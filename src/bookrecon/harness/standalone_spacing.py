"""Constrained vertical spacing variant for headerless/footerless standalone pages.

Operates strictly after an initial single-page Typst compilation succeeds on a VLM-declared
standalone page type (`frontmatter`, `title`, `copyright`, `colophon`, `backmatter`) that has
no running header/footer, no figures/tables/formulas/assets, a uniquely verified first-line
heading, and multiple bound `TextRegion` groups.

Derives ONLY:
  1. A local page-top inset (and conservative bottom margin if source bottom space requires it)
     in the page's local `#set page(...)` setup — never touching the book theme or left/right margins.
  2. Bounded positive `#v(...)` gaps before uniquely matched subsequent `#text-region(...)` macros
     when the source page has clear inter-group whitespace and the region remains shifted upward
     after accounting for cumulative prior shifts.

Trial-compiles in an isolated subdirectory and accepts the variant ONLY when unique ordered
line matching, >=2 verified anchor supports, content/line-break protection, and character-position
improvement all pass without overflow or layout anomalies.
"""

from __future__ import annotations

import difflib
import re
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import pdfplumber
from pydantic import BaseModel, Field

from ..bench.layout import (
    LayoutDelta,
    LayoutIR,
    LocalRegionMetrics,
    _extract_pdf_line_entries,
    _norm_line_alnum,
    _populate_region_displacement,
    compare_layout,
    measure_layout,
)
from ..typst_engine.compiler import TypstCompileResult, compile_book_typst
from ..typst_engine.palette import BookTypstPalette
from .page_plan import Block, PagePlan
from .text_regions import TextRegion, _find_line_intervals_in_block, _normalize_match_text

STANDALONE_PAGE_TYPES = frozenset({"frontmatter", "title", "copyright", "colophon", "backmatter"})
MAX_INTER_REGION_GAPS = 3

_RE_TEXT_REGION_OPEN = re.compile(r"(?m)^#text-region\(([^)\n]*)\)\[")
_RE_ASSET_OR_AMBIGUOUS = re.compile(
    r"(?:#(?:image|block-figure|side-figure|figure-row|table-block|table|mitex|mi|eq-tag)\s*[(\[]"
    r"|assets/"
    r"|\$)"
)
_EXCLUDED_NONTEXT_KINDS = frozenset({"table", "figure", "diagram", "image", "formula", "chart"})
_EXCLUDED_SOURCE_STYLES = frozenset({"header", "folio"})


class StandaloneSpacingOutcome(BaseModel):
    """Sanitized outcome of one constrained standalone-page spacing trial (zero raw book text)."""

    applied: bool = False
    reason: str = "not_eligible"
    page_type: str | None = None
    base_m_top_pt: float = 0.0
    trial_m_top_pt: float = 0.0
    base_m_bot_pt: float = 0.0
    trial_m_bot_pt: float = 0.0
    inter_region_gaps: list[dict[str, Any]] = Field(default_factory=list)
    supports_checked: int = 0
    supports_improved: int = 0
    base_char_p50_pt: float | None = None
    trial_char_p50_pt: float | None = None
    base_char_p95_pt: float | None = None
    trial_char_p95_pt: float | None = None
    char_pos_reason: str | None = None


def _source_lines_sorted(source_page: dict[str, Any]) -> list[dict[str, Any]]:
    """Return physical reading-order non-header/non-folio source lines with normalized text."""
    rows: list[dict[str, Any]] = []
    for orig_idx, ln in enumerate(source_page.get("lines") or []):
        if str(ln.get("style_id") or "body") in _EXCLUDED_SOURCE_STYLES:
            continue
        box = ln.get("source_bbox_bp")
        if not box or len(box) != 4:
            continue
        x0, y0, x1, y1 = (float(v) for v in box)
        if x1 <= x0 or y1 <= y0:
            continue
        txt = str(ln.get("text") or "").strip()
        norm = _norm_line_alnum(txt)
        if len(norm) < 2:
            continue
        rows.append(
            {
                "line_id": str(ln.get("line_id") or ln.get("id") or f"L{orig_idx + 1}"),
                "orig_idx": orig_idx,
                "norm": norm,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "yc": 0.5 * (y0 + y1),
                "is_formula": bool(ln.get("is_formula")),
            }
        )
    rows.sort(key=lambda r: (round(r["y0"], 1), r["x0"], r["orig_idx"]))
    return rows


def _render_lines_sorted(pdf_lines: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Return reading-order rendered PDF lines (including short 2+ char headings)."""
    if not pdf_lines:
        return []
    rows: list[dict[str, Any]] = []
    for ln in pdf_lines:
        norm = _norm_line_alnum(str(ln.get("text") or ""))
        if len(norm) < 2:
            continue
        top = ln.get("top")
        bottom = ln.get("bottom")
        x0 = ln.get("x0")
        chars = ln.get("chars")
        if x0 is None and isinstance(chars, list) and chars:
            xs = [float(c["x0"]) for c in chars if "x0" in c]
            x0 = min(xs) if xs else None
        if top is None or bottom is None or x0 is None:
            continue
        t_f, b_f = float(top), float(bottom)
        rows.append(
            {
                "norm": norm,
                "x0": float(x0),
                "top": t_f,
                "bottom": b_f,
                "yc": 0.5 * (t_f + b_f),
            }
        )
    rows.sort(key=lambda r: (round(r["yc"], 1), r["x0"]))
    return rows


def _line_matches_heading(heading_norm: str, cand_norm: str) -> bool:
    """Strict match predicate for heading verification (exact for short headings, high-ratio for longer)."""
    if not heading_norm or not cand_norm:
        return False
    if heading_norm == cand_norm:
        return True
    if min(len(heading_norm), len(cand_norm)) < 4:
        return False
    min_len = min(len(heading_norm), len(cand_norm))
    max_len = max(len(heading_norm), len(cand_norm))
    if (heading_norm in cand_norm or cand_norm in heading_norm) and (min_len / max_len) >= 0.75:
        return True
    return difflib.SequenceMatcher(None, heading_norm, cand_norm, autojunk=False).ratio() >= 0.80


def _verify_first_heading_displacement(
    heading_block: Block,
    src_lines: list[dict[str, Any]],
    ren_lines: list[dict[str, Any]],
) -> tuple[bool, float | None, float | None]:
    """Verify first non-slot heading uniquely matches source line 0 & render line 0.

    Returns `(verified, heading_dy_pt, src_heading_y0)`.
    """
    if not src_lines or not ren_lines:
        return False, None, None
    first_line_txt = next((ln.strip() for ln in heading_block.text.splitlines() if ln.strip()), "")
    heading_norm = _normalize_match_text(first_line_txt)
    if len(heading_norm) < 2:
        return False, None, None

    src_hits = [idx for idx, row in enumerate(src_lines) if _line_matches_heading(heading_norm, row["norm"])]
    if src_hits != [0]:
        return False, None, None

    ren_hits = [idx for idx, row in enumerate(ren_lines) if _line_matches_heading(heading_norm, row["norm"])]
    if ren_hits != [0]:
        return False, None, None

    dy = round(float(ren_lines[0]["yc"] - src_lines[0]["yc"]), 2)
    return True, dy, float(src_lines[0]["y0"])


def _extract_plan_region_runs(plan: PagePlan) -> list[tuple[str, list[int], list[Block]]]:
    """Extract contiguous bound region runs `(rid, block_indices, blocks)` in plan order."""
    runs: list[tuple[str, list[int], list[Block]]] = []
    cur_rid: str | None = None
    cur_idxs: list[int] = []
    cur_blocks: list[Block] = []

    def _flush() -> None:
        nonlocal cur_rid, cur_idxs, cur_blocks
        if cur_rid is not None and cur_blocks:
            runs.append((cur_rid, list(cur_idxs), list(cur_blocks)))
        cur_rid = None
        cur_idxs = []
        cur_blocks = []

    for idx, blk in enumerate(plan.blocks):
        rid = blk.region_ref(plan.regions)
        if rid is not None:
            if rid == cur_rid:
                cur_idxs.append(idx)
                cur_blocks.append(blk)
            else:
                _flush()
                cur_rid = rid
                cur_idxs = [idx]
                cur_blocks = [blk]
        else:
            _flush()
    _flush()
    return runs


def _verify_region_block_content(
    reg: TextRegion,
    run_blocks: list[Block],
    source_page: dict[str, Any],
) -> bool:
    """Confirm that the plan blocks bound to `reg` match `reg`'s source evidence lines in order."""
    blk_norm = _normalize_match_text("\n".join(b.text for b in run_blocks))
    if len(blk_norm) < 8:
        return False
    raw_lines = source_page.get("lines") or []
    by_id: dict[str, dict[str, Any]] = {}
    for orig_idx, ln in enumerate(raw_lines):
        lid = str(ln.get("line_id") or ln.get("id") or f"L{orig_idx + 1}")
        by_id[lid] = ln

    usable: list[str] = []
    for lid in reg.evidence_line_ids:
        ln = by_id.get(lid)
        if not ln:
            continue
        norm = _normalize_match_text(str(ln.get("text") or ""))
        if len(norm) >= 4:
            usable.append(norm)
    if len(usable) < 2:
        return False

    matched = 0
    prev_end = -1
    for ln_norm in usable:
        intervals = _find_line_intervals_in_block(ln_norm, blk_norm)
        ordered = [iv for iv in intervals if iv[0] >= prev_end - 2]
        if ordered:
            matched += 1
            prev_end = ordered[0][1]
    return matched >= 2 and (matched / len(usable)) >= 0.50


def _collect_bound_region_metrics(
    bound_rids: list[str],
    regions: dict[str, TextRegion],
    source_page: dict[str, Any],
    pdf_lines: list[dict[str, Any]],
    layout_delta: LayoutDelta | None,
    *,
    page_count: int = 1,
) -> dict[str, LocalRegionMetrics]:
    """Return `LocalRegionMetrics` for every bound region, reusing `layout_delta.local_regions`
    and filling any body-width bound region using the exact same unique ordered line matcher.
    """
    by_rid: dict[str, LocalRegionMetrics] = {}
    if layout_delta is not None:
        for lm in layout_delta.local_regions:
            by_rid[lm.region_id] = lm

    missing = [rid for rid in bound_rids if rid not in by_rid and rid in regions]
    if not missing:
        return by_rid

    raw_lines = source_page.get("lines") or []
    by_id: dict[str, dict[str, Any]] = {}
    source_norm_counts: Counter[str] = Counter()
    for orig_idx, ln in enumerate(raw_lines):
        lid = str(ln.get("line_id") or ln.get("id") or f"L{orig_idx + 1}")
        by_id[lid] = ln
        box = ln.get("source_bbox_bp")
        if box and len(box) == 4:
            norm = _norm_line_alnum(str(ln.get("text") or ""))
            if len(norm) >= 4:
                source_norm_counts[norm] += 1

    region_norm_rids: dict[str, set[str]] = {}
    for rid, reg in regions.items():
        for lid in reg.evidence_line_ids:
            ln = by_id.get(lid)
            if not ln:
                continue
            box = ln.get("source_bbox_bp")
            if box and len(box) == 4:
                norm = _norm_line_alnum(str(ln.get("text") or ""))
                if len(norm) >= 4:
                    region_norm_rids.setdefault(norm, set()).add(rid)
    duplicate_norms = {n for n, c in source_norm_counts.items() if c >= 2} | {
        n for n, rids in region_norm_rids.items() if len(rids) >= 2
    }
    pdf_entries = _extract_pdf_line_entries(pdf_lines)

    pdf_claims: dict[int, list[LocalRegionMetrics]] = {}
    for rid in missing:
        reg = regions[rid]
        m = LocalRegionMetrics(region_id=rid, style_id=reg.style_id)
        claimed = _populate_region_displacement(
            m,
            reg,
            by_id,
            pdf_entries,
            page_count=page_count,
            duplicate_source_norms=duplicate_norms,
        )
        for p_idx in claimed:
            pdf_claims.setdefault(p_idx, []).append(m)
        by_rid[rid] = m

    for claimed_list in pdf_claims.values():
        if len(claimed_list) >= 2:
            for item in claimed_list:
                item.displacement_reliable = False
                item.displacement_kind = "unreliable"
    return by_rid


def _has_ambiguous_page_structures(
    plan: PagePlan,
    clean_body: str,
    setup: str,
    source_page: dict[str, Any],
    expected_figs: list[str],
    expected_tables: int,
    ref_formulas: list[str],
) -> bool:
    """Reject pages with figures, tables, equations, or relative asset references."""
    if expected_figs or expected_tables > 0 or ref_formulas:
        return True
    if any(b.role in ("figure", "row", "side-left", "side-right", "wrap-left", "wrap-right", "table", "equation") for b in plan.blocks):
        return True
    if _RE_ASSET_OR_AMBIGUOUS.search(clean_body) or _RE_ASSET_OR_AMBIGUOUS.search(setup):
        return True
    for nt in source_page.get("nontext_blocks") or []:
        if str(nt.get("kind") or "").lower() in _EXCLUDED_NONTEXT_KINDS:
            return True
    for ln in source_page.get("lines") or []:
        if ln.get("is_formula"):
            return True
    return False


def _source_gap_above_region(
    reg: TextRegion,
    src_lines: list[dict[str, Any]],
) -> float | None:
    """Measure the vertical whitespace gap in the source page directly above `reg.bbox_bp[1]`."""
    reg_y0 = float(reg.bbox_bp[1])
    ev_ids = set(reg.evidence_line_ids)
    above_y1s = [
        float(row["y1"])
        for row in src_lines
        if row["line_id"] not in ev_ids and float(row["yc"]) < reg_y0
    ]
    if not above_y1s:
        return None
    prev_y1 = max(above_y1s)
    return round(reg_y0 - prev_y1, 2)


def _match_text_region_macros(
    clean_body: str,
    region_runs: list[tuple[str, list[int], list[Block]]],
    regions: dict[str, TextRegion],
) -> list[tuple[str, int]] | None:
    """Verify exact 1-to-1 ordered correspondence between plan region runs and `#text-region(...)` macros."""
    matches = list(_RE_TEXT_REGION_OPEN.finditer(clean_body))
    if len(matches) != len(region_runs):
        return None
    out: list[tuple[str, int]] = []
    for m, (rid, _, _) in zip(matches, region_runs, strict=True):
        reg = regions.get(rid)
        if reg is None:
            return None
        if m.group(1).strip() != reg.typst_args().strip():
            return None
        out.append((rid, m.start()))
    return out


def _headings_and_first_region_agree(
    heading_dy: float,
    first_reg_dy: float,
    min_shift_pt: float,
) -> bool:
    """Require same direction and mutually consistent magnitude before adjusting top inset."""
    if heading_dy * first_reg_dy <= 0.0:
        return False
    ah, ar = abs(heading_dy), abs(first_reg_dy)
    if ah < min_shift_pt or ar < min_shift_pt:
        return False
    lo, hi = min(ah, ar), max(ah, ar)
    if (lo / hi) < 0.45:
        return False
    return abs(heading_dy - first_reg_dy) <= max(14.0, 0.55 * hi)


def try_standalone_spacing_variant(
    *,
    plan: PagePlan | None,
    clean_body: str,
    hdr_c: str | None,
    ftr_c: str | None,
    base_setup: str,
    base_res: TypstCompileResult,
    cur_theme_typ: str,
    palette: BookTypstPalette,
    p_work: Path,
    ppi: float,
    pw: float,
    ph: float,
    m_l: float,
    m_r: float,
    m_top: float,
    m_bot: float,
    hdr_asc: float,
    ftr_desc: float,
    is_odd: bool,
    source_layout: LayoutIR,
    source_page: dict[str, Any],
    text_regions: dict[str, TextRegion],
    expected_figs: list[str],
    expected_tables: int,
    ref_formulas: list[str],
    body_pitch_pt: float,
    make_page_setup: Callable[..., str],
    verify_structural: Callable[[Path, str, int, int], Any],
    content_regressed: Callable[[Any, Any], bool],
    compare_char_positions: Callable[[Any, Any], tuple[int, str]],
) -> tuple[str | None, str | None, TypstCompileResult | None, StandaloneSpacingOutcome]:
    """Try one reversible, evidence-grounded spacing variant on an eligible standalone page.

    Returns `(variant_body, variant_setup, variant_res, outcome)`. On abstention or rejection,
    the first three elements are `(None, None, None)` and `p_work` remains completely untouched.
    """
    outcome = StandaloneSpacingOutcome(
        page_type=plan.page_type if plan is not None else None,
        base_m_top_pt=round(m_top, 2),
        trial_m_top_pt=round(m_top, 2),
        base_m_bot_pt=round(m_bot, 2),
        trial_m_bot_pt=round(m_bot, 2),
    )
    if plan is None:
        outcome.reason = "no_plan"
        return None, None, None, outcome
    if plan.page_type not in STANDALONE_PAGE_TYPES:
        outcome.reason = "ineligible_page_type"
        return None, None, None, outcome
    if hdr_c or ftr_c or any(b.role in ("header", "footer") for b in plan.blocks):
        outcome.reason = "has_header_or_footer"
        return None, None, None, outcome
    if base_res.page_count != 1 or not base_res.page_images:
        outcome.reason = "base_not_single_page"
        return None, None, None, outcome
    if _has_ambiguous_page_structures(
        plan, clean_body, base_setup, source_page, expected_figs, expected_tables, ref_formulas
    ):
        outcome.reason = "ambiguous_nontext_or_assets"
        return None, None, None, outcome

    non_slot = [(i, b) for i, b in enumerate(plan.blocks) if b.role not in ("header", "footer")]
    if not non_slot or non_slot[0][1].role != "heading":
        outcome.reason = "first_block_not_heading"
        return None, None, None, outcome
    first_heading_idx, first_heading_blk = non_slot[0]

    region_runs = _extract_plan_region_runs(plan)
    if len(region_runs) < 2:
        outcome.reason = "insufficient_bound_regions"
        return None, None, None, outcome
    rids_in_order = [rid for rid, _, _ in region_runs]
    if len(set(rids_in_order)) != len(rids_in_order):
        outcome.reason = "duplicate_region_binding"
        return None, None, None, outcome
    if any(idxs[0] <= first_heading_idx for _, idxs, _ in region_runs):
        outcome.reason = "region_not_after_heading"
        return None, None, None, outcome

    macro_positions = _match_text_region_macros(clean_body, region_runs, plan.regions)
    if macro_positions is None:
        outcome.reason = "region_macro_mismatch"
        return None, None, None, outcome

    src_lines = _source_lines_sorted(source_page)
    if len(src_lines) < 3:
        outcome.reason = "insufficient_source_lines"
        return None, None, None, outcome

    trial_dir: Path | None = None
    accepted = False
    try:
        # Inspect initial compiled PDF once (read-only)
        base_ren_g = cv2.imread(base_res.page_images[0], cv2.IMREAD_GRAYSCALE)
        if base_ren_g is None:
            outcome.reason = "missing_base_render"
            return None, None, None, outcome
        with pdfplumber.open(base_res.pdf_path) as pdf:
            if not pdf.pages:
                outcome.reason = "empty_base_pdf"
                return None, None, None, outcome
            base_pdf_lines = pdf.pages[0].extract_text_lines(return_chars=True)
            base_pdf_chars = pdf.pages[0].chars

        base_ren_lines = _render_lines_sorted(base_pdf_lines)
        h_ok, base_heading_dy, _src_heading_y0 = _verify_first_heading_displacement(
            first_heading_blk, src_lines, base_ren_lines
        )
        if not h_ok or base_heading_dy is None:
            outcome.reason = "first_heading_unverified"
            return None, None, None, outcome

        base_layout = compare_layout(
            source_layout,
            measure_layout(base_ren_g),
            source_page,
            base_pdf_lines,
            base_pdf_chars,
            page_count=1,
            regions=text_regions,
        )
        base_reg_metrics = _collect_bound_region_metrics(
            rids_in_order, text_regions, source_page, base_pdf_lines, base_layout, page_count=1
        )

        # Verify the first bound region after heading matches both source & render reliably
        first_rid, _, first_run_blocks = region_runs[0]
        first_reg = plan.regions.get(first_rid)
        first_m = base_reg_metrics.get(first_rid)
        if (
            first_reg is None
            or not first_reg.reliable
            or first_m is None
            or not first_m.displacement_reliable
            or first_m.dy_top_pt is None
            or first_m.dy_pt is None
            or not _verify_region_block_content(first_reg, first_run_blocks, source_page)
        ):
            outcome.reason = "first_region_unverified"
            return None, None, None, outcome

        # Measure rendered content span and source bottom space for safe bounds
        ren_first_top = min(row["top"] for row in base_ren_lines)
        ren_last_bot = max(row["bottom"] for row in base_ren_lines)
        ren_content_h = max(24.0, ren_last_bot - ren_first_top)
        src_last_y1 = max(row["y1"] for row in src_lines)
        src_bottom_space = max(0.0, ph - src_last_y1)

        ref_pitch = max(12.0, float(body_pitch_pt or 14.0), float(first_reg.baseline_pitch_pt or 0.0))
        min_top_bound = round(max(12.0, 0.025 * ph), 2)
        safe_bot_floor = round(max(12.0, 0.025 * ph), 2)

        # 1. Derive evidence-grounded independent page-top inset (only when heading & first region agree)
        min_shift_pt = max(4.0, 0.30 * ref_pitch)
        new_m_top = float(m_top)
        if _headings_and_first_region_agree(base_heading_dy, float(first_m.dy_top_pt), min_shift_pt):
            common_dy = 0.5 * (base_heading_dy + float(first_m.dy_top_pt))
            proposed_top = m_top - common_dy
            # Reserve conservative bottom margin if source content extends closer to paper bottom than default m_bot
            tentative_bot = (
                max(safe_bot_floor, min(m_bot, round(src_bottom_space - 4.0, 2)))
                if src_bottom_space < m_bot
                else float(m_bot)
            )
            max_top_bound = min(0.45 * ph, max(min_top_bound, ph - tentative_bot - ren_content_h - 8.0))
            clamped_top = round(max(min_top_bound, min(max_top_bound, proposed_top)), 2)
            if abs(clamped_top - m_top) >= 3.0:
                new_m_top = clamped_top

        effective_top_shift = round(new_m_top - m_top, 2)

        # 2. Derive bounded positive `#v(...)` gaps before uniquely matched subsequent reliable regions
        cumulative_shift = effective_top_shift
        macro_pos_by_rid = dict(macro_positions)
        gap_insertions: list[tuple[int, str, float]] = []  # (char_offset, rid, gap_pt)
        verified_subsequent_rids: list[str] = []

        # Conservative bottom margin (reduced only if needed and bounded by actual source bottom whitespace)
        new_m_bot = float(m_bot)
        prelim_total_v = 0.0
        max_single_v = round(0.65 * ph, 2)

        # First pass to check if bottom margin needs conservative expansion for downward content
        tentative_gaps: list[tuple[int, str, float, float]] = []  # (offset, rid, raw_v, src_gap)
        for rid, _, run_blocks in region_runs[1:]:
            reg = plan.regions.get(rid)
            rm = base_reg_metrics.get(rid)
            if (
                reg is None
                or not reg.reliable
                or rm is None
                or not rm.displacement_reliable
                or rm.dy_top_pt is None
                or rm.dy_pt is None
                or not _verify_region_block_content(reg, run_blocks, source_page)
            ):
                continue
            verified_subsequent_rids.append(rid)
            if len(tentative_gaps) >= MAX_INTER_REGION_GAPS:
                continue
            src_gap = _source_gap_above_region(reg, src_lines)
            reg_pitch = max(ref_pitch, float(reg.baseline_pitch_pt or 0.0))
            if src_gap is None or src_gap < max(12.0, 1.15 * reg_pitch):
                continue
            residual_dy = float(rm.dy_top_pt) + cumulative_shift
            if residual_dy > -max(5.0, 0.35 * reg_pitch):
                continue
            raw_v = min(-residual_dy, src_gap, max_single_v)
            if raw_v < 4.0:
                continue
            tentative_gaps.append((macro_pos_by_rid[rid], rid, round(raw_v, 2), src_gap))
            cumulative_shift += round(raw_v, 2)
            prelim_total_v += round(raw_v, 2)

        projected_bottom = ren_last_bot + effective_top_shift + prelim_total_v
        if (
            (effective_top_shift > 0.0 or prelim_total_v > 0.0)
            and projected_bottom > (ph - m_bot - 4.0)
            and src_bottom_space < m_bot
        ):
            new_m_bot = round(max(safe_bot_floor, min(m_bot, src_bottom_space - 4.0)), 2)

        # Enforce page vertical slack budget so added `#v` stays conservative and avoids overflow
        available_slack = max(0.0, (ph - new_m_top - new_m_bot) - ren_content_h - 4.0)
        used_v = 0.0
        for offset, rid, raw_v, _src_gap in tentative_gaps:
            remain = available_slack - used_v
            if remain < 4.0:
                break
            v_pt = round(min(raw_v, remain), 2)
            if v_pt < 4.0:
                continue
            gap_insertions.append((offset, rid, v_pt))
            used_v += v_pt

        if abs(new_m_top - m_top) < 3.0 and not gap_insertions:
            outcome.reason = "no_supported_adjustment"
            return None, None, None, outcome

        # Build modified body (inserting `#v(...)` right-to-left to preserve character offsets)
        trial_body = clean_body
        for offset, _rid, v_pt in sorted(gap_insertions, key=lambda item: item[0], reverse=True):
            trial_body = trial_body[:offset] + f"#v({v_pt:.2f}pt)\n" + trial_body[offset:]

        trial_setup = make_page_setup(
            pw,
            ph,
            m_l,
            m_r,
            new_m_top,
            new_m_bot,
            is_odd=is_odd,
            header_content=None,
            footer_content=None,
            header_ascent=hdr_asc,
            footer_descent=ftr_desc,
        )

        outcome.trial_m_top_pt = round(new_m_top, 2)
        outcome.trial_m_bot_pt = round(new_m_bot, 2)
        outcome.inter_region_gaps = [{"region_id": rid, "v_pt": v_pt} for _, rid, v_pt in gap_insertions]

        # Trial-compile in a unique isolated subdirectory so `p_work` is never polluted or overwritten
        p_work.mkdir(parents=True, exist_ok=True)
        trial_dir = Path(tempfile.mkdtemp(prefix="_standalone_spacing_trial_", dir=p_work))
        try:
            trial_res = compile_book_typst(
                cur_theme_typ + "\n" + trial_setup + "\n" + trial_body + "\n",
                palette,
                trial_dir,
                ppi=ppi,
            )
        except Exception:  # noqa: BLE001
            outcome.reason = "trial_compile_error"
            return None, None, None, outcome

        if trial_res.page_count != 1 or not trial_res.page_images:
            outcome.reason = "trial_overflow"
            return None, None, None, outcome
        if trial_res.total_image_xobjects > base_res.total_image_xobjects:
            outcome.reason = "trial_image_xobject_regressed"
            return None, None, None, outcome

        trial_ren_g = cv2.imread(trial_res.page_images[0], cv2.IMREAD_GRAYSCALE)
        if trial_ren_g is None:
            outcome.reason = "missing_trial_render"
            return None, None, None, outcome

        with pdfplumber.open(trial_res.pdf_path) as pdf:
            if not pdf.pages:
                outcome.reason = "empty_trial_pdf"
                return None, None, None, outcome
            trial_pdf_lines = pdf.pages[0].extract_text_lines(return_chars=True)
            trial_pdf_chars = pdf.pages[0].chars

        trial_ren_lines = _render_lines_sorted(trial_pdf_lines)
        th_ok, trial_heading_dy, _ = _verify_first_heading_displacement(
            first_heading_blk, src_lines, trial_ren_lines
        )
        if not th_ok or trial_heading_dy is None:
            outcome.reason = "trial_heading_unverified"
            return None, None, None, outcome

        trial_layout = compare_layout(
            source_layout,
            measure_layout(trial_ren_g),
            source_page,
            trial_pdf_lines,
            trial_pdf_chars,
            page_count=1,
            regions=text_regions,
        )
        trial_reg_metrics = _collect_bound_region_metrics(
            rids_in_order, text_regions, source_page, trial_pdf_lines, trial_layout, page_count=1
        )

        # Structural & content protection checks
        base_tel = verify_structural(
            Path(base_res.pdf_path), clean_body, base_res.page_count, base_res.total_image_xobjects
        )
        trial_tel = verify_structural(
            Path(trial_res.pdf_path), trial_body, trial_res.page_count, trial_res.total_image_xobjects
        )
        base_tel.layout = base_layout
        trial_tel.layout = trial_layout

        if base_layout.char_pos is not None:
            outcome.base_char_p50_pt = base_layout.char_pos.p50_pt
            outcome.base_char_p95_pt = base_layout.char_pos.p95_pt
        if trial_layout.char_pos is not None:
            outcome.trial_char_p50_pt = trial_layout.char_pos.p50_pt
            outcome.trial_char_p95_pt = trial_layout.char_pos.p95_pt

        if (
            content_regressed(trial_tel, base_tel)
            or trial_tel.char_overlap_collisions > base_tel.char_overlap_collisions
            or trial_tel.bare_math_leaks > base_tel.bare_math_leaks
            or trial_tel.literal_dollar_leaks > base_tel.literal_dollar_leaks
        ):
            outcome.reason = "trial_content_or_collision_regressed"
            return None, None, None, outcome

        # Line-break & layout anomaly protection
        if trial_layout.render.extent is None:
            outcome.reason = "trial_empty_ink"
            return None, None, None, outcome
        if trial_layout.render.extent.top < 1.5 or trial_layout.render.extent.bottom > 98.5:
            outcome.reason = "trial_edge_clip_risk"
            return None, None, None, outcome
        if base_layout.eligible_breaks > 0 and trial_layout.preserved_breaks < base_layout.preserved_breaks:
            outcome.reason = "trial_line_breaks_regressed"
            return None, None, None, outcome
        if trial_layout.penalty_without_char_pos() > base_layout.penalty_without_char_pos() + 0.5:
            outcome.reason = "trial_layout_penalty_regressed"
            return None, None, None, outcome

        # Verify >=2 anchor supports improved and no verified anchor regressed
        anchor_pairs: list[tuple[float, float]] = [(base_heading_dy, trial_heading_dy)]
        for rid in [first_rid, *verified_subsequent_rids]:
            bm = base_reg_metrics.get(rid)
            tm = trial_reg_metrics.get(rid)
            if bm is None or tm is None or not tm.displacement_reliable or bm.dy_top_pt is None or tm.dy_top_pt is None:
                outcome.reason = "trial_region_reliability_lost"
                return None, None, None, outcome
            if bm.eligible_breaks > 0 and tm.preserved_breaks < bm.preserved_breaks:
                outcome.reason = "trial_local_breaks_regressed"
                return None, None, None, outcome
            anchor_pairs.append((float(bm.dy_top_pt), float(tm.dy_top_pt)))

        supports_improved = 0
        supports_aligned_or_improved = 0
        for b_dy, t_dy in anchor_pairs:
            if abs(t_dy) > max(abs(b_dy) + 2.5, 5.0):
                outcome.reason = "trial_anchor_regressed"
                return None, None, None, outcome
            if abs(t_dy) <= abs(b_dy) - 2.0:
                supports_improved += 1
                supports_aligned_or_improved += 1
            elif abs(t_dy) <= 4.0:
                supports_aligned_or_improved += 1

        outcome.supports_checked = len(anchor_pairs)
        outcome.supports_improved = supports_improved
        top_changed = abs(new_m_top - m_top) >= 3.0
        min_improved = 2 if top_changed else 1
        if len(anchor_pairs) < 2 or supports_improved < min_improved or supports_aligned_or_improved < 2:
            outcome.reason = "insufficient_support_improvement"
            return None, None, None, outcome

        # Require strict character-position improvement on identical matched source-char set
        pos_cmp, pos_reason = compare_char_positions(trial_tel, base_tel)
        outcome.char_pos_reason = pos_reason
        if pos_cmp <= 0:
            outcome.reason = f"char_pos_rejected:{pos_reason}"
            return None, None, None, outcome

        # Also verify vertical char-position error itself improved when available
        if (
            base_layout.char_pos is not None
            and trial_layout.char_pos is not None
            and base_layout.char_pos.dy_p50_pt is not None
            and trial_layout.char_pos.dy_p50_pt is not None
            and trial_layout.char_pos.dy_p50_pt > base_layout.char_pos.dy_p50_pt - 1.5
        ):
            outcome.reason = "char_dy_not_improved"
            return None, None, None, outcome

        accepted = True
        outcome.applied = True
        outcome.reason = "accepted"
        return trial_body, trial_setup, trial_res, outcome
    except Exception:  # noqa: BLE001
        outcome.reason = "trial_internal_error"
        return None, None, None, outcome
    finally:
        if not accepted and trial_dir is not None:
            shutil.rmtree(trial_dir, ignore_errors=True)
