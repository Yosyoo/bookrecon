"""Candidate local text-region geometry extraction from Stage 0 physical line evidence.

Groups contiguous prose lines sharing local frame geometry (left edge, width, line height,
style role) into stable-ID candidate regions (`R1`, `R2`, ...) using robust multi-line
statistics that guard against short paragraph-ending lines, formulas, and OCR noise.

The VLM decides whether a block should bind a candidate region ID; deterministic code then
emits `#text-region(...)` so Typst reflows contiguous paragraphs naturally inside the
measured local frame without line-by-line or character-by-character coordinate tracing.
"""

from __future__ import annotations

import difflib
import math
import re
from collections import Counter
from statistics import median
from typing import Any, Literal

from pydantic import BaseModel, Field

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_MATH_OP = re.compile(r"(?:\\frac|\\lim|\\int|\\sum|\\sqrt|[=<>≤≥⩽⩾±×÷∑∫∞∂∇])")
_RE_NON_SPACE = re.compile(r"\S")

_EXCLUDED_STYLES = frozenset({"header", "folio"})
_EXCLUDED_LAYOUT_ROLES = frozenset(
    {"header", "footer", "folio", "display_formula", "formula_number", "table", "stamp_or_seal"}
)


class TextRegion(BaseModel):
    """Measured local text-frame geometry backed by multi-line physical evidence."""

    region_id: str
    bbox_bp: tuple[float, float, float, float]
    left_offset_bp: float
    width_bp: float
    min_left_offset_bp: float = 0.0
    max_width_bp: float | None = None
    char_pitch_pt: float | None = None
    font_size_pt: float | None = None
    font_size_source: Literal["char_pitch", "baseline_ratio", "none"] = "none"
    baseline_pitch_pt: float | None = None
    first_line_indent_em: float = 2.0
    hanging_indent_em: float = 0.0
    line_count: int
    full_line_count: int = 0
    evidence_line_ids: list[str] = Field(default_factory=list)
    style_id: str = "body"
    layout_role: str | None = None
    reliable: bool = True
    differs_from_body: bool = False
    sample_text: str = ""

    def effective_left_offset_bp(self) -> float:
        """Return bounded left offset; allow safe negative shifts only for reliable regions.

        Ordinary body prose regions aligned to the shared body frame are reprojected to `0.0pt`
        via `estimate_page_body_frame()` + `reproject_text_regions_to_frame()`, preventing any
        split-margin discontinuity without relaxing the safety clamp on unreliable local regions.
        """
        raw = float(self.left_offset_bp)
        if raw < 0.0:
            if not self.reliable:
                return 0.0
            return round(max(float(self.min_left_offset_bp), raw), 2)
        return round(raw, 2)

    def typst_args(self, *, max_width_bp: float | None = None) -> str:
        """Build deterministic `#text-region(...)` keyword arguments for Typst reflow."""
        left = self.effective_left_offset_bp()
        width = max(48.0, float(self.width_bp))
        bound_w = max_width_bp if max_width_bp is not None else self.max_width_bp
        if bound_w is not None and bound_w > 48.0:
            avail = bound_w - left if left >= 0.0 else bound_w + abs(left)
            width = min(width, max(48.0, avail))
        args = [f"left: {left:.2f}pt", f"width: {width:.2f}pt"]
        if self.font_size_pt is not None and 5.5 <= self.font_size_pt <= 24.0:
            args.append(f"size: {self.font_size_pt:.2f}pt")
        if self.baseline_pitch_pt is not None and 7.0 <= self.baseline_pitch_pt <= 42.0:
            args.append(f"pitch: {self.baseline_pitch_pt:.2f}pt")
        args.append(f"indent: {max(0.0, float(self.first_line_indent_em)):.2f}em")
        if self.hanging_indent_em > 0.05:
            args.append(f"hanging: {min(6.0, float(self.hanging_indent_em)):.2f}em")
        return ", ".join(args)


def _effective_em_count(text: str) -> float:
    """Count effective em units: CJK/fullwidth = 1.0, halfwidth ASCII = 0.5 (excluding spaces)."""
    total = 0.0
    for ch in text:
        if ch.isspace():
            continue
        total += 1.0 if ord(ch) > 127 else 0.5
    return total


def sanitize_explicit_gaps(
    text: str,
    explicit_gaps: Any,
    line_width_bp: float,
) -> list[tuple[int, float]]:
    """Validate decoder `explicit_gaps` (`(char_index, gap_bp)`) against text length and line width."""
    if not explicit_gaps or not text or line_width_bp <= 0.0:
        return []
    n_text = len(text)
    by_idx: dict[int, float] = {}
    for item in explicit_gaps:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        try:
            idx = int(item[0])
            gap = float(item[1])
        except (TypeError, ValueError):
            continue
        if not (0 < idx < n_text) or not math.isfinite(gap) or gap <= 0.0 or gap >= line_width_bp:
            continue
        if idx not in by_idx or gap > by_idx[idx]:
            by_idx[idx] = gap
    if not by_idx:
        return []
    valid = sorted(by_idx.items(), key=lambda kv: kv[0])
    if sum(g for _, g in valid) >= 0.92 * line_width_bp:
        return []
    return valid


def effective_text_width_bp(
    text: str,
    line_width_bp: float,
    explicit_gaps: Any,
) -> tuple[float, float, list[tuple[int, float]]]:
    """Return `(net_text_width_bp, total_gap_bp, valid_gaps)` excluding explicit horizontal whitespace."""
    valid = sanitize_explicit_gaps(text, explicit_gaps, line_width_bp)
    total_gap = sum(g for _, g in valid)
    return max(0.0, line_width_bp - total_gap), total_gap, valid


def _is_formula_like_text(text: str) -> bool:
    """Detect math-heavy lines so formula spans do not pollute CJK pitch/size statistics."""
    non_sp = _RE_NON_SPACE.findall(text)
    if not non_sp:
        return True
    cjk_n = len(_RE_CJK.findall(text))
    math_ops = len(_RE_MATH_OP.findall(text))
    if math_ops >= 2 and cjk_n < 4:
        return True
    return bool(math_ops >= 3 and cjk_n / max(len(non_sp), 1) < 0.35)


def _box_overlap_ratio(
    ax0: float, ay0: float, ax1: float, ay1: float,
    bx0: float, by0: float, bx1: float, by1: float,
) -> float:
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    area_a = max(1.0, (ax1 - ax0) * (ay1 - ay0))
    return ((ix1 - ix0) * (iy1 - iy0)) / area_a


def _layout_role_for_box(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    layout_boxes: list[dict[str, Any]] | None,
) -> str | None:
    if not layout_boxes:
        return None
    best_role: str | None = None
    best_ov = 0.45
    for lb in layout_boxes:
        bb = lb.get("bbox_bp")
        if not bb or len(bb) != 4:
            continue
        ov = _box_overlap_ratio(x0, y0, x1, y1, float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        if ov >= best_ov:
            best_ov = ov
            best_role = str(lb.get("role") or lb.get("label") or "")
    return best_role


def _blocked_between(
    y_top: float,
    y_bot: float,
    nt_boxes: list[tuple[float, float, float, float]],
    min_width: float,
) -> bool:
    for fx0, fy0, fx1, fy1 in nt_boxes:
        if (fx1 - fx0) >= min_width and fy0 >= y_top - 2.0 and fy1 <= y_bot + 2.0:
            return True
    return False


def _summarize_group(
    group: list[dict[str, Any]],
    *,
    region_id: str,
    page_width: float,
    body_x0: float,
    body_width: float,
    body_size_pt: float,
    body_pitch_pt: float | None,
) -> TextRegion | None:
    """Compute robust multi-line geometry statistics for one candidate line group."""
    if len(group) < 2:
        return None

    h_med = float(median(item["h"] for item in group))
    x0_vals = sorted(item["x0"] for item in group)
    # Guard against 2em-indented paragraph-first lines pulling the left edge right,
    # and against single noisy left-outlier specks pulling it left.
    idx_q = min(len(x0_vals) - 1, max(0, int(0.2 * (len(x0_vals) - 1))))
    q_x0 = x0_vals[idx_q]
    left_cluster = [x for x in x0_vals if abs(x - q_x0) <= max(6.0, 0.9 * max(h_med, body_size_pt))]
    x0_bp = float(median(left_cluster)) if left_cluster else q_x0

    max_x1 = max(item["x1"] for item in group)
    max_lw = max(item["w"] for item in group)
    if max_lw < 36.0:
        return None

    # Full-width lines exclude short paragraph-ending lines and stray narrow fragments.
    full_lines = [
        item
        for item in group
        if item["x1"] >= max_x1 - max(12.0, 2.2 * h_med)
        and item["w"] >= 0.72 * max_lw
        and item["eff_em"] >= 6.0
    ]
    if len(full_lines) >= 2:
        x1_bp = float(median(item["x1"] for item in full_lines))
    elif len(full_lines) == 1:
        x1_bp = float(full_lines[0]["x1"])
    else:
        return None

    width_bp = round(max(40.0, x1_bp - x0_bp), 2)
    left_offset_bp = round(x0_bp - body_x0, 2)

    # Reliable CJK character pitch & font size from clean, continuous full-width CJK lines only.
    # Subtract validated explicit_gaps so column/leader/key-value whitespace never inflates pitch,
    # and enforce scale-invariant pitch/height consistency to reject sparse aligned lines.
    cjk_pitches: list[float] = []
    for item in full_lines:
        if item["cjk_n"] < 6 or item["eff_em"] < 8.0:
            continue
        if item["cjk_n"] / max(item["non_space_n"], 1) < 0.5:
            continue
        if item["w"] < 0.72 * width_bp:
            continue
        if item["gap_frac"] >= 0.35 or item["net_w"] <= 0.0:
            continue
        pitch = item["net_w"] / item["eff_em"]
        line_h = max(item["h"], 1.0)
        # Scale-invariant ratio check: continuous CJK advance is close to line box height;
        # sparse/leader/column lines without recorded gaps exhibit pitch >> line_h and are rejected.
        if not (0.65 * line_h <= pitch <= 1.45 * line_h):
            continue
        if 4.0 <= pitch <= 36.0:
            cjk_pitches.append(pitch)

    char_pitch_pt: float | None = None
    font_size_pt: float | None = None
    font_size_source: Literal["char_pitch", "baseline_ratio", "none"] = "none"
    if len(cjk_pitches) >= 2:
        med_pitch = float(median(cjk_pitches))
        pitch_inliers = [p for p in cjk_pitches if abs(p - med_pitch) <= max(0.8, 0.18 * med_pitch)]
        if len(pitch_inliers) >= 2 and (len(pitch_inliers) / len(cjk_pitches)) >= 0.65:
            char_pitch_pt = round(float(median(pitch_inliers)), 2)
            # Cross-check against median line-box height so stretched tracking doesn't inflate font size.
            if 0.78 * h_med <= char_pitch_pt <= 1.28 * h_med:
                font_size_pt = char_pitch_pt
            else:
                font_size_pt = round(max(4.0, min(36.0, min(char_pitch_pt, h_med * 1.15))), 2)
            font_size_source = "char_pitch"

    est_sz = font_size_pt or h_med or body_size_pt

    # Baseline-to-baseline pitch from consecutive line pairs inside this group.
    dys: list[float] = []
    for i in range(1, len(group)):
        dy = group[i]["baseline_y"] - group[i - 1]["baseline_y"]
        if 0.85 * est_sz <= dy <= 2.55 * est_sz:
            dys.append(dy)
    baseline_pitch_pt = round(float(median(dys)), 2) if dys else None

    # For dense lines without reliable CJK char-pitch estimation, invert local font size
    # from reliable multi-pair local baseline pitch and the book's measured size/pitch ratio.
    # Use median + inlier consistency ratio so a single paragraph gap does not invalidate the region.
    if (
        font_size_pt is None
        and baseline_pitch_pt is not None
        and len(dys) >= 2
        and body_pitch_pt is not None
        and body_pitch_pt > 0.0
    ):
        tol = max(1.2, 0.14 * baseline_pitch_pt)
        inliers = [d for d in dys if abs(d - baseline_pitch_pt) <= tol]
        if len(inliers) >= 2 and (len(inliers) / len(dys)) >= 0.65:
            baseline_pitch_pt = round(float(median(inliers)), 2)
            ratio_sz = baseline_pitch_pt * (body_size_pt / body_pitch_pt)
            if 5.5 <= ratio_sz <= 24.0 and (h_med <= 0 or 0.65 * h_med <= ratio_sz <= 1.38 * h_med):
                font_size_pt = round(ratio_sz, 2)
                font_size_source = "baseline_ratio"
                est_sz = font_size_pt

    # Infer continuous evidence-backed first-line indentation (0, 1, 1.5, 2, 3em, ...) AND hanging indent
    # directly from measured `x0` differences between paragraph-start lines and wrapped continuation lines!
    indent_ratios: list[float] = []
    hanging_ratios: list[float] = []
    flush_starts = 0
    par_start_idxs: set[int] = set()
    for i, item in enumerate(group):
        is_par_start = (
            i == 0
            or (group[i - 1]["x1"] < x1_bp - max(12.0, 2.2 * est_sz))
            or (
                baseline_pitch_pt is not None
                and (item["baseline_y"] - group[i - 1]["baseline_y"]) > 1.35 * baseline_pitch_pt
            )
        )
        if is_par_start:
            par_start_idxs.add(i)

    cont_lines = [group[i] for i in range(len(group)) if i not in par_start_idxs]
    cont_x0 = float(median(item["x0"] for item in cont_lines)) if cont_lines else x0_bp
    has_wrap_anchor = bool(cont_lines)

    for i in sorted(par_start_idxs):
        item = group[i]
        dx_vs_cont = item["x0"] - cont_x0
        if has_wrap_anchor and 0.65 * est_sz <= dx_vs_cont <= 4.2 * est_sz:
            indent_ratios.append(dx_vs_cont / max(est_sz, 1.0))
        elif has_wrap_anchor and -4.2 * est_sz <= dx_vs_cont <= -0.65 * est_sz:
            hanging_ratios.append(abs(dx_vs_cont) / max(est_sz, 1.0))
        elif abs(dx_vs_cont) <= max(4.5, 0.55 * est_sz):
            flush_starts += 1

    hanging_indent_em = 0.0
    if hanging_ratios and len(hanging_ratios) >= max(1, len(indent_ratios)):
        raw_hang = float(median(hanging_ratios))
        hanging_indent_em = round(round(raw_hang * 4.0) / 4.0, 2)
        first_line_indent_em = 0.0
    elif indent_ratios and len(indent_ratios) >= flush_starts:
        raw_ind = float(median(indent_ratios))
        # Snap cleanly to 0.25em steps (supports 1.0, 1.5, 2.0, 2.5, 3.0em accurately!)
        snapped = round(round(raw_ind * 4.0) / 4.0, 2)
        first_line_indent_em = max(0.5, min(4.0, snapped))
    else:
        first_line_indent_em = 0.0

    style_votes = Counter(item["style_id"] for item in group)
    style_id = style_votes.most_common(1)[0][0]
    role_votes = Counter(item["layout_role"] for item in group if item["layout_role"])
    layout_role = role_votes.most_common(1)[0][0] if role_votes else None

    reliable = bool(
        len(full_lines) >= 2
        and baseline_pitch_pt is not None
        and (char_pitch_pt is not None or font_size_source == "baseline_ratio")
    )

    safe_edge_bp = 12.0
    min_left_offset_bp = round(-max(0.0, body_x0 - safe_edge_bp), 2)
    eff_left = max(min_left_offset_bp, left_offset_bp) if (reliable and left_offset_bp < 0.0) else max(0.0, left_offset_bp)
    max_width_bp = round(max(48.0, page_width - safe_edge_bp - (body_x0 + eff_left)), 2)

    differs_from_body = bool(
        abs(left_offset_bp) >= 4.0
        or abs(width_bp - body_width) >= 10.0
        or (font_size_pt is not None and abs(font_size_pt - body_size_pt) >= 0.6)
        or (
            baseline_pitch_pt is not None
            and body_pitch_pt is not None
            and abs(baseline_pitch_pt - body_pitch_pt) >= 0.8
        )
        or style_id not in ("body", "text")
    )

    y0_min = round(min(item["y0"] for item in group), 2)
    y1_max = round(max(item["y1"] for item in group), 2)
    sample = " ".join(item["text"] for item in group[:2])[:48]

    return TextRegion(
        region_id=region_id,
        bbox_bp=(round(x0_bp, 2), y0_min, round(x1_bp, 2), y1_max),
        left_offset_bp=left_offset_bp,
        width_bp=width_bp,
        min_left_offset_bp=min_left_offset_bp,
        max_width_bp=max_width_bp,
        char_pitch_pt=char_pitch_pt,
        font_size_pt=font_size_pt,
        font_size_source=font_size_source,
        baseline_pitch_pt=baseline_pitch_pt,
        first_line_indent_em=first_line_indent_em,
        hanging_indent_em=hanging_indent_em,
        line_count=len(group),
        full_line_count=len(full_lines),
        evidence_line_ids=[item["line_id"] for item in group],
        style_id=style_id,
        layout_role=layout_role,
        reliable=reliable,
        differs_from_body=differs_from_body,
        sample_text=sample,
    )


def extract_text_regions(
    prog_page: dict[str, Any],
    *,
    body_x0: float | None = None,
    body_width: float | None = None,
    body_size_pt: float | None = None,
    body_pitch_pt: float | None = None,
    layout_boxes: list[dict[str, Any]] | None = None,
) -> dict[str, TextRegion]:
    """Extract stable-ID candidate local text regions from Stage 0 page physical evidence."""
    pw = float(prog_page.get("width_bp", 450.0) or 450.0)
    ph = float(prog_page.get("height_bp", 630.0) or 630.0)
    b_size = max(7.0, float(body_size_pt or prog_page.get("body_size_pt") or 10.0))

    nt_boxes: list[tuple[float, float, float, float]] = []
    for nt in prog_page.get("nontext_blocks", []) or []:
        bb = nt.get("bbox_bp")
        if bb and len(bb) == 4:
            nt_boxes.append((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])))

    records: list[dict[str, Any]] = []
    for orig_idx, ln in enumerate(prog_page.get("lines", []) or []):
        txt = str(ln.get("text", "")).strip()
        non_space_n = len(_RE_NON_SPACE.findall(txt))
        if non_space_n < 2:
            continue
        sb = ln.get("source_bbox_bp")
        if not sb or len(sb) != 4:
            continue
        x0, y0, x1, y1 = (float(v) for v in sb)
        w, h = x1 - x0, y1 - y0
        if w < 10.0 or h < 3.5 or h > 48.0:
            continue
        style_id = str(ln.get("style_id") or "body")
        if style_id in _EXCLUDED_STYLES:
            continue
        if y1 < 0.065 * ph or y0 > 0.935 * ph:
            continue
        if ln.get("is_formula"):
            continue
        lay_label = str(ln.get("layout_label") or "") or None
        lay_role = _layout_role_for_box(x0, y0, x1, y1, layout_boxes) or lay_label
        if lay_role in _EXCLUDED_LAYOUT_ROLES:
            continue
        if _is_formula_like_text(txt):
            continue
        if any(_box_overlap_ratio(x0, y0, x1, y1, *nb) >= 0.55 for nb in nt_boxes):
            continue

        baseline_y = float(ln.get("baseline_y_bp") or y1)
        line_id = str(ln.get("line_id") or ln.get("id") or f"L{orig_idx + 1}")
        net_w, total_gap, _valid_gaps = effective_text_width_bp(txt, w, ln.get("explicit_gaps"))
        records.append(
            {
                "line_id": line_id,
                "orig_idx": orig_idx,
                "text": txt,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "w": w,
                "net_w": net_w,
                "gap_frac": total_gap / max(w, 1.0),
                "h": h,
                "baseline_y": baseline_y,
                "style_id": style_id,
                "layout_role": lay_role,
                "layout_block_id": ln.get("layout_block_id"),
                "cjk_n": len(_RE_CJK.findall(txt)),
                "non_space_n": non_space_n,
                "eff_em": _effective_em_count(txt),
            }
        )

    if len(records) < 2:
        return {}

    records.sort(key=lambda r: (round(r["y0"], 1), r["x0"], r["orig_idx"]))

    # Estimate default body frame if caller did not supply locked margins
    if body_x0 is None or body_width is None:
        wide = [r for r in records if r["w"] >= 0.45 * pw]
        if wide:
            est_x0 = sorted(r["x0"] for r in wide)[max(0, int(0.15 * (len(wide) - 1)))]
            est_x1 = sorted(r["x1"] for r in wide)[min(len(wide) - 1, int(0.85 * (len(wide) - 1)))]
            b_x0 = float(body_x0 if body_x0 is not None else est_x0)
            b_w = float(body_width if body_width is not None else max(100.0, est_x1 - b_x0))
        else:
            b_x0 = float(body_x0 if body_x0 is not None else 0.12 * pw)
            b_w = float(body_width if body_width is not None else 0.76 * pw)
    else:
        b_x0 = float(body_x0)
        b_w = float(body_width)

    # Estimate page median vertical pitch
    all_dys = [
        records[i]["baseline_y"] - records[i - 1]["baseline_y"]
        for i in range(1, len(records))
        if 0.8 * b_size <= (records[i]["baseline_y"] - records[i - 1]["baseline_y"]) <= 2.6 * b_size
    ]
    b_pitch = float(body_pitch_pt) if body_pitch_pt is not None else (float(median(all_dys)) if all_dys else 1.55 * b_size)

    # Group vertically contiguous lines with compatible local geometry
    groups: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = [records[0]]

    def _compatible(grp: list[dict[str, Any]], nxt: dict[str, Any]) -> bool:
        prev = grp[-1]
        dy = nxt["baseline_y"] - prev["baseline_y"]
        h_ref = float(median(item["h"] for item in grp))
        max_dy = max(2.45 * h_ref, 2.25 * b_pitch)
        if dy <= 0.3 * h_ref or dy > max_dy:
            return False
        if _blocked_between(prev["y1"], nxt["y0"], nt_boxes, min_width=0.4 * b_w):
            return False
        # Distinct explicit layout blocks do not merge
        if (
            prev["layout_block_id"] is not None
            and nxt["layout_block_id"] is not None
            and prev["layout_block_id"] != nxt["layout_block_id"]
        ):
            return False
        # Style mismatch (e.g. footnote vs body, quote vs body) splits regions
        if prev["style_id"] != nxt["style_id"]:
            return False
        # Line height jump splits regions (e.g. smaller note vs body)
        if not (0.76 * h_ref <= nxt["h"] <= 1.32 * h_ref):
            return False

        # Left-edge compatibility: allow 0em base edge OR ~2em paragraph-first-line indent
        x0_base = min(item["x0"] for item in grp)
        tol_x = max(5.0, 0.9 * max(h_ref, b_size))
        indent_hi = 3.2 * max(h_ref, b_size)
        same_left = abs(nxt["x0"] - x0_base) <= tol_x
        indented_start = (x0_base + tol_x) < nxt["x0"] <= (x0_base + indent_hi)
        # Or grp[0] was a 2em-indented first line and nxt wraps back to true left edge
        unindented_wrap = (
            len(grp) == 1
            and 0.9 * max(h_ref, b_size) <= (grp[0]["x0"] - nxt["x0"]) <= indent_hi
        )
        if not (same_left or indented_start or unindented_wrap):
            return False

        # Right-edge compatibility: a full line must not wildly exceed or contradict an established narrower column
        x1_ref = max(item["x1"] for item in grp)
        return not (nxt["x1"] > x1_ref + max(14.0, 2.2 * h_ref) and any(item["w"] >= 0.45 * b_w for item in grp))

    for rec in records[1:]:
        if _compatible(cur, rec):
            cur.append(rec)
        else:
            groups.append(cur)
            cur = [rec]
    groups.append(cur)

    regions: dict[str, TextRegion] = {}
    rid_counter = 1
    for grp in groups:
        reg = _summarize_group(
            grp,
            region_id=f"R{rid_counter}",
            page_width=pw,
            body_x0=b_x0,
            body_width=b_w,
            body_size_pt=b_size,
            body_pitch_pt=b_pitch,
        )
        if reg is not None:
            regions[reg.region_id] = reg
            rid_counter += 1
    return regions


def format_text_regions_manifest(regions: dict[str, TextRegion]) -> str:
    """Format candidate local text-region geometry as concise VLM reference evidence."""
    if not regions:
        return ""
    lines = [
        "=== CANDIDATE LOCAL TEXT REGIONS (Optional: reference `R<id>` on block marker line to bind measured local frame & line spacing) ==="
    ]
    for rid, reg in regions.items():
        sz = f"{reg.font_size_pt:.2f}pt" if reg.font_size_pt is not None else "n/a"
        cp = f"{reg.char_pitch_pt:.2f}pt" if reg.char_pitch_pt is not None else "n/a"
        bp = f"{reg.baseline_pitch_pt:.2f}pt" if reg.baseline_pitch_pt is not None else "n/a"
        ev_ids = ",".join(reg.evidence_line_ids[:6]) + ("..." if len(reg.evidence_line_ids) > 6 else "")
        tag = "local-diff" if reg.differs_from_body else "body-match"
        rel = "reliable" if reg.reliable else "partial"
        lines.append(
            f"  [{rid}] ({tag}, {rel}, style={reg.style_id}, lines={reg.line_count}/{reg.full_line_count}full, "
            f"evidence={ev_ids}) left_offset={reg.left_offset_bp:+.1f}pt, width={reg.width_bp:.1f}pt, "
            f"indent={reg.first_line_indent_em:.0f}em, font_size={sz}({reg.font_size_source}), "
            f"char_pitch={cp}, baseline_pitch={bp} | \"{reg.sample_text}\""
        )
    return "\n".join(lines)


_RE_STRIP_MATH = re.compile(r"#(?:mi|mitex)\(\s*`[^`]*`\s*\)|\$[^$]+\$")
_RE_STRIP_MACRO_HEAD = re.compile(r"#[a-zA-Z][a-zA-Z0-9_-]*(?:\([^)]*\))?\[?")
_RE_ALNUM_CJK = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")
_BINDABLE_BLOCK_ROLES = frozenset({"paragraph", "heading", "exercise", "columns", "kv", "rich"})


class RegionBlockFeedback(BaseModel):
    """Structured Stage 3 local feedback associating one reliable candidate region to PagePlan blocks."""

    region_id: str
    status: Literal["associated", "abstained"]
    abstain_reason: str | None = None
    matched_block_ids: list[str] = Field(default_factory=list)
    current_bindings: dict[str, str | None] = Field(default_factory=dict)
    unique_coverage: float = 0.0
    matched_lines: int = 0
    source_lines: int = 0
    measured_left_offset_bp: float
    measured_width_bp: float
    measured_font_size_pt: float | None = None
    measured_baseline_pitch_pt: float | None = None
    measured_indent_em: float = 2.0
    local_break_error_rate: float | None = None
    local_pitch_delta_pt: float | None = None
    overflow_evidence: bool = False
    dx_pt: float | None = None
    dy_pt: float | None = None
    dy_top_pt: float | None = None
    dy_bottom_pt: float | None = None
    within_region_dy_drift_pt: float | None = None
    within_region_dy_slope: float | None = None
    pdf_line_match_coverage: float = 0.0
    pdf_matched_lines: int = 0
    displacement_reliable: bool = False
    displacement_kind: Literal[
        "aligned", "rigid_shift", "spacing_drift", "mixed_shift_and_spacing", "unreliable"
    ] = "unreliable"


def _normalize_match_text(text: str) -> str:
    cleaned = _RE_STRIP_MATH.sub("", text)
    cleaned = _RE_STRIP_MACRO_HEAD.sub("", cleaned)
    return "".join(_RE_ALNUM_CJK.findall(cleaned)).lower()


def _find_line_intervals_in_block(ln_norm: str, blk_norm: str) -> list[tuple[int, int]]:
    """Find non-overlapping exact (or slight-OCR-noise fuzzy) intervals `[start, end)` of `ln_norm` in `blk_norm`."""
    if not ln_norm or not blk_norm:
        return []
    hits: list[tuple[int, int]] = []
    pos = 0
    ln_len = len(ln_norm)
    while True:
        idx = blk_norm.find(ln_norm, pos)
        if idx < 0:
            break
        hits.append((idx, idx + ln_len))
        pos = idx + max(1, ln_len)
    if hits or ln_len < 8:
        return hits

    # Fuzzy fallback for slight OCR noise: anchor via 4-gram offsets, verify window similarity >= 0.72
    cand_starts: list[int] = []
    step = 2
    n_shingles = 0
    for off in range(0, ln_len - 3, step):
        n_shingles += 1
        sh = ln_norm[off : off + 4]
        p = 0
        while True:
            found = blk_norm.find(sh, p)
            if found < 0:
                break
            cand_starts.append(found - off)
            p = found + 1
    if not cand_starts or n_shingles == 0:
        return []

    # Cluster candidate start offsets within ±3 chars
    cand_starts.sort()
    clusters: list[list[int]] = []
    for st in cand_starts:
        if not clusters or st - clusters[-1][-1] > 3:
            clusters.append([st])
        else:
            clusters[-1].append(st)

    fuzzy_hits: list[tuple[int, int]] = []
    for cl in clusters:
        if len(cl) < max(2, int(0.45 * n_shingles)):
            continue
        est = max(0, round(median(cl)))
        w_start = max(0, est - 2)
        w_end = min(len(blk_norm), est + ln_len + 2)
        window = blk_norm[w_start:w_end]
        if not window:
            continue
        sm = difflib.SequenceMatcher(None, ln_norm, window, autojunk=False)
        if sm.ratio() >= 0.72:
            m_blocks = [b for b in sm.get_matching_blocks() if b.size > 0]
            if m_blocks:
                span_s = w_start + m_blocks[0].b
                span_e = w_start + m_blocks[-1].b + m_blocks[-1].size
                if span_e > span_s:
                    fuzzy_hits.append((span_s, span_e))
    return fuzzy_hits


def associate_regions_to_blocks(
    blocks: list[Any],
    regions: dict[str, TextRegion],
    prog_page: dict[str, Any],
    *,
    local_metrics: list[Any] | None = None,
    page_count: int = 1,
    overflow_comparable_only: bool = False,
) -> list[RegionBlockFeedback]:
    """Associate reliable local text regions to existing PagePlan blocks with strict abstention.

    Matches region source lines to bindable text blocks using reading order, unique-block
    matching, and character-coverage evidence. Explicitly abstains on short text, duplicate
    text ambiguity, math/table noise, or weak/non-contiguous evidence.
    """
    if not regions or not blocks:
        return []

    raw_lines = prog_page.get("lines") or []
    lines_by_id: dict[str, dict[str, Any]] = {}
    for orig_idx, ln in enumerate(raw_lines):
        lid = str(ln.get("line_id") or ln.get("id") or f"L{orig_idx + 1}")
        lines_by_id[lid] = ln

    metrics_by_rid: dict[str, Any] = {}
    for lm in local_metrics or []:
        rid = getattr(lm, "region_id", None) or (lm.get("region_id") if isinstance(lm, dict) else None)
        if rid:
            metrics_by_rid[str(rid)] = lm

    bound_rids = {
        ref
        for blk in blocks
        for ref in (getattr(blk, "refs", None) or [])
        if str(ref).startswith("R")
    }

    # Pre-normalize eligible bindable non-table text blocks
    eligible_blocks: dict[int, str] = {}
    for idx, blk in enumerate(blocks):
        role = getattr(blk, "role", "")
        text = str(getattr(blk, "text", "") or "")
        if role not in _BINDABLE_BLOCK_ROLES:
            continue
        if "#table(" in text or "#table-block(" in text:
            continue
        norm = _normalize_match_text(text)
        if len(norm) >= 6:
            eligible_blocks[idx] = norm

    overflow_ev = bool(page_count > 1 or overflow_comparable_only)
    results: list[RegionBlockFeedback] = []

    def _lm_get(metric: Any, key: str, default: Any = None) -> Any:
        if metric is None:
            return default
        if isinstance(metric, dict):
            return metric.get(key, default)
        return getattr(metric, key, default)

    for rid, reg in regions.items():
        if not reg.reliable or (not reg.differs_from_body and rid not in bound_rids):
            continue

        lm = metrics_by_rid.get(rid)
        l_brk = _lm_get(lm, "line_break_error_rate")
        l_pitch = _lm_get(lm, "pitch_delta_pt")
        disp_rel = bool(_lm_get(lm, "displacement_reliable", False)) and not overflow_ev
        raw_kind = str(_lm_get(lm, "displacement_kind", "unreliable") or "unreliable")
        disp_kind = (
            raw_kind
            if (disp_rel and raw_kind in ("aligned", "rigid_shift", "spacing_drift", "mixed_shift_and_spacing"))
            else "unreliable"
        )

        base_fields: dict[str, Any] = {
            "region_id": rid,
            "measured_left_offset_bp": reg.effective_left_offset_bp(),
            "measured_width_bp": reg.width_bp,
            "measured_font_size_pt": reg.font_size_pt,
            "measured_baseline_pitch_pt": reg.baseline_pitch_pt,
            "measured_indent_em": reg.first_line_indent_em,
            "local_break_error_rate": l_brk,
            "local_pitch_delta_pt": l_pitch,
            "overflow_evidence": overflow_ev,
            "dx_pt": _lm_get(lm, "dx_pt"),
            "dy_pt": _lm_get(lm, "dy_pt"),
            "dy_top_pt": _lm_get(lm, "dy_top_pt"),
            "dy_bottom_pt": _lm_get(lm, "dy_bottom_pt"),
            "within_region_dy_drift_pt": _lm_get(lm, "within_region_dy_drift_pt"),
            "within_region_dy_slope": _lm_get(lm, "within_region_dy_slope"),
            "pdf_line_match_coverage": float(_lm_get(lm, "line_match_coverage", 0.0) or 0.0),
            "pdf_matched_lines": int(_lm_get(lm, "matched_lines", 0) or 0),
            "displacement_reliable": disp_rel,
            "displacement_kind": disp_kind,
        }

        src_lines = [lines_by_id[lid] for lid in reg.evidence_line_ids if lid in lines_by_id]
        if not src_lines:
            results.append(RegionBlockFeedback(**base_fields, status="abstained", abstain_reason="weak_evidence"))
            continue

        usable_norms: list[str] = []
        noisy_lines = 0
        for ln in src_lines:
            txt = str(ln.get("text") or "").strip()
            if ln.get("is_formula") or _is_formula_like_text(txt):
                noisy_lines += 1
                continue
            norm = _normalize_match_text(txt)
            if len(norm) >= 4:
                usable_norms.append(norm)

        if noisy_lines > len(usable_norms):
            results.append(
                RegionBlockFeedback(
                    **base_fields, status="abstained", abstain_reason="math_or_table_noise", source_lines=len(src_lines)
                )
            )
            continue

        total_chars = sum(len(s) for s in usable_norms)
        if len(usable_norms) < 2 or total_chars < 16:
            results.append(
                RegionBlockFeedback(
                    **base_fields, status="abstained", abstain_reason="too_short", source_lines=len(src_lines)
                )
            )
            continue

        unique_matches: list[tuple[int, int, int, int]] = []  # (bidx, start, end, char_len)
        ambiguous_lines = 0
        for ln_norm in usable_norms:
            all_hits: list[tuple[int, int, int]] = []
            for bidx, bnorm in eligible_blocks.items():
                for hs, he in _find_line_intervals_in_block(ln_norm, bnorm):
                    all_hits.append((bidx, hs, he))
            if len(all_hits) == 1:
                bidx, hs, he = all_hits[0]
                unique_matches.append((bidx, hs, he, len(ln_norm)))
            elif len(all_hits) >= 2:
                ambiguous_lines += 1

        # Verify strict reading-order monotonicity AND non-overlapping interval consumption
        # both across blocks and within the same block (prevents reversed lines or reused substrings!).
        order_conflict = False
        overlap_conflict = False
        accepted: list[tuple[int, int, int, int]] = []
        for bidx, hs, he, clen in unique_matches:
            if accepted:
                pb, ps, pe, _ = accepted[-1]
                if bidx < pb or (bidx == pb and hs < ps):
                    order_conflict = True
                    break
                if bidx == pb and hs < pe - 2:
                    overlap_conflict = True
                    break
            accepted.append((bidx, hs, he, clen))

        matched_chars = sum(c for _, _, _, c in accepted)
        cov = round(matched_chars / max(total_chars, 1), 4)

        if order_conflict:
            results.append(
                RegionBlockFeedback(
                    **base_fields,
                    status="abstained",
                    abstain_reason="order_conflict",
                    unique_coverage=cov,
                    matched_lines=len(accepted),
                    source_lines=len(usable_norms),
                )
            )
            continue

        if overlap_conflict or (ambiguous_lines > 0 and (ambiguous_lines >= len(accepted) or cov < 0.50)):
            results.append(
                RegionBlockFeedback(
                    **base_fields,
                    status="abstained",
                    abstain_reason="duplicate_text",
                    unique_coverage=cov,
                    matched_lines=len(accepted),
                    source_lines=len(usable_norms),
                )
            )
            continue

        if len(accepted) < 2 or cov < 0.50:
            results.append(
                RegionBlockFeedback(
                    **base_fields,
                    status="abstained",
                    abstain_reason="weak_evidence",
                    unique_coverage=cov,
                    matched_lines=len(accepted),
                    source_lines=len(usable_norms),
                )
            )
            continue

        uniq_bidxs = sorted({bidx for bidx, _, _, _ in accepted})
        contiguous = (uniq_bidxs[-1] - uniq_bidxs[0] + 1) == len(uniq_bidxs)
        if not contiguous:
            results.append(
                RegionBlockFeedback(
                    **base_fields,
                    status="abstained",
                    abstain_reason="non_contiguous_match",
                    unique_coverage=cov,
                    matched_lines=len(accepted),
                    source_lines=len(usable_norms),
                )
            )
            continue

        matched_ids = [f"B{bidx + 1}" for bidx in uniq_bidxs]
        cur_bindings: dict[str, str | None] = {}
        for bidx in uniq_bidxs:
            brefs = getattr(blocks[bidx], "refs", None) or []
            cur_bindings[f"B{bidx + 1}"] = next((str(r) for r in brefs if str(r).startswith("R")), None)

        results.append(
            RegionBlockFeedback(
                **base_fields,
                status="associated",
                matched_block_ids=matched_ids,
                current_bindings=cur_bindings,
                unique_coverage=cov,
                matched_lines=len(accepted),
                source_lines=len(usable_norms),
            )
        )

    return results
