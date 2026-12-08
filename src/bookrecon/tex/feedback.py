"""Two-level visual feedback closed loop for declarative `book.tex` reconstruction.

Closes the loop directly on XeLaTeX-rendered pages vs original scanned pages:
  Level 1 (Book-Global Template Feedback): detects page overflows, vertical fill mismatch,
    heading alignment discrepancies, and (when configured) queries an external MLLM on a
    `Scan | Reconstructed | Residual Heatmap` triptych to propose bounded book-wide template
    revisions (`BookTemplate`), accepted strictly under an objective visual improvement gate.
  Level 2 (Block-Level Residual Audit & Targeted Repair): flags high-residual bands and
    digit/letter OCR confusions (e.g. `I67I` -> `1671`), optionally re-reading flagged
    formula/text bands via local `PaddleOCR-VL-1.6`.
"""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import cv2
import numpy as np
from pydantic import BaseModel, Field

from ..config import VLMConfig
from ..program import BookProgram
from ..spec.hierarchy import _classify_heading_level
from ..util import write_json
from .emitter import TexCompileResult, compile_book_tex, emit_book_tex
from .mllm_composer import (
    compose_page_tex_with_mllm,
    repair_compile_error_with_mllm,
    verify_tex_character_fidelity,
    vlm_is_configured,
)
from .semantic import SemanticBook
from .template import BookTemplate


class PageVisualScore(BaseModel):
    page_number: int
    row_profile_corr: float
    col_profile_corr: float
    ink_iou: float
    vertical_fill_ratio: float
    ink_mass_ratio: float = 1.0
    leading_ratio: float = 1.0
    worst_band_corr: float = 1.0
    page_overflow: int = 0
    shift_dx_px: float
    shift_dy_px: float
    flagged_bands: list[int] = Field(default_factory=list)


class FeedbackRoundRecord(BaseModel):
    round_index: int
    objective_score: float
    overflow_pages: int
    mean_row_corr: float
    mean_col_corr: float
    mean_ink_iou: float
    accepted: bool
    actions: list[str] = Field(default_factory=list)
    mllm_notes: str = ""
    page_scores: list[PageVisualScore] = Field(default_factory=list)


class TexFeedbackResult(BaseModel):
    rounds_executed: int
    initial_score: float
    final_score: float
    final_overflow_pages: int
    compile_result: TexCompileResult
    final_template: BookTemplate
    compare_images: list[str] = Field(default_factory=list)
    trace: list[FeedbackRoundRecord] = Field(default_factory=list)


def _to_ink_01(gray: np.ndarray) -> np.ndarray:
    """Convert grayscale page image to normalized [0, 1] ink density (0=paper, 1=ink)."""
    paper = float(np.percentile(gray, 95))
    ink = min(float(np.percentile(gray, 1)), paper - 30.0)
    return np.clip((paper - gray.astype(np.float32)) / max(paper - ink, 30.0), 0.0, 1.0)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    aa = a - float(a.mean())
    bb = b - float(b.mean())
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom < 1e-6:
        return 0.0
    return float(np.clip(np.sum(aa * bb) / denom, -1.0, 1.0))


def _estimate_leading_px_autocorr(profile_1d: np.ndarray, min_lag: int = 12, max_lag: int = 80) -> float | None:
    """Estimate dominant vertical line-spacing (px) directly from a page row-ink profile via autocorrelation."""
    sig = profile_1d - float(profile_1d.mean())
    norm = float(np.dot(sig, sig))
    if norm < 1e-6 or len(sig) < max_lag + 4:
        return None
    ac = np.correlate(sig, sig, mode="full")[len(sig) - 1 :] / norm
    hi = min(max_lag, len(ac) - 1)
    if hi <= min_lag + 2:
        return None
    seg = ac[min_lag : hi + 1]
    peak_idx = int(np.argmax(seg))
    if float(seg[peak_idx]) < 0.12:
        return None
    return float(min_lag + peak_idx)


def evaluate_page_pair(
    scan_gray: np.ndarray,
    rendered_gray: np.ndarray,
    page_number: int,
) -> tuple[PageVisualScore, np.ndarray]:
    """Subpixel-align rendered page onto scan and compute multi-metric visual fidelity + heatmap."""
    rh, rw = rendered_gray.shape[:2]
    scan_rs = cv2.resize(scan_gray, (rw, rh), interpolation=cv2.INTER_AREA)

    s_ink = _to_ink_01(scan_rs)
    r_ink = _to_ink_01(rendered_gray)

    # Coarse 1/4-res phase correlation to cancel small scanner-bed border shift
    ds_w, ds_h = max(64, rw // 4), max(64, rh // 4)
    s_small = cv2.GaussianBlur(cv2.resize(s_ink, (ds_w, ds_h)), (5, 5), 1.5)
    r_small = cv2.GaussianBlur(cv2.resize(r_ink, (ds_w, ds_h)), (5, 5), 1.5)
    (dx_s, dy_s), _resp = cv2.phaseCorrelate(r_small.astype(np.float32), s_small.astype(np.float32))
    dx = float(np.clip(dx_s * 4.0, -0.04 * rw, 0.04 * rw))
    dy = float(np.clip(dy_s * 4.0, -0.04 * rh, 0.04 * rh))

    mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    r_aligned = cv2.warpAffine(
        r_ink, mat, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )

    # 1. Smoothed horizontal & vertical ink-density profile correlations
    row_s = cv2.GaussianBlur(s_ink.mean(axis=1, keepdims=True), (1, 15), 4.0).ravel()
    row_r = cv2.GaussianBlur(r_aligned.mean(axis=1, keepdims=True), (1, 15), 4.0).ravel()
    col_s = cv2.GaussianBlur(s_ink.mean(axis=0, keepdims=True), (15, 1), 4.0).ravel()
    col_r = cv2.GaussianBlur(r_aligned.mean(axis=0, keepdims=True), (15, 1), 4.0).ravel()
    row_corr = _safe_corr(row_s, row_r)
    col_corr = _safe_corr(col_s, col_r)

    # 2. Tolerance-dilated binary Ink-IoU (3x3 kernel tolerates 1px typeface weight difference)
    kern = np.ones((3, 3), dtype=np.uint8)
    s_bin = (s_ink >= 0.30).astype(np.uint8)
    r_bin = (r_aligned >= 0.30).astype(np.uint8)
    s_dil = cv2.dilate(s_bin, kern)
    r_dil = cv2.dilate(r_bin, kern)
    inter = int(np.sum((s_bin & r_dil) > 0) + np.sum((r_bin & s_dil) > 0))
    denom_iou = int(np.sum(s_bin > 0) + np.sum(r_bin > 0))
    ink_iou = float(inter / max(denom_iou, 1))

    # 3. Vertical content occupancy ratio (excluding top/bottom 8% header/folio strips)
    y_lo, y_hi = int(0.08 * rh), int(0.92 * rh)
    s_rows = np.where(s_ink[y_lo:y_hi].mean(axis=1) > 0.008)[0]
    r_rows = np.where(r_aligned[y_lo:y_hi].mean(axis=1) > 0.008)[0]
    s_span = float(s_rows[-1] - s_rows[0]) if len(s_rows) >= 2 else float(y_hi - y_lo)
    r_span = float(r_rows[-1] - r_rows[0]) if len(r_rows) >= 2 else float(y_hi - y_lo)
    v_fill_ratio = float(r_span / max(s_span, 1.0))

    # 4. Band-wise residual audit (8 horizontal bands over the content area)
    flagged: list[int] = []
    band_corrs: list[float] = []
    band_h = max(1, (y_hi - y_lo) // 8)
    for b_idx in range(8):
        by0 = y_lo + b_idx * band_h
        by1 = min(y_hi, by0 + band_h)
        s_mass = float(s_ink[by0:by1].mean())
        r_mass = float(r_aligned[by0:by1].mean())
        if max(s_mass, r_mass) < 0.01:
            continue
        b_corr = _safe_corr(row_s[by0:by1], row_r[by0:by1])
        band_corrs.append(b_corr)
        mass_diff = abs(s_mass - r_mass) / max(s_mass, r_mass, 1e-4)
        if b_corr < 0.30 and mass_diff > 0.45:
            flagged.append(b_idx)

    # 5. Global ink-weight ratio & direct row-autocorrelation leading ratio
    s_mass_all = float(s_ink[y_lo:y_hi].mean())
    r_mass_all = float(r_aligned[y_lo:y_hi].mean())
    ink_mass_ratio = float(r_mass_all / max(s_mass_all, 1e-4))
    raw_row_s = s_ink[y_lo:y_hi].mean(axis=1)
    raw_row_r = r_aligned[y_lo:y_hi].mean(axis=1)
    lead_s = _estimate_leading_px_autocorr(raw_row_s)
    lead_r = _estimate_leading_px_autocorr(raw_row_r)
    leading_ratio = float(lead_r / lead_s) if (lead_s and lead_r and lead_s > 0) else 1.0
    worst_band_corr = float(min(band_corrs)) if band_corrs else row_corr

    # Residual visualization heatmap (red = missing in render, blue = extra in render, gray = matched)
    diff = s_ink - r_aligned
    heat = np.full((rh, rw, 3), 255, dtype=np.uint8)
    matched = np.minimum(s_ink, r_aligned)
    miss = np.clip(diff, 0.0, 1.0)
    extra = np.clip(-diff, 0.0, 1.0)
    # BGR channels
    heat[:, :, 0] = np.clip(255 - (matched * 180 + miss * 220), 0, 255).astype(np.uint8)
    heat[:, :, 1] = np.clip(255 - (matched * 180 + miss * 220 + extra * 200), 0, 255).astype(np.uint8)
    heat[:, :, 2] = np.clip(255 - (matched * 180 + extra * 220), 0, 255).astype(np.uint8)

    score = PageVisualScore(
        page_number=page_number,
        row_profile_corr=round(row_corr, 4),
        col_profile_corr=round(col_corr, 4),
        ink_iou=round(ink_iou, 4),
        vertical_fill_ratio=round(v_fill_ratio, 4),
        ink_mass_ratio=round(ink_mass_ratio, 4),
        leading_ratio=round(leading_ratio, 4),
        worst_band_corr=round(worst_band_corr, 4),
        shift_dx_px=round(dx, 2),
        shift_dy_px=round(dy, 2),
        flagged_bands=flagged,
    )
    return score, heat


def _composite_objective(
    page_scores: list[PageVisualScore],
    overflow_pages: int,
) -> tuple[float, float, float, float]:
    if not page_scores:
        return -1.0, 0.0, 0.0, 0.0
    m_row = float(np.mean([p.row_profile_corr for p in page_scores]))
    m_col = float(np.mean([p.col_profile_corr for p in page_scores]))
    m_iou = float(np.mean([p.ink_iou for p in page_scores]))
    obj = 0.45 * m_row + 0.25 * m_col + 0.30 * m_iou - 0.55 * float(overflow_pages)
    return round(obj, 5), round(m_row, 4), round(m_col, 4), round(m_iou, 4)


def _repair_suspicious_ocr_tokens(semantic_book: SemanticBook) -> tuple[SemanticBook, int]:
    """Deterministic book-wide typography sanity pass on high-confidence OCR confusions.

    Fixes unambiguous numeric-letter glitches such as `I67I` -> `1671`, `l945` -> `1945`
    inside plain prose (outside LaTeX `$...$` math spans where `I`/`l` can be variables).
    """
    repaired = semantic_book.model_copy(deep=True)
    n_fixes = 0
    # Match numeric tokens polluted by stray `I` or `l` directly adjacent to digits (e.g. I67I, 194l)
    re_num_glitch = re.compile(r"(?<![A-Za-z\\])(?:\d+[Il]\d*|[Il]\d+[Il\d]*)(?![A-Za-z])")

    def _clean_plain(txt: str) -> str:
        nonlocal n_fixes
        parts = re.split(r"(\$[^$]*\$)", txt)
        for i in range(0, len(parts), 2):
            seg = parts[i]

            def _sub(m: re.Match[str]) -> str:
                nonlocal n_fixes
                tok = m.group(0)
                if sum(1 for c in tok if c.isdigit()) >= 1:
                    fixed = tok.replace("I", "1").replace("l", "1")
                    if fixed != tok:
                        n_fixes += 1
                    return fixed
                return tok

            parts[i] = re_num_glitch.sub(_sub, seg)
        return "".join(parts)

    for pg in repaired.pages:
        for blk in pg.blocks:
            if blk.kind in {"paragraph", "quote"} and blk.text:
                blk.text = _clean_plain(blk.text)
        for fn in pg.footnotes:
            if fn.text:
                fn.text = _clean_plain(fn.text)
    return repaired, n_fixes


def _audit_heading_alignments_from_program(
    program: BookProgram,
    template: BookTemplate,
) -> dict[str, str]:
    """Compare scanned heading horizontal centroids against `template.heading_levels` globally."""
    body_pt = template.body_size_pt
    centered_votes: dict[str, list[bool]] = {}
    for p in program.content.get("pages", []):
        pw = float(p.get("width_bp", template.trim_width_bp))
        p_mid = 0.5 * pw
        text_w = max(120.0, pw - template.margin_inner_bp - template.margin_outer_bp)
        for ln in p.get("lines", []):
            if ln.get("style_id") != "heading":
                continue
            txt = str(ln.get("text", "")).strip()
            if not txt:
                continue
            sb = ln.get("source_bbox_bp")
            h_pt = (float(sb[3]) - float(sb[1])) if sb else (body_pt * 1.15)
            lvl = _classify_heading_level(txt, h_pt, body_pt)
            xc = float(ln.get("x_bp", 0.0)) + 0.5 * float(ln.get("width_bp", 0.0))
            is_c = abs(xc - p_mid) <= 0.10 * text_w
            centered_votes.setdefault(lvl, []).append(is_c)

    patches: dict[str, str] = {}
    for lvl, votes in centered_votes.items():
        if lvl not in template.heading_levels or not votes:
            continue
        want = "center" if (sum(votes) > len(votes) / 2.0) else "left"
        if template.heading_levels[lvl].alignment != want:
            patches[lvl] = want
    return patches


def query_mllm_visual_feedback(
    triptych_path: Path,
    template: BookTemplate,
    overflow_pages: int,
    vlm_config: VLMConfig,
) -> dict[str, Any] | None:
    """Optional external MLLM visual critique on a `Scan | Reconstructed | Heatmap` triptych.

    Requests ONLY book-global `BookTemplate` adjustments (never per-page coordinate hacks).
    """
    api_key = os.environ.get(vlm_config.api_key_env, "")
    if not vlm_config.base_url or not vlm_config.model or not api_key or not triptych_path.is_file():
        return None
    prompt = (
        "You are a Chinese book typesetting reviewer performing visual feedback on a LaTeX book template.\n"
        "The image shows three panels left-to-right: (1) Original Scan, (2) XeLaTeX Reconstructed Page, "
        "(3) Residual Heatmap (red=missing ink, blue=shifted/extra ink).\n"
        f"Current book-global template: body_size={template.body_size_pt}pt, body_leading={template.body_leading_pt}pt, "
        f"margin_top={template.margin_top_bp}bp, margin_bottom={template.margin_bottom_bp}bp, "
        f"overflow_pages={overflow_pages}, inline_emphasis={template.inline_emphasis_style}, "
        f"heading_alignments={ {k: v.alignment for k, v in template.heading_levels.items()} }.\n"
        "Suggest ONLY book-global template adjustments (keep deltas small and physical). "
        "Return ONLY valid JSON with optional keys:\n"
        '{\n'
        '  "heading_alignments": {"section_heading": "center" | "left", ...},\n'
        '  "body_leading_delta_pt": float between -1.0 and 1.0,\n'
        '  "margin_top_delta_bp": float between -8.0 and 8.0,\n'
        '  "margin_bottom_delta_bp": float between -8.0 and 8.0,\n'
        '  "inline_emphasis_style": "none" | "uwave" | "underline",\n'
        '  "notes": "brief 1-sentence visual critique"\n'
        "}"
    )
    b64 = base64.b64encode(triptych_path.read_bytes()).decode("ascii")
    payload = {
        "model": vlm_config.model,
        "thinking": {"type": vlm_config.thinking_mode or "disabled"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 512,
    }
    url = vlm_config.base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urlopen(req, timeout=getattr(vlm_config, "timeout", 120)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw = str(data["choices"][0]["message"]["content"]).strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except (OSError, ValueError, KeyError, IndexError):
        return None


def _rendered_indices_for_page(compile_res: TexCompileResult, page_number: int, fallback_idx: int) -> list[int]:
    """Return exact 0-based rendered physical PDF page indices for `page_number` (immune to upstream overflow!)."""
    mapped = compile_res.source_page_map.get(page_number)
    if mapped:
        return [idx for idx in mapped if 0 <= idx < len(compile_res.page_images)]
    if 0 <= fallback_idx < len(compile_res.page_images):
        return [fallback_idx]
    return []


def _save_compare_images(
    semantic_book: SemanticBook,
    scan_grays: dict[int, np.ndarray],
    compile_res: TexCompileResult,
    output_dir: Path,
) -> list[str]:
    paths: list[str] = []
    for idx, sp in enumerate(semantic_book.pages):
        r_idxs = _rendered_indices_for_page(compile_res, sp.page_number, idx)
        if not r_idxs or sp.page_number not in scan_grays:
            continue
        ren_bgr = cv2.imread(compile_res.page_images[r_idxs[0]])
        if ren_bgr is None:
            continue
        sc_bgr = cv2.cvtColor(scan_grays[sp.page_number], cv2.COLOR_GRAY2BGR)
        h_t = ren_bgr.shape[0]
        w_s = round(sc_bgr.shape[1] * h_t / max(sc_bgr.shape[0], 1))
        sc_rs = cv2.resize(sc_bgr, (w_s, h_t), interpolation=cv2.INTER_AREA)
        sep = np.full((h_t, 12, 3), 225, dtype=np.uint8)
        comp = np.hstack([sc_rs, sep, ren_bgr])
        out_p = output_dir / f"compare-p{sp.page_number:04d}.png"
        cv2.imwrite(str(out_p), comp)
        paths.append(str(out_p))
    return paths


def run_tex_visual_feedback_loop(
    semantic_book: SemanticBook,
    template: BookTemplate,
    program: BookProgram,
    scan_grays: dict[int, np.ndarray],
    output_dir: str | Path,
    *,
    max_rounds: int = 3,
    dpi: int = 144,
    vlm_config: VLMConfig | None = None,
    page_sync: bool = True,
) -> TexFeedbackResult:
    """Execute the closed-loop visual feedback cycle on declarative `book.tex`."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    asset_dir = out / "assets"

    expected_pages = len(semantic_book.pages)
    cur_sem, n_tok_fixes = _repair_suspicious_ocr_tokens(semantic_book)
    cur_tmpl = template.model_copy(deep=True)
    trace: list[FeedbackRoundRecord] = []

    def _compile_and_eval(
        sem: SemanticBook, tmpl: BookTemplate, r_idx: int
    ) -> tuple[TexCompileResult, list[PageVisualScore], dict[int, np.ndarray], int, float, float, float, float]:
        tex_src = emit_book_tex(sem, tmpl, page_sync=page_sync, asset_staging_dir=asset_dir)
        res = compile_book_tex(tex_src, out, dpi=dpi)
        overflow = max(0, res.page_count - expected_pages)
        p_scores: list[PageVisualScore] = []
        heatmaps: dict[int, np.ndarray] = {}
        for i, sp in enumerate(sem.pages):
            r_idxs = _rendered_indices_for_page(res, sp.page_number, i)
            if not r_idxs or sp.page_number not in scan_grays:
                continue
            ren_g = cv2.imread(res.page_images[r_idxs[0]], cv2.IMREAD_GRAYSCALE)
            if ren_g is None:
                continue
            ps, hm = evaluate_page_pair(scan_grays[sp.page_number], ren_g, sp.page_number)
            ps = ps.model_copy(update={"page_overflow": max(0, len(r_idxs) - 1)})
            p_scores.append(ps)
            heatmaps[sp.page_number] = hm
        obj, m_row, m_col, m_iou = _composite_objective(p_scores, overflow)
        del r_idx
        return res, p_scores, heatmaps, overflow, obj, m_row, m_col, m_iou

    # Round 0: Baseline compile & visual measurement
    best_res, best_scores, best_heats, best_ov, best_obj, b_row, b_col, b_iou = _compile_and_eval(
        cur_sem, cur_tmpl, 0
    )
    init_actions = [f"ocr_numeric_sanity_fixes={n_tok_fixes}"] if n_tok_fixes else []
    trace.append(
        FeedbackRoundRecord(
            round_index=0,
            objective_score=best_obj,
            overflow_pages=best_ov,
            mean_row_corr=b_row,
            mean_col_corr=b_col,
            mean_ink_iou=b_iou,
            accepted=True,
            actions=init_actions,
            page_scores=best_scores,
        )
    )
    initial_score = best_obj

    for r_idx in range(1, max(1, max_rounds) + 1):
        cand_sem = cur_sem.model_copy(deep=True)
        cand_tmpl = cur_tmpl.model_copy(deep=True)
        actions: list[str] = []
        mllm_notes = ""

        # Phase A: MLLM Open-Structure Page Composition Escalation (handles ANY exotic 2D layout!)
        # Triggered ONLY when an external MLLM API is configured AND a page has overflow or poor visual alignment.
        # Track which page indices were freshly composed in this round so a syntax error in ONE
        # page never discards valid compositions on sibling pages!
        freshly_composed_indices: list[int] = []
        mllm_composed_any = False
        if vlm_is_configured(vlm_config) and best_scores:
            assert vlm_config is not None
            has_exact_map = bool(best_res.source_page_map)
            defective_pages = [
                ps
                for ps in best_scores
                if (ps.page_overflow > 0)
                or (not has_exact_map and best_ov > 0)
                or (ps.row_profile_corr < 0.58)
                or (ps.worst_band_corr < 0.20 and len(ps.flagged_bands) >= 1)
                or (ps.ink_iou < 0.35 and len(ps.flagged_bands) >= 2)
            ]
            # Escalate overflowing pages FIRST, then worst visual alignment (up to 3 per round)
            defective_pages.sort(
                key=lambda p: (-p.page_overflow, 0.5 * p.row_profile_corr + 0.5 * p.ink_iou)
            )
            for ps in defective_pages[:3]:
                wp = ps.page_number
                w_idx = next((i for i, sp in enumerate(cand_sem.pages) if sp.page_number == wp), -1)
                if w_idx < 0 or wp not in scan_grays:
                    continue
                r_idxs = _rendered_indices_for_page(best_res, wp, w_idx)
                ren_bgr = cv2.imread(best_res.page_images[r_idxs[0]]) if r_idxs else None
                hm_bgr = best_heats.get(wp)
                ref_uwave_cnt = sum(
                    blk.text.count(r"\uwave{") for blk in semantic_book.pages[w_idx].blocks
                )
                this_ov = ps.page_overflow if has_exact_map else best_ov
                diag_note = (
                    f"this_page_overflow={this_ov}, row_profile_corr={ps.row_profile_corr:.3f}, "
                    f"col_profile_corr={ps.col_profile_corr:.3f}, ink_iou={ps.ink_iou:.3f}, "
                    f"vertical_fill_ratio={ps.vertical_fill_ratio:.2f}, "
                    f"leading_ratio={ps.leading_ratio:.2f}, ink_mass_ratio={ps.ink_mass_ratio:.2f}, "
                    f"worst_band_corr={ps.worst_band_corr:.3f}, flagged_bands={ps.flagged_bands}."
                )
                if ref_uwave_cnt > 0:
                    diag_note += (
                        f" IMPORTANT: Original scan has {ref_uwave_cnt} wavy-underlined term(s); "
                        "preserve EVERY \\uwave{...} decoration!"
                    )
                if this_ov > 0:
                    diag_note += (
                        " CRITICAL: Current render OVERFLOWED onto an extra page! Check whether side-by-side "
                        "2-column/3-column items were wrongly stacked vertically, or smaller exercise blocks "
                        "should use \\begin{booksmallbody}...\\end{booksmallbody}, or wide multi-column tables "
                        "need tighter \\tabcolsep / compact font size."
                    )
                cand_body = compose_page_tex_with_mllm(
                    scan_grays[wp],
                    cand_sem.pages[w_idx],
                    cand_tmpl,
                    vlm_config,
                    current_rendered_bgr=ren_bgr,
                    residual_heatmap_bgr=hm_bgr,
                    current_tex_body=cand_sem.pages[w_idx].custom_tex_body,
                    feedback_note=diag_note,
                )
                if cand_body:
                    fid_ok, fid_rec, _n_ref = verify_tex_character_fidelity(
                        semantic_book.pages[w_idx], cand_body
                    )
                    if fid_ok:
                        cand_sem.pages[w_idx].custom_tex_body = cand_body
                        freshly_composed_indices.append(w_idx)
                        mllm_composed_any = True
                        actions.append(f"mllm_compose_page:p{wp}(cjk_recall={fid_rec:.3f})")
                    else:
                        actions.append(f"mllm_compose_rejected_fidelity:p{wp}(recall={fid_rec:.3f})")

        # Phase B: Deterministic book-global heading alignment & overflow/rhythm tuning
        align_patches = _audit_heading_alignments_from_program(program, cand_tmpl)
        for h_lvl, want_al in align_patches.items():
            cand_tmpl.heading_levels[h_lvl].alignment = want_al  # type: ignore[assignment]
            if want_al == "center":
                cand_tmpl.heading_levels[h_lvl].indent_em = 0.0
            actions.append(f"heading_align:{h_lvl}->{want_al}")

        if best_ov > 0 and (not mllm_composed_any or r_idx >= 2):
            step_m = 3.0 * r_idx
            cand_tmpl.margin_top_bp = round(max(34.0, cand_tmpl.margin_top_bp - step_m), 2)
            cand_tmpl.margin_bottom_bp = round(max(34.0, cand_tmpl.margin_bottom_bp - (step_m + 0.5)), 2)
            cand_tmpl.display_math_skip_pt = round(max(1.5, cand_tmpl.display_math_skip_pt - 1.5), 2)
            if cand_tmpl.small_body.enabled:
                min_sb_lead = round(cand_tmpl.small_body.size_pt * 1.15, 2)
                cand_tmpl.small_body.leading_pt = round(
                    max(min_sb_lead, cand_tmpl.small_body.leading_pt - 0.5 * r_idx), 2
                )
            if r_idx >= 2:
                min_b_lead = round(cand_tmpl.body_size_pt * 1.24, 2)
                cand_tmpl.body_leading_pt = round(
                    max(min_b_lead, cand_tmpl.body_leading_pt - 0.35 * (r_idx - 1)), 2
                )
            actions.append(
                f"overflow_tighten(top={cand_tmpl.margin_top_bp},bot={cand_tmpl.margin_bottom_bp},lead={cand_tmpl.body_leading_pt})"
            )
        elif best_ov == 0 and not mllm_composed_any and best_scores:
            med_vfill = float(np.median([p.vertical_fill_ratio for p in best_scores]))
            if med_vfill > 1.06 and r_idx == 1:
                min_b_lead = round(cand_tmpl.body_size_pt * 1.25, 2)
                cand_tmpl.body_leading_pt = round(
                    max(min_b_lead, cand_tmpl.body_leading_pt - 0.35), 2
                )
                actions.append(f"vfill_compact(ratio={med_vfill:.2f}->lead={cand_tmpl.body_leading_pt})")
            elif med_vfill < 0.90 and r_idx == 1:
                cand_tmpl.body_leading_pt = round(cand_tmpl.body_leading_pt + 0.35, 2)
                actions.append(f"vfill_relax(ratio={med_vfill:.2f}->lead={cand_tmpl.body_leading_pt})")

        # Phase C: Optional MLLM book-global template critique when no page needed structural rewrite
        if vlm_is_configured(vlm_config) and not mllm_composed_any and best_scores and r_idx == 1:
            assert vlm_config is not None
            worst = min(best_scores, key=lambda p: 0.5 * p.row_profile_corr + 0.5 * p.ink_iou)
            wp = worst.page_number
            w_idx = next((i for i, sp in enumerate(cur_sem.pages) if sp.page_number == wp), -1)
            r_idxs_c = _rendered_indices_for_page(best_res, wp, w_idx)
            if r_idxs_c and wp in scan_grays and wp in best_heats:
                ren_bgr = cv2.imread(best_res.page_images[r_idxs_c[0]])
                if ren_bgr is not None:
                    h_t, w_t = ren_bgr.shape[:2]
                    sc_bgr = cv2.resize(
                        cv2.cvtColor(scan_grays[wp], cv2.COLOR_GRAY2BGR), (w_t, h_t)
                    )
                    hm_bgr = cv2.resize(best_heats[wp], (w_t, h_t))
                    sep = np.full((h_t, 8, 3), 210, dtype=np.uint8)
                    trip = np.hstack([sc_bgr, sep, ren_bgr, sep, hm_bgr])
                    trip_path = out / f"feedback-triptych-r{r_idx}.png"
                    cv2.imwrite(str(trip_path), trip)
                    m_patch = query_mllm_visual_feedback(trip_path, cand_tmpl, best_ov, vlm_config)
                    if m_patch:
                        mllm_notes = str(m_patch.get("notes", ""))
                        h_als = m_patch.get("heading_alignments")
                        if isinstance(h_als, dict):
                            for hk, hv in h_als.items():
                                if hk in cand_tmpl.heading_levels and hv in {"center", "left"}:
                                    cand_tmpl.heading_levels[hk].alignment = hv
                                    actions.append(f"mllm_align:{hk}->{hv}")
                        if isinstance(m_patch.get("body_leading_delta_pt"), (int, float)):
                            dl = float(np.clip(m_patch["body_leading_delta_pt"], -1.0, 1.0))
                            if abs(dl) >= 0.15:
                                cand_tmpl.body_leading_pt = round(
                                    max(cand_tmpl.body_size_pt * 1.22, cand_tmpl.body_leading_pt + dl),
                                    2,
                                )
                                actions.append(f"mllm_lead_delta:{dl:+.2f}")
                        if isinstance(m_patch.get("margin_top_delta_bp"), (int, float)):
                            dt = float(np.clip(m_patch["margin_top_delta_bp"], -8.0, 8.0))
                            if abs(dt) >= 1.0:
                                cand_tmpl.margin_top_bp = round(max(34.0, cand_tmpl.margin_top_bp + dt), 2)
                                actions.append(f"mllm_top_delta:{dt:+.1f}")
                        if m_patch.get("inline_emphasis_style") in {"none", "uwave", "underline"}:
                            cand_tmpl.inline_emphasis_style = m_patch["inline_emphasis_style"]

        if not actions:
            break

        # Compile candidate (with 1-shot MLLM syntax self-healing + per-page fault isolation!)
        try:
            c_res, c_scores, c_heats, c_ov, c_obj, c_row, c_col, c_iou = _compile_and_eval(
                cand_sem, cand_tmpl, r_idx
            )
        except RuntimeError as compile_err:
            if mllm_composed_any and vlm_config is not None:
                # 1. Try 1-shot self-healing on freshly composed pages
                healed = False
                for fi in freshly_composed_indices:
                    sp = cand_sem.pages[fi]
                    if sp.custom_tex_body:
                        fixed = repair_compile_error_with_mllm(
                            sp.custom_tex_body, str(compile_err), vlm_config
                        )
                        if fixed:
                            sp.custom_tex_body = fixed
                            healed = True
                compiled_ok = False
                if healed:
                    actions.append("mllm_compile_self_heal")
                    try:
                        c_res, c_scores, c_heats, c_ov, c_obj, c_row, c_col, c_iou = _compile_and_eval(
                            cand_sem, cand_tmpl, r_idx
                        )
                        compiled_ok = True
                    except RuntimeError:
                        compiled_ok = False
                # 2. Fault isolation: if batch still fails, revert ONLY the broken page(s) so valid
                #    sibling MLLM compositions & global template adjustments are preserved!
                if not compiled_ok:
                    for fi in freshly_composed_indices:
                        probe_sem = cur_sem.model_copy(deep=True)
                        probe_sem.pages[fi].custom_tex_body = cand_sem.pages[fi].custom_tex_body
                        try:
                            tex_p = emit_book_tex(
                                probe_sem, cand_tmpl, page_sync=page_sync, asset_staging_dir=asset_dir
                            )
                            compile_book_tex(tex_p, out, dpi=dpi)
                        except RuntimeError:
                            cand_sem.pages[fi].custom_tex_body = cur_sem.pages[fi].custom_tex_body
                            actions.append(f"mllm_page_reverted:p{cand_sem.pages[fi].page_number}")
                    try:
                        c_res, c_scores, c_heats, c_ov, c_obj, c_row, c_col, c_iou = _compile_and_eval(
                            cand_sem, cand_tmpl, r_idx
                        )
                        compiled_ok = True
                    except RuntimeError:
                        compiled_ok = False
                if not compiled_ok:
                    actions.append("mllm_compile_failed_reverted")
                    best_res, _, _, _, _, _, _, _ = _compile_and_eval(cur_sem, cur_tmpl, r_idx)
                    continue
            else:
                best_res, _, _, _, _, _, _, _ = _compile_and_eval(cur_sem, cur_tmpl, r_idx)
                break

        accepted = (c_ov < best_ov) or (c_ov == best_ov and c_obj > best_obj + 0.002)
        trace.append(
            FeedbackRoundRecord(
                round_index=r_idx,
                objective_score=c_obj,
                overflow_pages=c_ov,
                mean_row_corr=c_row,
                mean_col_corr=c_col,
                mean_ink_iou=c_iou,
                accepted=accepted,
                actions=actions,
                mllm_notes=mllm_notes,
                page_scores=c_scores,
            )
        )
        if accepted:
            cur_sem = cand_sem
            cur_tmpl = cand_tmpl
            best_res, best_scores, best_heats = c_res, c_scores, c_heats
            best_ov, best_obj = c_ov, c_obj
            # Stop early only when overflow is 0 AND visual alignment is already strong
            worst_row = min((p.row_profile_corr for p in best_scores), default=1.0)
            if best_ov == 0 and not align_patches and (worst_row >= 0.62 or not vlm_is_configured(vlm_config)):
                break
        elif best_ov > 0 and r_idx < max(1, max_rounds):
            # If MLLM already produced a structurally sound page body that still spilled by 1-2 lines,
            # retain its custom body so the next round can visually refine / tighten it instead of discarding!
            if mllm_composed_any and c_ov <= best_ov:
                cur_sem = cand_sem
                best_res, best_scores, best_heats = c_res, c_scores, c_heats
            continue
        else:
            best_res, _, _, _, _, _, _, _ = _compile_and_eval(cur_sem, cur_tmpl, r_idx)
            break

    comp_imgs = _save_compare_images(cur_sem, scan_grays, best_res, out)
    result = TexFeedbackResult(
        rounds_executed=len(trace) - 1,
        initial_score=initial_score,
        final_score=best_obj,
        final_overflow_pages=best_ov,
        compile_result=best_res,
        final_template=cur_tmpl,
        compare_images=comp_imgs,
        trace=trace,
    )
    write_json(out / "feedback-trace.json", result.model_dump())
    write_json(out / "template.json", cur_tmpl.model_dump())
    return result
