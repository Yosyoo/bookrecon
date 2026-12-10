"""Stage-A Book-Wide Typographic Hierarchy Inversion (levels -> per-level discrete size, font, leading, spacing).

Implements the two-stage inverse typesetting principle:
  Stage A (this module): Discover WHAT typographic levels exist in the book (e.g. chapter_heading,
    section_heading, subsection_heading, body, quote, footnote, header, folio), and for EACH level
    independently measure its discrete publisher font size (号/pt), uniform leading, alignment,
    vertical skips, AND retrieve its physical CJK font family (宋体 / 黑体 / 楷体 / 仿宋) via
    S4 forward-domain glyph matching.
  Stage B (semantic/decoder): Classify every paragraph/block into one of the discovered levels,
    yielding 100% book-wide typographic uniformity without per-page fitting or hardcoded font guesses.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal
from urllib.request import Request, urlopen

import cv2
import numpy as np
from pydantic import BaseModel, Field

from ..config import VLMConfig
from ..content.decoder import (
    WordSlot,
    _extract_ocr_boxes,
    _is_folio_text,
    _looks_like_heading_text,
    assemble_physical_lines,
    assign_block_styles,
    detect_horizontal_rules_px,
)
from ..glyphs.atlas import _is_cjk_ideograph
from ..glyphs.retrieve import (
    CandidateFont,
    _align_and_metrics,
    _compute_sdf,
    _degrade_from_sdf,
    discover_cjk_fonts,
    prose_weight_penalty,
    render_candidate_glyph_4x,
)
from ..measure import iter_native_pages
from ..measure.subpixel import _estimate_skew_deg, _rotate_gray
from ..program import BookSpecV2, DegradationParams, SizeCode
from ..util import write_json
from .tables import ALL_SIZE_CODES


class HierarchyLevel(BaseModel):
    """Complete measured publisher specification for one typographic level in the book."""

    level_id: str
    role: str
    size: SizeCode
    raw_size_pt: float
    leading_pt: float | None = None
    typeface_class: Literal["songti", "heiti", "kaiti", "fangsong"] = "songti"
    typeface_source: Literal["mllm+s4", "physics+s4", "body_s4"] = "physics+s4"
    rel_ink_fill: float = 1.0
    vh_stroke_ratio: float = 1.0
    oblique_edge_ratio: float = 0.5
    font: CandidateFont
    font_score: float = 0.0
    font_margin: float = 0.0
    alignment: Literal["left", "center", "right", "outer", "inner", "justify"] = "justify"
    indent_em: float = 0.0
    space_before_pt: float = 0.0
    space_after_pt: float = 0.0
    sample_lines: int = 0
    sample_glyphs: int = 0
    examples: list[str] = Field(default_factory=list)


class BookHierarchy(BaseModel):
    """Complete Stage-A discovered style palette and book-wide vertical page frame."""

    schema_version: str = "2.0"
    source_pdf: str
    pages_scanned: int
    swatch_sheet_path: str | None = None
    margin_top_bp: float | None = None
    margin_bottom_bp: float | None = None
    headsep_bp: float | None = None
    footskip_bp: float | None = None
    levels: dict[str, HierarchyLevel] = Field(default_factory=dict)


def _font_typeface_class(font: CandidateFont) -> Literal["songti", "heiti", "kaiti", "fangsong"]:
    """Map a physical CJK font family/postscript name to its canonical Chinese book typeface class."""
    key = f"{font.family} {font.postscript_name}".lower()
    if any(t in key for t in ("fangsong", "fandolfang", "stfang", "fzfs", "仿宋")):
        return "fangsong"
    if any(t in key for t in ("kai", "fzkt", "楷")):
        return "kaiti"
    if any(t in key for t in ("hei", "sans", "fzht", "fzlt", "黑", "gothic")):
        return "heiti"
    return "songti"


def _measure_stroke_physics(rois: list[np.ndarray]) -> tuple[float, float, float]:
    """Measure median ink fill, vertical/horizontal stroke-width contrast (W_v / W_h), and oblique-edge ratio.

    Universal CJK typography physics:
      - Heiti (黑体): uniform strokes (V/H ≈ 1.0), high relative ink fill (>= 1.28x body), low oblique ratio
      - Songti (宋体): thick vertical vs thin horizontal strokes (V/H ≈ 1.25–1.8), medium fill, axis-aligned edges
      - Kaiti (楷体): brush calligraphy with slanted horizontals & hooks -> high oblique gradient ratio (8°..82°)
      - FangSong (仿宋): uniform thin slanted strokes, low relative ink fill (<= 0.85x body), elevated oblique ratio
    """
    fills: list[float] = []
    vh_ratios: list[float] = []
    oblique_ratios: list[float] = []
    for roi in rois:
        bw = (roi >= 0.45).astype(np.uint8)
        if int(bw.sum()) < 12:
            continue
        fills.append(float(bw.mean()))
        h_runs: list[int] = []
        v_runs: list[int] = []
        max_h = max(2, int(bw.shape[1] * 0.38))
        max_v = max(2, int(bw.shape[0] * 0.38))
        for row in bw:
            diff = np.diff(np.concatenate(([0], row, [0])))
            lens = np.where(diff == -1)[0] - np.where(diff == 1)[0]
            h_runs.extend(int(x) for x in lens if 1 <= x <= max_h)
        for col in bw.T:
            diff = np.diff(np.concatenate(([0], col, [0])))
            lens = np.where(diff == -1)[0] - np.where(diff == 1)[0]
            v_runs.extend(int(x) for x in lens if 1 <= x <= max_v)
        if h_runs and v_runs:
            w_vert = float(np.percentile(h_runs, 60))
            w_horiz = float(np.percentile(v_runs, 60))
            vh_ratios.append(w_vert / max(w_horiz, 0.5))

        # Sobel gradient angle energy: oblique (8°..82°) vs strictly axis-aligned (<=8° or >=82°)
        gx = cv2.Sobel(roi.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(roi.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        max_m = float(mag.max())
        if max_m > 1e-4:
            strong = mag >= 0.25 * max_m
            if np.any(strong):
                ang = np.degrees(np.arctan2(np.abs(gy[strong]), np.abs(gx[strong])))
                w_s = mag[strong]
                axis_e = float(w_s[(ang <= 8.0) | (ang >= 82.0)].sum())
                oblique_e = float(w_s[(ang > 8.0) & (ang < 82.0)].sum())
                oblique_ratios.append(oblique_e / max(axis_e + oblique_e, 1e-6))
    return (
        float(np.median(fills)) if fills else 0.22,
        float(np.median(vh_ratios)) if vh_ratios else 1.25,
        float(np.median(oblique_ratios)) if oblique_ratios else 0.52,
    )


def _render_hierarchy_swatch_sheet(
    level_strips: dict[str, list[np.ndarray]],
    level_meta: dict[str, str],
    output_path: Path,
) -> Path:
    """Render a clean, labeled swatch sheet showing real scanned line strips for every discovered level."""
    rows: list[np.ndarray] = []
    canvas_w = 1280
    label_w = 340
    strip_max_w = canvas_w - label_w - 24

    for lvl in sorted(level_strips.keys()):
        strips = level_strips[lvl][:2]
        if not strips:
            continue
        # Upscale small strips up to 2x (capped at 96px height) for crisp visual & MLLM inspection
        rendered_strips: list[np.ndarray] = []
        for st in strips:
            sh, sw = st.shape[:2]
            scale = min(2.0, strip_max_w / max(sw, 1), 88.0 / max(sh, 1))
            nh, nw = max(16, round(sh * scale)), max(16, round(sw * scale))
            rs = cv2.resize(st, (nw, nh), interpolation=cv2.INTER_CUBIC)
            if rs.ndim == 2:
                rs = cv2.cvtColor(rs, cv2.COLOR_GRAY2BGR)
            rendered_strips.append(rs)

        row_h = max(72, sum(r.shape[0] + 8 for r in rendered_strips) + 16)
        row = np.full((row_h, canvas_w, 3), 252, dtype=np.uint8)
        cv2.line(row, (0, row_h - 1), (canvas_w, row_h - 1), (215, 215, 215), 1)
        cv2.line(row, (label_w, 0), (label_w, row_h), (225, 225, 225), 1)

        cv2.putText(
            row, lvl, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (25, 25, 25), 2, cv2.LINE_AA
        )
        meta_txt = level_meta.get(lvl, "")
        if meta_txt:
            cv2.putText(
                row, meta_txt, (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA
            )
        y_cur = 10
        for rs in rendered_strips:
            rh, rw = rs.shape[:2]
            row[y_cur : y_cur + rh, label_w + 12 : label_w + 12 + rw] = rs
            y_cur += rh + 8
        rows.append(row)

    sheet = np.vstack(rows) if rows else np.full((120, canvas_w, 3), 255, dtype=np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), sheet)
    return output_path


def query_mllm_hierarchy_priors(
    swatch_path: str | Path,
    level_ids: list[str],
    vlm_config: VLMConfig,
) -> dict[str, Literal["songti", "heiti", "kaiti", "fangsong"]] | None:
    """Query an OpenAI-compatible MLLM on the Stage-A swatch sheet to classify each level's CJK typeface class."""
    api_key = os.environ.get(vlm_config.api_key_env, "")
    p = Path(swatch_path)
    if not vlm_config.base_url or not vlm_config.model or not api_key or not p.is_file():
        return None
    prompt = (
        "You are a book typography expert. The image shows real scanned line samples for each "
        f"discovered typographic level of a scanned book: {level_ids}.\n"
        "For EACH level_id, classify its primary CJK typeface class into ONE of:\n"
        '  "songti" (serif/Ming, thin horizontal + thick vertical strokes with triangular serifs),\n'
        '  "heiti" (sans-serif/Gothic, uniform strokes without serifs),\n'
        '  "kaiti" (regular calligraphic script),\n'
        '  "fangsong" (slanted thin-stroke imitation Song).\n'
        "Return ONLY a valid JSON object mapping each level_id to one of those 4 strings."
    )
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    payload: dict[str, Any] = {
        "model": vlm_config.model,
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
    if vlm_config.thinking_mode:
        payload["thinking"] = {"type": vlm_config.thinking_mode}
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
        if not isinstance(parsed, dict):
            return None
        valid = {"songti", "heiti", "kaiti", "fangsong"}
        return {str(k): v for k, v in parsed.items() if v in valid}  # type: ignore[misc]
    except (OSError, ValueError, KeyError, IndexError):
        return None


def _classify_heading_level(text: str, raw_size_pt: float, body_pt: float) -> str:
    """Distinguish the 4 universal Chinese book heading levels cleanly so distinct typefaces never mix.

    - chapter_heading       : 第X章 / 第X编 / 第X篇
    - section_heading       : 第X节 / 第X讲
    - subsection_heading    : 一、二、三、 (Chinese numeral major sub-heading, often Heiti while 第X节 is Songti/Kaiti)
    - subsubsection_heading : 1. 2. 1.1 / （一） / (1) (numeric or parenthesized sub-heading)
    """
    s = text.strip()
    if s.startswith("第") and any(k in s[:6] for k in ("章", "编", "篇")):
        return "chapter_heading"
    if s.startswith("第") and any(k in s[:6] for k in ("节", "讲")):
        return "section_heading"
    if re.match(r"^[一二三四五六七八九十]+[、.．]", s):
        return "subsection_heading"
    if re.match(r"^\d+(?:\.\d+)*[.．。、]", s) or re.match(r"^[（(][一二三四五六七八九十\d]+[）)]", s):
        return "subsubsection_heading"
    if raw_size_pt >= 1.45 * body_pt:
        return "chapter_heading"
    if raw_size_pt >= 1.22 * body_pt:
        return "section_heading"
    if raw_size_pt >= 1.08 * body_pt:
        return "subsection_heading"
    return "subsubsection_heading"


def _snap_discrete_size(raw_pt: float, *, min_pt: float = 5.5, max_pt: float = 26.0) -> SizeCode:
    """Snap a continuous subpixel size measurement (pt) onto the Chinese publishing discrete table."""
    clamped = float(np.clip(raw_pt, min_pt, max_pt))
    best: SizeCode | None = None
    best_cost = float("inf")
    for sc in ALL_SIZE_CODES:
        # Gaussian measurement likelihood (sigma ≈ 0.35 pt) + mild discrete publishing prior
        err = (sc.size_pt - clamped) / 0.35
        cost = 0.5 * err * err + 0.30 * sc.prior_bits
        if cost < best_cost:
            best_cost = cost
            best = sc
    assert best is not None
    return best


def _extract_cjk_pitches_px(words: list[WordSlot]) -> list[float]:
    """Extract adjacent CJK ideograph center-to-center horizontal pitches (immune to vertical OCR padding)."""
    pitches: list[float] = []
    for i in range(1, len(words)):
        a, b = words[i - 1], words[i]
        if not (_is_cjk_ideograph(a.char) and _is_cjk_ideograph(b.char)):
            continue
        dx = 0.5 * (b.x0 + b.x1) - 0.5 * (a.x0 + a.x1)
        aw = max(a.x1 - a.x0, 4.0)
        if 0.72 * aw <= dx <= 1.45 * aw:
            pitches.append(float(dx))
    return pitches


def _recenter_ink_patch(patch: np.ndarray) -> np.ndarray:
    """Shift an ink-density glyph patch so its foreground ink bbox sits at the exact canvas center."""
    h, w = patch.shape
    mask = patch >= 0.35
    if not np.any(mask):
        return patch
    ys, xs = np.nonzero(mask)
    cy = 0.5 * (float(ys.min()) + float(ys.max()))
    cx = 0.5 * (float(xs.min()) + float(xs.max()))
    dx = 0.5 * (w - 1) - cx
    dy = 0.5 * (h - 1) - cy
    if abs(dx) < 0.25 and abs(dy) < 0.25:
        return patch
    mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(
        patch, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )


def _retrieve_font_for_level_crops(
    glyph_samples: list[tuple[str, np.ndarray]],
    pitch_px: float,
    degradation: DegradationParams,
    candidates: Sequence[CandidateFont],
    fallback_font: CandidateFont,
    *,
    oblique_edge_ratio: float = 0.52,
    is_prose: bool = False,
    upscale: int = 4,
) -> tuple[CandidateFont, float, float]:
    """Retrieve the physical CJK font for ONE typographic level from its pooled glyph crops.

    Uses the exact same S4 forward-domain PSF + ink-spread (delta_px) model as body retrieval,
    operating even with 2+ unique glyphs (crucial for short section headings & headers), plus
    shared level-wide scale calibration so positively-tracked headings never mis-scale.
    """
    if len(glyph_samples) < 2 or not candidates:
        return fallback_font, 0.0, 0.0

    # Filter out generic system fallback UI fonts that are never Chinese book typefaces
    book_cands = [c for c in candidates if "arial" not in c.family.lower()] or list(candidates)

    # Deduplicate by char after recentering each instance onto its ink bbox center
    by_char: dict[str, list[np.ndarray]] = {}
    for ch, patch in glyph_samples:
        by_char.setdefault(ch, []).append(_recenter_ink_patch(patch))

    # Select up to 24 richest CJK characters (prefer higher stroke density & more instances)
    ranked_chars = sorted(
        by_char.keys(),
        key=lambda c: (-len(by_char[c]), -float(np.mean([p.mean() for p in by_char[c]])), c),
    )[:24]

    canvas_1x = glyph_samples[0][1].shape[0]
    canvas_4x = canvas_1x * upscale
    pitch_4x = pitch_px * upscale
    sigma_4x = degradation.sigma_px * upscale

    obs_map: dict[str, np.ndarray] = {}
    obs_ink_hs: list[float] = []
    for ch in ranked_chars:
        avg_1x = np.mean(by_char[ch], axis=0).astype(np.float32)
        ys = np.nonzero(avg_1x >= 0.40)[0]
        if len(ys):
            obs_ink_hs.append(float(ys.max() - ys.min() + 1))
        up = cv2.resize(avg_1x, (canvas_4x, canvas_4x), interpolation=cv2.INTER_CUBIC)
        obs_map[ch] = np.clip(up, 0.0, 1.0)

    # Shared level-wide scale grid: headings often have positive tracking (pitch > em), so if
    # observed ink height is noticeably smaller than pitch_px, also evaluate the ink-height-implied
    # untracked em scale across ALL candidates equally (preserving Kaiti vs Songti face-ratio cues).
    scale_grid: list[float] = [1.0]
    if obs_ink_hs:
        h_ratio = float(np.median(obs_ink_hs)) / max(pitch_px, 1.0)
        if h_ratio < 0.83:
            untracked_scale = round(float(np.clip(h_ratio / 0.88, 0.84, 0.94)), 3)
            if abs(untracked_scale - 1.0) >= 0.04:
                scale_grid.append(untracked_scale)

    # Narrow delta grid anchored around book-wide degradation.delta_px
    base_d = float(degradation.delta_px)
    delta_grid = sorted({round(base_d + o, 2) for o in (-0.20, -0.08, 0.0, 0.08, 0.20)})

    min_valid_chars = min(len(ranked_chars), max(2, len(ranked_chars) // 2))

    # Stage 1 (Fast Coarse Screen): when candidate pool is large (> 16 faces), screen at `base_d`
    # on up to 8 richest chars first, keeping top-12 overall + top-2 per typeface class so all 4
    # Chinese book families remain represented during full multi-delta & scale refinement (~3x faster).
    if len(book_cands) > 16 and len(ranked_chars) >= 4:
        screen_chars = ranked_chars[:8]
        min_screen = min(len(screen_chars), max(2, len(screen_chars) // 2))
        coarse_scores: list[tuple[float, CandidateFont]] = []
        d4_base = base_d * upscale
        sc0 = scale_grid[-1] if len(scale_grid) > 1 else 1.0
        sz0 = max(16, round(pitch_4x * sc0))
        for font in book_cands:
            ious, nccs, chams = [], [], []
            for ch in screen_chars:
                clean = render_candidate_glyph_4x(font, ch, sz0, canvas_4x)
                if clean is None:
                    continue
                sdf = _compute_sdf(_recenter_ink_patch(clean))
                pred = _degrade_from_sdf(sdf, d4_base, sigma_4x)
                iou, ncc, cham = _align_and_metrics(pred, obs_map[ch], pitch_4x * sc0)
                ious.append(iou)
                nccs.append(ncc)
                chams.append(cham)
            if len(ious) >= min_screen:
                c_sc = 0.45 * float(np.mean(ious)) + 0.45 * float(np.mean(nccs)) - 1.5 * float(np.mean(chams))
                coarse_scores.append((c_sc, font))
        if coarse_scores:
            coarse_scores.sort(key=lambda t: -t[0])
            finalists: list[CandidateFont] = []
            seen_fids: set[str] = set()
            for _sc, f in coarse_scores[:12]:
                finalists.append(f)
                seen_fids.add(f.font_id)
            per_cls_cnt: dict[str, int] = {}
            for _sc, f in coarse_scores:
                cls = _font_typeface_class(f)
                if per_cls_cnt.get(cls, 0) < 2:
                    per_cls_cnt[cls] = per_cls_cnt.get(cls, 0) + 1
                    if f.font_id not in seen_fids:
                        finalists.append(f)
                        seen_fids.add(f.font_id)
            book_cands = finalists

    scored: list[tuple[float, CandidateFont]] = []
    for font in book_cands:
        tf_cls = _font_typeface_class(font)
        # Mild physical oblique-stroke consistency bonus when observed strokes clearly carry
        # calligraphic slant (breaks sub-0.01 photo-finish ties on tiny 8pt Kaiti/FangSong headers)
        oblique_bonus = (
            0.025 if (oblique_edge_ratio >= 0.62 and tf_cls in {"kaiti", "fangsong"}) else 0.0
        )
        w_pen = prose_weight_penalty(font) if is_prose else 0.0

        best_comb = -1e9
        for sc in scale_grid:
            size_px_4x = max(16, round(pitch_4x * sc))
            sdfs: list[tuple[str, np.ndarray]] = []
            clean_fills: list[float] = []
            obs_fills: list[float] = []
            for ch in ranked_chars:
                clean = render_candidate_glyph_4x(font, ch, size_px_4x, canvas_4x)
                if clean is not None:
                    c_rec = _recenter_ink_patch(clean)
                    sdfs.append((ch, _compute_sdf(c_rec)))
                    clean_fills.append(float((c_rec >= 0.5).mean()))
                    obs_fills.append(float((obs_map[ch] >= 0.5).mean()))
            if len(sdfs) < min_valid_chars:
                continue

            # For continuous prose levels (quote/small_body/footnote/header), penalize faces whose
            # undegraded stroke density already exceeds the observed scanned ink density (e.g. heavy
            # semi-bold Kaiti masquerading as delicate book Kaiti via negative delta erosion).
            fill_ratio = float(np.mean(clean_fills)) / max(float(np.mean(obs_fills)), 1e-4)
            density_pen = (0.45 * max(0.0, fill_ratio - 1.04) ** 2) if is_prose else 0.0

            for d_px in delta_grid:
                d4 = d_px * upscale
                ious, nccs, chams = [], [], []
                for ch, sdf in sdfs:
                    pred = _degrade_from_sdf(sdf, d4, sigma_4x)
                    iou, ncc, cham = _align_and_metrics(pred, obs_map[ch], pitch_4x * sc)
                    ious.append(iou)
                    nccs.append(ncc)
                    chams.append(cham)
                diff_d = d_px - base_d
                if is_prose and diff_d < 0.0:
                    prior_pen = 0.075 * ((diff_d / 0.28) ** 2)
                else:
                    prior_pen = 0.04 * ((diff_d / 0.35) ** 2)
                comb = (
                    0.45 * float(np.mean(ious))
                    + 0.45 * float(np.mean(nccs))
                    - 1.5 * float(np.mean(chams))
                    - prior_pen
                    - w_pen
                    - density_pen
                    + oblique_bonus
                )
                best_comb = max(best_comb, comb)
        if best_comb > -1e8:
            scored.append((best_comb, font))

    if not scored:
        return fallback_font, 0.0, 0.0
    scored.sort(key=lambda t: -t[0])
    top1_score, top1_font = scored[0]
    margin = (top1_score - scored[1][0]) if len(scored) >= 2 else 0.0
    return top1_font, round(float(top1_score), 4), round(float(margin), 4)


def invert_book_hierarchy(
    pdf_path: str | Path,
    spec: BookSpecV2,
    body_font: CandidateFont,
    degradation: DegradationParams,
    *,
    page_numbers: Sequence[int] | None = None,
    excluded: Sequence[int] = (),
    max_pages: int = 16,
    candidates: Sequence[CandidateFont] | None = None,
    vlm_config: VLMConfig | None = None,
    swatch_output_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> BookHierarchy:
    """Stage-A Book-Wide Hierarchy Inversion: discover all levels & measure each level's size + font."""
    src = Path(pdf_path)
    s = spec.scale_pt_per_px
    body_pt = spec.styles["body"].size.size_pt
    body_pitch_px = body_pt * (1.0 + spec.styles["body"].tracking_em) / s

    all_cands = list(candidates) if candidates is not None else discover_cjk_fonts()
    wanted = set(page_numbers) if page_numbers is not None else None
    excl = set(excluded)

    # Per-level accumulators across the sampled pages
    level_pitches_px: dict[str, list[float]] = {}
    level_heights_px: dict[str, list[float]] = {}
    level_dys_bp: dict[str, list[float]] = {}
    level_aligns: dict[str, list[str]] = {}
    level_indents_em: dict[str, list[float]] = {}
    level_before_bp: dict[str, list[float]] = {}
    level_after_bp: dict[str, list[float]] = {}
    level_examples: dict[str, list[str]] = {}
    level_line_counts: dict[str, int] = {}
    level_crops_raw: dict[str, list[tuple[str, np.ndarray, float]]] = {}
    level_ink_rois: dict[str, list[np.ndarray]] = {}
    level_strips: dict[str, list[np.ndarray]] = {}

    # Book-wide vertical page-frame accumulators (cancels single-page opener/ending & scan drift!)
    frame_top_bps: list[float] = []
    frame_bottom_bps: list[float] = []
    frame_headsep_bps: list[float] = []
    frame_footskip_bps: list[float] = []

    pages_scanned = 0
    for pnum, gray, _pw, _ph in iter_native_pages(src, excluded=excl):
        if wanted is not None and pnum not in wanted:
            continue
        if pages_scanned >= max_pages:
            break
        pages_scanned += 1

        skew = _estimate_skew_deg(gray)
        work = _rotate_gray(gray, skew) if abs(skew) >= 0.08 else gray
        h, w = work.shape
        paper = float(np.percentile(work, 92))
        ink = min(degradation.ink_level, paper - 30.0)
        ink_density = np.clip((paper - work.astype(np.float32)) / max(paper - ink, 25.0), 0.0, 1.0)

        raw_boxes = _extract_ocr_boxes(work)
        assembled = assemble_physical_lines(raw_boxes, body_pitch_px=body_pitch_px)
        if not assembled:
            continue

        margins = spec.margins_odd_pt if (pnum % 2 == 1) else spec.margins_even_pt
        if margins is None:
            margins = spec.margins_odd_pt or spec.margins_even_pt
        margin_l_px = (margins[0] / s) if margins is not None else (0.12 * w)
        margin_r_px = (margins[1] / s) if margins is not None else (0.88 * w)

        line_boxes_px = [
            (
                min(sl.x0 for sl in words),
                min(sl.y0 for sl in words),
                max(sl.x1 for sl in words),
                max(sl.y1 for sl in words),
            )
            for words, _gaps in assembled
            if words
        ]
        raw_rules = detect_horizontal_rules_px(work, body_pitch_px, line_boxes_px)
        block_styles = assign_block_styles(
            assembled,
            raw_rules=raw_rules,
            spec=spec,
            body_pitch_px=body_pitch_px,
            page_height_px=h,
            margin_left_px=margin_l_px,
        )

        # Determine printed folio parity if folio exists on this page
        book_pnum = pnum
        for idx, (words, _gaps) in enumerate(assembled):
            st_id, _sz = block_styles[idx]
            txt = "".join(sl.char for sl in words)
            if st_id == "folio" or (idx == len(assembled) - 1 and _is_folio_text(txt)):
                digs = re.findall(r"\d+", txt)
                if digs:
                    book_pnum = int(digs[0])

        # Normalize per-line level_id (splitting headings into chapter / section / subsection!)
        line_records: list[dict[str, Any]] = []
        for idx, (words, _gaps) in enumerate(assembled):
            if not words:
                continue
            st_id, _sz = block_styles[idx]
            txt = "".join(sl.char for sl in words)
            x0, y0, x1, y1 = line_boxes_px[idx]
            cjk_pitches = _extract_cjk_pitches_px(words)
            line_h = y1 - y0
            est_pitch_px = float(np.median(cjk_pitches)) if cjk_pitches else line_h

            # Map raw assign_block_styles id to canonical hierarchy level_id
            if st_id == "heading" or (
                st_id == "body"
                and len(txt) <= 22
                and _looks_like_heading_text(txt)
                and not any(c in "=<>∈→←≤≥" for c in txt)
            ):
                lvl = _classify_heading_level(txt, est_pitch_px * s, body_pt)
            elif st_id == "small_body":
                lvl = "small_body"
            elif st_id.startswith("secondary") or st_id == "footnote":
                # Distinguish bottom footnote zone vs mid-page quote block vs flush-left small_body
                if 0.5 * (y0 + y1) > 0.55 * h or any(c in txt[:2] for c in "①②③④⑤⑥⑦⑧⑨⑩"):
                    lvl = "footnote"
                elif x0 >= margin_l_px + 1.25 * body_pitch_px:
                    lvl = "quote"
                else:
                    lvl = "small_body"
            else:
                lvl = st_id

            line_records.append(
                {
                    "lvl": lvl,
                    "words": words,
                    "txt": txt,
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "base_bp": (y0 + 0.86 * line_h) * s,
                    "pitches": cjk_pitches,
                    "est_pitch": est_pitch_px,
                    "line_h": line_h,
                }
            )

        # Unsupervised visual prose clustering (zero text regex!):
        #   1) Contiguous >= 2 body-sized lines ALL left-indented (>= 1.35em) -> `quote`
        #   2) Contiguous >= 2 mid-page non-indented prose lines whose median pitch/height is
        #      visibly smaller than body (<= 0.89x body_pitch) -> `small_body` (exercises/notes!)
        q_start: int | None = None
        for k_idx, rec in enumerate(line_records):
            is_indented_prose = (
                rec["lvl"] == "body"
                and rec["x0"] >= margin_l_px + 1.35 * body_pitch_px
                and (rec["x1"] - rec["x0"]) >= 6.0 * body_pitch_px
                and not any(c in "=<>∈→←≤≥" for c in rec["txt"])
            )
            if is_indented_prose:
                if q_start is None:
                    q_start = k_idx
            else:
                if q_start is not None and (k_idx - q_start) >= 2:
                    for qj in range(q_start, k_idx):
                        line_records[qj]["lvl"] = "quote"
                q_start = None
        if q_start is not None and (len(line_records) - q_start) >= 2:
            for qj in range(q_start, len(line_records)):
                line_records[qj]["lvl"] = "quote"

        body_lead_bp = spec.grid.leading_rule.leading_pt
        sb_run: list[int] = []
        for k_idx, rec in enumerate(line_records):
            is_small_visual = (
                rec["lvl"] in {"body", "small_body"}
                and rec["y0"] > 0.08 * h
                and rec["y1"] < 0.86 * h
                and len(rec["pitches"]) >= 3
                and rec["est_pitch"] <= 0.90 * body_pitch_px
            )
            if is_small_visual:
                if sb_run:
                    prev_rec = line_records[sb_run[-1]]
                    dy_bp = rec["base_bp"] - prev_rec["base_bp"]
                    if dy_bp > 1.8 * body_lead_bp:
                        if len(sb_run) >= 2:
                            for sj in sb_run:
                                line_records[sj]["lvl"] = "small_body"
                        sb_run = [k_idx]
                    else:
                        sb_run.append(k_idx)
                else:
                    sb_run = [k_idx]
            else:
                if len(sb_run) >= 2:
                    for sj in sb_run:
                        line_records[sj]["lvl"] = "small_body"
                sb_run = []
        if len(sb_run) >= 2:
            for sj in sb_run:
                line_records[sj]["lvl"] = "small_body"

        # Accumulate book-wide vertical page frame landmarks on normal (non-opener) full pages
        main_recs = [r for r in line_records if r["lvl"] not in {"header", "folio"}]
        hdr_recs = [r for r in line_records if r["lvl"] == "header"]
        fol_recs = [r for r in line_records if r["lvl"] == "folio"]
        if main_recs:
            first_y0_px = min(float(r["y0"]) for r in main_recs)
            last_y1_px = max(float(r["y1"]) for r in main_recs)
            page_h_bp = h * s
            # Exclude half-blank chapter-opener pages whose content starts below 22% of page height
            if 0.05 * h <= first_y0_px <= 0.22 * h:
                top_bp = first_y0_px * s
                frame_top_bps.append(top_bp)
                if hdr_recs:
                    hdr_base_bp = float(hdr_recs[0]["base_bp"])
                    if top_bp - hdr_base_bp >= 6.0:
                        frame_headsep_bps.append(top_bp - hdr_base_bp)
            # Exclude short chapter-ending pages whose last line stops above 74% of page height
            if 0.74 * h <= last_y1_px <= 0.95 * h:
                bot_margin_bp = max(36.0, page_h_bp - last_y1_px * s)
                frame_bottom_bps.append(bot_margin_bp)
                if fol_recs:
                    fol_base_bp = float(fol_recs[0]["base_bp"])
                    if fol_base_bp - last_y1_px * s >= 10.0:
                        frame_footskip_bps.append(fol_base_bp - last_y1_px * s)

        # Accumulate per-level metrics & glyph crops
        for k, rec in enumerate(line_records):
            lvl = rec["lvl"]
            level_line_counts[lvl] = level_line_counts.get(lvl, 0) + 1
            if rec["pitches"]:
                level_pitches_px.setdefault(lvl, []).extend(rec["pitches"])
            if len(rec["txt"]) >= 3:
                level_heights_px.setdefault(lvl, []).append(rec["line_h"])
            if len(level_examples.get(lvl, [])) < 3:
                level_examples.setdefault(lvl, []).append(rec["txt"][:32])

            # Alignment relative to text block
            xc = 0.5 * (rec["x0"] + rec["x1"])
            page_mid = 0.5 * w
            if lvl in {"header", "folio"}:
                if abs(xc - page_mid) <= 0.12 * w:
                    level_aligns.setdefault(lvl, []).append("center")
                elif (book_pnum % 2 == 1 and xc > page_mid) or (book_pnum % 2 == 0 and xc < page_mid):
                    level_aligns.setdefault(lvl, []).append("outer")
                else:
                    level_aligns.setdefault(lvl, []).append("inner")
            elif lvl.endswith("heading"):
                if abs(xc - 0.5 * (margin_l_px + margin_r_px)) <= 0.10 * (margin_r_px - margin_l_px):
                    level_aligns.setdefault(lvl, []).append("center")
                else:
                    level_aligns.setdefault(lvl, []).append("left")
                    level_indents_em.setdefault(lvl, []).append(
                        max(0.0, (rec["x0"] - margin_l_px) / max(body_pitch_px, 1.0))
                    )
                if k > 0 and line_records[k - 1]["lvl"] not in {"header"}:
                    gap_b = rec["y0"] * s - line_records[k - 1]["y1"] * s
                    if 2.0 <= gap_b <= 60.0:
                        level_before_bp.setdefault(lvl, []).append(gap_b)
                if k + 1 < len(line_records) and line_records[k + 1]["lvl"] not in {"folio"}:
                    gap_a = line_records[k + 1]["y0"] * s - rec["y1"] * s
                    if 1.0 <= gap_a <= 50.0:
                        level_after_bp.setdefault(lvl, []).append(gap_a)
            elif lvl == "body":
                level_aligns.setdefault(lvl, []).append("justify")
            else:
                level_aligns.setdefault(lvl, []).append("left")

            # Consecutive same-level leading
            if k > 0 and line_records[k - 1]["lvl"] == lvl:
                dy = rec["base_bp"] - line_records[k - 1]["base_bp"]
                if 5.0 <= dy <= 35.0:
                    level_dys_bp.setdefault(lvl, []).append(dy)

            # Capture real scanned line strips for the Stage-A swatch sheet (visual & MLLM inspection)
            if len(level_strips.get(lvl, [])) < 2 and len(rec["txt"]) >= 2:
                pad_x = max(8, round(0.35 * body_pitch_px))
                pad_y = max(6, round(0.25 * body_pitch_px))
                lx0 = max(0, math.floor(rec["x0"]) - pad_x)
                ly0 = max(0, math.floor(rec["y0"]) - pad_y)
                lx1 = min(w, math.ceil(rec["x1"]) + pad_x)
                ly1 = min(h, math.ceil(rec["y1"]) + pad_y)
                if lx1 > lx0 + 10 and ly1 > ly0 + 6:
                    level_strips.setdefault(lvl, []).append(work[ly0:ly1, lx0:lx1].copy())

            # Collect tight ink ROIs (for stroke physics) & isolated CJK glyph crops (for S4 font matching)
            if lvl != "folio":
                est_p = float(np.median(rec["pitches"])) if rec["pitches"] else rec["line_h"]
                words_for_font = rec["words"]
                # On mixed running headers, publishers sometimes set a short leading chapter tag
                # in a contrasting weight/face while the main header title carries the dominant face.
                # Skip that short leading tag when >= 5 CJK title characters follow it.
                if lvl == "header":
                    m_pref = re.match(r"^第[一二三四五六七八九十百\d]+[章节编篇]", rec["txt"].strip())
                    if m_pref:
                        pref_len = len(m_pref.group(0))
                        rem_words = words_for_font[pref_len:]
                        if sum(1 for sl in rem_words if _is_cjk_ideograph(sl.char)) >= 5:
                            words_for_font = rem_words
                for sl in words_for_font:
                    if not _is_cjk_ideograph(sl.char) or sl.conf < 0.85:
                        continue
                    sx0 = max(0, math.floor(sl.x0) - 1)
                    sy0 = max(0, math.floor(sl.y0) - 1)
                    sx1 = min(w, math.ceil(sl.x1) + 1)
                    sy1 = min(h, math.ceil(sl.y1) + 1)
                    sw, sh = sx1 - sx0, sy1 - sy0
                    if sw < 6 or sh < 6:
                        continue
                    glyph_roi = ink_density[sy0:sy1, sx0:sx1]
                    if float(glyph_roi.mean()) < 0.08:
                        continue
                    if len(level_ink_rois.get(lvl, [])) < 80:
                        level_ink_rois.setdefault(lvl, []).append(glyph_roi.copy())
                    if lvl != "body" and len(level_crops_raw.get(lvl, [])) < 80:
                        c_sz = max(24, (round(1.9 * max(est_p, float(max(sw, sh)))) // 2) * 2)
                        patch = np.zeros((c_sz, c_sz), dtype=np.float32)
                        ox = (c_sz - sw) // 2
                        oy = (c_sz - sh) // 2
                        if ox >= 0 and oy >= 0:
                            patch[oy : oy + sh, ox : ox + sw] = glyph_roi
                            level_crops_raw.setdefault(lvl, []).append((sl.char, patch, est_p))

    # Calibrate height-to-pitch factor & baseline stroke physics from body cluster
    body_h_med = float(np.median(level_heights_px["body"])) if level_heights_px.get("body") else body_pitch_px
    h_to_pitch = body_pitch_px / max(body_h_med, 1.0)
    body_fill, body_vh, body_oblique = _measure_stroke_physics(level_ink_rois.get("body", []))
    body_tf_class = _font_typeface_class(body_font)

    # Pre-filter valid levels before rendering swatch sheet & querying optional MLLM prior
    valid_levels: dict[str, tuple[SizeCode, float, float | None]] = {}
    for lvl in sorted(level_line_counts.keys()):
        if lvl == "body" or level_line_counts[lvl] == 0:
            continue
        pitches = level_pitches_px.get(lvl, [])
        heights = level_heights_px.get(lvl, [])
        if len(pitches) >= 3:
            raw_pitch_px = float(np.median(pitches))
        elif heights:
            raw_pitch_px = float(np.median(heights)) * h_to_pitch
        else:
            raw_pitch_px = body_pitch_px * (0.82 if lvl in {"header", "folio", "footnote"} else 1.15)
        raw_pt = raw_pitch_px * s
        size_code = _snap_discrete_size(raw_pt)
        lead_pt: float | None = None
        if lvl in {"footnote", "quote", "small_body"} and level_dys_bp.get(lvl):
            lead_pt = round(float(np.median(level_dys_bp[lvl])), 2)
        elif lvl in {"footnote", "quote", "small_body"}:
            lead_pt = round(size_code.size_pt * 1.25, 2)
        if lvl in {"footnote", "quote", "small_body"}:
            body_lead = spec.grid.leading_rule.leading_pt
            has_cjk_samples = len(level_crops_raw.get(lvl, [])) >= 6
            if not has_cjk_samples:
                continue
            if lvl == "footnote":
                has_note_ex = any(
                    bool(ex) and ex[0] in "①②③④⑤⑥⑦⑧⑨⑩" for ex in level_examples.get(lvl, [])
                )
                indistinguishable_from_body = (
                    size_code.size_pt >= 0.92 * body_pt
                    and (lead_pt is None or lead_pt >= 0.92 * body_lead)
                )
                if indistinguishable_from_body and not has_note_ex:
                    continue
            elif lvl == "small_body" and (
                size_code.size_pt >= 0.92 * body_pt and (lead_pt is None or lead_pt >= 0.90 * body_lead)
            ):
                continue
        valid_levels[lvl] = (size_code, raw_pt, lead_pt)

    # Render labeled Stage-A swatch sheet & optionally query MLLM for per-level typeface-class priors
    swatch_path_str: str | None = None
    mllm_priors: dict[str, Literal["songti", "heiti", "kaiti", "fangsong"]] | None = None
    swatch_levels = ["body"] + [k for k in valid_levels if k != "folio"]
    if swatch_output_path is not None:
        meta_labels = {"body": f"{body_pt:.1f}pt / lead {spec.grid.leading_rule.leading_pt:.1f}pt"}
        for k, (sc, _rp, lp) in valid_levels.items():
            meta_labels[k] = f"{sc.size_pt:.1f}pt" + (f" / lead {lp:.1f}pt" if lp else "")
        sp = _render_hierarchy_swatch_sheet(
            {k: level_strips[k] for k in swatch_levels if k in level_strips},
            meta_labels,
            Path(swatch_output_path),
        )
        swatch_path_str = str(sp)
        if vlm_config is not None:
            mllm_priors = query_mllm_hierarchy_priors(sp, swatch_levels, vlm_config)

    levels_out: dict[str, HierarchyLevel] = {}

    # Body level is anchored directly by S3/S4
    levels_out["body"] = HierarchyLevel(
        level_id="body",
        role="body",
        size=spec.styles["body"].size,
        raw_size_pt=round(body_pt, 3),
        leading_pt=round(spec.grid.leading_rule.leading_pt, 3),
        typeface_class=body_tf_class,
        typeface_source="body_s4",
        rel_ink_fill=1.0,
        vh_stroke_ratio=round(body_vh, 3),
        oblique_edge_ratio=round(body_oblique, 3),
        font=body_font,
        alignment="justify",
        indent_em=2.0,
        sample_lines=level_line_counts.get("body", 0),
        examples=level_examples.get("body", []),
    )

    # Every other discovered level: combine MLLM/Stroke-Physics typeface prior + S4 forward glyph ranking!
    for lvl, (size_code, raw_pt, lead_pt) in valid_levels.items():
        n_lines = level_line_counts[lvl]
        exact_pitch_px = size_code.size_pt / s
        lvl_fill, lvl_vh, lvl_oblique = _measure_stroke_physics(level_ink_rois.get(lvl, []))
        rel_fill = lvl_fill / max(body_fill, 0.05)

        raw_crops = level_crops_raw.get(lvl, [])
        tf_source: Literal["mllm+s4", "physics+s4", "body_s4"] = "physics+s4"
        if lvl != "folio" and len(raw_crops) >= 2:
            # Determine candidate typeface-family filter (MLLM prior if available, else universal stroke physics)
            if mllm_priors and lvl in mllm_priors:
                tf_source = "mllm+s4"
                allowed_classes = {mllm_priors[lvl]}
            elif rel_fill >= 1.28 and lvl_vh <= 1.15 and lvl_oblique < 0.58:
                allowed_classes = {"heiti"}
            elif rel_fill <= 0.85:
                allowed_classes = {"songti", "fangsong", "kaiti"}
            elif rel_fill >= 1.15 and lvl_vh <= 1.12 and lvl_oblique < 0.58:
                allowed_classes = {"heiti", "songti"}
            elif lvl.endswith("heading"):
                # Headings in Chinese books freely span Heiti (including light/thin Heiti!), Songti, Kaiti, FangSong
                allowed_classes = {"songti", "heiti", "kaiti", "fangsong"}
            else:
                allowed_classes = {"songti", "fangsong", "kaiti"}

            filtered_cands = [c for c in all_cands if _font_typeface_class(c) in allowed_classes] or all_cands

            target_c1x = max(24, (round(1.9 * exact_pitch_px) // 2) * 2)
            norm_crops: list[tuple[str, np.ndarray]] = []
            for ch, p_arr, _ep in raw_crops:
                if p_arr.shape[0] != target_c1x:
                    cur_sz = p_arr.shape[0]
                    if cur_sz > target_c1x:
                        off = (cur_sz - target_c1x) // 2
                        p_norm = p_arr[off : off + target_c1x, off : off + target_c1x]
                    else:
                        p_norm = np.zeros((target_c1x, target_c1x), dtype=np.float32)
                        off = (target_c1x - cur_sz) // 2
                        p_norm[off : off + cur_sz, off : off + cur_sz] = p_arr
                else:
                    p_norm = p_arr
                norm_crops.append((ch, p_norm))
            lvl_font, f_score, f_margin = _retrieve_font_for_level_crops(
                norm_crops,
                pitch_px=exact_pitch_px,
                degradation=degradation,
                candidates=filtered_cands,
                fallback_font=body_font,
                oblique_edge_ratio=lvl_oblique,
                is_prose=(not lvl.endswith("heading")),
            )
        else:
            # Even with <2 glyphs, honor clear stroke physics (Heiti vs Songti)
            if lvl != "folio" and rel_fill >= 1.28 and lvl_vh <= 1.15 and lvl_oblique < 0.58:
                heiti_cands = [c for c in all_cands if _font_typeface_class(c) == "heiti"]
                lvl_font = heiti_cands[0] if heiti_cands else body_font
            else:
                lvl_font = body_font
            f_score, f_margin = 0.0, 0.0

        lvl_tf_class = _font_typeface_class(lvl_font)
        # Keep `quote` whenever EITHER its size/leading differs from body OR its typeface differs
        # (e.g., an indented same-size Kaiti/FangSong block quote inside a Songti monograph!)
        if lvl == "quote":
            body_lead = spec.grid.leading_rule.leading_pt
            same_size_and_lead = size_code.size_pt >= 0.92 * body_pt and (
                lead_pt is None or lead_pt >= 0.92 * body_lead
            )
            if same_size_and_lead and lvl_tf_class == body_tf_class:
                continue

        aligns = level_aligns.get(lvl, ["left"])
        dom_align = max(set(aligns), key=aligns.count)
        ind_em = round(float(np.median(level_indents_em[lvl])), 1) if level_indents_em.get(lvl) else 0.0
        sb = round(float(np.median(level_before_bp[lvl])), 1) if level_before_bp.get(lvl) else 10.0
        sa = round(float(np.median(level_after_bp[lvl])), 1) if level_after_bp.get(lvl) else 6.0

        levels_out[lvl] = HierarchyLevel(
            level_id=lvl,
            role=lvl,
            size=size_code,
            raw_size_pt=round(raw_pt, 3),
            leading_pt=lead_pt,
            typeface_class=lvl_tf_class,
            typeface_source=tf_source,
            rel_ink_fill=round(rel_fill, 3),
            vh_stroke_ratio=round(lvl_vh, 3),
            oblique_edge_ratio=round(lvl_oblique, 3),
            font=lvl_font,
            font_score=f_score,
            font_margin=f_margin,
            alignment=dom_align,  # type: ignore[arg-type]
            indent_em=ind_em,
            space_before_pt=sb if lvl.endswith("heading") else 0.0,
            space_after_pt=sa if lvl.endswith("heading") else 0.0,
            sample_lines=n_lines,
            sample_glyphs=len(raw_crops),
            examples=level_examples.get(lvl, []),
        )

    hier = BookHierarchy(
        source_pdf=str(src),
        pages_scanned=pages_scanned,
        swatch_sheet_path=swatch_path_str,
        margin_top_bp=round(float(np.percentile(frame_top_bps, 35)), 2) if frame_top_bps else None,
        margin_bottom_bp=round(float(np.percentile(frame_bottom_bps, 35)), 2) if frame_bottom_bps else None,
        headsep_bp=round(float(np.median(frame_headsep_bps)), 2) if frame_headsep_bps else None,
        footskip_bp=round(float(np.median(frame_footskip_bps)), 2) if frame_footskip_bps else None,
        levels=levels_out,
    )
    if output_path is not None:
        write_json(output_path, hier.model_dump())
    return hier
