"""Per-Block Visual Surgery Closed Loop (`run_typst_visual_surgery_loop`).

Unlike page-level rewrite loops that risk breaking healthy regions while fixing one bug,
this closed loop operates at the INDIVIDUAL FRAME level:
  1. Compiles `RichBookIR` via Typst in ~120ms/page -> renders 144 DPI PNGs.
  2. Crops EVERY individual `RichFrame` `(scan_crop, render_crop)` and attributes orthogonal
     residuals:
       - Subpixel `(dx, dy)` geometric shift -> direct frame anchor calibration (offline, 0 API!)
       - Block vertical span ratio -> direct multi-line leading calibration (offline, 0 API!)
       - Block ink-weight & oblique-slope mismatch -> direct `heiti` / `kaiti` style flip (offline!)
       - High-residual single block (`local_iou < 0.36`) -> crops ONLY that single block's
         `[Scan | Render]` pair for surgical MLLM (or local VL) content/style repair,
         committed atomically ONLY if that single block's local visual score improves!
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from ..config import VLMConfig
from ..spec.hierarchy import _measure_stroke_physics
from ..tex.feedback import PageVisualScore, _to_ink_01, evaluate_page_pair
from ..tex.mllm_composer import call_mllm_vision, vlm_is_configured
from ..util import write_json
from .emitter import TypstCompileResult, compile_book_typst, emit_book_typst
from .ir import GridColumnCell, InlineStyleSpan, RichBookIR, RichFrame, RichPageIR


class BlockVisualAudit(BaseModel):
    frame_id: str
    kind: str
    local_iou: float
    min_sub_iou: float = 1.0
    mass_ratio: float
    dx_bp: float
    dy_bp: float
    height_ratio: float
    scan_fill: float
    render_fill: float
    scan_oblique: float
    render_oblique: float


class TypstSurgeryResult(BaseModel):
    initial_mean_row_corr: float
    final_mean_row_corr: float
    initial_mean_ink_iou: float
    final_mean_ink_iou: float
    final_overflow_pages: int
    actions: list[str] = Field(default_factory=list)
    page_scores: list[PageVisualScore] = Field(default_factory=list)
    compile_result: TypstCompileResult
    compare_images: list[str] = Field(default_factory=list)


def _crop_frame_pair(
    scan_ink: np.ndarray,
    ren_ink: np.ndarray,
    frame: RichFrame,
    page_w_bp: float,
    page_h_bp: float,
    pad_bp: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Crop aligned `(scan_crop, ren_crop)` for one `RichFrame` in rendered pixel coordinates."""
    rh, rw = ren_ink.shape[:2]
    sx = rw / max(page_w_bp, 1.0)
    sy = rh / max(page_h_bp, 1.0)
    x0 = max(0, math.floor((frame.x_bp - pad_bp) * sx))
    y0 = max(0, math.floor((frame.y_bp - pad_bp) * sy))
    x1 = min(rw, math.ceil((frame.x_bp + frame.width_bp + pad_bp) * sx))
    y1 = min(rh, math.ceil((frame.y_bp + frame.height_bp + pad_bp) * sy))
    if x1 <= x0 + 6 or y1 <= y0 + 6:
        z = np.zeros((8, 8), dtype=np.float32)
        return z, z, sx, sy
    return scan_ink[y0:y1, x0:x1], ren_ink[y0:y1, x0:x1], sx, sy


def _audit_single_frame(
    scan_ink: np.ndarray,
    ren_ink: np.ndarray,
    frame: RichFrame,
    page: RichPageIR,
) -> BlockVisualAudit:
    sc, rc, sx, sy = _crop_frame_pair(scan_ink, ren_ink, frame, page.width_bp, page.height_bp, pad_bp=5.0)
    ch, cw = sc.shape[:2]

    # Local subpixel shift via phase correlation (bounded to +-6bp)
    if ch >= 12 and cw >= 12 and float(sc.max()) > 0.2 and float(rc.max()) > 0.2:
        (dx_px, dy_px), _resp = cv2.phaseCorrelate(rc.astype(np.float32), sc.astype(np.float32))
        dx_bp = float(np.clip(dx_px / max(sx, 1e-4), -6.0, 6.0))
        dy_bp = float(np.clip(dy_px / max(sy, 1e-4), -6.0, 6.0))
    else:
        dx_bp, dy_bp = 0.0, 0.0

    # Dilated tolerance IoU (3x3 kernel) + worst horizontal third sub-IoU (catches localized typos!)
    kern = np.ones((3, 3), dtype=np.uint8)
    sb = (sc >= 0.30).astype(np.uint8)
    rb = (rc >= 0.30).astype(np.uint8)
    sd = cv2.dilate(sb, kern)
    rd = cv2.dilate(rb, kern)
    inter = int(np.sum((sb & rd) > 0) + np.sum((rb & sd) > 0))
    denom = int(np.sum(sb > 0) + np.sum(rb > 0))
    local_iou = float(inter / max(denom, 1))

    min_sub_iou = local_iou
    # Compute worst horizontal third IoU strictly over the INK-ACTIVE horizontal span
    # (never diluted by trailing empty right-margin whitespace on short lines!)
    col_active = np.where(((sb > 0) | (rb > 0)).any(axis=0))[0]
    if len(col_active) >= 45:
        ax0, ax1 = int(col_active[0]), int(col_active[-1]) + 1
        aw = ax1 - ax0
        sub_ious: list[float] = []
        for s_k in range(3):
            sx0 = ax0 + (aw * s_k) // 3
            sx1 = ax0 + (aw * (s_k + 1)) // 3
            s_den = int(np.sum(sb[:, sx0:sx1] > 0) + np.sum(rb[:, sx0:sx1] > 0))
            if s_den >= 20:
                s_int = int(
                    np.sum((sb[:, sx0:sx1] & rd[:, sx0:sx1]) > 0)
                    + np.sum((rb[:, sx0:sx1] & sd[:, sx0:sx1]) > 0)
                )
                sub_ious.append(float(s_int / max(s_den, 1)))
        if sub_ious:
            min_sub_iou = min(sub_ious)

    s_mass = float(sc.mean())
    r_mass = float(rc.mean())
    mass_ratio = float(r_mass / max(s_mass, 1e-4))

    # Height span ratio inside crop
    s_ys = np.where(sc.mean(axis=1) > 0.01)[0]
    r_ys = np.where(rc.mean(axis=1) > 0.01)[0]
    s_h = float(s_ys[-1] - s_ys[0]) if len(s_ys) >= 2 else float(ch)
    r_h = float(r_ys[-1] - r_ys[0]) if len(r_ys) >= 2 else float(ch)
    h_ratio = float(r_h / max(s_h, 1.0))

    # Ink-fill & oblique edge physics on non-empty ink bounding box
    s_fill, _s_vh, s_ob = _measure_stroke_physics([sc]) if s_mass > 0.01 else (0.0, 1.2, 0.5)
    r_fill, _r_vh, r_ob = _measure_stroke_physics([rc]) if r_mass > 0.01 else (0.0, 1.2, 0.5)

    return BlockVisualAudit(
        frame_id=frame.frame_id,
        kind=frame.kind,
        local_iou=round(local_iou, 4),
        min_sub_iou=round(min_sub_iou, 4),
        mass_ratio=round(mass_ratio, 4),
        dx_bp=round(dx_bp, 2),
        dy_bp=round(dy_bp, 2),
        height_ratio=round(h_ratio, 4),
        scan_fill=round(s_fill, 4),
        render_fill=round(r_fill, 4),
        scan_oblique=round(s_ob, 4),
        render_oblique=round(r_ob, 4),
    )


def _crop_zone_iou(
    scan_ink: np.ndarray,
    ren_ink: np.ndarray,
    x0_bp: float,
    y0_bp: float,
    x1_bp: float,
    y1_bp: float,
    page: RichPageIR,
) -> float:
    rh, rw = ren_ink.shape[:2]
    sx = rw / max(page.width_bp, 1.0)
    sy = rh / max(page.height_bp, 1.0)
    x0 = max(0, math.floor((x0_bp - 4.0) * sx))
    y0 = max(0, math.floor((y0_bp - 4.0) * sy))
    x1 = min(rw, math.ceil((x1_bp + 4.0) * sx))
    y1 = min(rh, math.ceil((y1_bp + 4.0) * sy))
    if x1 <= x0 + 8 or y1 <= y0 + 8:
        return 0.0
    sc, rc = scan_ink[y0:y1, x0:x1], ren_ink[y0:y1, x0:x1]
    kern = np.ones((3, 3), dtype=np.uint8)
    sb = (sc >= 0.30).astype(np.uint8)
    rb = (rc >= 0.30).astype(np.uint8)
    sd = cv2.dilate(sb, kern)
    rd = cv2.dilate(rb, kern)
    inter = int(np.sum((sb & rd) > 0) + np.sum((rb & sd) > 0))
    denom = int(np.sum(sb > 0) + np.sum(rb > 0))
    return float(inter / max(denom, 1))


def _query_mllm_zone_surgery(
    scan_bgr: np.ndarray,
    ren_bgr: np.ndarray,
    zone_frames: list[RichFrame],
    vlm_config: VLMConfig,
) -> list[dict[str, Any]] | None:
    """Ask external MLLM to cleanly reconstruct a multi-frame defective zone (e.g. broken piecewise cases or 2-col exercises)."""
    if not vlm_is_configured(vlm_config):
        return None
    h_s, w_s = scan_bgr.shape[:2]
    h_r, w_r = ren_bgr.shape[:2]
    tw = max(w_s, w_r, 420)
    sc_rs = cv2.resize(scan_bgr, (tw, max(36, round(h_s * tw / max(w_s, 1)))), interpolation=cv2.INTER_CUBIC)
    rn_rs = cv2.resize(ren_bgr, (tw, max(36, round(h_r * tw / max(w_r, 1)))), interpolation=cv2.INTER_CUBIC)
    bar = np.full((18, tw, 3), 230, dtype=np.uint8)
    cv2.putText(
        bar,
        "TOP: ORIGINAL SCAN ZONE (GROUND TRUTH)  |  BOTTOM: BROKEN RENDER ZONE",
        (8, 13),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )
    pair_img = np.vstack([sc_rs, bar, rn_rs])

    cur_summary = [
        {"kind": f.kind, "text": f.text[:120], "cells": [c.text[:60] for c in f.grid_cells]}
        for f in zone_frames
    ]
    prompt = (
        "You are repairing a broken multi-line zone of a scanned Chinese book.\n"
        "TOP = Original Scanned Book Crop (GROUND TRUTH). BOTTOM = Current broken/overlapping render.\n"
        f"Broken current frames: {json.dumps(cur_summary, ensure_ascii=False)}\n\n"
        "Reconstruct the TOP zone cleanly as a minimal ordered list of non-overlapping frames from top to bottom:\n"
        "- Use kind=\"display_math\" for standalone centered equations or piecewise formulas (raw LaTeX, e.g. `f(x) = \\begin{cases} ... \\end{cases}`).\n"
        "- Use kind=\"grid_row\" for a horizontal row with 2+ side-by-side items (e.g. `[\"解\", \"$$f(x)=\\begin{cases}...\\end{cases}$$\"]` or `[\"(1) ...\", \"(2) ...\"]`), specifying each cell's relative horizontal start `x_frac` in [0.0, 0.9].\n"
        "- Use kind=\"prose\" for a normal text line (with inline `$...$` math, `\\uwave{...}`, optional `inline_heiti_prefix`).\n"
        "- Specify each frame's `y_frac` (vertical start fraction in [0.0, 0.92] of the zone height) and `h_frac` (vertical height fraction in [0.1, 0.9]).\n"
        "Return ONLY valid JSON:\n"
        '{\n'
        '  "frames": [\n'
        '    {"kind": "display_math" | "prose" | "grid_row", "y_frac": 0.0, "h_frac": 0.45, '
        '"text": "...", "cells": [{"x_frac": 0.0, "text": "..."}], "font_class": "songti"|"heiti"|"kaiti", "inline_heiti_prefix": ""}\n'
        "  ]\n"
        "}"
    )
    raw = call_mllm_vision(prompt, [pair_img], vlm_config, max_tokens=1536, temperature=0.0)
    if not raw:
        return None
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL).strip()
    try:
        parsed = json.loads(raw)
        frs = parsed.get("frames") if isinstance(parsed, dict) else None
        return frs if isinstance(frs, list) and frs else None
    except ValueError:
        return None


def _query_mllm_single_block_surgery(
    scan_bgr: np.ndarray,
    ren_bgr: np.ndarray,
    frame: RichFrame,
    vlm_config: VLMConfig,
) -> dict[str, Any] | None:
    """Ask external MLLM to perform razor-focused visual surgery on ONE single defective block."""
    if not vlm_is_configured(vlm_config):
        return None
    # Stack [Original Scan Crop (TOP)] / [Current Render Crop (BOTTOM)] so wide horizontal lines stay high-res!
    h_s, w_s = scan_bgr.shape[:2]
    h_r, w_r = ren_bgr.shape[:2]
    tw = max(w_s, w_r, 320)
    sc_rs = cv2.resize(scan_bgr, (tw, max(24, round(h_s * tw / max(w_s, 1)))), interpolation=cv2.INTER_CUBIC)
    rn_rs = cv2.resize(ren_bgr, (tw, max(24, round(h_r * tw / max(w_r, 1)))), interpolation=cv2.INTER_CUBIC)
    bar = np.full((18, tw, 3), 230, dtype=np.uint8)
    cv2.putText(bar, "TOP: ORIGINAL SCAN  |  BOTTOM: CURRENT RENDER", (8, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
    pair_img = np.vstack([sc_rs, bar, rn_rs])

    current_payload = (
        f"Current grid cells: {[c.text for c in frame.grid_cells]!r}"
        if frame.kind == "grid_row"
        else f"Current text: {frame.text!r}"
    )
    json_schema = (
        '{\n  "cells": ["corrected cell 0", "corrected cell 1", ...],\n  "font_class": "songti" | "heiti" | "kaiti" | "fangsong"\n}'
        if frame.kind == "grid_row"
        else (
            '{\n'
            '  "text": "corrected text (keep LaTeX $...$ for math and \\uwave{...} for wavy underlines)",\n'
            '  "font_class": "songti" | "heiti" | "kaiti" | "fangsong",\n'
            '  "inline_heiti_prefix": "" or exact leading prefix string in bold/Heiti\n'
            "}"
        )
    )
    prompt = (
        "You are performing precision single-block visual proofreading on a scanned Chinese book.\n"
        "The image shows ONE block: TOP = Original Scanned Book Crop (GROUND TRUTH), BOTTOM = Current Render.\n"
        f"Current block kind={frame.kind}, font_class={frame.font_class}, size_pt={frame.size_pt}.\n"
        f"{current_payload}\n\n"
        "Compare TOP vs BOTTOM carefully and fix EVERY visual or text discrepancy:\n"
        "1. Missing/wrong math formulas (e.g. missing `\\int`, wrong symbols/subscripts, piecewise `\\begin{cases}...\\end{cases}` -> wrap inline math in `$...$`, display math in raw LaTeX).\n"
        "2. OCR character typos (e.g. `投`->`设`, `抗`->`扛`, `I`->`1`, missing `*` superscript on `*18.`).\n"
        "3. Whole-block Chinese typeface family: `\"heiti\"` if TOP is bold/Heiti (e.g. bold theorem statements or headings), "
        "`\"kaiti\"` if TOP is calligraphic Kaiti (e.g. analysis remarks/quotes), `\"songti\"` for normal Songti.\n"
        "4. Inline bold/Heiti prefix at the start of the block (e.g. `\"例1\"`, `\"例3\"`, `\"解\"`, `\"证\"`, `\"柯西中值定理\"`) if TOP starts with bold/Heiti followed by normal Songti.\n"
        "5. Wavy underline: wrap any phrase with a wavy underline beneath it in TOP as `\\uwave{...}`.\n"
        f"Return ONLY valid JSON:\n{json_schema}"
    )
    raw = call_mllm_vision(prompt, [pair_img], vlm_config, max_tokens=1024, temperature=0.0)
    if not raw:
        return None
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL).strip()
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        return None


def _save_typst_compare_images(
    book_ir: RichBookIR,
    scan_grays: dict[int, np.ndarray],
    compile_res: TypstCompileResult,
    output_dir: Path,
) -> list[str]:
    paths: list[str] = []
    for idx, pg in enumerate(book_ir.pages):
        if idx >= len(compile_res.page_images) or pg.page_number not in scan_grays:
            continue
        ren_bgr = cv2.imread(compile_res.page_images[idx])
        if ren_bgr is None:
            continue
        sc_bgr = cv2.cvtColor(scan_grays[pg.page_number], cv2.COLOR_GRAY2BGR)
        h_t = ren_bgr.shape[0]
        w_s = round(sc_bgr.shape[1] * h_t / max(sc_bgr.shape[0], 1))
        sc_rs = cv2.resize(sc_bgr, (w_s, h_t), interpolation=cv2.INTER_AREA)
        sep = np.full((h_t, 12, 3), 225, dtype=np.uint8)
        comp = np.hstack([sc_rs, sep, ren_bgr])
        out_p = output_dir / f"compare-p{pg.page_number:04d}.png"
        cv2.imwrite(str(out_p), comp)
        paths.append(str(out_p))
    return paths


def run_typst_visual_surgery_loop(
    book_ir: RichBookIR,
    scan_grays: dict[int, np.ndarray],
    output_dir: str | Path,
    *,
    vlm_config: VLMConfig | None = None,
    max_surgical_blocks_per_page: int = 6,
    ppi: float = 144.0,
) -> TypstSurgeryResult:
    """Execute the fast Frame-Anchored Typst Per-Block Visual Surgery Closed Loop."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    asset_dir = out / "assets"

    cur_ir = book_ir.model_copy(deep=True)
    actions: list[str] = []

    def _compile_and_score(ir: RichBookIR) -> tuple[TypstCompileResult, list[PageVisualScore], dict[int, np.ndarray], dict[int, np.ndarray]]:
        typ_src = emit_book_typst(ir, asset_staging_dir=asset_dir)
        res = compile_book_typst(typ_src, ir.palette, out, ppi=ppi)
        p_scores: list[PageVisualScore] = []
        s_inks: dict[int, np.ndarray] = {}
        r_inks: dict[int, np.ndarray] = {}
        for i, pg in enumerate(ir.pages):
            if i >= len(res.page_images) or pg.page_number not in scan_grays:
                continue
            ren_g = cv2.imread(res.page_images[i], cv2.IMREAD_GRAYSCALE)
            if ren_g is None:
                continue
            ps, _hm = evaluate_page_pair(scan_grays[pg.page_number], ren_g, pg.page_number)
            p_scores.append(ps)
            rh, rw = ren_g.shape[:2]
            sc_rs = cv2.resize(scan_grays[pg.page_number], (rw, rh), interpolation=cv2.INTER_AREA)
            s_inks[pg.page_number] = _to_ink_01(sc_rs)
            r_inks[pg.page_number] = _to_ink_01(ren_g)
        return res, p_scores, s_inks, r_inks

    # Pass 0: Baseline compile (~120ms/page!)
    best_res, init_scores, s_inks, r_inks = _compile_and_score(cur_ir)
    init_row = float(np.mean([p.row_profile_corr for p in init_scores])) if init_scores else 0.0
    init_iou = float(np.mean([p.ink_iou for p in init_scores])) if init_scores else 0.0

    # Pass 1: Deterministic Offline Per-Block Geometric, Tracking, Leading & Style Calibration (0 API!)
    # Decoupled 2-round control: Round 1 locks line-count (`tracking_em`) + coarse `(dx,dy)` + style;
    # Round 2 fine-tunes `leading_pt` + subpixel `(dx,dy)` without double-compensating tracking & leading!
    for _off_round in range(2):
        cand_ir = cur_ir.model_copy(deep=True)
        n_geo_adj = 0
        n_style_flips = 0
        for pg in cand_ir.pages:
            if pg.page_number not in s_inks:
                continue
            s_ink = s_inks[pg.page_number]
            r_ink = r_inks[pg.page_number]
            for fr in pg.frames:
                if fr.kind in {"rule", "figure"}:
                    continue
                aud = _audit_single_frame(s_ink, r_ink, fr, pg)
                # 1a. Micro-nudge vertical/horizontal anchor when local phase correlation is clear
                if abs(aud.dy_bp) >= 0.7 and abs(aud.dy_bp) <= 5.5 and aud.local_iou >= 0.12:
                    fr.y_bp = round(max(4.0, fr.y_bp + 0.75 * aud.dy_bp), 2)
                    n_geo_adj += 1
                if fr.kind in {"header", "folio", "grid_row"} and abs(aud.dx_bp) >= 1.0 and abs(aud.dx_bp) <= 5.5:
                    fr.x_bp = round(max(4.0, fr.x_bp + 0.70 * aud.dx_bp), 2)
                    n_geo_adj += 1
                # 1b. Round 1 ONLY: Multi-line prose tracking calibration (locks exact line count!)
                if _off_round == 0 and fr.kind == "prose" and fr.line_count >= 3:
                    if aud.height_ratio < 0.91:
                        fr.tracking_em = round(float(np.clip(fr.tracking_em + 0.022, -0.015, 0.085)), 4)
                        n_geo_adj += 1
                    elif aud.height_ratio > 1.07:
                        fr.tracking_em = round(float(np.clip(fr.tracking_em - 0.018, -0.015, 0.085)), 4)
                        n_geo_adj += 1
                # 1c. Round 2 ONLY (or 2-line prose): leading calibration after line-count is locked!
                if (
                    (_off_round == 1 or fr.line_count == 2)
                    and fr.kind == "prose"
                    and fr.line_count >= 2
                    and 0.82 <= aud.height_ratio <= 1.22
                    and abs(aud.height_ratio - 1.0) >= 0.035
                ):
                    new_ld = fr.leading_pt / aud.height_ratio
                    fr.leading_pt = round(float(np.clip(new_ld, fr.size_pt * 1.14, fr.size_pt * 1.90)), 2)
                    n_geo_adj += 1
                # 1d. Per-block ink-weight style correction (catches missed Heiti; never flips math prose to Kaiti!)
                if _off_round == 0 and fr.kind == "prose" and fr.font_class == "songti" and aud.render_fill > 0.05:
                    if aud.scan_fill >= 1.28 * aud.render_fill and aud.scan_oblique < 0.59:
                        fr.font_class = "heiti"
                        n_style_flips += 1
                    elif (
                        "$" not in fr.text
                        and len(fr.text) >= 12
                        and aud.scan_oblique >= max(0.66, aud.render_oblique + 0.11)
                        and aud.scan_fill < 1.15 * aud.render_fill
                    ):
                        fr.font_class = "kaiti"
                        n_style_flips += 1

        if n_geo_adj or n_style_flips:
            c_res, c_scores, c_s_inks, c_r_inks = _compile_and_score(cand_ir)
            # Per-page atomic accept/revert so 1 noisy page never blocks another page's clean gain!
            old_map = {ps.page_number: ps for ps in init_scores}
            new_map = {ps.page_number: ps for ps in c_scores}
            kept_any = False
            reverted_any = False
            for idx_p, pg in enumerate(cand_ir.pages):
                o_ps = old_map.get(pg.page_number)
                n_ps = new_map.get(pg.page_number)
                if o_ps is not None and n_ps is not None:
                    o_j = 0.5 * o_ps.row_profile_corr + 0.5 * o_ps.ink_iou
                    n_j = 0.5 * n_ps.row_profile_corr + 0.5 * n_ps.ink_iou
                    if n_j >= o_j - 0.003:
                        cur_ir.pages[idx_p] = pg
                        kept_any = True
                    else:
                        reverted_any = True
                else:
                    cur_ir.pages[idx_p] = pg
                    kept_any = True
            if kept_any:
                if reverted_any:
                    best_res, init_scores, s_inks, r_inks = _compile_and_score(cur_ir)
                else:
                    best_res, init_scores, s_inks, r_inks = c_res, c_scores, c_s_inks, c_r_inks
                actions.append(f"offline_block_calibration_r{_off_round + 1}(geo={n_geo_adj},style_flips={n_style_flips})")
            else:
                break
        else:
            break

    # Pass 2: Zone-Level & Single-Block Visual Surgery via MLLM (strict atomic local-IoU gate!)
    _re_ocr_artifact = re.compile(
        r"\b(?:uparrow|downarrow|end\s+matrix|begin\{aligned\})\b|^\d+。|[A-Za-z]\"+\([A-Za-z0-9]+\)"
    )
    if vlm_is_configured(vlm_config):
        assert vlm_config is not None
        for p_idx, pg in enumerate(cur_ir.pages):
            if pg.page_number not in s_inks or p_idx >= len(best_res.page_images):
                continue
            s_ink = s_inks[pg.page_number]
            r_ink = r_inks[pg.page_number]
            ren_bgr_full = cv2.imread(best_res.page_images[p_idx])
            if ren_bgr_full is None:
                continue
            rh, rw = ren_bgr_full.shape[:2]
            sc_bgr_full = cv2.resize(
                cv2.cvtColor(scan_grays[pg.page_number], cv2.COLOR_GRAY2BGR),
                (rw, rh),
                interpolation=cv2.INTER_AREA,
            )

            # Pass 2A: Cluster contiguous severe-defect frames (local_iou < 0.39) into Zone-Level Surgery!
            severe_idxs: list[tuple[int, BlockVisualAudit]] = []
            for f_i, fr in enumerate(pg.frames):
                if fr.kind not in {"prose", "display_math", "grid_row"}:
                    continue
                aud = _audit_single_frame(s_ink, r_ink, fr, pg)
                if aud.local_iou < 0.39:
                    severe_idxs.append((f_i, aud))
            severe_idxs.sort(key=lambda t: pg.frames[t[0]].y_bp)
            zones: list[list[int]] = []
            for f_i, _aud in severe_idxs:
                fr = pg.frames[f_i]
                if not zones:
                    zones.append([f_i])
                else:
                    prev_fr = pg.frames[zones[-1][-1]]
                    if fr.y_bp <= (prev_fr.y_bp + prev_fr.height_bp + 18.0):
                        zones[-1].append(f_i)
                    else:
                        zones.append([f_i])

            repaired_zone_frames: set[str] = set()
            for z_idxs in zones:
                if len(z_idxs) < 2:
                    continue
                z_frs = [pg.frames[i] for i in z_idxs]
                zx0 = min(f.x_bp for f in z_frs)
                zy0 = min(f.y_bp for f in z_frs)
                zx1 = max(f.x_bp + f.width_bp for f in z_frs)
                zy1 = max(f.y_bp + f.height_bp for f in z_frs)
                z_h = max(18.0, zy1 - zy0)
                before_z_iou = _crop_zone_iou(s_ink, r_ink, zx0, zy0, zx1, zy1, pg)

                sx = rw / max(pg.width_bp, 1.0)
                sy = rh / max(pg.height_bp, 1.0)
                x0 = max(0, math.floor((zx0 - 6.0) * sx))
                y0 = max(0, math.floor((zy0 - 6.0) * sy))
                x1 = min(rw, math.ceil((zx1 + 6.0) * sx))
                y1 = min(rh, math.ceil((zy1 + 6.0) * sy))
                if x1 <= x0 + 24 or y1 <= y0 + 16:
                    continue
                z_patch = _query_mllm_zone_surgery(
                    sc_bgr_full[y0:y1, x0:x1], ren_bgr_full[y0:y1, x0:x1], z_frs, vlm_config
                )
                if not z_patch:
                    continue

                base_sz = float(np.median([f.size_pt for f in z_frs]))
                base_ld = float(np.median([f.leading_pt for f in z_frs]))
                new_z_frames: list[RichFrame] = []
                for k_n, item in enumerate(z_patch):
                    if not isinstance(item, dict):
                        continue
                    kind_n = str(item.get("kind", "prose"))
                    if kind_n not in {"prose", "display_math", "grid_row"}:
                        continue
                    yf = float(np.clip(float(item.get("y_frac", k_n / max(len(z_patch), 1))), 0.0, 0.92))
                    hf = float(np.clip(float(item.get("h_frac", 1.0 / max(len(z_patch), 1))), 0.12, 0.95))
                    fc_n = str(item.get("font_class", "songti"))
                    if fc_n not in {"songti", "heiti", "kaiti", "fangsong"}:
                        fc_n = "songti"
                    fy_n = round(zy0 + yf * z_h, 2)
                    fh_n = round(max(base_sz * 1.3, hf * z_h), 2)
                    fid_n = f"{z_frs[0].frame_id}-z{k_n}"
                    if kind_n == "grid_row":
                        raw_cells = item.get("cells") or []
                        g_cells: list[GridColumnCell] = []
                        for ci_n, cd in enumerate(raw_cells):
                            if not isinstance(cd, dict):
                                continue
                            ct = str(cd.get("text", "")).strip()
                            if not ct:
                                continue
                            xf = float(np.clip(float(cd.get("x_frac", ci_n / max(len(raw_cells), 1))), 0.0, 0.88))
                            nxt_xf = (
                                float(np.clip(float(raw_cells[ci_n + 1].get("x_frac", 1.0)), xf + 0.08, 1.0))
                                if ci_n + 1 < len(raw_cells) and isinstance(raw_cells[ci_n + 1], dict)
                                else 1.0
                            )
                            cx_n = round(zx0 + xf * (zx1 - zx0), 2)
                            cw_n = round(max(24.0, (nxt_xf - xf) * (zx1 - zx0) - 4.0), 2)
                            g_cells.append(GridColumnCell(x_bp=cx_n, width_bp=cw_n, text=ct))
                        if g_cells:
                            new_z_frames.append(
                                RichFrame(
                                    frame_id=fid_n,
                                    kind="grid_row",
                                    x_bp=round(zx0, 2),
                                    y_bp=fy_n,
                                    width_bp=round(zx1 - zx0, 2),
                                    height_bp=fh_n,
                                    font_class=fc_n,  # type: ignore[arg-type]
                                    size_pt=base_sz,
                                    leading_pt=base_ld,
                                    grid_cells=g_cells,
                                )
                            )
                    else:
                        txt_n = str(item.get("text", "")).strip()
                        if not txt_n:
                            continue
                        if kind_n == "display_math":
                            txt_n = re.sub(r"^\$\$|\$\$$", "", txt_n).strip()
                        pref_n = str(item.get("inline_heiti_prefix", "")).strip()
                        inl_n = (
                            [InlineStyleSpan(start=0, end=len(pref_n), font_class="heiti")]
                            if (pref_n and kind_n == "prose" and txt_n.startswith(pref_n))
                            else []
                        )
                        new_z_frames.append(
                            RichFrame(
                                frame_id=fid_n,
                                kind=kind_n,  # type: ignore[arg-type]
                                x_bp=round(zx0, 2),
                                y_bp=fy_n,
                                width_bp=round(zx1 - zx0, 2),
                                height_bp=fh_n,
                                font_class=fc_n,  # type: ignore[arg-type]
                                size_pt=base_sz,
                                leading_pt=base_ld,
                                align="center" if kind_n == "display_math" else "left",
                                text=txt_n,
                                inline_styles=inl_n,
                            )
                        )
                if not new_z_frames:
                    continue

                # Tentatively swap zone frames & verify compile + zone IoU strictly improves!
                old_frames_backup = list(pg.frames)
                z_id_set = {f.frame_id for f in z_frs}
                insert_pos = min(z_idxs)
                pg.frames = (
                    [f for f in old_frames_backup[:insert_pos] if f.frame_id not in z_id_set]
                    + new_z_frames
                    + [f for f in old_frames_backup[insert_pos:] if f.frame_id not in z_id_set]
                )
                try:
                    t_res, t_scores, t_s_inks, t_r_inks = _compile_and_score(cur_ir)
                except Exception:  # noqa: BLE001
                    pg.frames = old_frames_backup
                    continue
                after_z_iou = _crop_zone_iou(
                    t_s_inks[pg.page_number], t_r_inks[pg.page_number], zx0, zy0, zx1, zy1, pg
                )
                if after_z_iou >= before_z_iou + 0.025:
                    best_res, init_scores, s_inks, r_inks = t_res, t_scores, t_s_inks, t_r_inks
                    s_ink, r_ink = s_inks[pg.page_number], r_inks[pg.page_number]
                    ren_bgr_full = cv2.imread(best_res.page_images[p_idx])
                    repaired_zone_frames.update(f.frame_id for f in new_z_frames)
                    actions.append(
                        f"zone_surgery_accept:{z_frs[0].frame_id}({len(z_frs)}->{len(new_z_frames)},iou {before_z_iou:.3f}->{after_z_iou:.3f})"
                    )
                else:
                    pg.frames = old_frames_backup

            # Pass 2B: Audit individual prose, display_math, grid_row, and footnote frames
            flagged: list[tuple[float, int, BlockVisualAudit]] = []
            for f_i, fr in enumerate(pg.frames):
                if fr.frame_id in repaired_zone_frames:
                    continue
                if fr.kind not in {"prose", "display_math", "grid_row", "footnote"}:
                    continue
                if fr.kind != "grid_row" and len(fr.text.strip()) < 2:
                    continue
                if fr.kind == "grid_row" and not fr.grid_cells:
                    continue
                aud = _audit_single_frame(s_ink, r_ink, fr, pg)
                # For narrow standalone display_math frames (no sibling frame on same y band), also check
                # full-row IoU across [margin_l .. margin_r] to catch truncated left/right text (e.g. `(2) ∫v du 要比`)!
                has_sibling_on_row = any(
                    of.frame_id != fr.frame_id
                    and min(fr.y_bp + fr.height_bp, of.y_bp + of.height_bp) - max(fr.y_bp, of.y_bp) > 3.0
                    for of in pg.frames
                    if of.kind not in {"rule"}
                )
                full_row_trunc = False
                if (
                    fr.kind == "display_math"
                    and not has_sibling_on_row
                    and fr.width_bp < 0.75 * (pg.margin_right_bp - pg.margin_left_bp)
                ):
                    row_iou = _crop_zone_iou(
                        s_ink, r_ink, pg.margin_left_bp, fr.y_bp, pg.margin_right_bp, fr.y_bp + fr.height_bp, pg
                    )
                    if row_iou < aud.local_iou - 0.12:
                        full_row_trunc = True
                mass_err = abs(aud.mass_ratio - 1.0)
                full_t = " ".join(c.text for c in fr.grid_cells) if fr.kind == "grid_row" else fr.text
                has_artifact = bool(_re_ocr_artifact.search(full_t))
                sub_defect = aud.min_sub_iou < 0.30 and aud.local_iou < 0.68
                if aud.local_iou < 0.44 or mass_err > 0.28 or sub_defect or has_artifact or full_row_trunc:
                    prio = (
                        aud.local_iou
                        - 0.3 * mass_err
                        - (0.30 if has_artifact else 0.0)
                        - (0.25 if full_row_trunc else 0.0)
                        - (0.14 if sub_defect else 0.0)
                    )
                    flagged.append((prio, f_i, aud))

            flagged.sort(key=lambda t: t[0])
            for _prio, f_i, before_aud in flagged[:max_surgical_blocks_per_page]:
                fr = pg.frames[f_i]
                sx = rw / max(pg.width_bp, 1.0)
                sy = rh / max(pg.height_bp, 1.0)
                pad_bp = 6.0
                has_sib = any(
                    of.frame_id != fr.frame_id
                    and min(fr.y_bp + fr.height_bp, of.y_bp + of.height_bp) - max(fr.y_bp, of.y_bp) > 3.0
                    for of in pg.frames
                    if of.kind not in {"rule"}
                )
                use_full_row = (
                    fr.kind == "display_math"
                    and not has_sib
                    and fr.width_bp < 0.75 * (pg.margin_right_bp - pg.margin_left_bp)
                )
                crop_x0_bp = pg.margin_left_bp if use_full_row else fr.x_bp
                crop_x1_bp = pg.margin_right_bp if use_full_row else (fr.x_bp + fr.width_bp)
                x0 = max(0, math.floor((crop_x0_bp - pad_bp) * sx))
                y0 = max(0, math.floor((fr.y_bp - pad_bp) * sy))
                x1 = min(rw, math.ceil((crop_x1_bp + pad_bp) * sx))
                y1 = min(rh, math.ceil((fr.y_bp + fr.height_bp + pad_bp) * sy))
                if x1 <= x0 + 16 or y1 <= y0 + 10:
                    continue
                patch = _query_mllm_single_block_surgery(
                    sc_bgr_full[y0:y1, x0:x1], ren_bgr_full[y0:y1, x0:x1], fr, vlm_config
                )
                if not patch:
                    continue

                # Tentatively apply patch to ONLY this single frame and verify compile + local IoU!
                backup = fr.model_copy(deep=True)
                changed = False
                if fr.kind == "grid_row" and isinstance(patch.get("cells"), list):
                    p_cells = [str(x).strip() for x in patch["cells"]]
                    if len(p_cells) == len(fr.grid_cells):
                        for ci, c_txt in enumerate(p_cells):
                            if c_txt and c_txt != fr.grid_cells[ci].text:
                                fr.grid_cells[ci].text = c_txt
                                changed = True
                else:
                    new_txt = str(patch.get("text", "")).strip()
                    if new_txt and new_txt != fr.text:
                        # If a truncated display_math crop actually contains mixed prose + inline math
                        # (e.g. `(2) $\int v du$ 要比 $\int u dv$ 容易积出.`), promote cleanly to full-row prose!
                        if use_full_row and sum(1 for c in new_txt if 0x4E00 <= ord(c) <= 0x9FFF) >= 2:
                            fr.kind = "prose"
                            fr.x_bp = round(pg.margin_left_bp, 2)
                            fr.width_bp = round(pg.margin_right_bp - pg.margin_left_bp, 2)
                            fr.align = "left"
                            fr.first_line_indent_bp = round(2.0 * fr.size_pt, 2)
                            fr.text = new_txt
                        else:
                            if fr.kind == "display_math":
                                new_txt = new_txt.strip("$").strip()
                            fr.text = new_txt
                        changed = True
                fc = patch.get("font_class")
                if fc in {"songti", "heiti", "kaiti", "fangsong"} and fc != fr.font_class:
                    fr.font_class = fc  # type: ignore[assignment]
                    changed = True
                pref = str(patch.get("inline_heiti_prefix", "")).strip()
                if pref and fr.kind == "prose" and fr.text.startswith(pref):
                    new_inl = [InlineStyleSpan(start=0, end=len(pref), font_class="heiti")]
                    if new_inl != fr.inline_styles:
                        fr.inline_styles = new_inl
                        changed = True
                if not changed:
                    continue

                try:
                    t_res, t_scores, t_s_inks, t_r_inks = _compile_and_score(cur_ir)
                except Exception:  # noqa: BLE001 — catch TypstError & RuntimeError cleanly on tentative surgical trial
                    pg.frames[f_i] = backup
                    continue

                after_aud = _audit_single_frame(
                    t_s_inks[pg.page_number], t_r_inks[pg.page_number], fr, pg
                )
                # Accept ONLY if local IoU, worst sub-slice IoU, full-row IoU (if expanded), or mass balance strictly improved!
                if use_full_row:
                    b_row = _crop_zone_iou(
                        s_ink, r_ink, pg.margin_left_bp, backup.y_bp, pg.margin_right_bp, backup.y_bp + backup.height_bp, pg
                    )
                    a_row = _crop_zone_iou(
                        t_s_inks[pg.page_number],
                        t_r_inks[pg.page_number],
                        pg.margin_left_bp,
                        fr.y_bp,
                        pg.margin_right_bp,
                        fr.y_bp + fr.height_bp,
                        pg,
                    )
                    improved_iou = a_row >= b_row + 0.015
                else:
                    improved_iou = after_aud.local_iou >= before_aud.local_iou + 0.012
                improved_sub = (
                    after_aud.min_sub_iou >= before_aud.min_sub_iou + 0.06
                    and after_aud.local_iou >= before_aud.local_iou - 0.015
                )
                improved_mass = (
                    abs(after_aud.mass_ratio - 1.0) <= abs(before_aud.mass_ratio - 1.0) - 0.08
                    and after_aud.local_iou >= before_aud.local_iou - 0.02
                )
                old_full_t = " ".join(c.text for c in backup.grid_cells) if backup.kind == "grid_row" else backup.text
                new_full_t = " ".join(c.text for c in fr.grid_cells) if fr.kind == "grid_row" else fr.text
                fixed_artifact = (
                    bool(_re_ocr_artifact.search(old_full_t))
                    and not bool(_re_ocr_artifact.search(new_full_t))
                    and after_aud.local_iou >= before_aud.local_iou - 0.02
                )
                if improved_iou or improved_sub or improved_mass or fixed_artifact:
                    best_res, init_scores, s_inks, r_inks = t_res, t_scores, t_s_inks, t_r_inks
                    s_ink, r_ink = s_inks[pg.page_number], r_inks[pg.page_number]
                    ren_bgr_full = cv2.imread(best_res.page_images[p_idx])
                    actions.append(
                        f"surgery_accept:{fr.frame_id}(iou {before_aud.local_iou:.3f}->{after_aud.local_iou:.3f},sub {before_aud.min_sub_iou:.2f}->{after_aud.min_sub_iou:.2f},fc={fr.font_class})"
                    )
                else:
                    pg.frames[f_i] = backup

        # Re-emit final clean `book.typ` / `book.pdf` if last tentative trial was reverted
        best_res, init_scores, s_inks, r_inks = _compile_and_score(cur_ir)

    comp_imgs = _save_typst_compare_images(cur_ir, scan_grays, best_res, out)
    final_row = float(np.mean([p.row_profile_corr for p in init_scores])) if init_scores else 0.0
    final_iou = float(np.mean([p.ink_iou for p in init_scores])) if init_scores else 0.0
    final_ov = max(0, best_res.page_count - len(cur_ir.pages))

    result = TypstSurgeryResult(
        initial_mean_row_corr=round(init_row, 4),
        final_mean_row_corr=round(final_row, 4),
        initial_mean_ink_iou=round(init_iou, 4),
        final_mean_ink_iou=round(final_iou, 4),
        final_overflow_pages=final_ov,
        actions=actions,
        page_scores=init_scores,
        compile_result=best_res,
        compare_images=comp_imgs,
    )
    write_json(out / "rich-ir.json", cur_ir.model_dump())
    write_json(out / "surgery-trace.json", result.model_dump())
    return result
