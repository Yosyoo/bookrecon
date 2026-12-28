"""Same-character instance harvesting, ECC subpixel registration, and 4x super-resolved glyph atlas."""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from ..measure import iter_native_pages
from ..measure.subpixel import _estimate_skew_deg, _rotate_gray
from ..program import DegradationParams
from ..util import write_json


def _is_cjk_ideograph(ch: str) -> bool:
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return 0x4E00 <= cp <= 0x9FFF


def _is_target_glyph(ch: str) -> bool:
    if len(ch) != 1:
        return False
    cp = ord(ch)
    if 0x4E00 <= cp <= 0x9FFF:
        return True
    if ch.isalnum() and cp < 128:
        return True
    return ch in "，。、；：？！（）《》“”‘’—…"


@dataclass
class RawCharInstance:
    char: str
    conf: float
    page_number: int
    bbox_px: tuple[float, float, float, float]  # (x0, y0, x1, y1)
    crop_density: np.ndarray  # float32 in [0, 1], 1 = ink, 0 = paper


class AtlasOutlier(BaseModel):
    """Instance rejected during ECC registration (suspected OCR error -> feeds S5)."""

    char: str
    page_number: int
    bbox_px: tuple[float, float, float, float]
    conf: float
    residual_l2: float


class AtlasCharEntry(BaseModel):
    char: str
    n_total: int
    n_inliers: int
    n_outliers: int
    mean_residual: float
    blur_4x_path: str
    sr_4x_path: str
    ink_fraction: float


class GlyphAtlas(BaseModel):
    schema_version: str = "2.0"
    source_path: str
    body_pitch_px: float
    canvas_1x_px: int
    upscale: int = 4
    sigma_px: float
    pages_processed: int
    sampled_pages: list[int] = Field(default_factory=list)
    total_instances: int
    entries: dict[str, AtlasCharEntry] = Field(default_factory=dict)
    outliers: list[AtlasOutlier] = Field(default_factory=list)


_OCR_ENGINE_CACHE: dict[tuple[int, str], Any] = {}


def _get_rapidocr_engine(threads: int = 4, tier: str | None = None) -> Any:
    """Return cached RapidOCR (PP-OCRv6) engine.

    `tier` (or `BOOKRECON_OCR_TIER`):
      - `small` (default): `PP-OCRv6_det_small` + `PP-OCRv6_rec_small` (~1.4s/page CPU)
      - `hybrid`: `PP-OCRv6_det_small` + `PP-OCRv6_rec_medium` (higher rec precision without det fragmentation)
      - `medium`: `PP-OCRv6_det_medium` + `PP-OCRv6_rec_medium` (server-grade 34.5M)
      - `tiny`: `PP-OCRv6_det_tiny` + `PP-OCRv6_rec_tiny` (fastest edge tier)
    """
    import os

    eff_tier = (tier or os.environ.get("BOOKRECON_OCR_TIER", "small")).strip().lower()
    if eff_tier not in ("tiny", "small", "hybrid", "medium"):
        eff_tier = "small"
    key = (threads, eff_tier)
    if key not in _OCR_ENGINE_CACHE:
        import rapidocr
        from rapidocr import ModelType

        logging.getLogger("RapidOCR").setLevel(logging.WARNING)
        tier_map = {
            "tiny": (ModelType.TINY, ModelType.TINY),
            "small": (ModelType.SMALL, ModelType.SMALL),
            "hybrid": (ModelType.SMALL, ModelType.MEDIUM),
            "medium": (ModelType.MEDIUM, ModelType.MEDIUM),
        }
        det_mt, rec_mt = tier_map[eff_tier]
        _OCR_ENGINE_CACHE[key] = rapidocr.RapidOCR(
            params={
                "Det.model_type": det_mt,
                "Rec.model_type": rec_mt,
                "EngineConfig.onnxruntime.intra_op_num_threads": threads,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                "EngineConfig.onnxruntime.use_cuda": False,
                "EngineConfig.onnxruntime.use_coreml": False,
            }
        )
    return _OCR_ENGINE_CACHE[key]


def _crop_centered_density(
    ink_density: np.ndarray,
    cx: float,
    cy: float,
    canvas_size: int,
) -> np.ndarray | None:
    """Extract a `canvas_size x canvas_size` crop centered at subpixel `(cx, cy)`."""
    h, w = ink_density.shape
    half = (canvas_size - 1) * 0.5
    # Reject boxes too close to page edge
    if cx - half < 1 or cy - half < 1 or cx + half >= w - 1 or cy + half >= h - 1:
        return None
    patch = cv2.getRectSubPix(ink_density, (canvas_size, canvas_size), (float(cx), float(cy)))
    return patch.astype(np.float32)


def _center_of_mass_shift(patch: np.ndarray, pitch_px: float) -> tuple[float, float]:
    """Subpixel shift to align the inner glyph ink center-of-mass to canvas center."""
    s = patch.shape[0]
    c = (s - 1) * 0.5
    # Weight strongly inside the central character box so neighboring chars don't pull CoM
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    r = max(4.0, 0.52 * pitch_px)
    win = ((np.abs(xx - c) <= r) & (np.abs(yy - c) <= r)).astype(np.float32)
    w = np.clip(patch, 0.0, 1.0) * win
    mass = float(w.sum())
    if mass < 1e-3:
        return 0.0, 0.0
    mx = float((w * xx).sum() / mass)
    my = float((w * yy).sum() / mass)
    return mx - c, my - c


def harvest_char_instances(
    pdf_path: str | Path,
    body_pitch_px: float,
    degradation: DegradationParams,
    *,
    page_numbers: Sequence[int] | None = None,
    excluded: Sequence[int] = (),
    max_pages: int = 10,
    min_conf: float = 0.88,
    max_instances_per_char: int = 40,
    deskew: bool = True,
    sampled_pages: list[int] | None = None,
) -> tuple[dict[str, list[RawCharInstance]], int, int]:
    """Harvest normalized character ink crops from scanned pages using RapidOCR word boxes.

    Filters to lines consistent with `body_pitch_px` so titles/footnotes don't mix into body atlas.
    Returns `(instances_by_char, pages_processed, canvas_1x_px)`.
    """
    canvas = round(1.45 * body_pitch_px)
    if canvas % 2 == 0:
        canvas += 1
    canvas = max(25, canvas)

    engine = _get_rapidocr_engine()
    instances: dict[str, list[RawCharInstance]] = defaultdict(list)
    pages_done = 0

    span_tone = max(degradation.paper_level - degradation.ink_level, 25.0)
    # Estimate reasonable box height bounds for body-style text
    min_box_h = 0.65 * body_pitch_px
    max_box_h = 1.60 * body_pitch_px

    for pnum, gray, _pw, _ph in iter_native_pages(
        pdf_path, page_numbers=page_numbers, excluded=set(excluded), max_pages=max_pages
    ):
        if sampled_pages is not None:
            sampled_pages.append(pnum)
        work = _rotate_gray(gray, _estimate_skew_deg(gray)) if deskew else gray
        # Local paper/ink tone normalization
        paper = float(np.percentile(work, 92))
        ink = min(degradation.ink_level, paper - 30.0)
        tone_span = max(paper - ink, span_tone * 0.6, 25.0)
        ink_density = np.clip((paper - work.astype(np.float32)) / tone_span, 0.0, 1.0)

        # RapidOCR accepts BGR or RGB numpy array
        rgb = cv2.cvtColor(work, cv2.COLOR_GRAY2BGR)
        res = engine(rgb, return_word_box=True)
        word_results = getattr(res, "word_results", None)
        if not word_results:
            pages_done += 1
            continue

        for line_words in word_results:
            if not line_words or len(line_words) < 6:
                continue
            # Check line height consistency with body_pitch_px
            hs = []
            for _ch, _sc, poly in line_words:
                ys = [pt[1] for pt in poly]
                hs.append(max(ys) - min(ys))
            med_h = float(np.median(hs))
            if not (min_box_h <= med_h <= max_box_h):
                continue

            # Also check median char advance along the line matches body_pitch_px
            cjk_xs = []
            for ch, _sc, poly in line_words:
                if _is_cjk_ideograph(ch):
                    xs = [pt[0] for pt in poly]
                    cjk_xs.append(0.5 * (min(xs) + max(xs)))
            if len(cjk_xs) >= 5:
                diffs = np.diff(sorted(cjk_xs))
                near = diffs[(diffs >= 0.70 * body_pitch_px) & (diffs <= 1.35 * body_pitch_px)]
                if len(near) >= 3:
                    line_pitch = float(np.median(near))
                    if abs(line_pitch - body_pitch_px) / body_pitch_px > 0.12:
                        continue

            for ch, conf, poly in line_words:
                if float(conf) < min_conf or not _is_target_glyph(ch):
                    continue
                if len(instances[ch]) >= max_instances_per_char:
                    continue
                xs = [float(pt[0]) for pt in poly]
                ys = [float(pt[1]) for pt in poly]
                x0, x1 = min(xs), max(xs)
                y0, y1 = min(ys), max(ys)
                bw, bh = x1 - x0, y1 - y0
                if _is_cjk_ideograph(ch) and not (0.55 * body_pitch_px <= bw <= 1.45 * body_pitch_px):
                    continue
                if not (0.45 * body_pitch_px <= bh <= 1.65 * body_pitch_px):
                    continue

                cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                patch = _crop_centered_density(ink_density, cx, cy, canvas)
                if patch is None:
                    continue
                # Quick CoM recenter so initial ECC offset is < 2 px
                dx, dy = _center_of_mass_shift(patch, body_pitch_px)
                if abs(dx) <= 0.35 * body_pitch_px and abs(dy) <= 0.35 * body_pitch_px:
                    patch2 = _crop_centered_density(ink_density, cx + dx, cy + dy, canvas)
                    if patch2 is not None:
                        patch = patch2

                instances[ch].append(
                    RawCharInstance(
                        char=ch,
                        conf=float(conf),
                        page_number=pnum,
                        bbox_px=(round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)),
                        crop_density=patch,
                    )
                )

        pages_done += 1

    return dict(instances), pages_done, canvas


def _ecc_register_translation(
    template: np.ndarray,
    moving: np.ndarray,
    max_shift_px: float = 4.0,
) -> tuple[float, float, np.ndarray]:
    """Subpixel translation alignment of `moving` onto `template` via OpenCV ECC."""
    h, w = template.shape
    # Mask border slightly so adjacent characters at crop edges never drive registration
    margin = max(2, round(0.14 * w))
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[margin : h - margin, margin : w - margin] = 255

    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4)
    try:
        _cc, warp = cv2.findTransformECC(
            template.astype(np.float32),
            moving.astype(np.float32),
            warp,
            cv2.MOTION_TRANSLATION,
            criteria,
            inputMask=mask,
            gaussFiltSize=3,
        )
        tx, ty = float(warp[0, 2]), float(warp[1, 2])
        if math.hypot(tx, ty) > max_shift_px:
            tx, ty = 0.0, 0.0
            warp = np.eye(2, 3, dtype=np.float32)
    except cv2.error:
        tx, ty = 0.0, 0.0
        warp = np.eye(2, 3, dtype=np.float32)

    aligned = cv2.warpAffine(
        moving,
        warp,
        (w, h),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    return tx, ty, np.clip(aligned, 0.0, 1.0)


def _rl_deconvolve(
    blur_img: np.ndarray,
    sigma_px: float,
    *,
    iterations: int = 10,
    tv_weight: float = 0.004,
) -> np.ndarray:
    """Damped Richardson-Lucy deconvolution with mild TV regularization."""
    img = np.clip(blur_img.astype(np.float64), 0.0, 1.0)
    if sigma_px < 0.25:
        return img.astype(np.float32)

    ksize = max(3, math.ceil(sigma_px * 3.5) * 2 + 1)

    def blur(x: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(
            x, (ksize, ksize), sigmaX=sigma_px, sigmaY=sigma_px, borderType=cv2.BORDER_REPLICATE
        )

    eps = 1e-4
    est = np.clip(img.copy(), eps, 1.0)
    obs = np.clip(img, eps, 1.0)

    for _ in range(iterations):
        conv = np.maximum(blur(est), eps)
        ratio = obs / conv
        correction = blur(ratio)
        # Mild total-variation damping suppresses Gibbs ringing around sharp strokes
        if tv_weight > 0:
            gx = np.roll(est, -1, axis=1) - est
            gy = np.roll(est, -1, axis=0) - est
            norm = np.sqrt(gx * gx + gy * gy + 1e-5)
            nx, ny = gx / norm, gy / norm
            div = (nx - np.roll(nx, 1, axis=1)) + (ny - np.roll(ny, 1, axis=0))
            denom = np.maximum(1.0 - tv_weight * div, 0.5)
            est = np.clip(est * correction / denom, 0.0, 1.0)
        else:
            est = np.clip(est * correction, 0.0, 1.0)

    return est.astype(np.float32)


def _suppress_neighbor_bleed(patch: np.ndarray, pitch_px: float, upscale: int = 1) -> np.ndarray:
    """Zero out neighboring character strokes near the extreme crop border (outside 1.12 * pitch)."""
    s = patch.shape[0]
    c = (s - 1) * 0.5
    half_box = 0.56 * pitch_px * upscale
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    # Soft 3-px cosine taper just outside the character em-box
    dx = np.maximum(0.0, np.abs(xx - c) - half_box)
    dy = np.maximum(0.0, np.abs(yy - c) - half_box)
    dist = np.maximum(dx, dy)
    taper = max(2.0, 0.08 * pitch_px * upscale)
    weight = np.clip(1.0 - dist / taper, 0.0, 1.0)
    return (patch * weight).astype(np.float32)


def build_glyph_prototype(
    instances: list[RawCharInstance],
    body_pitch_px: float,
    sigma_px: float,
    *,
    upscale: int = 4,
    ecc_rounds: int = 3,
) -> tuple[np.ndarray, np.ndarray, list[AtlasOutlier], float]:
    """Register same-character instances via ECC, reject outliers, and super-resolve to `upscale`x.

    Returns `(blur_hi_4x, sr_hi_4x, outliers, mean_inlier_residual)`.
    """
    n = len(instances)
    s = instances[0].crop_density.shape[0]
    margin = max(2, round(0.15 * s))

    # Initial template = pixel-wise median
    stack = np.stack([inst.crop_density for inst in instances], axis=0)
    template = np.median(stack, axis=0).astype(np.float32)

    shifts: list[tuple[float, float]] = [(0.0, 0.0)] * n
    aligned_list: list[np.ndarray] = [inst.crop_density for inst in instances]
    inlier_mask = np.ones(n, dtype=bool)
    residuals = np.zeros(n, dtype=np.float64)

    for _rnd in range(ecc_rounds):
        new_shifts: list[tuple[float, float]] = []
        new_aligned: list[np.ndarray] = []
        for inst in instances:
            tx, ty, al = _ecc_register_translation(
                template, inst.crop_density, max_shift_px=max(3.5, 0.12 * body_pitch_px)
            )
            new_shifts.append((tx, ty))
            new_aligned.append(al)

        shifts = new_shifts
        aligned_list = new_aligned
        arr = np.stack(aligned_list, axis=0)

        # Compute core-region L2 residual per instance
        core_t = template[margin : s - margin, margin : s - margin]
        core_a = arr[:, margin : s - margin, margin : s - margin]
        residuals = np.sqrt(np.mean((core_a - core_t[None, :, :]) ** 2, axis=(1, 2)))

        if n >= 4:
            med_r = float(np.median(residuals))
            mad_r = float(np.median(np.abs(residuals - med_r)))
            thresh = med_r + max(0.06, 3.0 * 1.4826 * mad_r)
            inlier_mask = residuals <= thresh
            if int(np.sum(inlier_mask)) < 2:
                # Keep best 2 if threshold was too tight
                order = np.argsort(residuals)
                inlier_mask = np.zeros(n, dtype=bool)
                inlier_mask[order[:2]] = True
        else:
            inlier_mask = np.ones(n, dtype=bool)

        template = np.median(arr[inlier_mask], axis=0).astype(np.float32)

    outliers: list[AtlasOutlier] = []
    for i, keep in enumerate(inlier_mask):
        if not keep:
            inst = instances[i]
            outliers.append(
                AtlasOutlier(
                    char=inst.char,
                    page_number=inst.page_number,
                    bbox_px=inst.bbox_px,
                    conf=round(inst.conf, 5),
                    residual_l2=round(float(residuals[i]), 5),
                )
            )

    # 4x Shift-and-Add Super-Resolution using exact subpixel ECC shifts
    s_hi = s * upscale
    hi_stack: list[np.ndarray] = []
    for i, keep in enumerate(inlier_mask):
        if not keep:
            continue
        tx, ty = shifts[i]
        # Map 1x crop -> 4x grid incorporating the exact subpixel shift (tx, ty):
        # Under WARP_INVERSE_MAP, dst(x_hi, y_hi) samples src((x_hi + 0.5)/u - 0.5 + tx, ...)
        inv_u = 1.0 / upscale
        m_hi = np.array(
            [
                [inv_u, 0.0, 0.5 * inv_u - 0.5 + tx],
                [0.0, inv_u, 0.5 * inv_u - 0.5 + ty],
            ],
            dtype=np.float32,
        )
        warped_hi = cv2.warpAffine(
            instances[i].crop_density,
            m_hi,
            (s_hi, s_hi),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        hi_stack.append(np.clip(warped_hi, 0.0, 1.0))

    blur_hi = np.median(np.stack(hi_stack, axis=0), axis=0).astype(np.float32)
    blur_hi = _suppress_neighbor_bleed(blur_hi, body_pitch_px, upscale=upscale)
    sr_hi = _rl_deconvolve(blur_hi, sigma_px=sigma_px * upscale, iterations=10, tv_weight=0.004)
    mean_res = float(np.mean(residuals[inlier_mask]))
    return blur_hi, sr_hi, outliers, mean_res


def build_glyph_atlas(
    pdf_path: str | Path,
    body_pitch_px: float,
    degradation: DegradationParams,
    output_dir: str | Path,
    *,
    page_numbers: Sequence[int] | None = None,
    excluded: Sequence[int] = (),
    max_pages: int = 10,
    min_instances: int = 3,
    max_chars: int = 300,
    upscale: int = 4,
) -> GlyphAtlas:
    """Build a book-level 4x super-resolved glyph atlas from raw scanned pages (S4 part 1)."""
    out = Path(output_dir)
    blur_dir = out / "blur_4x"
    sr_dir = out / "sr_4x"
    blur_dir.mkdir(parents=True, exist_ok=True)
    sr_dir.mkdir(parents=True, exist_ok=True)

    sampled: list[int] = []
    instances_by_char, pages_done, canvas_1x = harvest_char_instances(
        pdf_path,
        body_pitch_px=body_pitch_px,
        degradation=degradation,
        page_numbers=page_numbers,
        excluded=excluded,
        sampled_pages=sampled,
        max_pages=max_pages,
    )

    # Sort characters by frequency (prefer CJK ideographs first for font ID + reconstruction)
    ranked = sorted(
        [(ch, lst) for ch, lst in instances_by_char.items() if len(lst) >= min_instances],
        key=lambda kv: (0 if _is_cjk_ideograph(kv[0]) else 1, -len(kv[1]), kv[0]),
    )[:max_chars]

    entries: dict[str, AtlasCharEntry] = {}
    all_outliers: list[AtlasOutlier] = []
    total_inst = sum(len(lst) for lst in instances_by_char.values())

    for ch, lst in ranked:
        blur_hi, sr_hi, outs, mean_res = build_glyph_prototype(
            lst,
            body_pitch_px=body_pitch_px,
            sigma_px=degradation.sigma_px,
            upscale=upscale,
        )
        all_outliers.extend(outs)

        code_hex = f"u{ord(ch):04x}"
        blur_path = blur_dir / f"{code_hex}.png"
        sr_path = sr_dir / f"{code_hex}.png"
        # Save as clean grayscale: 255 = paper, 0 = ink
        Image.fromarray(np.clip(np.rint((1.0 - blur_hi) * 255.0), 0, 255).astype(np.uint8)).save(
            blur_path
        )
        Image.fromarray(np.clip(np.rint((1.0 - sr_hi) * 255.0), 0, 255).astype(np.uint8)).save(
            sr_path
        )

        entries[ch] = AtlasCharEntry(
            char=ch,
            n_total=len(lst),
            n_inliers=len(lst) - len(outs),
            n_outliers=len(outs),
            mean_residual=round(mean_res, 5),
            blur_4x_path=str(blur_path),
            sr_4x_path=str(sr_path),
            ink_fraction=round(float(np.mean(sr_hi > 0.5)), 5),
        )

    atlas = GlyphAtlas(
        source_path=str(pdf_path),
        body_pitch_px=round(body_pitch_px, 4),
        canvas_1x_px=canvas_1x,
        upscale=upscale,
        sigma_px=degradation.sigma_px,
        pages_processed=pages_done,
        sampled_pages=sampled,
        total_instances=total_inst,
        entries=entries,
        outliers=all_outliers,
    )
    write_json(out / "atlas.json", atlas.model_dump())
    return atlas
