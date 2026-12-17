"""Objective figure classification & region-level fidelity verification gate (V17.6).

Prevents destructive vectorization (e.g., collapsing shaded illustrations into black blobs,
burning faint watermarks into dark contours, or mangling embedded diagram text into jagged
outlines) by auditing every reconstructed vector asset against the original cropped scan
region before acceptance.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

FigureClass = Literal[
    "line_diagram",
    "diagram_with_text",
    "grayscale_illustration",
    "screenshot_or_ui",
    "photograph",
    "cover_art",
]
FigurePolicy = Literal["strict-vector", "fidelity"]
FigureFidelityStatus = Literal[
    "vectorized_verified",
    "revectorize_rejected_rolled_back",
    "unvectorizable_raster_retained",
    "verified_raster_asset",
]

_RE_ALNUM_CJK = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]")


class FigureFidelityVerdict(BaseModel):
    """Auditable region-level verdict comparing original figure crop vs reconstructed asset."""

    figure_id: str = ""
    asset_path: str = ""
    figure_class: FigureClass = "line_diagram"
    vectorizable: bool = True
    accepted: bool = False
    status: FigureFidelityStatus = "unvectorizable_raster_retained"
    reason: str = ""
    ocr_chars_src: int = 0
    ocr_chars_vec: int = 0
    ocr_text_recall: float | None = None
    src_dark_frac: float = 0.0
    vec_dark_frac: float = 0.0
    stroke_inflation_ratio: float = 1.0
    src_midtone_frac: float = 0.0
    vec_midtone_frac: float = 0.0
    tonal_collapse: float = 0.0
    dark_iou: float = 0.0
    edge_corr: float = 0.0
    diagnostics: dict[str, Any] = Field(default_factory=dict)


def _extract_alnum_cjk_chars(gray: np.ndarray, *, suppress_faint_watermark: bool = True) -> list[str]:
    """Run RapidOCR on a figure crop and extract normalized CJK/alphanumeric tokens.

    When `suppress_faint_watermark=True`, masks faint low-contrast pixels (`> 175` on white paper)
    to pure paper so cleanly removing a light-gray watermark NEVER penalizes diagram text recall!
    """
    if gray is None or gray.size == 0:
        return []
    try:
        from ..glyphs.atlas import _get_rapidocr_engine

        engine = _get_rapidocr_engine()
        if engine is None:
            return []
        g_in = gray
        if suppress_faint_watermark and g_in.ndim == 2:
            paper = float(np.percentile(g_in, 95))
            if paper >= 215.0:
                g_in = np.where(g_in > 175, 255, g_in).astype(np.uint8)
        rgb = cv2.cvtColor(g_in, cv2.COLOR_GRAY2BGR) if g_in.ndim == 2 else g_in
        res = engine(rgb)
        texts: list[str] = []
        if res is not None and hasattr(res, "txts") and res.txts:
            texts = [str(t) for t in res.txts if t]
        elif isinstance(res, tuple) and res and res[0]:
            for item in res[0]:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    texts.append(str(item[1]))
        joined = "".join(texts)
        return _RE_ALNUM_CJK.findall(joined.lower())
    except Exception:  # noqa: BLE001
        return []


def _multiset_recall(src_chars: list[str], vec_chars: list[str]) -> float:
    if not src_chars:
        return 1.0
    cs = Counter(src_chars)
    cv = Counter(vec_chars)
    matched = sum(min(cnt, cv.get(ch, 0)) for ch, cnt in cs.items())
    return float(matched) / float(len(src_chars))


def _render_pdf_to_gray(pdf_path: Path, target_w: int, target_h: int) -> np.ndarray | None:
    """Render first page of a single-figure vector PDF to grayscale matched to `(target_w, target_h)`."""
    if not pdf_path.is_file():
        return None
    try:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(str(pdf_path))
        if len(doc) == 0:
            doc.close()
            return None
        page = doc[0]
        pw, _ph = page.get_size()
        scale = max(1.0, min(6.0, float(target_w) / max(float(pw), 1.0)))
        bmp = page.render(scale=scale)
        pil_img = bmp.to_pil()
        doc.close()
        gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)
        if gray.shape[1] != target_w or gray.shape[0] != target_h:
            gray = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
        return gray
    except Exception:  # noqa: BLE001
        return None


def _odd_kernel(k_ref: int, scale_ratio: float, min_k: int = 3) -> int:
    """Scale a reference odd morphological kernel (calibrated at 144 DPI = 2.0 px/pt) to physical size."""
    v = max(min_k, round(k_ref * scale_ratio))
    return v if v % 2 == 1 else v + 1


def _resolve_scale_ratio(h: int, w: int, px_per_pt: float | None = None) -> float:
    """Compute dimensionless scale ratio relative to 144-DPI reference (`2.0 px/pt`)."""
    if px_per_pt is not None and px_per_pt > 0.0:
        return max(0.35, min(4.0, float(px_per_pt) / 2.0))
    return max(0.55, min(3.0, float(min(h, w)) / 240.0))


def classify_figure_asset(
    img_path: Path,
    *,
    run_ocr: bool = True,
    px_per_pt: float | None = None,
) -> tuple[FigureClass, dict[str, float]]:
    """Classify a figure crop using universal chroma, interior-shading, and text-density physics.

    Crucially separates:
      - Thin light-gray watermarks (vanish under physical-scale ~2.5pt morphological erosion of midtones)
      - Solid interior grayscale shading / 3D icons / UI panels (survive ~2.5pt midtone erosion)
      - Continuous-tone photographs (high chroma or low paper background)
      - Bimodal line-art diagrams (with or without embedded text labels)
    """
    if not img_path.is_file():
        return "photograph", {"missing": 1.0}
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return "photograph", {"unreadable": 1.0}
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    scale_ratio = _resolve_scale_ratio(h, w, px_per_pt=px_per_pt)
    k_blur_sz = _odd_kernel(3, scale_ratio, min_k=3)
    k_int_sz = _odd_kernel(5, scale_ratio, min_k=3)

    # 1. Color saturation check (white-balanced against 95th-percentile paper)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    high_sat_frac = float(np.mean((hsv[:, :, 1] > 45) & (hsv[:, :, 2] > 35)))

    # 2. Background whiteness & dark stroke mass
    paper = float(np.percentile(gray, 95))
    white_frac = float(np.mean(gray >= max(195.0, paper - 38.0)))
    dark_frac = float(np.mean(gray <= 115))

    # 3. Solid interior midtone shading (distinguishes shaded illustrations / 3D icons / UI panels
    #    from thin diagonal watermarks, because thin strokes vanish under ~2.5pt physical erosion!)
    blur = cv2.GaussianBlur(gray, (k_blur_sz, k_blur_sz), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    # Normalize gradient magnitude by scale_ratio so physical intensity slope is DPI-invariant
    grad = np.hypot(gx, gy) * scale_ratio
    mid_mask = ((blur >= 70) & (blur <= 185)).astype(np.uint8)
    k_int = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_int_sz, k_int_sz))
    eroded_mid = cv2.erode(mid_mask, k_int)
    eroded_mid_frac = float(np.mean(eroded_mid > 0))
    smooth_mid_frac = float(np.mean((blur >= 70) & (blur <= 185) & (grad < 28.0)))

    # Solid dark fill blobs (e.g., dark icons, black screen monitors, screenshots)
    dark_mask = (gray <= 95).astype(np.uint8)
    eroded_dark = cv2.erode(dark_mask, k_int)
    eroded_dark_frac = float(np.mean(eroded_dark > 0))

    # 4. Midtone histogram spread (continuous tonal richness)
    mid_vals = gray[(gray >= 45) & (gray <= 205)]
    tonal_std = float(np.std(mid_vals)) if mid_vals.size >= 40 else 0.0

    ocr_chars = len(_extract_alnum_cjk_chars(gray)) if run_ocr else 0

    metrics = {
        "width_px": float(w),
        "height_px": float(h),
        "scale_ratio": round(scale_ratio, 3),
        "kernel_int_px": float(k_int_sz),
        "high_sat_frac": round(high_sat_frac, 4),
        "white_frac": round(white_frac, 4),
        "dark_frac": round(dark_frac, 4),
        "eroded_mid_frac": round(eroded_mid_frac, 4),
        "smooth_mid_frac": round(smooth_mid_frac, 4),
        "eroded_dark_frac": round(eroded_dark_frac, 4),
        "tonal_std": round(tonal_std, 2),
        "ocr_chars": float(ocr_chars),
    }

    if high_sat_frac > 0.18 or white_frac < 0.36 or eroded_mid_frac >= 0.14:
        return "photograph", metrics
    if (eroded_mid_frac >= 0.032 and smooth_mid_frac >= 0.055) or (
        eroded_dark_frac >= 0.065 and eroded_mid_frac >= 0.018
    ):
        # Shaded 3D icon illustration or UI screenshot with solid gray/dark panels
        if ocr_chars >= 18 and eroded_mid_frac >= 0.05:
            return "screenshot_or_ui", metrics
        return "grayscale_illustration", metrics
    if ocr_chars >= 4:
        return "diagram_with_text", metrics
    return "line_diagram", metrics


def is_figure_class_vectorizable(fig_class: FigureClass) -> bool:
    return fig_class in {"line_diagram", "diagram_with_text"}


def _normalized_corr(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float32).ravel()
    bf = b.astype(np.float32).ravel()
    if af.size == 0 or af.size != bf.size:
        return 0.0
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom < 1e-6:
        return 1.0 if float(np.max(np.abs(af - bf))) < 1e-4 else 0.0
    return float(np.dot(af, bf) / denom)


def verify_revectorized_figure(
    orig_img_path: Path,
    vec_pdf_path: Path,
    *,
    figure_id: str = "",
    figure_class: FigureClass = "diagram_with_text",
    figure_policy: FigurePolicy = "strict-vector",
    check_ocr: bool = True,
    px_per_pt: float | None = None,
) -> FigureFidelityVerdict:
    """Verify a reconstructed vector PDF against the original cropped scan figure.

    Rejects vectorization whenever it degrades embedded text legibility, bloats dark strokes
    (e.g., burning in watermarks or thickening small labels), collapses grayscale shading into
    solid black blobs, or breaks structural line continuity.
    """
    src_gray = cv2.imread(str(orig_img_path), cv2.IMREAD_GRAYSCALE)
    if src_gray is None or src_gray.size == 0:
        return FigureFidelityVerdict(
            figure_id=figure_id,
            asset_path=str(orig_img_path.name),
            figure_class=figure_class,
            vectorizable=is_figure_class_vectorizable(figure_class),
            accepted=False,
            status="revectorize_rejected_rolled_back",
            reason="source_crop_unreadable",
        )

    sh, sw = src_gray.shape[:2]
    vec_gray = _render_pdf_to_gray(vec_pdf_path, sw, sh)
    if vec_gray is None or vec_gray.size == 0:
        return FigureFidelityVerdict(
            figure_id=figure_id,
            asset_path=str(vec_pdf_path.name),
            figure_class=figure_class,
            vectorizable=is_figure_class_vectorizable(figure_class),
            accepted=False,
            status="revectorize_rejected_rolled_back",
            reason="vector_pdf_render_failed",
        )

    # 1. Dark stroke area & inflation ratio (excludes light-gray watermarks >= 150)
    src_dark_mask = (src_gray <= 140).astype(np.uint8)
    vec_dark_mask = (vec_gray <= 140).astype(np.uint8)
    src_dark_frac = float(src_dark_mask.mean())
    vec_dark_frac = float(vec_dark_mask.mean())
    stroke_inflation = vec_dark_frac / max(src_dark_frac, 0.008)

    # 2. Tonal/midtone collapse check
    src_mid_frac = float(np.mean((src_gray >= 75) & (src_gray <= 185)))
    vec_mid_frac = float(np.mean((vec_gray >= 75) & (vec_gray <= 185)))
    dark_gain = max(0.0, vec_dark_frac - src_dark_frac)
    mid_loss = max(0.0, src_mid_frac - vec_mid_frac)
    tonal_collapse = min(1.0, (dark_gain / max(src_mid_frac, 0.02))) if src_mid_frac >= 0.04 else 0.0

    # 3. Structural fidelity: physical-tolerance-dilated dark-ink IoU (~0.75pt) + DPI-normalized Sobel edge correlation
    scale_ratio = _resolve_scale_ratio(sh, sw, px_per_pt=px_per_pt)
    k_tol_sz = _odd_kernel(3, scale_ratio, min_k=3)
    k_tol = np.ones((k_tol_sz, k_tol_sz), np.uint8)
    src_dil = cv2.dilate(src_dark_mask, k_tol)
    vec_dil = cv2.dilate(vec_dark_mask, k_tol)
    inter = float(np.sum((src_dark_mask & vec_dil) > 0) + np.sum((vec_dark_mask & src_dil) > 0)) * 0.5
    union = float(np.sum((src_dark_mask | vec_dark_mask) > 0))
    dark_iou = inter / max(union, 1.0)

    # Suppress very faint watermark noise (> 192) on source before edge correlation
    # Smooth with physical sigma (~0.3pt) so Sobel correlation stays invariant across 96..300 DPI
    src_clean = np.where(src_gray > 192, 255, src_gray).astype(np.float32)
    vec_clean = vec_gray.astype(np.float32)
    sigma_edge = max(0.35, 0.55 * scale_ratio)
    src_clean = cv2.GaussianBlur(src_clean, (0, 0), sigmaX=sigma_edge)
    vec_clean = cv2.GaussianBlur(vec_clean, (0, 0), sigmaX=sigma_edge)
    sg = np.hypot(cv2.Sobel(src_clean, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(src_clean, cv2.CV_32F, 0, 1, ksize=3))
    vg = np.hypot(cv2.Sobel(vec_clean, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(vec_clean, cv2.CV_32F, 0, 1, ksize=3))
    edge_corr = max(0.0, _normalized_corr(sg, vg))

    # 4. Embedded text legibility check via RapidOCR
    src_chars = _extract_alnum_cjk_chars(src_gray) if check_ocr else []
    vec_chars = _extract_alnum_cjk_chars(vec_gray) if (check_ocr and len(src_chars) >= 4) else []
    ocr_recall = _multiset_recall(src_chars, vec_chars) if len(src_chars) >= 4 else None

    # Decision gates (every gate is an objective physical failure mode)
    reject_reasons: list[str] = []
    if ocr_recall is not None and ocr_recall < 0.78:
        reject_reasons.append(f"diagram_text_legibility_degraded(ocr_recall={ocr_recall:.2f})")
    if stroke_inflation > 1.55:
        reject_reasons.append(f"stroke_or_watermark_bloated(ratio={stroke_inflation:.2f})")
    elif stroke_inflation < 0.48:
        reject_reasons.append(f"diagram_strokes_lost(ratio={stroke_inflation:.2f})")
    if src_mid_frac >= 0.055 and dark_gain >= 0.035 and mid_loss >= 0.03 and vec_mid_frac < 0.40 * src_mid_frac:
        reject_reasons.append(f"grayscale_shading_collapsed(collapse={tonal_collapse:.2f})")
    if dark_iou < 0.45 or edge_corr < 0.38:
        reject_reasons.append(f"structural_fidelity_low(iou={dark_iou:.2f},edge={edge_corr:.2f})")

    accepted = len(reject_reasons) == 0
    return FigureFidelityVerdict(
        figure_id=figure_id,
        asset_path=str(vec_pdf_path.name if accepted else orig_img_path.name),
        figure_class=figure_class,
        vectorizable=is_figure_class_vectorizable(figure_class),
        accepted=accepted,
        status="vectorized_verified" if accepted else "revectorize_rejected_rolled_back",
        reason="fidelity_gate_passed" if accepted else "; ".join(reject_reasons),
        ocr_chars_src=len(src_chars),
        ocr_chars_vec=len(vec_chars),
        ocr_text_recall=round(ocr_recall, 4) if ocr_recall is not None else None,
        src_dark_frac=round(src_dark_frac, 4),
        vec_dark_frac=round(vec_dark_frac, 4),
        stroke_inflation_ratio=round(stroke_inflation, 3),
        src_midtone_frac=round(src_mid_frac, 4),
        vec_midtone_frac=round(vec_mid_frac, 4),
        tonal_collapse=round(tonal_collapse, 3),
        dark_iou=round(dark_iou, 4),
        edge_corr=round(edge_corr, 4),
    )


def build_retained_raster_verdict(
    orig_img_path: Path,
    *,
    figure_id: str,
    figure_class: FigureClass,
    figure_policy: FigurePolicy = "strict-vector",
    metrics: dict[str, float] | None = None,
    reason: str = "",
) -> FigureFidelityVerdict:
    """Create an explicit audit record for a legitimately retained raster figure asset."""
    status: FigureFidelityStatus = (
        "verified_raster_asset" if figure_policy == "fidelity" else "unvectorizable_raster_retained"
    )
    return FigureFidelityVerdict(
        figure_id=figure_id,
        asset_path=orig_img_path.name,
        figure_class=figure_class,
        vectorizable=False,
        accepted=(figure_policy == "fidelity"),
        status=status,
        reason=reason or f"classified_as_{figure_class}",
        diagnostics=dict(metrics or {}),
    )
