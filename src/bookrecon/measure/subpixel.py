"""Full-resolution subpixel typographic measurement across scanned books (S2)."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
from pypdf import PageObject, PdfReader

from ..program import (
    BookMeasurement,
    MarginParityObs,
    PageMeasureObs,
    ScalarEstimate,
    StyleClusterObs,
)
from ..util import file_hash
from .dewarp import dewarp_page_if_curved


@dataclass
class _LineSample:
    page_number: int
    top: float
    bottom: float
    centroid_y: float
    left: float
    right: float
    ink_height: float
    pitch_px: float
    snr: float


def _parabolic_peak(arr: np.ndarray, idx: int) -> float:
    """3-point parabolic refinement around discrete peak `idx`."""
    if idx <= 0 or idx >= len(arr) - 1:
        return float(idx)
    y0, y1, y2 = float(arr[idx - 1]), float(arr[idx]), float(arr[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-12:
        return float(idx)
    delta = 0.5 * (y0 - y2) / denom
    delta = max(-0.5, min(0.5, delta))
    return float(idx) + delta


def _scalar_estimate(values: Sequence[float], *, seed: int = 0) -> ScalarEstimate:
    """Compute robust scalar summary with bootstrap standard error."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return ScalarEstimate(mean=0.0, median=0.0, std_err=0.0, mad=0.0, n_samples=0)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if n == 1:
        return ScalarEstimate(mean=med, median=med, std_err=0.0, mad=0.0, n_samples=1)

    # Trimmed inliers within 3.0 * robust sigma
    rob_sig = 1.4826 * mad
    if rob_sig > 1e-9:
        inliers = arr[np.abs(arr - med) <= 3.0 * rob_sig]
        if len(inliers) < max(2, n // 3):
            inliers = arr
    else:
        inliers = arr

    mean = float(np.mean(inliers))
    # Bootstrap SE of the median (fast vectorized, 200 resamples)
    rng = np.random.default_rng(seed)
    m = len(inliers)
    if m <= 3:
        se = float(np.std(inliers, ddof=1) / math.sqrt(m))
    else:
        idx = rng.integers(0, m, size=(200, m))
        boot_meds = np.median(inliers[idx], axis=1)
        se = float(np.std(boot_meds, ddof=1))

    return ScalarEstimate(
        mean=round(mean, 5),
        median=round(med, 5),
        std_err=round(se, 6),
        mad=round(mad, 5),
        n_samples=n,
    )


def _dense_mode(values: np.ndarray, rel_window: float = 0.04) -> float | None:
    """Find the median of the densest relative-width interval."""
    if len(values) == 0:
        return None
    a = np.sort(values)
    best_count = 0
    best_start = 0
    best_end = 1
    j = 0
    n = len(a)
    for i in range(n):
        hi = a[i] * (1.0 + rel_window)
        while j < n and a[j] <= hi:
            j += 1
        if j - i > best_count:
            best_count = j - i
            best_start = i
            best_end = j
    return float(np.median(a[best_start:best_end]))


def _dense_mode_abs(values: np.ndarray, window: float) -> float | None:
    """Find the median of the densest absolute-width interval."""
    if len(values) == 0:
        return None
    a = np.sort(values)
    ends = np.searchsorted(a, a + window, side="right")
    start = int(np.argmax(ends - np.arange(len(a))))
    return float(np.median(a[start : ends[start]]))


def _estimate_skew_deg(gray: np.ndarray) -> float:
    """Fast projection-variance skew estimator in [-2.5, +2.5] degrees."""
    h, w = gray.shape
    scale = min(1.0, 500.0 / max(w, 1))
    sw, sh = max(64, round(w * scale)), max(64, round(h * scale))
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    roi = small[int(0.08 * sh) : int(0.92 * sh), int(0.05 * sw) : int(0.95 * sw)]
    _, bw = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if float(np.mean(bw > 0)) < 0.005:
        return 0.0

    rh, rw = bw.shape
    center = (rw * 0.5, rh * 0.5)

    def score(angle: float) -> float:
        if abs(angle) < 1e-6:
            rot = bw
        else:
            mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            rot = cv2.warpAffine(bw, mat, (rw, rh), flags=cv2.INTER_NEAREST, borderValue=0)
        proj = rot.sum(axis=1, dtype=np.float64)
        return float(np.var(proj))

    # Coarse search
    coarse_angles = np.linspace(-2.5, 2.5, 21)
    coarse_scores = [score(float(a)) for a in coarse_angles]
    best_a = float(coarse_angles[int(np.argmax(coarse_scores))])

    # Fine search around best
    fine_angles = np.linspace(best_a - 0.30, best_a + 0.30, 13)
    fine_scores = np.array([score(float(a)) for a in fine_angles])
    idx = int(np.argmax(fine_scores))
    refined_idx = _parabolic_peak(fine_scores, idx)
    step = float(fine_angles[1] - fine_angles[0])
    return float(fine_angles[0] + refined_idx * step)


def _rotate_gray(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 0.08:
        return gray
    h, w = gray.shape
    paper = round(float(np.percentile(gray, 92)))
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    return cv2.warpAffine(
        gray, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=paper
    )


def _rotate_rgb(rgb: np.ndarray, angle_deg: float) -> np.ndarray:
    """Apply the exact same deskew transform to an RGB page array, filling borders with paper RGB."""
    if abs(angle_deg) < 0.08:
        return rgb
    h, w = rgb.shape[:2]
    paper_rgb = tuple(round(float(np.percentile(rgb[:, :, c], 92))) for c in range(3))
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    return cv2.warpAffine(
        rgb, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=paper_rgb
    )


def load_native_page_rgb(
    pdf_path: str | Path,
    page_number: int,
    *,
    target_shape: tuple[int, int] | None = None,
    fallback_dpi: float = 300.0,
) -> np.ndarray | None:
    """Lazily load 1-based `page_number` in native RGB (`H x W x 3`, uint8) for color/raster figure extraction.

    Returns `None` on failure. If `target_shape=(H, W)` is given and differs from decoded size, resizes
    cleanly to align 1:1 with the grayscale page coordinates.
    """
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    path = Path(pdf_path)
    idx = page_number - 1
    if idx < 0:
        return None
    rgb: np.ndarray | None = None
    try:
        reader = PdfReader(str(path))
        if idx >= len(reader.pages):
            return None
        imgs = list(reader.pages[idx].images)
        if len(imgs) == 1:
            pil_img = imgs[0].image
            iw, ih = pil_img.size
            if iw >= 600 and ih >= 800:
                rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    except (OSError, ValueError, KeyError, NotImplementedError):
        rgb = None

    if rgb is None:
        pdfium_doc: pdfium.PdfDocument | None = None
        try:
            pdfium_doc = pdfium.PdfDocument(path)
            if idx >= len(pdfium_doc):
                return None
            p = pdfium_doc[idx]
            try:
                bmp = p.render(scale=fallback_dpi / 72.0, grayscale=False)
                try:
                    arr = np.asarray(bmp.to_numpy(), dtype=np.uint8)
                    # pypdfium2 returns BGR/BGRA on most platforms -> convert to RGB cleanly
                    if arr.ndim == 3 and arr.shape[2] >= 3:
                        rgb = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2RGB)
                    elif arr.ndim == 2:
                        rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
                finally:
                    bmp.close()
            finally:
                p.close()
        except (OSError, RuntimeError, ValueError):
            rgb = None
        finally:
            if pdfium_doc is not None:
                pdfium_doc.close()

    if rgb is not None and target_shape is not None and rgb.shape[:2] != target_shape:
        th, tw = target_shape
        rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
    return rgb


def _subpixel_char_pitch_px(
    col_profile: np.ndarray,
    min_pitch_px: float,
    max_pitch_px: float,
) -> tuple[float, float] | None:
    """Measure subpixel character pitch (px) on one prose line via FFT + multi-lag autocorrelation.

    Returns (pitch_px, snr) or None if the line lacks strong CJK periodicity.
    """
    n = len(col_profile)
    if n < max(120, int(6 * min_pitch_px)):
        return None

    z = col_profile.astype(np.float64)
    z = z - np.mean(z)
    energy = float(np.dot(z, z))
    if energy < 1e-6:
        return None

    # 1. Zero-padded Hanning FFT for robust fundamental period identification
    n_fft = 16384
    windowed = z * np.hanning(n)
    spec = np.abs(np.fft.rfft(windowed, n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft)  # cycles per pixel

    f_lo = 1.0 / max_pitch_px
    f_hi = 1.0 / min_pitch_px
    band = np.flatnonzero((freqs >= f_lo) & (freqs <= f_hi))
    if len(band) < 5:
        return None

    band_spec = spec[band]
    local_k = int(np.argmax(band_spec))
    k = int(band[local_k])
    med_power = float(np.median(band_spec))
    snr = float(spec[k] / max(med_power, 1e-9))
    if snr < 6.0 or local_k == 0 or local_k == len(band) - 1:
        return None

    # Guard against picking the 2nd harmonic (half-period): check if half-frequency is also strong
    half_k = k // 2
    if half_k >= band[0] and spec[half_k] > 0.35 * spec[k]:
        # Search around half_k for true fundamental
        lo = max(int(band[0]), half_k - 6)
        hi = min(int(band[-1]), half_k + 6)
        sub_k = lo + int(np.argmax(spec[lo : hi + 1]))
        if spec[sub_k] > 0.40 * spec[k]:
            k = sub_k
            snr = float(spec[k] / max(med_power, 1e-9))

    # Parabolic interpolation on log power spectrum
    k_ref = _parabolic_peak(np.log(spec + 1e-12), k)
    pitch_fft = n_fft / k_ref

    # 2. Normalized autocorrelation multi-lag parabolic refinement (lags k = 1..4)
    # Using unwindowed zero-padded FFT for unbiased autocorrelation
    ac_fft_n = 1 << math.ceil(math.log2(2 * n))
    f_z = np.fft.rfft(z, n=ac_fft_n)
    ac_raw = np.fft.irfft(f_z * np.conj(f_z), n=ac_fft_n)[:n]
    # Normalize by overlap count so higher lags aren't attenuated by triangle taper
    overlap = np.arange(n, 0, -1, dtype=np.float64)
    ac = (ac_raw / overlap) / max(ac_raw[0] / n, 1e-12)

    lags: list[tuple[int, float, float]] = []
    max_harm = min(4, int((0.45 * n) / pitch_fft))
    for h_idx in range(1, max_harm + 1):
        center = h_idx * pitch_fft
        radius = max(2.0, 0.16 * pitch_fft)
        lo = max(2, math.floor(center - radius))
        hi = min(n - 3, math.ceil(center + radius))
        if hi <= lo + 2:
            continue
        peak_i = lo + int(np.argmax(ac[lo : hi + 1]))
        peak_val = float(ac[peak_i])
        if peak_val < 0.12 or peak_i == lo or peak_i == hi:
            continue
        lag_ref = _parabolic_peak(ac, peak_i)
        lags.append((h_idx, lag_ref, peak_val))

    if lags:
        # Weighted least-squares through origin: lag_k = k * P
        num = sum((h_idx * val) * h_idx * lag_ref for h_idx, lag_ref, val in lags)
        den = sum((h_idx * val) * (h_idx**2) for h_idx, _, val in lags)
        pitch_ac = num / den
        # Accept autocorrelation refinement if consistent with FFT fundamental
        if abs(pitch_ac - pitch_fft) / pitch_fft <= 0.025:
            return float(pitch_ac), snr

    return float(pitch_fft), snr


def _extract_page_lines(
    gray: np.ndarray,
    page_number: int,
) -> tuple[list[_LineSample], float]:
    """Deskew lightly if needed and extract subpixel line samples from a native-res scan page."""
    skew = _estimate_skew_deg(gray)
    work = _rotate_gray(gray, skew)
    h, w = work.shape

    # Estimate paper background and continuous ink darkness
    roi = work[int(0.05 * h) : int(0.95 * h), int(0.03 * w) : int(0.97 * w)]
    paper = float(np.percentile(roi, 92))
    otsu_t, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ink_bin = (work <= otsu_t).astype(np.uint8)
    ink_density = np.clip(paper - work.astype(np.float32), 0.0, 255.0)
    # Zero out light paper noise below 35% of Otsu threshold contrast
    noise_floor = max(12.0, 0.30 * (paper - float(otsu_t)))
    ink_density[ink_density < noise_floor] = 0.0

    # Horizontal projection inside page body (exclude only extreme header/footer borders)
    x0, x1 = int(0.03 * w), int(0.97 * w)
    band_bin = ink_bin[:, x0:x1]
    band_dens = ink_density[:, x0:x1]
    row_active = (band_bin.sum(axis=1) > 0.015 * w).astype(np.uint8)
    row_active[: int(0.06 * h)] = 0
    row_active[int(0.96 * h) :] = 0

    edges = np.flatnonzero(np.diff(np.r_[0, row_active, 0]))
    if len(edges) < 2:
        return [], skew

    min_line_h = max(8.0, 0.0045 * h)
    max_line_h = max(40.0, 0.032 * h)
    min_pitch = max(10.0, 0.011 * w)
    max_pitch = max(45.0, 0.055 * w)

    samples: list[_LineSample] = []
    for top, bottom in edges.reshape(-1, 2):
        lh = float(bottom - top)
        if not (min_line_h <= lh <= max_line_h):
            continue

        # Subpixel row ink density profile for centroid and tight ink height
        sub_dens = band_dens[top:bottom]
        sub_bin = band_bin[top:bottom]
        row_mass = sub_dens.sum(axis=1, dtype=np.float64)
        total_mass = float(row_mass.sum())
        if total_mass <= 0:
            continue

        ys = np.arange(top, bottom, dtype=np.float64)
        centroid_y = float(np.dot(ys, row_mass) / total_mass)

        # Robust ink height: rows carrying >= 12% of peak row ink mass (excludes lone speckle)
        peak_row = float(np.max(row_mass))
        core_rows = np.flatnonzero(row_mass >= 0.12 * peak_row)
        if len(core_rows) < 4:
            continue
        ink_h = float(core_rows[-1] - core_rows[0] + 1)

        # Column projection (continuous ink density)
        col_bin = sub_bin.sum(axis=0)
        xs = np.flatnonzero(col_bin > 0)
        if len(xs) < 0.18 * w:
            continue

        # Exclude stray dust pixels at extreme left/right by finding tight 0.3%..99.7% mass bounds
        col_dens = sub_dens.sum(axis=0, dtype=np.float64)
        col_cum = np.cumsum(col_dens)
        if col_cum[-1] <= 0:
            continue
        left_rel = float(np.searchsorted(col_cum, 0.002 * col_cum[-1]))
        right_rel = float(np.searchsorted(col_cum, 0.998 * col_cum[-1]))
        span = right_rel - left_rel
        if span < 0.30 * w:
            continue

        # Reject sparse/multi-column/wide-gap lines (tables, wide display equations)
        inner_xs = xs[(xs >= left_rel) & (xs <= right_rel)]
        if len(inner_xs) < 20 or float(np.max(np.diff(inner_xs))) > 0.14 * w:
            continue

        # Refine subpixel left/right edge using first/last column with >= 15% median active density
        active_slice = col_dens[int(left_rel) : int(right_rel) + 1]
        pos_cols = active_slice[active_slice > 0]
        if len(pos_cols) < 20:
            continue
        edge_thresh = 0.15 * float(np.median(pos_cols))
        strong = np.flatnonzero(active_slice >= edge_thresh)
        if len(strong) < 20:
            continue
        left_px = float(x0 + int(left_rel) + strong[0])
        right_px = float(x0 + int(left_rel) + strong[-1])

        pitch_res = _subpixel_char_pitch_px(
            col_dens[int(left_px - x0) : int(right_px - x0) + 1],
            min_pitch_px=min_pitch,
            max_pitch_px=max_pitch,
        )
        if pitch_res is None:
            continue
        pitch_px, snr = pitch_res

        # Sanity: CJK ink height is typically 0.55..1.15 of char pitch
        if not (0.50 * pitch_px <= ink_h <= 1.25 * pitch_px):
            continue

        samples.append(
            _LineSample(
                page_number=page_number,
                top=float(top),
                bottom=float(bottom),
                centroid_y=centroid_y,
                left=left_px,
                right=right_px,
                ink_height=ink_h,
                pitch_px=pitch_px,
                snr=snr,
            )
        )

    return samples, skew


def _subpixel_leadings_from_lines(lines: list[_LineSample], pitch_ref: float) -> list[float]:
    """Compute subpixel leading (px) by linear regression over contiguous paragraph runs."""
    if len(lines) < 3:
        return []
    ordered = sorted(lines, key=lambda s: s.centroid_y)
    ys = np.array([s.centroid_y for s in ordered], dtype=np.float64)
    diffs = np.diff(ys)

    # Valid prose line-to-line steps lie in [1.05 * pitch, 2.55 * pitch]
    valid = (diffs >= 1.05 * pitch_ref) & (diffs <= 2.55 * pitch_ref)
    if not np.any(valid):
        return []
    med_step = _dense_mode_abs(diffs[valid], max(2.0, 0.12 * pitch_ref))
    if med_step is None:
        return []

    # Break into contiguous runs where each consecutive step is within +-10% of med_step
    tol = max(1.5, 0.10 * med_step)
    runs: list[list[float]] = []
    cur = [float(ys[0])]
    for i, d in enumerate(diffs):
        if abs(d - med_step) <= tol:
            cur.append(float(ys[i + 1]))
        else:
            if len(cur) >= 3:
                runs.append(cur)
            cur = [float(ys[i + 1])]
    if len(cur) >= 3:
        runs.append(cur)

    # Fit linear slope y_c(j) = a + b*j on each contiguous run (yields true subpixel leading)
    leadings: list[float] = []
    for run in runs:
        j = np.arange(len(run), dtype=np.float64)
        y = np.asarray(run, dtype=np.float64)
        slope = float(np.polyfit(j, y, 1)[0])
        # Weight longer runs by repeating slope per interior step count (capped)
        weight = min(len(run) - 1, 8)
        leadings.extend([slope] * weight)

    return leadings


def _simple_jpx_size(page: PageObject) -> tuple[int, int] | None:
    """Restrict native extraction to a single plain JPEG 2000 scan."""
    try:
        objects = page["/Resources"]["/XObject"]
        if len(objects) != 1:
            return None
        obj = next(iter(objects.values())).get_object()
        filters = obj.get("/Filter", [])
        if isinstance(filters, str):
            filters = [filters]
        if (
            obj.get("/Subtype") != "/Image"
            or not filters
            or filters[-1] != "/JPXDecode"
            or obj.get("/ColorSpace") not in ("/DeviceRGB", "/DeviceGray")
            or obj.get("/BitsPerComponent") != 8
            or any(
                key in obj for key in ("/Decode", "/SMask", "/Mask", "/ImageMask", "/SMaskInData")
            )
        ):
            return None
        w, h = int(obj["/Width"]), int(obj["/Height"])
        return (w, h) if w >= 600 and h >= 800 else None
    except (KeyError, AttributeError, TypeError, ValueError):
        return None


def _native_jpx_gray(doc: pdfium.PdfDocument, idx: int, size: tuple[int, int]) -> np.ndarray | None:
    page = doc[idx]
    try:
        images = list(page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE]))
        if len(images) != 1:
            return None
        bitmap = images[0].get_bitmap(render=False)
        if (bitmap.width, bitmap.height) != size:
            return None
        # Copy before releasing the PDFium-owned bitmap.
        return np.array(bitmap.to_pil().convert("L"), dtype=np.uint8)
    finally:
        page.close()


def iter_native_pages(
    pdf_path: str | Path,
    *,
    excluded: set[int] | None = None,
    page_numbers: Sequence[int] | None = None,
    max_pages: int | None = None,
    fallback_dpi: float = 300.0,
    auto_dewarp: bool = True,
) -> Iterator[tuple[int, np.ndarray, float, float]]:
    """Yield (page_number_1based, gray_uint8, pdf_width_pt, pdf_height_pt) at native scan dpi.

    Filter before raster decoding. Extract plain JPEG 2000 bitmaps via PDFium without
    resampling, other scans via pypdf, and render composite pages at fallback_dpi.
    """
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    path = Path(pdf_path)
    excl = excluded or set()
    reader = PdfReader(str(path))
    pdfium_doc: pdfium.PdfDocument | None = None
    yielded = 0

    try:
        count = len(reader.pages)
        numbers = range(1, count + 1) if page_numbers is None else sorted(set(page_numbers))
        for num in numbers:
            if max_pages is not None and yielded >= max_pages:
                break
            if num in excl or not 1 <= num <= count:
                continue
            idx = num - 1
            page = reader.pages[idx]
            pdf_w = float(page.mediabox.width)
            pdf_h = float(page.mediabox.height)
            if min(pdf_w, pdf_h) < 50 or max(pdf_w, pdf_h) > 1500:
                continue

            gray: np.ndarray | None = None
            size = _simple_jpx_size(page)
            if size is not None:
                try:
                    if pdfium_doc is None:
                        pdfium_doc = pdfium.PdfDocument(path)
                    gray = _native_jpx_gray(pdfium_doc, idx, size)
                except (pdfium.PdfiumError, OSError, ValueError, IndexError, RuntimeError):
                    gray = None
            try:
                imgs = list(page.images) if gray is None else []
                if len(imgs) == 1:
                    pil_img = imgs[0].image
                    iw, ih = pil_img.size
                    # Check it is a full-page scan image (not a small figure on a vector page)
                    if iw >= 600 and ih >= 800:
                        gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)
            except (OSError, ValueError, KeyError, NotImplementedError):
                gray = None

            if gray is None:
                if pdfium_doc is None:
                    pdfium_doc = pdfium.PdfDocument(path)
                p = pdfium_doc[idx]
                try:
                    bmp = p.render(scale=fallback_dpi / 72.0, grayscale=True)
                    try:
                        gray = np.array(bmp.to_numpy(), dtype=np.uint8)
                        if gray.ndim == 3:
                            gray = gray[:, :, 0]
                    finally:
                        bmp.close()
                finally:
                    p.close()

            if auto_dewarp and gray is not None:
                gray, _dw = dewarp_page_if_curved(gray)

            yield num, gray, pdf_w, pdf_h
            yielded += 1
    finally:
        if pdfium_doc is not None:
            pdfium_doc.close()


def measure_page_array(
    gray: np.ndarray,
    page_number: int = 1,
    *,
    pdf_width_pt: float | None = None,
    pdf_height_pt: float | None = None,
) -> tuple[PageMeasureObs, list[_LineSample]]:
    """Run S2 subpixel measurement on a single grayscale page array."""
    h, w = gray.shape
    lines, skew = _extract_page_lines(gray, page_number)
    if not lines:
        return (
            PageMeasureObs(
                page_number=page_number,
                width_px=w,
                height_px=h,
                pdf_width_pt=pdf_width_pt,
                pdf_height_pt=pdf_height_pt,
                skew_deg=round(skew, 4),
                n_lines=0,
            ),
            [],
        )

    pitches = np.array([s.pitch_px for s in lines], dtype=np.float64)
    body_pitch = _dense_mode(pitches, rel_window=0.045)
    body_lines = (
        [s for s in lines if body_pitch is not None and abs(s.pitch_px - body_pitch) <= 0.05 * body_pitch]
        if body_pitch is not None
        else lines
    )
    leadings = _subpixel_leadings_from_lines(body_lines, body_pitch) if body_pitch else []
    body_leading = float(np.median(leadings)) if leadings else None
    body_ink_h = float(np.median([s.ink_height for s in body_lines])) if body_lines else None

    full_left: float | None = None
    full_right: float | None = None
    est_m: int | None = None
    if body_pitch is not None and len(body_lines) >= 4:
        lefts = np.array([s.left for s in body_lines], dtype=np.float64)
        rights = np.array([s.right for s in body_lines], dtype=np.float64)
        full_left = _dense_mode_abs(lefts, 0.5 * body_pitch)
        full_right = _dense_mode_abs(rights, 0.5 * body_pitch)
        if body_leading is not None and len(body_lines) >= 10:
            ys = sorted(s.centroid_y for s in body_lines)
            span_y = ys[-1] - ys[0]
            if span_y > 0.55 * h:
                est_m = round(span_y / body_leading) + 1

    obs = PageMeasureObs(
        page_number=page_number,
        width_px=w,
        height_px=h,
        pdf_width_pt=round(pdf_width_pt, 3) if pdf_width_pt is not None else None,
        pdf_height_pt=round(pdf_height_pt, 3) if pdf_height_pt is not None else None,
        skew_deg=round(skew, 4),
        n_lines=len(lines),
        body_pitch_px=round(body_pitch, 4) if body_pitch is not None else None,
        body_leading_px=round(body_leading, 4) if body_leading is not None else None,
        body_ink_height_px=round(body_ink_h, 4) if body_ink_h is not None else None,
        full_left_px=round(full_left, 3) if full_left is not None else None,
        full_right_px=round(full_right, 3) if full_right is not None else None,
        estimated_lines_per_page=est_m,
    )
    return obs, lines


def _build_cluster(
    cluster_id: str,
    role_hint: str,
    lines: list[_LineSample],
) -> StyleClusterObs:
    pitches = [s.pitch_px for s in lines]
    ink_hs = [s.ink_height for s in lines]
    pitch_est = _scalar_estimate(pitches, seed=1)
    ink_est = _scalar_estimate(ink_hs, seed=2)

    # Group by page to compute subpixel leadings within this style cluster
    by_page: dict[int, list[_LineSample]] = {}
    for s in lines:
        by_page.setdefault(s.page_number, []).append(s)

    all_leadings: list[float] = []
    for p_lines in by_page.values():
        all_leadings.extend(_subpixel_leadings_from_lines(p_lines, pitch_est.median))

    leading_est = _scalar_estimate(all_leadings, seed=3) if len(all_leadings) >= 3 else None
    pages_sorted = sorted(by_page.keys())
    return StyleClusterObs(
        cluster_id=cluster_id,
        role_hint=role_hint,  # type: ignore[arg-type]
        char_pitch_px=pitch_est,
        leading_px=leading_est,
        ink_height_px=ink_est,
        n_lines=len(lines),
        n_pages=len(pages_sorted),
        sample_pages=pages_sorted[:20],
    )


def _compute_parity_margins(
    body_lines: list[_LineSample],
    body_pitch_px: float,
    parity: int,
) -> MarginParityObs | None:
    """Compute subpixel odd (parity=1) or even (parity=0) full-line text boundaries."""
    subset = [s for s in body_lines if (s.page_number % 2) == parity]
    if len(subset) < 6:
        return None
    lefts = np.array([s.left for s in subset], dtype=np.float64)
    rights = np.array([s.right for s in subset], dtype=np.float64)

    # Flush-left mode (excludes 2-em paragraph indents) and flush-right mode (excludes short ends)
    left_mode = _dense_mode_abs(lefts, 0.45 * body_pitch_px)
    right_mode = _dense_mode_abs(rights, 0.45 * body_pitch_px)
    if left_mode is None or right_mode is None:
        return None

    tol = 0.45 * body_pitch_px
    full = [
        s for s in subset if abs(s.left - left_mode) <= tol and abs(s.right - right_mode) <= tol
    ]
    if len(full) < 4:
        return None

    return MarginParityObs(
        left_px=_scalar_estimate([s.left for s in full], seed=10 + parity),
        right_px=_scalar_estimate([s.right for s in full], seed=20 + parity),
        width_px=_scalar_estimate([s.right - s.left for s in full], seed=30 + parity),
        n_pages=len({s.page_number for s in full}),
    )


def measure_book(
    pdf_path: str | Path,
    *,
    excluded: Sequence[int] = (),
    max_pages: int | None = None,
    fallback_dpi: float = 300.0,
) -> BookMeasurement:
    """Run S2 full-resolution subpixel measurement across a scanned PDF book."""
    path = Path(pdf_path)
    excl_set = set(excluded)
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    total_pages = len(PdfReader(str(path)).pages)

    page_obs_list: list[PageMeasureObs] = []
    all_lines: list[_LineSample] = []
    widths_px: list[float] = []
    heights_px: list[float] = []
    scale_hints: list[float] = []

    for num, gray, pdf_w, pdf_h in iter_native_pages(
        path, excluded=excl_set, max_pages=max_pages, fallback_dpi=fallback_dpi
    ):
        obs, lines = measure_page_array(
            gray, page_number=num, pdf_width_pt=pdf_w, pdf_height_pt=pdf_h
        )
        page_obs_list.append(obs)
        all_lines.extend(lines)
        widths_px.append(float(obs.width_px))
        heights_px.append(float(obs.height_px))
        if pdf_w > 0 and obs.width_px > 0:
            scale_hints.append(pdf_w / obs.width_px)

    page_w_est = _scalar_estimate(widths_px, seed=101)
    page_h_est = _scalar_estimate(heights_px, seed=102)
    scale_hint = round(float(np.median(scale_hints)), 6) if scale_hints else None

    if not all_lines:
        return BookMeasurement(
            source_path=str(path),
            source_sha256=file_hash(path),
            page_count=total_pages,
            measured_pages=len(page_obs_list),
            excluded_pages=sorted(excl_set),
            page_width_px=page_w_est,
            page_height_px=page_h_est,
            pdf_scale_hint_pt_per_px=scale_hint,
            pages=page_obs_list,
        )

    # 1. Primary body style cluster (densest char_pitch_px mode across all measured lines)
    all_pitches = np.array([s.pitch_px for s in all_lines], dtype=np.float64)
    body_mode = _dense_mode(all_pitches, rel_window=0.035)
    assert body_mode is not None
    body_lines = [s for s in all_lines if abs(s.pitch_px - body_mode) <= 0.045 * body_mode]
    body_cluster = _build_cluster("body", "body", body_lines)

    # 2. Secondary recurring styles (footnotes, quotes, headings)
    # Universal publishing principle: real secondary sizes differ from body by >= 10%
    # (e.g. 小五/五号 = 0.857, 六号/五号 = 0.714, 四号/五号 = 1.333); the band [0.90, 1.16]
    # around body pitch is punctuation compression or justification stretch, NOT a new font size.
    remaining = [
        s
        for s in all_lines
        if s.pitch_px < 0.90 * body_mode or s.pitch_px > 1.16 * body_mode
    ]
    secondary_clusters: list[StyleClusterObs] = []
    sec_idx = 0
    while len(remaining) >= 8 and sec_idx < 3:
        rem_pitches = np.array([s.pitch_px for s in remaining], dtype=np.float64)
        sec_mode = _dense_mode(rem_pitches, rel_window=0.040)
        if sec_mode is None:
            break
        sec_lines = [s for s in remaining if abs(s.pitch_px - sec_mode) <= 0.045 * sec_mode]
        sec_pages = {s.page_number for s in sec_lines}
        if len(sec_lines) < 8 or len(sec_pages) < 2:
            remaining = [s for s in remaining if abs(s.pitch_px - sec_mode) > 0.055 * sec_mode]
            continue

        # Check cluster tightness, ink-height proportionality, and multi-line leading coherence
        sec_arr = np.array([s.pitch_px for s in sec_lines], dtype=np.float64)
        rel_mad = float(np.median(np.abs(sec_arr - sec_mode))) / sec_mode
        sec_ink_med = float(np.median([s.ink_height for s in sec_lines]))
        pitch_ratio = sec_mode / body_mode
        ink_ratio = sec_ink_med / max(body_cluster.ink_height_px.median, 1.0)
        ink_consistent = abs(ink_ratio - pitch_ratio) <= 0.11

        if rel_mad <= 0.022 and ink_consistent:
            role = "footnote" if sec_mode < 0.90 * body_mode else "heading"
            cand_cluster = _build_cluster(f"secondary_{sec_idx + 1}", role, sec_lines)
            # Smaller secondary styles (footnotes/quotes) must appear as multi-line blocks with
            # measurable leading (rejects scattered math/numeric noise lines with no block structure)
            has_block_evidence = (
                role == "heading"
                or (cand_cluster.leading_px is not None and cand_cluster.leading_px.n_samples >= 4)
            )
            if has_block_evidence:
                sec_idx += 1
                secondary_clusters.append(cand_cluster)
        remaining = [s for s in remaining if abs(s.pitch_px - sec_mode) > 0.055 * sec_mode]

    # 3. Odd/even full-line margins
    margins_odd = _compute_parity_margins(body_lines, body_cluster.char_pitch_px.median, parity=1)
    margins_even = _compute_parity_margins(body_lines, body_cluster.char_pitch_px.median, parity=0)

    # 4. Full-page body line count m
    m_vals = [
        float(p.estimated_lines_per_page)
        for p in page_obs_list
        if p.estimated_lines_per_page is not None
    ]
    lines_per_page_est: ScalarEstimate | None = None
    if len(m_vals) >= 3:
        # Full pages sit at the upper mode (chapter starts/ends have fewer lines)
        arr_m = np.asarray(m_vals, dtype=np.float64)
        hi_cut = float(np.percentile(arr_m, 65))
        dense_m = arr_m[arr_m >= hi_cut - 1.0]
        lines_per_page_est = _scalar_estimate(dense_m.tolist(), seed=40)

    return BookMeasurement(
        source_path=str(path),
        source_sha256=file_hash(path),
        page_count=total_pages,
        measured_pages=len(page_obs_list),
        excluded_pages=sorted(excl_set),
        page_width_px=page_w_est,
        page_height_px=page_h_est,
        pdf_scale_hint_pt_per_px=scale_hint,
        body_cluster=body_cluster,
        secondary_clusters=secondary_clusters,
        margins_odd=margins_odd,
        margins_even=margins_even,
        lines_per_page=lines_per_page_est,
        pages=page_obs_list,
    )
