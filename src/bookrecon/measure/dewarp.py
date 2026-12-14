"""Curvature-gated curved-page dewarping via local CPU ONNX `UVDoc` (Apache 2.0).

Design principles:
  1. Zero-damage fast gate (`estimate_page_baseline_curvature`, ~3ms CPU): measures median
     quadratic-smoothed baseline sagitta-to-width ratio across horizontal text lines.
     Flat flatbed scans (`curvature < 0.0022`) bypass neural inference completely (0 pixel loss).
  2. Verified rectification (`dewarp_page_if_curved`): when a page is genuinely curved
     (photographed / thick-spine warp), runs `UVDoc` ONNX (~90ms CPU at full resolution) and
     accepts the output ONLY when post-dewarp baseline curvature drops by >= 15%.
  3. Graceful offline fallback: weights live under gitignored `models/uvdoc/uvdoc.onnx`
     (override/disable via `BOOKRECON_UVDOC_ONNX_DIR` or `BOOKRECON_DISABLE_DEWARP=1`).
     When unavailable, returns the original image untouched.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel

DEFAULT_CURVATURE_THRESHOLD = 0.0022
DEFAULT_MIN_IMPROVEMENT_RATIO = 0.85


class DewarpResult(BaseModel):
    """Telemetry returned by `dewarp_page_if_curved`."""

    applied: bool = False
    before_curvature: float = 0.0
    after_curvature: float = 0.0
    lines_measured: int = 0
    reason: str = "flat_skip"


def _find_uvdoc_model_path() -> Path | None:
    """Locate `uvdoc.onnx` (or `inference.onnx`). Authoritative env override via `BOOKRECON_UVDOC_ONNX_DIR`."""
    if os.environ.get("BOOKRECON_DISABLE_DEWARP", "").strip().lower() in ("1", "true", "yes"):
        return None

    if "BOOKRECON_UVDOC_ONNX_DIR" in os.environ:
        env_val = os.environ["BOOKRECON_UVDOC_ONNX_DIR"].strip()
        if not env_val:
            return None
        p = Path(env_val)
        if p.is_file():
            return p
        for fname in ("uvdoc.onnx", "inference.onnx", "UVDoc_infer.onnx"):
            cand = p / fname
            if cand.is_file():
                return cand
        return None

    repo_root = Path(__file__).resolve().parents[3]
    for base in (repo_root / "models" / "uvdoc", Path.cwd() / "models" / "uvdoc"):
        for fname in ("uvdoc.onnx", "inference.onnx", "UVDoc_infer.onnx"):
            cand = base / fname
            if cand.is_file():
                return cand
    return None


def estimate_page_baseline_curvature(
    gray: np.ndarray,
    *,
    max_width: int = 1000,
    min_lines: int = 4,
) -> tuple[float, int]:
    """Pure-CV baseline curvature estimator returning `(median_sagitta_ratio, lines_measured)`.

    Downscales large pages to `max_width` for ~3ms latency, links characters horizontally into
    text-line bands, tracks median vertical ink centroids across 14 horizontal slices, fits a
    smooth quadratic residual over the linear baseline, and computes `sagitta / line_width`.
    """
    if gray is None or gray.size == 0 or gray.ndim < 2:
        return 0.0, 0
    g = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
    h, w = g.shape[:2]
    if w < 120 or h < 120:
        return 0.0, 0
    if w > max_width:
        scale = max_width / float(w)
        g = cv2.resize(g, (max_width, max(64, round(h * scale))), interpolation=cv2.INTER_AREA)
        h, w = g.shape[:2]

    paper = float(np.percentile(g, 92))
    ink = (g.astype(np.float32) < max(50.0, paper - 25.0)).astype(np.uint8)

    k_w = max(12, int(0.025 * w))
    conn = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 3)))
    n_lbl, _labels, stats, _centroids = cv2.connectedComponentsWithStats(conn, connectivity=8)

    curvs: list[float] = []
    n_bins = 14
    for i in range(1, n_lbl):
        x, y, cw, ch, _area = (int(v) for v in stats[i])
        if cw < int(0.30 * w) or cw > int(0.94 * w) or ch < 5 or ch > int(0.10 * h):
            continue
        sub = ink[y : y + ch, x : x + cw]
        xs: list[float] = []
        ys: list[float] = []
        for b in range(n_bins):
            bx0 = int(b * cw / n_bins)
            bx1 = int((b + 1) * cw / n_bins)
            ry, _rx = np.where(sub[:, bx0:bx1] > 0)
            if len(ry) >= 3:
                xs.append(0.5 * (bx0 + bx1))
                ys.append(float(np.median(ry)))
        if len(xs) < 8:
            continue
        xs_a = np.asarray(xs, dtype=np.float64)
        ys_a = np.asarray(ys, dtype=np.float64)
        # Detrend tilt (linear) then fit quadratic bow to suppress ascender/descender jitter
        p1 = np.polyfit(xs_a, ys_a, 1)
        resid = ys_a - np.polyval(p1, xs_a)
        p2 = np.polyfit(xs_a, resid, 2)
        smooth_r = np.polyval(p2, xs_a)
        sagitta = float(np.max(smooth_r) - np.min(smooth_r)) * 0.5
        curvs.append(sagitta / max(float(cw), 1.0))

    if len(curvs) < min_lines:
        return 0.0, len(curvs)
    return round(float(np.median(curvs)), 6), len(curvs)


class UVDocDewarper:
    """CPU ONNX wrapper for PaddlePaddle's Apache-2.0 `UVDoc` geometric unwarping model."""

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        self.model_path = model_path
        self._sess: Any = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._input_name: str = self._sess.get_inputs()[0].name

    def dewarp_gray(self, gray: np.ndarray) -> np.ndarray:
        """Dewarp a grayscale uint8 page image at full resolution via `UVDoc` ONNX."""
        if gray.ndim == 3:
            rgb = cv2.cvtColor(gray, cv2.COLOR_BGR2RGB)
        else:
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        orig_h, orig_w = rgb.shape[:2]
        inp = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        out = self._sess.run(None, {self._input_name: inp})[0]
        out_rgb = np.clip(out[0].transpose(1, 2, 0) * 255.0, 0.0, 255.0).astype(np.uint8)
        out_gray = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2GRAY)
        if out_gray.shape[:2] != (orig_h, orig_w):
            out_gray = cv2.resize(out_gray, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        return out_gray


@lru_cache(maxsize=1)
def get_onnx_uvdoc_dewarper() -> UVDocDewarper | None:
    """Return cached `UVDocDewarper` singleton, or `None` if ONNX runtime or weights are unavailable."""
    model_path = _find_uvdoc_model_path()
    if model_path is None:
        return None
    try:
        return UVDocDewarper(model_path)
    except Exception:  # noqa: BLE001
        return None


def dewarp_page_if_curved(
    gray: np.ndarray,
    *,
    curvature_threshold: float = DEFAULT_CURVATURE_THRESHOLD,
    min_improvement_ratio: float = DEFAULT_MIN_IMPROVEMENT_RATIO,
) -> tuple[np.ndarray, DewarpResult]:
    """Gate-checked page dewarping: skips flat scans untouched; applies & verifies `UVDoc` on curved scans."""
    if os.environ.get("BOOKRECON_DISABLE_DEWARP", "").strip().lower() in ("1", "true", "yes"):
        return gray, DewarpResult(applied=False, reason="disabled")

    before_c, n_lines = estimate_page_baseline_curvature(gray)
    if before_c < curvature_threshold or n_lines < 4:
        return gray, DewarpResult(
            applied=False,
            before_curvature=before_c,
            after_curvature=before_c,
            lines_measured=n_lines,
            reason="flat_skip",
        )

    dewarper = get_onnx_uvdoc_dewarper()
    if dewarper is None:
        return gray, DewarpResult(
            applied=False,
            before_curvature=before_c,
            after_curvature=before_c,
            lines_measured=n_lines,
            reason="model_unavailable",
        )

    try:
        dewarped = dewarper.dewarp_gray(gray)
        after_c, _ = estimate_page_baseline_curvature(dewarped)
        if after_c <= before_c * min_improvement_ratio:
            return dewarped, DewarpResult(
                applied=True,
                before_curvature=before_c,
                after_curvature=after_c,
                lines_measured=n_lines,
                reason="dewarped",
            )
        return gray, DewarpResult(
            applied=False,
            before_curvature=before_c,
            after_curvature=after_c,
            lines_measured=n_lines,
            reason="no_curvature_improvement",
        )
    except Exception:  # noqa: BLE001
        return gray, DewarpResult(
            applied=False,
            before_curvature=before_c,
            after_curvature=before_c,
            lines_measured=n_lines,
            reason="inference_error",
        )
