"""Pixel-level inline decoration detection (wavy underlines `\\uwave`, explicit spacing gaps).

Detects visual inline emphasis directly from the scanned ink signal underneath each physical line
rather than relying on OCR models to hallucinate or remember markup tags.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectedUnderlineSpan:
    kind: str  # "uwave" | "uline"
    x0_px: float
    x1_px: float
    phrase: str
    zero_crossings: int
    amplitude_px: float


def detect_line_underlines(
    ink_density: np.ndarray,
    words: list,
    *,
    body_pitch_px: float,
    next_line_y0_px: float | None = None,
) -> list[DetectedUnderlineSpan]:
    """Inspect the strip directly beneath a line's baseline to detect wavy/straight underlines.

    Purely physical signal processing:
      - Searches `y in [line_bot, min(next_line_y0 - 2, line_bot + 0.42 * body_pitch)]`
      - Finds thin horizontal ink runs of width >= 1.45 * body_pitch_px
      - Measures detrended vertical centroid oscillation: >= 3 zero-crossings & peak-to-peak
        amplitude in [0.85, 6.5] px => wavy underline (`uwave`).
    """
    if not words or body_pitch_px < 10.0:
        return []
    h, w = ink_density.shape
    line_x0 = max(0, math.floor(min(sl.x0 for sl in words)) - 2)
    line_x1 = min(w, math.ceil(max(sl.x1 for sl in words)) + 2)
    # Use the median bottom of CJK ideographs (or all slots) so tall math descenders don't push the strip down
    slot_y1s = [sl.y1 for sl in words if (sl.y1 - sl.y0) <= 1.35 * body_pitch_px]
    if not slot_y1s:
        slot_y1s = [sl.y1 for sl in words]
    line_bot = float(np.percentile(slot_y1s, 65))

    y_start = max(0, math.floor(line_bot) - 1)
    y_end = min(h, math.ceil(line_bot + 0.44 * body_pitch_px))
    if next_line_y0_px is not None and next_line_y0_px > y_start + 5:
        y_end = min(y_end, math.floor(next_line_y0_px))
    if y_end - y_start < 4 or line_x1 - line_x0 < int(1.5 * body_pitch_px):
        return []

    strip = ink_density[y_start:y_end, line_x0:line_x1]
    sh, _sw = strip.shape
    # Exclude top 1px contact with character bottom when detecting detached underline support
    sub = strip[1:, :] if sh > 4 else strip
    bw = (sub >= 0.25).astype(np.uint8)
    if int(bw.sum()) < int(1.5 * body_pitch_px):
        return []

    # Reject columns that are merely vertical strokes descending continuously from the character above
    # (true underlines leave a small white/light gap at the top row or stay thin throughout)
    col_has_ink = (bw.max(axis=0) > 0).astype(np.uint8)
    # Close tiny 1-3px horizontal breaks in scanned wavy lines
    k_close = max(3, min(7, round(0.14 * body_pitch_px)))
    closed = cv2.morphologyEx(
        col_has_ink.reshape(1, -1),
        cv2.MORPH_CLOSE,
        np.ones((1, k_close), dtype=np.uint8),
    ).ravel()

    # Extract contiguous horizontal ink runs
    diff = np.diff(np.concatenate(([0], closed, [0])))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    spans: list[DetectedUnderlineSpan] = []
    min_run_w = max(24.0, 1.45 * body_pitch_px)
    ys_idx = np.arange(sub.shape[0], dtype=np.float32)[:, None]

    for rs, re_idx in zip(starts, ends, strict=False):
        run_w = float(re_idx - rs)
        if run_w < min_run_w:
            continue
        seg = sub[:, rs:re_idx]
        seg_bw = bw[:, rs:re_idx]
        col_sums = seg.sum(axis=0)
        valid = col_sums > 0.20
        if int(valid.sum()) < int(0.65 * run_w):
            continue

        # Check mean ink thickness per column (underlines are thin: <= 0.26 * body_pitch_px)
        col_thick = seg_bw[:, valid].sum(axis=0)
        if float(np.median(col_thick)) > max(5.0, 0.26 * body_pitch_px):
            continue

        # Detrended vertical centroid curve y_c(x)
        xs_v = np.nonzero(valid)[0].astype(np.float32)
        yc_v = (ys_idx * seg[:, valid]).sum(axis=0) / np.maximum(col_sums[valid], 1e-5)
        if len(xs_v) < 12:
            continue
        slope, intercept = np.polyfit(xs_v, yc_v, 1)
        detrend = yc_v - (slope * xs_v + intercept)
        # Mild 3-tap smoothing to suppress single-pixel scanner jitter
        if len(detrend) >= 5:
            detrend = np.convolve(detrend, [0.25, 0.5, 0.25], mode="same")
        amp = float(np.percentile(detrend, 95) - np.percentile(detrend, 5))
        # Count sign changes across a small deadband (0.18 px) to avoid flat-line noise
        signs = np.sign(np.where(np.abs(detrend) >= 0.18, detrend, 0.0))
        nz_signs = signs[signs != 0]
        zc = int(np.sum(nz_signs[1:] * nz_signs[:-1] < 0)) if len(nz_signs) >= 2 else 0

        # Scale wavy-underline amplitude bounds proportionally to glyph pitch (DPI-independent!)
        amp_min = max(0.55, 0.022 * body_pitch_px)
        amp_max = max(4.0, 0.17 * body_pitch_px)
        if zc >= 3 and amp_min <= amp <= amp_max:
            kind = "uwave"
        else:
            continue

        abs_x0 = float(line_x0 + rs)
        abs_x1 = float(line_x0 + re_idx)
        # Map horizontal extent onto WordSlots whose centers lie inside the wavy underline
        covered_chars = [
            sl.char
            for sl in words
            if (abs_x0 - 0.15 * body_pitch_px) <= 0.5 * (sl.x0 + sl.x1) <= (abs_x1 + 0.15 * body_pitch_px)
        ]
        phrase = "".join(covered_chars).strip("，。、；：！？（）().,;: ")
        if len(phrase) >= 2:
            spans.append(
                DetectedUnderlineSpan(
                    kind=kind,
                    x0_px=abs_x0,
                    x1_px=abs_x1,
                    phrase=phrase,
                    zero_crossings=zc,
                    amplitude_px=round(amp, 2),
                )
            )
    return spans


def inject_wavy_underlines_into_text(
    text: str,
    spans: list[DetectedUnderlineSpan],
) -> str:
    """Wrap visually detected wavy-underlined phrases with `\\uwave{...}` outside math delimiters."""
    if not spans or not text:
        return text
    out = text
    for sp in spans:
        if sp.kind != "uwave" or not sp.phrase:
            continue
        if rf"\uwave{{{sp.phrase}}}" in out:
            continue
        # Only replace occurrences OUTSIDE `$...$` math spans and outside existing `\uwave{...}`
        parts = re.split(r"(\$[^$]*\$|\\uwave\{[^{}]*\})", out)
        replaced = False
        for i in range(0, len(parts), 2):
            if sp.phrase in parts[i]:
                parts[i] = parts[i].replace(sp.phrase, rf"\uwave{{{sp.phrase}}}", 1)
                replaced = True
                break
        if replaced:
            out = "".join(parts)
    return out


def format_text_with_explicit_gaps(
    text: str,
    explicit_gaps: list[tuple[int, float]] | list[list[float]],
    *,
    min_gap_bp: float,
    sep: str = "  ",
) -> str:
    """Re-insert explicit wide horizontal gaps (e.g. `第二节  数列的极限`, `表2-2  1940—1949`) cleanly."""
    if not explicit_gaps or not text or "$" in text:
        return text
    # Sort descending so character indices stay valid while inserting
    valid_indices = sorted(
        {
            int(g[0])
            for g in explicit_gaps
            if len(g) >= 2 and float(g[1]) >= min_gap_bp and 0 < int(g[0]) < len(text)
        },
        reverse=True,
    )
    if not valid_indices:
        return text
    out = text
    for idx in valid_indices:
        if out[idx - 1].isspace() or out[idx].isspace():
            continue
        out = out[:idx] + sep + out[idx:]
    return out
