"""Compare actual impressions of a flowing design, independent of OCR character positions."""

from dataclasses import dataclass

import cv2
import numpy as np


def ink(gray):
    """Estimate local contrast against the paper without equating darkness with weight."""
    paper = float(np.percentile(gray, 90))
    pigment = np.maximum(0, paper - gray.astype(np.float32))
    contrast = float(np.percentile(pigment, 99))
    if contrast < 5:
        raise ValueError("no measurable contrast")
    return np.minimum(pigment / contrast, 1.0), contrast


def trimmed(gray):
    pigment, contrast = ink(gray)
    y, x = np.where(pigment > 0.35)
    if len(y) < 8:
        raise ValueError("insufficient ink")
    return pigment[y.min() : y.max() + 1, x.min() : x.max() + 1], contrast


def face_distance(scan, render):
    """Compare shape in a common ink box, profiling over mild scanner blur.

    Logical dimensions are deliberately returned separately. Resampling is
    restricted to this measurement, never the typeset output.
    """
    a, strength = trimmed(scan)
    b, _ = trimmed(render)
    density = float(b.mean() - a.mean())
    b = cv2.resize(b, a.shape[::-1], interpolation=cv2.INTER_AREA)
    trials = []
    for blur in (0, 0.025, 0.05):
        sample = cv2.GaussianBlur(b, (0, 0), blur * len(a)) if blur else b
        # Absolute error can reward an almost blank specimen when character
        # shapes disagree. Normalize by the energy of BOTH impressions.
        trials.append((1 - similarity(a, sample), blur, float(np.mean(np.abs(a - sample)))))
    residual, blur, _ = min(trials)
    return {
        "shape": residual,
        "blur": blur,
        "contrast": strength,
        "density_delta": density,
        "absolute": min(v[2] for v in trials),
    }


def similarity(a, b):
    return float(2 * np.sum(a * b) / max(float(np.sum(a * a) + np.sum(b * b)), 1e-6))


@dataclass
class Impression:
    target: np.ndarray
    mask: np.ndarray
    em: float

    @classmethod
    def observe(cls, gray, rectangles, em):
        mask = np.zeros_like(gray, dtype=bool)
        for x, y, r, b in rectangles:
            mask[max(0, int(y)) : int(np.ceil(b)), max(0, int(x)) : int(np.ceil(r))] = True
        if not mask.any() or em <= 0:
            raise ValueError("empty observation")
        target = np.zeros_like(gray, dtype=np.float32)
        target[mask] = ink(gray[mask])[0]
        return cls(target, mask, em)

    def pitch(self, expected):
        """Local peak of the vertical autocorrelation, in pixels. Abstain on weak repeats."""
        rows = self.target.sum(1)
        if len(rows) < 4 * expected:
            return None
        autocorr = np.correlate(rows - rows.mean(), rows - rows.mean(), mode="full")[
            len(rows) - 1 :
        ]
        lo, hi = round(expected * 0.8), round(expected * 1.2)
        if lo < 2 or hi <= lo:
            return None
        peak = int(np.argmax(autocorr[lo : hi + 1])) + lo
        if peak in (lo, hi) or autocorr[peak] < 0.25 * autocorr[0]:
            return None
        a, b, c = map(float, autocorr[peak - 1 : peak + 2])
        if b <= max(a, c):
            return None
        return peak + 0.5 * (a - c) / (a - 2 * b + c)

    def compare(self, gray):
        """One bounded translation per page, shared across all regions.

        Estimate it from coarse ink correlation. Do not align individual lines,
        clip shifted text at mask edges, or reward a candidate for losing ink.
        """
        if gray.shape != self.target.shape:
            raise ValueError("page geometry changed")
        candidate = np.zeros_like(self.target)
        candidate[self.mask] = ink(gray[self.mask])[0]
        a = self.target
        radius = max(1, round(self.em * 0.6))
        sigma = max(0.5, self.em / 10)

        def smooth(item):
            return cv2.GaussianBlur(item, (0, 0), sigma)

        pad = ((radius, radius),) * 2
        scores = cv2.matchTemplate(np.pad(smooth(a), pad), smooth(candidate), cv2.TM_CCORR)
        x, y = cv2.minMaxLoc(scores)[3]
        dy, dx = y - radius, x - radius
        # Zero padding prevents wraparound, preserving all foreground mass.
        a = np.pad(a, pad)
        b = np.roll(np.pad(candidate, pad), (dy, dx), axis=(0, 1))
        profile = similarity(a.sum(1), b.sum(1))
        coarse = similarity(smooth(a), smooth(b))
        fine = similarity(a, b)
        return {
            "loss": 1 - (profile + coarse + fine) / 3,
            "projection": profile,
            "coarse": coarse,
            "detail": fine,
            "shift_px": [dx, dy],
        }
