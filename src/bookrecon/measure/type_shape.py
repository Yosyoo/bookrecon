"""Strip-level registration for type evidence only. No positions enter typesetting."""

import cv2
import numpy as np

from ..solver.imprint import trimmed


def strip_shape(scan, rendered):
    """Profile over a small common blur and bounded local spacing drift.

    Use overlapping windows twice the ink height, not OCR character boxes.
    The energy of both sides enters the score so a faint substitute cannot win
    just by reducing black pixels. Return raw and registered discrepancies.
    """
    left, _ = trimmed(scan)
    right, _ = trimmed(rendered)
    h = 32
    w = round(left.shape[1] * h / len(left))
    if not 2 * h <= w <= 4096:
        raise ValueError("unusable strip aspect ratio")
    a, b = [cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA) for m in (left, right)]
    width = 2 * h
    starts = list(range(0, w - width + 1, h))
    if starts[-1] != w - width:
        starts.append(w - width)
    variants = []
    for blur in (0, 0.8, 1.6):
        target = cv2.GaussianBlur(b, (0, 0), blur) if blur else b
        pad = cv2.copyMakeBorder(target, 2, 2, 6, 6, cv2.BORDER_CONSTANT, value=0)
        scores = []
        for x in starts:
            patch = a[:, x : x + width]
            energy = float((patch * patch).sum())
            if energy < 1:
                continue
            region = pad[:, x : x + width + 12]
            corr = cv2.matchTemplate(region, patch, cv2.TM_CCORR)
            integral = cv2.integral(region * region)
            squared = (
                integral[h:, width:]
                - integral[h:, :-width]
                - integral[:-h, width:]
                + integral[:-h, :-width]
            )
            sim = 2 * corr / (energy + squared)
            j, i = np.unravel_index(sim.argmax(), sim.shape)
            scores.append([sim[j, i], sim[2, 6], abs(i - 6)])
        if scores:
            avg, raw, drift = np.mean(scores, axis=0)
            variants.append((1 - float(avg), 1 - float(raw), float(drift) / h, blur))
    if not variants:
        raise ValueError("no measurable windows")
    residual, unregistered, drift, blur = min(variants)
    return {"shape": max(0, residual), "unregistered": max(0, unregistered), "drift": drift, "blur": blur}
