"""Joint typography hypotheses from noisy OCR measurements."""

from itertools import product

import numpy as np


def profile(f, mask):
    w, h, y, _, _, _x, _ = f[:, mask]
    width = np.percentile(w, 90)
    height = np.median(h[w > width / 2])
    gaps = np.diff(y)
    gaps = gaps[(gaps > height * 0.85) & (gaps < height * 2.5)]
    pitch = float(np.median(gaps)) if len(gaps) else height * 1.35
    return width, height, pitch


def grid(f, mask, indent):
    width, height, pitch = profile(f, mask)
    return np.array(
        list(
            product(
                [width + d * height for d in (-1, -0.5, 0, 0.5, 1)],
                np.arange(round(height * 1.3), round(height * 2.3) + 1) / 2,
                [-0.6, -0.3, 0, 0.3, 0.6],
                [pitch + d for d in (-1, -0.5, 0, 0.5, 1)],
                sorted({0, 1, 2, indent}),
            )
        ),
        dtype=float,
    )


def residual(f, hyp):
    w, h, _y, advance, spaces, _x, _c = f
    width, size, tracking, _pitch, indent = hyp.T[:, :, None]
    return (
        abs(w - advance * size - spaces * tracking) / size,
        abs(h / size - 1.15),
        abs(width - w) / size,
        abs(width - w - size * indent) / size,
    )


def loss(f, mask, hyp, a):
    # A wide fragment may be a complete line or the start of a paragraph.
    width, size, _t, pitch, indent = hyp.T
    w, _h, p = profile(f, mask)
    subset = f[:, mask & (f[0] > w * 0.5)]
    adv, box, _, _ = residual(subset, hyp)
    weights = subset[-1]
    return (
        np.average(np.minimum(adv, 2) + box, axis=1, weights=weights)
        + abs(width - w) / size
        + abs(pitch - p) / 1.5
        + abs(indent - a["indent"]) * 0.45
    )


def vote(f, hyp):
    # Predict near-full main-text fragments, including indented first lines.
    adv, box, end, start = residual(f, hyp)
    return (adv < 1.5) & (box < 0.3) & (np.minimum(end, start) < 0.8)


def select(pool, hyp):
    scores = {}
    for n, f in pool.items():
        prob = vote(f, hyp).mean(axis=0)
        # Expected pairwise disagreement, weighted by recognition confidence.
        scores[n] = float(np.sum(2 * prob * (1 - prob) * f[-1]))
    return scores
