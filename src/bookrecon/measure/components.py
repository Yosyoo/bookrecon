"""Measured design evidence. A model decides which observations are components."""

import itertools

import cv2
import numpy as np


def color(pixels):
    return "#" + "".join(f"{int(v):02x}" for v in np.median(pixels, axis=0)[::-1])


def ink_color(image, rect, scale):
    x, y, r, b = [max(0, round(v * scale)) for v in rect]
    pixels = image[y:b, x:r].reshape(-1, 3)
    if not len(pixels):
        raise ValueError("empty measurement")
    dark = pixels.mean(1)
    return color(pixels[dark <= np.percentile(dark, 8)])


def components(image, assets, scale):
    """Look for uniform tinted surfaces and line segments independent of text."""
    h, w = image.shape[:2]
    if scale <= 0:
        raise ValueError("invalid scale")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.ones((h, w), np.uint8)
    for x, y, a, b in assets.values():
        mask[
            max(0, round(y * scale)) : round((y + b) * scale),
            max(0, round(x * scale)) : round((x + a) * scale),
        ] = 0
    chroma = np.ptp(image, axis=2)
    surface = ((chroma >= 6) & (gray > 190)).astype(np.uint8) * mask
    line = ((gray < 218) | (chroma >= 42)).astype(np.uint8) * mask
    line = cv2.morphologyEx(line, cv2.MORPH_OPEN, np.ones((1, max(3, w // 10 | 1)), np.uint8))

    def extract(binary, kind):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        found = []
        for i in range(1, count):
            x, y, a, b, area = map(int, stats[i])
            if kind == "panel":
                if area < w * h * 0.02 or area < 0.4 * a * b or min(a, b) < min(h, w) * 0.04:
                    continue
            elif a < 30 * b or b > 3 * scale:
                continue
            px = image[y : y + b, x : x + a][labels[y : y + b, x : x + a] == i]
            if kind == "panel" and np.max(np.std(px, axis=0)) > 12:
                continue
            found.append(
                {"box": [round(v / scale, 2) for v in (x, y, x + a, y + b)], "fill": color(px)}
            )
        return found[:24]

    return {"panels": extract(surface, "panel"), "rules": extract(line, "rule")}


def matrix_columns(latex: str) -> list[list[int]]:
    """Count explicit cells per row of simple LaTeX matrices, without inferring content."""
    import re

    counts = []
    for match in re.finditer(
        r"\\begin\{([bpvBV]?matrix)\}((?:(?!\\begin\{).)*?)\\end\{\1\}", latex, re.DOTALL
    ):
        rows = re.split(r"\\\\", match[2])
        counts.append([1 + len(re.findall(r"(?<!\\)&", row)) for row in rows if row.strip()])
    return counts


def field_gap(left, right):
    """Horizontal whitespace between two fragments sharing a baseline band."""
    overlap = min(left[3], right[3]) - max(left[1], right[1])
    height = min(left[3] - left[1], right[3] - right[1])
    if height > 0 and overlap >= height / 2 and right[0] > left[2]:
        return right[0] - left[2]
    return None


def field_evidence(regions, rows, em):
    """Offer paired fragments, never decide whether they form a semantic pair."""
    hints = []
    for region, _, _, observations in regions:
        for (a, _), (b, _) in itertools.pairwise(observations):
            left, right = rows[a - 1], rows[b - 1]
            gap = field_gap(left, right)
            if gap and gap >= em / 2:
                hints.append(
                    [region, a, b, round(gap / em, 2), round((right[0] - left[0]) / em, 2)]
                )
    return hints
