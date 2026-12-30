"""Independent OCR-anchored page and geometry scoring. No model groups or order."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pdfplumber

from .render import norm
from .scan import read, write


def windows(chars, index, k=5):
    for i in range(len(chars) - k + 1):
        run = chars[i : i + k]
        index["".join(r[0] for r in run)].append(run[k // 2][1:])


def references(d, ns):
    index = defaultdict(list)
    for j, n in enumerate(ns):
        for x, y, u, v, t, _ in read(d / str(n) / "ocr.json")["rows"]:
            s = norm(t)
            windows(
                [(c, j, x + (i + 0.5) * (u - x) / len(s), (y + v) / 2) for i, c in enumerate(s)],
                index,
            )
    return {k: v[0] for k, v in index.items() if len(v) == 1}


def score(anchors, pdf):
    index = defaultdict(list)
    with pdfplumber.open(pdf) as doc:
        for i, page in enumerate(doc.pages):
            chars = [
                (c, i, (r["x0"] + r["x1"]) / 2, (r["top"] + r["bottom"]) / 2)
                for r in page.chars
                for c in norm(r["text"])
            ]
            windows(chars, index)
    delta = defaultdict(list)
    found = 0
    for k, (j, x, y) in anchors.items():
        if len(index[k]) == 1:
            found += 1
            p, u, v = index[k][0]
            if p == j:
                delta[j].append([x - u, y - v])
    error = [
        float(e)
        for rows in delta.values()
        for e in np.linalg.norm(np.array(rows) - np.median(rows, axis=0), axis=1)
    ]
    return {
        "anchors": len(anchors),
        "found": found,
        "same": len(error),
        "within_5pt": sum(e <= 5 for e in error),
        "median_pt": float(np.median(error)) if error else None,
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for k, m in read(root / "split.json").items():
        d = root / k
        ref = references(d, m["target"])
        write(
            d / "anchors.json", {p.parent.name: score(ref, p) for p in sorted(d.glob("*/flow.pdf"))}
        )
