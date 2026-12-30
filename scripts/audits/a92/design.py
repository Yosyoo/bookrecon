"""Discrete joint profile. The cheap pool contains OCR, never semantic labels."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import typst

from bookrecon.solver.ocr_profile import grid, loss, select
from bookrecon.typst_engine.literals import encode_typst_string_literal as quote

from .scan import read, write


def labels(a):
    return {i for g in a["groups"] if g["role"] == "body" for i in g["ids"]}


def font(rows):
    text = "".join(r[4] for r in rows)
    return (
        "Source Han Serif CN"
        if len(re.findall("[一-鿿]", text)) > len(text) / 4
        else "Libertinus Serif"
    )


def features(rows, family):
    # Actual typographic advances at unit size, prior to justification.
    items = ",".join(quote(r[4]) for r in rows)
    src = f"#set text(font: {quote(family)},size: 1pt)\n#context {{ for s in ({items},) {{ metadata(measure(text(s)).width.pt()) }} }}"
    adv = json.loads(typst.query(src.encode(), "metadata", font_paths=["fonts"]))
    x, y, u, v = np.array([r[:4] for r in rows]).T
    return np.array(
        [
            u - x,
            v - y,
            (y + v) / 2,
            [a["value"] for a in adv],
            [len(r[4]) - 1 for r in rows],
            x,
            [r[5] for r in rows],
        ]
    )


def mask(f, a):
    return np.array([i + 1 in labels(a) for i in range(f.shape[1])])


def plan(d, ns):
    rows = {n: read(d / str(n) / "ocr.json")["rows"] for n in ns}
    first = ns[0]
    a = read(d / "seed.json")[0]
    family = font(rows[first])
    fs = {n: features(r, family) for n, r in rows.items()}
    f = fs[first]
    m = mask(f, a)
    if not m.any():
        raise ValueError("No seed body")
    hypotheses = grid(f, m, a["indent"])
    costs = loss(f, m, hypotheses, a)
    keep = costs <= costs.min() + 1
    support = hypotheses[keep]
    scores = select({n: fs[n] for n in ns[1:]}, support)
    choice = max(scores, key=scores.get)
    write(
        d / "plan.json",
        {
            "font": family,
            "columns": a["columns"],
            "choice": choice,
            "scores": scores,
            "grid": len(costs),
            "costs": costs[keep].tolist(),
            "support": support.tolist(),
            "features": {n: f.tolist() for n, f in fs.items()},
        },
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for k, m in read(root / "split.json").items():
        plan(root / k, m["pool"])
