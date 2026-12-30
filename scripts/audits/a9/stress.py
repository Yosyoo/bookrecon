"""Conditional sensitivity test. Reuse frozen structure/column origins, never the true gutter."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from bookrecon.ir.book import BookIR
from bookrecon.solver.identifiability import feasible

from .invert import render, scan, vary


def perturb(image, sigma, rng):
    blurred = cv2.GaussianBlur(image, (5, 5), sigma)
    return np.clip(np.rint(blurred + rng.normal(0, 2, image.shape)), 0, 255).astype("uint8")


def stress(d):
    book = BookIR.model_validate_json((d / "consensus/single/recovered.json").read_text())
    grid = json.loads((d / "consensus/plan.json").read_text())["loss"]
    clean = scan(d / "scan.png")
    rng = np.random.default_rng(391 + int(d.name))
    observations = [perturb(clean, s, rng) for s in (0.5, 1.0)]
    losses = [{"raw": {}, "profile": {}} for _ in observations]
    for g in map(int, grid):
        image = render(vary(book, g))
        predictions = [image] + [cv2.GaussianBlur(image, (5, 5), s) for s in (0.4, 0.6, 0.8, 1.2)]
        for obs, entry in zip(observations, losses, strict=True):
            errors = [float(cv2.absdiff(pred, obs).mean() / 255) for pred in predictions]
            entry["raw"][g] = errors[0]
            entry["profile"][g] = min(errors)
    # Same absolute budgets at each level, no truth-dependent tuning.
    return [
        {
            method: {str(t): feasible(err, t) for t in (0, 0.01, 0.02)}
            for method, err in entry.items()
        }
        for entry in losses
    ]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with (root / "stress.jsonl").open("x") as log:
        for d in sorted(p.parent for p in root.glob("*/scan.png")):
            print(json.dumps({"case": d.name, "results": stress(d)}), file=log, flush=True)
