"""Compare fixed predictions on the same OCR anchor universe, including misses."""

import sys
from pathlib import Path

import numpy as np

from bookrecon.solver.ocr_profile import grid, loss, vote

from .design import mask
from .scan import read, write


def sensitivity(d, plan, first):
    # Post-hoc audit of the complete grid, without proposal pruning.
    f = np.array(plan["features"][str(first)])
    a = read(d / "seed.json")[0]
    m = mask(f, a)
    hyp = grid(f, m, a["indent"])
    initial = loss(f, m, hyp, a)
    n = plan["choice"]
    f = np.array(plan["features"][str(n)])
    b = read(d / f"probe{n}.json")[0]
    m = mask(f, b)
    if not m.any() or a["columns"] != b["columns"]:
        return {}
    pred = vote(f, hyp)
    probe = loss(f, m, hyp, b) + (pred & ~m).sum(axis=1) / np.maximum(1, pred.sum(axis=1))
    return {
        t: {"initial": int(sum(initial <= t)), "joint": int(sum(np.maximum(initial, probe) <= t))}
        for t in (1.0, 1.25, 1.5, 1.75, 2.0)
    }


def report(root):
    rows = []
    for k, m in read(root / "split.json").items():
        d = root / k
        scores = read(d / "anchors.json")
        plan = read(d / "plan.json")
        frozen = read(d / "frozen.json")
        active = frozen["active"]
        s = np.array(plan["support"])[np.array(active["survivors"], dtype=int)]
        if not len(s):
            raise ValueError("Empty support; do not rank a diagnostic fit")
        summary = {
            "key": k,
            "sensitivity": sensitivity(d, plan, m["pool"][0]),
            "size_tracking": np.unique(s[:, 1:3], axis=0).tolist(),
            "range": [s.min(axis=0).tolist(), s.max(axis=0).tolist()],
        }
        for metric in ("same", "within_5pt"):

            def rate(name, metric=metric, scores=scores):
                v = scores[name]
                return v[metric] / v["anchors"]

            control = [rate(f"flow-{n}") for n in m["pool"][1:]]
            summary[metric] = {
                "seed": rate("flow-seed"),
                "active": rate(f"flow-{plan['choice']}"),
                "random": float(np.mean(control)),
                "proof": rate("proof-target"),
                "review": rate("proof-review"),
                "linked": rate("linked-flow"),
            }
        rows.append(summary)
    write(root / "summary.json", rows)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
