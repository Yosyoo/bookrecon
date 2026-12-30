"""Update on one independent visual probe. Report controls only after freezing."""

import sys
from pathlib import Path

import numpy as np

from bookrecon.solver.ocr_profile import loss, vote

from .design import mask
from .scan import read, write


def update(d, plan, n):
    hyp = np.array(plan["support"])
    costs = np.array(plan["costs"])
    f = np.array(plan["features"][str(n)])
    a = read(d / f"probe{n}.json")[0]
    m = mask(f, a)
    if not m.any():
        return {"count": 0, "reason": "no body"}
    # Negative evidence: predicted full body rows which are visually not body.
    pred = vote(f, hyp)
    wrong = (pred & ~m).sum(axis=1) / np.maximum(1, pred.sum(axis=1))
    probe = loss(f, m, hyp, a) + wrong
    joint = costs + probe
    keep = (costs <= 1.5) & (probe <= 1.5) & (a["columns"] == plan["columns"])
    best = np.argmin(np.where(keep, joint, np.inf)) if keep.any() else np.argmin(joint)
    return {
        "count": int(keep.sum()),
        "diagnostic": hyp[best].tolist(),
        "probe_min": float(probe.min()),
        "survivors": np.flatnonzero(keep).tolist(),
        "predicted": pred[best].nonzero()[0].tolist(),
        "false_body": float(wrong[best]),
        "columns": a["columns"],
    }


def freeze(d):
    plan = read(d / "plan.json")
    best = np.argmin(plan["costs"])
    active = update(d, plan, plan["choice"])
    write(
        d / "frozen.json",
        {
            "font": plan["font"],
            "columns": plan["columns"],
            "seed": plan["support"][best],
            "seed_count": sum(c <= 1.5 for c in plan["costs"]),
            "active": active,
        },
    )
    print(d.name, active["count"], active.get("diagnostic"), flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for k, m in read(root / "split.json").items():
        d = root / k
        if not (d / "frozen.json").exists():
            freeze(d)
        plan = read(d / "plan.json")
        write(d / "controls.json", {n: update(d, plan, n) for n in m["pool"][1:]})
