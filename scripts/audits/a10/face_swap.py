"""Post-selection diagnostic. Hold geometry fixed, change only the face, never promote."""

import hashlib
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from ..a92.scan import read, write
from .agent import prepare
from .inverse import Style, render
from .joint import JointPage


def contrasts(control, picks):
    """Cross family and weight so a paired change cannot hide a main effect."""
    styles = {}
    for p in picks:
        family, weight = p["family"], p["weight"]
        for f, w in ((family, weight), (family, control.weight), (control.family, weight)):
            style = replace(control, family=f, weight=w)
            if style != control:
                styles[style] = None
    return list(styles)


def measure(src, dest):
    review = read(src / "review.json")
    trial = review["selected"]
    if not trial.startswith("H") or not trial[1:].isdigit():
        raise ValueError("invalid selection")
    pdf = (src / trial / "trial.pdf").read_bytes()
    if hashlib.sha256(pdf).hexdigest() != review["digest"]:
        raise ValueError("reviewed trial changed")
    control = Style(**read(src / trial / "search.json")["selected"])
    picks = read(src / "joint.json")["live_font_starts"]
    if not picks:
        return {"unknown": "no stable ballot for this book"}
    base = read(src / "baseline.json")["selected"]
    if not base.startswith("H") or not base[1:].isdigit():
        raise ValueError("invalid baseline")
    for item in ("type-evidence.json", "baseline.json"):
        shutil.copyfile(src / item, dest / item)
    (dest / base).mkdir()
    for name in ("proposal.json", "graph.json", "trial.pdf"):
        shutil.copyfile(src / base / name, dest / base / name)
    page = JointPage(dest)
    if page.test(control) is None or not np.array_equal(
        render(pdf), render((page.folder / "1.pdf").read_bytes())
    ):
        raise ValueError("control could not be reproduced")
    reference = page.history[0]
    for style in contrasts(control, picks):
        page.test(style)
        entry = page.history[-1]
        if "loss" in entry:
            entry["loss_delta"] = entry["loss"] - reference["loss"]
            entry["breaks_changed"] = entry["breaks"] != reference["breaks"]
        if entry.get("error") == "spill":
            continue
        path = page.folder / f"{len(page.history)}.pdf"
        if path.exists():
            face = render(path.read_bytes())
            entry["changed_pixels"] = int(np.any(render(pdf) != face, axis=2).sum())
            scan = np.repeat(page.scan[:, :, None], 3, axis=2)
            Image.fromarray(np.hstack([scan, render(pdf), face])).save(
                dest / f"swap-{len(page.history)}.png"
            )
    return {"control_digest": review["digest"], "probes": page.history, "accepted": False}


def run(root, out):
    prepare(out, root)
    records = []
    for i, _ in enumerate(read(root / "split.json")):
        dest = out / str(i)
        report = measure(root / str(i), dest)
        write(dest / "result.json", report)
        records.append(report)
        print(
            i,
            [
                (
                    x.get("loss_delta"),
                    x.get("breaks_changed"),
                    x.get("changed_pixels"),
                    x.get("error"),
                )
                for x in report.get("probes", [])[1:]
            ],
        )
    write(out / "report.json", records)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
