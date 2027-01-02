"""Measure where the isolated paragraph assumptions hold on a frozen live selection."""

import sys
from dataclasses import asdict
from pathlib import Path

import cv2

from bookrecon.solver.paragraph_optics import ParagraphOptics

from ..a92.scan import read, write
from .inverse import slots
from .review import measure


def inspect_sample(d):
    review = read(d / "review.json")
    actual = measure(d)
    if not actual.get("digest") or actual["digest"] != review["digest"]:
        raise ValueError("missing or altered trial")
    if len(actual["checks"]["pages"]) != 1:
        raise ValueError("expected single-page trial")
    selected = d / actual["selected"]
    search = read(selected / "search.json")
    plan = read(selected / "proposal.json")
    rect = [0, 0, *read(d / "ocr.json")["size"]]
    frames = dict(slots(plan["tree"], rect, {}))
    pitch = read(d / "theme.json")["pitch"]
    scan = cv2.imread(str(d / "scan.png"), 0)
    trial = cv2.imread(str(selected / "render-000.png"), 0)
    scan = cv2.resize(scan, trial.shape[::-1], interpolation=cv2.INTER_AREA)
    result = []
    for stream in plan["streams"]:
        keys = stream["frames"]
        if int(keys[0][1:]) not in search["scope"]:
            continue
        row = {"sample": int(d.name), "frames": keys, "digest": actual["digest"]}
        result.append(row)
        if len(keys) != 1 or len(stream["paragraphs"]) != 1:
            row["unknown"] = "not isolated"
            continue
        x, y, r, b = [round(n * 1.5) for n in frames[keys[0]]]
        for tag, gray in (("scan", scan), ("trial", trial)):
            try:
                data = ParagraphOptics.measure(gray[y:b, x:r], 1.5, pitch)
                row[tag] = asdict(data)
            except ValueError as error:
                row["unknown"] = f"{tag}: {error}"
                break
    return result


def run(root, out):
    rows = []
    for i, _ in enumerate(read(root / "split.json")):
        rows.extend(inspect_sample(root / str(i)))
    write(out, {"streams": rows, "accepted": False})
    print(len(rows), sum("unknown" not in row for row in rows))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
