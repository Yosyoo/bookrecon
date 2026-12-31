"""Estimate separate note typography solely from disjoint calibration pages."""

import itertools
import sys
from pathlib import Path
from statistics import median
from unicodedata import east_asian_width

import cv2

from bookrecon.nontext.layout import run_doclayout

from ..a92.scan import read, write


def fit(directories):
    advances = []
    pitches = []
    pages = []
    for d in directories:
        rows = read(d / "ocr.json")["rows"]
        zones = [
            r.bbox_px
            for r in run_doclayout(cv2.imread(str(d / "scan.png")))
            if r.label == "footnote"
        ]
        mid = []
        for x, y, u, v, t, _ in rows:
            if not any(a < 1.25 * (x + u) < c and b < 1.25 * (y + v) < e for a, b, c, e in zones):
                continue
            units = sum(1 if east_asian_width(ch) in ("W", "F") else 0.5 for ch in t)
            if units < 10:
                continue
            advances.append((u - x) / units)
            mid.append((y + v) / 2)
        if mid:
            pages.append(d.name)
            typical = median(advances)
            centers = sorted(mid)
            pitches.extend(
                b - a for a, b in itertools.pairwise(centers) if typical < b - a < 2 * typical
            )
    evidence = {"pages": pages, "advances": advances, "pitches": pitches}
    if len(pages) >= 2 and len(pitches) >= 5 and median(pitches) > median(advances):
        evidence["note"] = [round(median(advances), 2), round(median(pitches), 2)]
    return evidence


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for i, path in enumerate(read(root / "split.json")):
        d = Path(path).parent
        split = read(d.parent / "split.json")[d.name]
        pool = split["pool"]
        if set(pool) & set(split["target"]) or int(Path(path).name) in pool:
            raise ValueError("calibration overlap")
        output = root / str(i) / "note.json"
        if output.exists():
            raise FileExistsError(output)
        evidence = fit([d / str(n) for n in pool])
        write(output, evidence)
        print(i, evidence.get("note"), flush=True)
