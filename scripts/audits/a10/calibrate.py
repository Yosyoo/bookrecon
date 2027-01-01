"""Calibrate retrieval with independently re-typeset, degraded specimens."""

import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from bookrecon.measure.type_shape import strip_shape
from bookrecon.solver.imprint import face_distance

from ..a92.scan import read, write
from .faces import specimens
from .library import eligible, font_index


def run(seed, out):
    out.mkdir(parents=True)
    index = font_index()
    records = []
    rng = np.random.default_rng(10405)
    rows = [
        row
        for i in range(len(read(seed / "split.json")))
        for row in read(seed / str(i) / "ocr.json")["rows"]
        if row[5] >= 0.95 and 12 <= len(row[4]) <= 45
    ]
    pool = eligible(index, rows)
    for is_cjk in (False, True):
        groups = Counter()
        for i, row in enumerate(rows, 1):
            if any(0x4E00 <= ord(c) <= 0x9FFF for c in row[4]) != is_cjk:
                continue
            keys = tuple(k for k in index if i in pool.get(k[0], {}).get(k[1:], ()))
            groups[keys] += 1
        keys = max((k for k, n in groups.items() if n >= 3), key=lambda k: (len(k), groups[k]))
        texts = [r[4] for i, r in enumerate(rows, 1) if all(i in pool[k[0]][k[1:]] for k in keys)][
            :3
        ]

        def render(label, pt, tracking, keys=keys, texts=texts, is_cjk=is_cjk):
            values = []
            for j, (family, weight, italic) in enumerate(keys):
                result = list(
                    specimens(
                        texts,
                        family,
                        weight,
                        pt,
                        out / f"{int(is_cjk)}-{label}-{j}.pdf",
                        italic=italic,
                        project=True,
                        tracking=tracking,
                    )
                )
                if any(len(names) != 1 for _, _, names in result):
                    raise ValueError("unexpected fallback")
                values.append(result)
            return values

        candidates = render("bank", 12, 0)
        for label, spacing in [("natural", 0), ("spaced", 0.65)]:
            sources = render(label, 11.25, spacing)
            for truth, source in enumerate(sources):
                for row, (img, _, names) in enumerate(source):
                    scan = cv2.resize(img, None, fx=0.58, fy=0.58, interpolation=cv2.INTER_AREA)
                    scan = cv2.GaussianBlur(scan, (0, 0), 0.55)
                    scan = np.clip(35 + scan * 0.81 + rng.normal(0, 2, scan.shape), 0, 255).astype(
                        "uint8"
                    )
                    costs = []
                    for k, items in enumerate(candidates):
                        ref, _, embedded = items[row]
                        old = face_distance(scan, ref)
                        measured = strip_shape(scan, ref)
                        costs.append(
                            {"whole": old["shape"], "strip": measured["shape"], "font": embedded}
                        )
                    result = {
                        "script": "CJK" if is_cjk else "other",
                        "spacing": label,
                        "true": names,
                        "n": len(keys),
                    }
                    for metric in ("whole", "strip"):
                        pick = min(range(len(costs)), key=lambda k: costs[k][metric])
                        result[metric] = costs[pick]["font"] == names
                        result[metric + "_family"] = keys[pick][0] == keys[truth][0]
                    records.append(result)
            print(label, len(keys), len(records), flush=True)
    write(out / "results.json", records)
    for key in ("natural", "spaced"):
        chosen = [r for r in records if r["spacing"] == key]
        print(
            key,
            len(chosen),
            {
                field: sum(r[field] for r in chosen)
                for field in ("whole", "strip", "whole_family", "strip_family")
            },
        )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
