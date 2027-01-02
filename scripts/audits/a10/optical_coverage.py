"""Measure where isolated and multi-paragraph optical assumptions hold on a frozen live selection."""

import sys
from dataclasses import asdict
from pathlib import Path

import cv2

from bookrecon.solver.paragraph_optics import ParagraphOptics, diagnose_stream_optics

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
    graph = read(selected / "graph.json")
    stream_meta = {s["order"][0]: s for s in graph["composition"]["streams"]}
    rect = [0, 0, *read(d / "ocr.json")["size"]]
    frames = dict(slots(plan["tree"], rect, {}))
    theme = read(d / "theme.json")
    pitch = theme["pitch"]
    em = theme["pt"]
    scan = cv2.imread(str(d / "scan.png"), 0)
    trial = cv2.imread(str(selected / "render-000.png"), 0)
    scan = cv2.resize(scan, trial.shape[::-1], interpolation=cv2.INTER_AREA)
    result = []
    for stream in plan["streams"]:
        keys = stream["frames"]
        first = int(keys[0][1:])
        if first not in search["scope"]:
            continue
        meta = stream_meta[first]
        row = {
            "sample": int(d.name),
            "frames": keys,
            "style": meta["style"],
            "paragraphs": len(stream["paragraphs"]),
            "digest": actual["digest"],
        }
        result.append(row)

        # Legacy isolated single-frame, single-paragraph check.
        if len(keys) == 1 and len(stream["paragraphs"]) == 1:
            x, y, r, b = [round(n * 1.5) for n in frames[keys[0]]]
            for tag, gray in (("scan", scan), ("trial", trial)):
                try:
                    data = ParagraphOptics.measure(gray[y:b, x:r], 1.5, pitch)
                    row[tag] = asdict(data)
                except ValueError as error:
                    row["unknown"] = f"{tag}: {error}"
                    break
        else:
            row["unknown"] = "not isolated"

        # A10.6 multi-paragraph / multi-frame block measurement.
        block_frames = []
        scan_blocks = []
        trial_blocks = []
        for k in keys:
            x, y, r, b = [round(n * 1.5) for n in frames[k]]
            entry = {"frame": k}
            sb = tb = None
            try:
                sb = ParagraphOptics.measure_block(scan[y:b, x:r], 1.5, pitch)
                entry["scan_block"] = asdict(sb)
                scan_blocks.append(sb)
            except ValueError as error:
                entry["scan_error"] = str(error)
            try:
                tb = ParagraphOptics.measure_block(trial[y:b, x:r], 1.5, pitch)
                entry["trial_block"] = asdict(tb)
                trial_blocks.append(tb)
            except ValueError as error:
                entry["trial_error"] = str(error)
            block_frames.append(entry)
        row["block_frames"] = block_frames
        row["block_covered"] = any(
            "scan_block" in f and "trial_block" in f for f in block_frames
        )
        first_row_id = stream["paragraphs"][0][0] if stream["paragraphs"] else None
        row["diagnostics"] = diagnose_stream_optics(
            scan_blocks,
            trial_blocks,
            stream_first=first,
            stream_style=meta["style"],
            stream_starts=meta["starts"],
            first_row_id=first_row_id,
            declared_paragraphs=len(stream["paragraphs"]),
            em_pt=em,
        )
    return result


def run(root, out):
    rows = []
    for i, _ in enumerate(read(root / "split.json")):
        rows.extend(inspect_sample(root / str(i)))
    isolated_ok = sum("unknown" not in row for row in rows)
    block_ok = sum(row.get("block_covered", False) for row in rows)
    diagnostics = [d for row in rows for d in row.get("diagnostics", [])]
    out.parent.mkdir(parents=True, exist_ok=True)
    write(
        out,
        {
            "streams": rows,
            "summary": {
                "total_streams": len(rows),
                "isolated_covered": isolated_ok,
                "block_covered": block_ok,
                "diagnostics": len(diagnostics),
            },
            "accepted": False,
        },
    )
    print(len(rows), isolated_ok, block_ok, len(diagnostics))
    for d in diagnostics:
        print("  DIAG:", d["stream_first"], d["issue"], {k: v for k, v in d.items() if k not in ("action_hint", "stream_first", "issue")})


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
