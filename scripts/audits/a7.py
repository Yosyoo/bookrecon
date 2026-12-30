"""Paired geometry and counterfactual edits, using only synthetic scenes."""

import argparse
import json
import math
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pdfplumber
import pypdfium2 as pdfium
import typst

from bookrecon.bench.strict_eval import _count_char_overlap_collisions
from bookrecon.ir.book import Band, BookIR, ContentStream, Design, InlineRun, Master, Sheet, Track
from bookrecon.typst_engine.thread import compile_threads

if __package__:
    from .geometry_reference import normalized, reference, scene
else:
    from geometry_reference import normalized, reference, scene


def candidate(s):
    panel = Track(
        kind="group",
        weight=100 - s.split if s.mirror else s.split,
        bands=[
            Band(weight=s.band, tracks=[Track(weight=3), Track(kind="figure", weight=2)]),
            Band(weight=100 - s.band, tracks=[Track()]),
        ],
    )
    sibling = Track(weight=s.split if s.mirror else 100 - s.split)
    slots = ["narrow", "art", "lower"]
    tracks = [panel, sibling]
    if s.mirror:
        tracks.reverse()
        slots.insert(0, "full")
    else:
        slots.append("full")
    return BookIR(
        design=Design(
            width=s.width, height=s.height, gutter=s.gap, margin=s.margin, body_size=s.size
        ),
        pagination="repeat",
        masters={"sheet": Master(bands=[Band(tracks=tracks)])},
        sheets=[Sheet(master="sheet", frames=slots)],
        streams={
            "body": ContentStream(
                frames=[k for k in slots if k != "art"],
                paragraphs=[[InlineRun(kind=kind, text=w) for kind, w in s.words]],
            )
        },
    )


def observe(pdf):
    positions = []
    figures = []
    collisions = images = 0
    with pdfplumber.open(BytesIO(pdf)) as doc:
        for i, p in enumerate(doc.pages):
            collisions += _count_char_overlap_collisions(p.chars)
            images += len(p.images)
            for c in p.chars:
                positions.extend((a, i, c["x0"], c["top"]) for a in normalized(c["text"]))
            figures.extend((i, r["x0"], r["top"], r["x1"], r["bottom"]) for r in p.rects)
        return {
            "chars": positions,
            "art": figures,
            "pages": len(doc.pages),
            "images": images,
            "collisions": collisions,
        }


def compare(a, b):
    same = "".join(c[0] for c in a["chars"]) == "".join(c[0] for c in b["chars"])
    metrics = {
        "content": same,
        "pages": b["pages"],
        "target_pages": a["pages"],
        "images": b["images"],
        "collisions": b["collisions"],
        "art": len(a["art"]) == len(b["art"]) and np.allclose(a["art"], b["art"], atol=0.1, rtol=0),
    }
    if same:
        drift = [
            math.hypot(x - u, y - v)
            for (_, i, x, y), (_, j, u, v) in zip(a["chars"], b["chars"], strict=True)
            if i == j
        ]
        metrics.update(
            migrated=len(a["chars"]) - len(drift),
            p95=float(np.percentile(drift, 95)) if drift else None,
            max_pt=max(drift, default=None),
        )
    metrics["exact"] = bool(
        same
        and metrics["art"]
        and a["pages"] == b["pages"]
        and not b["images"]
        and not b["collisions"]
        and not metrics["migrated"]
        and metrics["max_pt"] is not None
        and metrics["max_pt"] <= 0.1
    )
    return metrics


def execute(root, seed, change):
    s = scene(seed, change)
    d = root / f"{seed}-{change}"
    d.mkdir()
    truth = reference(s)
    (d / "reference.typ").write_text(truth)
    pdf = typst.compile(truth.encode())
    (d / "reference.pdf").write_bytes(pdf)
    a = observe(pdf)
    assert "".join(c[0] for c in a["chars"]) == normalized("".join(w for _, w in s.words))
    (d / "reference.json").write_text(json.dumps(a))
    book = candidate(s)
    (d / "book.json").write_text(book.model_dump_json())
    src = compile_threads(book)
    (d / "trial.typ").write_text(src)
    trial = typst.compile(src.encode())
    (d / "trial.pdf").write_bytes(trial)
    return compare(a, observe(trial))


def pixels(path):
    hashes = []
    with pdfium.PdfDocument(path) as doc:
        for page in doc:
            bitmap = page.render(scale=1.5)
            hashes.append(sha256(bitmap.to_numpy().tobytes()).hexdigest())
            bitmap.close()
            page.close()
    return hashes


def audit_edits(root):
    """Independent final raster comparison, retaining failed/missing pairs."""
    records = []
    for line in (root / "rows.jsonl").read_text().splitlines():
        row = json.loads(line)
        seed, edit = row["seed"], row["edit"]
        folder = root / f"{seed}-{edit}"
        item = {"seed": seed, "edit": edit}
        paths = [folder / "reference.pdf", folder / "trial.pdf", root / f"{seed}-base/trial.pdf"]
        if all(path.exists() for path in paths):
            ref, trial, base = map(pixels, paths)
            item.update(equal=ref == trial, delta=len(trial) - len(base), changed=trial != base)
        else:
            item.update(equal=False, changed=None, delta=None)
        records.append(item)
    (root / "edits.json").write_text(json.dumps(records, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, default=12)
    opt = parser.parse_args()
    opt.output.mkdir(parents=True)
    with (opt.output / "rows.jsonl").open("x") as f:
        for seed in range(opt.seeds):
            for edit in ["base", "insert", "delete", "wider"]:
                try:
                    result = execute(opt.output, seed, edit)
                except (typst.TypstError, ValueError, AssertionError) as exc:
                    result = {"exact": False, "error": str(exc)[:160]}
                print(json.dumps({"seed": seed, "edit": edit, **result}), file=f, flush=True)
    audit_edits(opt.output)


if __name__ == "__main__":
    main()
