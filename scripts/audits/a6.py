"""Stress dynamic nested frames with editable rich notes and moving anchors."""

import argparse
import json
from io import BytesIO
from pathlib import Path

import pdfplumber
import typst

from bookrecon.bench.strict_eval import _count_char_overlap_collisions
from bookrecon.ir.book import (
    Band,
    BookIR,
    ContentStream,
    Design,
    Footnote,
    InlineRun,
    Master,
    Sheet,
    Track,
)
from bookrecon.typst_engine.thread import compile_threads


def scene(depth, edit):
    tracks = [Track(weight=2), Track()]
    for _ in range(depth):
        tracks = [
            Track(kind="group", bands=[Band(tracks=tracks)]),
            Track(kind="figure", weight=0.07),
        ]
    keys = ["left", "right", *[f"panel{i}" for i in range(depth)]]
    paragraphs = []
    notes = {}
    body = []
    details = []
    for i in range(15):
        text = f"Entry {i} the salt water is clear and the horizon is a dark blue."
        if i == 1 and edit == "insert":
            text += " The waves return to shore." * 22
        if edit == "delete" and i in (0, 1, 4, 5, 6):
            continue
        ref = None
        label = ""
        if i in (2, 3, 7):
            ref = str(i)
            label = str(len(notes) + 1)
            title = f"Note {i} "
            end = f"End {i}."
            detail = "days pass quietly. " * ((120 if edit == "extend" else 60) if i == 3 else 4)
            notes[ref] = Footnote(
                paragraphs=[
                    [InlineRun(kind="strong", text=title), InlineRun(text=detail)],
                    [InlineRun(kind="emphasis", text=end)],
                ]
            )
            details.append(label + title + detail + end)
        paragraphs.append([InlineRun(text=text, note_id=ref)])
        body.append(text + label)
    book = BookIR(
        design=Design(width=390 if edit == "wider" else 340, height=270),
        pagination="repeat",
        masters={"m": Master(bands=[Band(tracks=tracks)])},
        sheets=[Sheet(master="m", frames=keys)],
        streams={"s": ContentStream(frames=keys[:2], paragraphs=paragraphs)},
        footnotes=notes,
    )
    return book, body, details


def compact(t):
    return "".join(t.split())


def run(folder, depth, edit):
    folder.mkdir()
    book, body, details = scene(depth, edit)
    (folder / "book.json").write_text(book.model_dump_json())
    src = compile_threads(book)
    (folder / "trial.typ").write_text(src)
    pdf = typst.compile(src.encode())
    (folder / "trial.pdf").write_bytes(pdf)
    prose = []
    notes = []
    defects = spaces = visible = 0
    margin = book.design.margin
    with pdfplumber.open(BytesIO(pdf)) as doc:
        for page in doc.pages:
            defects += _count_char_overlap_collisions(page.chars) + len(page.images)
            for c in page.chars:
                x = (c["x0"] + c["x1"]) / 2
                y = (c["top"] + c["bottom"]) / 2
                outside = int(
                    not (margin <= x <= page.width - margin and margin <= y <= page.height - margin)
                    or any(
                        r["x0"] <= x <= r["x1"] and r["top"] <= y <= r["bottom"] for r in page.rects
                    )
                )
                if c["text"].isspace():
                    spaces += outside
                else:
                    visible += outside
                defects += outside
            for target, size in ((prose, 10), (notes, 8.2)):
                target.append(
                    compact("".join(c["text"] for c in page.chars if round(c["size"], 2) == size))
                )
    anchors = [[p for p, t in enumerate(prose, 1) if f".{i}" in t] for i in range(1, 4)]
    starts = [[p for p, t in enumerate(notes, 1) if f"{i}Note" in t] for i in range(1, 4)]
    content = "".join(prose) == compact("".join(body)) and "".join(notes) == compact(
        "".join(details)
    )
    bound = anchors == starts and all(len(a) == 1 for a in anchors)
    return {
        "pages": len(prose),
        "anchors": anchors,
        "starts": starts,
        "content": content,
        "defects": defects,
        "outside_spaces": spaces,
        "outside_visible": visible,
        "ok": bound and content and not defects,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    root = parser.parse_args().output
    root.mkdir(parents=True)
    with (root / "rows.jsonl").open("x") as f:
        for depth in (0, 1, 2, 3):
            for edit in ("base", "insert", "delete", "wider", "extend"):
                try:
                    result = run(root / f"{depth}-{edit}", depth, edit)
                except (typst.TypstError, ValueError) as exc:
                    result = {"ok": False, "error": str(exc)[:160]}
                print(json.dumps({"depth": depth, "edit": edit, **result}), file=f, flush=True)


if __name__ == "__main__":
    main()
