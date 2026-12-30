import re
from io import BytesIO

import pdfplumber
import pytest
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


def sample(depth=1, n=18):
    tracks = [Track(weight=2), Track()]
    for _ in range(depth):
        tracks = [Track(kind="group", bands=[Band(tracks=tracks)])]
    notes = {
        str(i): Footnote(
            paragraphs=[
                [
                    InlineRun(text=f"Detail{i} ", kind="strong"),
                    InlineRun(text="Cool air at sea. " * (60 if i == 4 else 3)),
                ],
                [InlineRun(text=f"End{i}.")],
            ]
        )
        for i in (2, 4, 7)
    }
    return BookIR(
        design=Design(width=340, height=270),
        pagination="repeat",
        masters={"base": Master(bands=[Band(tracks=tracks)])},
        sheets=[Sheet(master="base", frames=["first", "last"])],
        streams={
            "prose": ContentStream(
                frames=["first", "last"],
                paragraphs=[
                    [
                        InlineRun(text=f"Item{i} "),
                        InlineRun(kind="math", text="x + 2"),
                        InlineRun(
                            text=" Sea winds bring a clear sky over the harbor.",
                            note_id=str(i) if str(i) in notes else None,
                        ),
                    ]
                    for i in range(n)
                ],
            )
        },
        footnotes=notes,
    )


def read(b):
    pdf = typst.compile(compile_threads(b).encode())
    with pdfplumber.open(BytesIO(pdf)) as doc:
        assert all(
            not p.images and p.chars and not _count_char_overlap_collisions(p.chars)
            for p in doc.pages
        )
        return ["".join(c["text"] for c in p.chars) for p in doc.pages]


@pytest.mark.parametrize("depth", [0, 1, 4, 9])
def test_repeat_with_long_notes(depth):
    b = sample(depth)
    pages = read(b)
    assert len(pages) > 1
    text = "".join(pages)
    assert re.findall(r"Item(\d+)", text) == list(map(str, range(18)))
    assert text.count("Cool") == 66
    for n in (2, 4, 7):
        assert text.count(f"Detail{n}") == text.count(f"End{n}.") == 1
    b.page_limit = 1
    with pytest.raises(typst.TypstError, match="stream overflow"):
        read(b)


def test_reject_bad_references_and_groups():
    b = sample()
    b.footnotes.pop("4")
    with pytest.raises(ValueError, match="unique anchors"):
        compile_threads(b)
    with pytest.raises(ValueError, match="group"):
        Track(kind="group")


def test_grow_and_shrink_master_chain():
    b = sample()
    s = b.streams["prose"]
    b.footnotes.clear()
    for p in s.paragraphs:
        p[-1].note_id = None
    s.paragraphs = s.paragraphs[:3]
    start = read(b)
    assert len(start) == 1
    s.paragraphs *= 15
    assert len(read(b)) > 1
    s.paragraphs = s.paragraphs[:3]
    assert read(b) == start


def test_native_notes_and_repeating_opener():
    b = sample(depth=0)
    b.masters["base"].bands[0].tracks[0].weight = 1
    pages = read(b)
    assert len(pages) > 1 and "".join(pages).count("Cool") == 66
    b.sheets[0].heading = "Opener"
    b.masters["continuation"] = Master(bands=[Band(tracks=[Track()])])
    b.sheets.append(Sheet(master="continuation", frames=["rest"]))
    b.streams["prose"].frames.append("rest")
    pages = read(b)
    assert len(pages) > 1 and "".join(pages).count("Opener") == 1
    assert "".join(pages).count("Cool") == 66


def test_note_counterfactuals(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/audits"))
    from a6 import run

    before = run(tmp_path / "base", 1, "base")
    after = run(tmp_path / "extended", 1, "extend")
    assert before["ok"] and after["ok"]
    inserted = run(tmp_path / "inserted", 1, "insert")
    assert inserted["ok"] and before["pages"] < inserted["pages"]
    assert inserted["anchors"] != before["anchors"]
    assert before["anchors"] != after["anchors"]


def test_independent_frame_geometry(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/audits"))
    from a7 import execute

    for seed in range(4):
        for edit in ("base", "wider"):
            assert execute(tmp_path, seed, edit)["exact"]
