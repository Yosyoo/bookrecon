from io import BytesIO

import pdfplumber
import pytest
import typst

from bookrecon.ir.book import (
    BookIR,
    ContentStream,
    Design,
    Footnote,
    InlineRun,
    Master,
    Region,
    RegionGraph,
    Sheet,
)
from bookrecon.typst_engine.thread import compile_threads


def pinwheel():
    graph = RegionGraph(
        columns=[1, 1, 1],
        rows=[1, 1, 1],
        regions=[
            Region(x=0, y=0, cols=2),
            Region(x=2, y=0, rows=2),
            Region(x=1, y=2, cols=2),
            Region(x=0, y=1, rows=2),
            Region(x=1, y=1, kind="figure"),
        ],
    )
    return BookIR(
        design=Design(width=390, height=330),
        masters={"m": Master(graph=graph)},
        sheets=[Sheet(master="m", frames=list("abcde"))],
        pagination="repeat",
        streams={
            "main": ContentStream(
                frames=["a", "c"],
                paragraphs=[
                    [InlineRun(text="Head ", note_id="ref"), InlineRun(text="star " * 170)]
                ],
            ),
            "extra": ContentStream(
                role="aside", frames=["b", "d"], paragraphs=[[InlineRun(text="wind " * 410)]]
            ),
        },
        footnotes={"ref": Footnote(paragraphs=[[InlineRun(text="cloud " * 49)]])},
    )


def test_graph_and_joint_flow():
    b = pinwheel()
    edges = set(b.masters["m"].graph.edges(b.sheets[0].frames))
    assert {("a", "above", "e"), ("e", "left_of", "b"), ("a", "align_top", "b")} <= edges
    pdf = typst.compile(compile_threads(b).encode())
    with pdfplumber.open(BytesIO(pdf)) as doc:
        assert len(doc.pages) > 1
        pages = ["".join(c["text"] for c in p.chars) for p in doc.pages]
        assert "Head" in pages[0] and "cloud" in pages[0]
        for word, count in [("star", 170), ("wind", 410), ("cloud", 49)]:
            assert "".join(pages).count(word) == count
        assert "wind" in pages[-1] and "star" not in pages[-1]
        for page in doc.pages:
            assert len(page.rects) == 1 and not page.images
            r = page.rects[0]
            assert not any(
                r["x0"] < c["x0"] < r["x1"] and r["top"] < c["top"] < r["bottom"]
                for c in page.chars
            )
    b.page_limit = 1
    with pytest.raises(typst.TypstError, match="overflow"):
        typst.compile(compile_threads(b).encode())


def test_invalid_graph():
    with pytest.raises(ValueError, match="overlapping"):
        RegionGraph(columns=[1, 1], rows=[1], regions=[Region(x=0, y=0, cols=2), Region(x=1, y=0)])
    with pytest.raises(ValueError, match="outside"):
        RegionGraph(columns=[1], rows=[1], regions=[Region(x=0, y=1)])
    b = pinwheel()
    b.streams["extra"].paragraphs[0][0].note_id = "second"
    b.footnotes["second"] = b.footnotes["ref"]
    with pytest.raises(ValueError, match="one annotated"):
        compile_threads(b)
