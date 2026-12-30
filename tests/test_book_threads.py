import re
import runpy
from io import BytesIO
from pathlib import Path

import pdfplumber
import pytest
import typst

from bookrecon.ir.book import BookIR
from bookrecon.ir.nodes import PageIR
from bookrecon.typst_engine.thread import compile_threads

fixtures = runpy.run_path(str(Path(__file__).parents[1] / "scripts/audits/publications.py"))
publication = fixtures["publication"]
FAMILIES = fixtures["FAMILIES"]


@pytest.mark.parametrize("family", FAMILIES)
def test_editable_thread(family):
    for edit in (False, True):
        book = publication(3, family, edit=edit)
        source = compile_threads(BookIR.model_validate_json(book.model_dump_json()))
        pdf = typst.compile(source.encode())
        with pdfplumber.open(BytesIO(pdf)) as doc:
            assert len(doc.pages) == len(book.sheets)
            assert all(not p.images for p in doc.pages)
            text = "".join(c["text"] for p in doc.pages for c in p.chars)
            assert ("channel" in text) == edit
            table = "".join(x for rows in book.tables.values() for row in rows for x in row)
            assert re.findall(r"\d+\.", text.removeprefix(table)) == [
                run.text.strip()
                for para in book.streams["body"].paragraphs
                for run in para
                if run.kind == "strong"
            ]


def test_invalid_ownership():
    b = publication(1, "continuation")
    b.streams["body"].frames.reverse()
    with pytest.raises(ValueError, match="backward"):
        compile_threads(b)
    b = publication(1, "aside")
    b.streams["body"].frames += b.streams["aside"].frames
    with pytest.raises(ValueError, match="ownership"):
        compile_threads(b)
    with pytest.raises(ValueError, match="bindings"):
        compile_threads(BookIR(pages=[PageIR()]))


def test_overflow_rejected():
    b = publication(3, "columns")
    b.design.height = 90
    with pytest.raises(typst.TypstError, match="stream overflow"):
        typst.compile(compile_threads(b).encode())


def test_selected_pages_have_no_invented_design():
    from bookrecon.ir import ParagraphNode

    page = PageIR(page_number=7, root_nodes=[ParagraphNode(id="a", text="Body paragraph")])
    stored = BookIR(pages=[page])
    assert BookIR.model_validate_json(stored.model_dump_json()).pages == [page]
    assert stored.design is None
    with pytest.raises(ValueError, match="duplicate source"):
        BookIR(pages=[page, page])


def test_source_edit_rethreads_without_regenerating_plan():
    book = publication(3, "continuation")
    src = compile_threads(book)
    original = book.streams["body"].paragraphs[0][1].text
    assert original in src

    def read(source):
        with pdfplumber.open(BytesIO(typst.compile(source.encode()))) as pdf:
            return ["".join(c["text"] for c in p.chars if c["text"].strip()) for p in pdf.pages]

    before = read(src)
    after = read(src.replace(original, "Fresh air fills the harbor. " * 4 + original, 1))
    assert len(before) == len(after) == 2 and before[1] != after[1]
    assert "".join(after).replace("Freshairfillstheharbor.", "") == "".join(before)


def test_frame_capacity_and_markup_are_checked():
    b = publication(1, "wrap")
    b.design.height = 110
    with pytest.raises(typst.TypstError, match="stream overflow"):
        typst.compile(compile_threads(b).encode())
    b = publication(1, "math")
    b.streams["body"].paragraphs[0][1].text = "#pagebreak()"
    with pytest.raises(ValueError, match="inline expression"):
        compile_threads(b)


def test_e0_audit_rejects_joined_words_and_empty_frames(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/audits"))
    audit = runpy.run_path(str(Path(__file__).parents[1] / "scripts/audits/e0.py"))["audit"]
    original = publication(0, "math")
    source = compile_threads(original)
    with pdfplumber.open(BytesIO(typst.compile(source.encode()))) as doc:
        assert not any(audit(original, doc).values())
    broken = BookIR.model_validate_json(original.model_dump_json())
    for para in broken.streams["body"].paragraphs:
        for run in para:
            run.text = run.text.lstrip()
    with pdfplumber.open(BytesIO(typst.compile(compile_threads(broken).encode()))) as doc:
        assert audit(original, doc)["joined_words"] > 0
    short = publication(2, "unequal")
    short.streams["body"].paragraphs = short.streams["body"].paragraphs[:1]
    with pdfplumber.open(BytesIO(typst.compile(compile_threads(short).encode()))) as doc:
        assert audit(short, doc)["unused_chain"] == 1
