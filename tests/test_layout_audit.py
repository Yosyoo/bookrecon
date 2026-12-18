"""Synthetic, offline geometry and assembly regressions."""

import json
from pathlib import Path

import cv2
import numpy as np
import pdfplumber
import pytest
import typst

from bookrecon.bench.layout import audit_book, compare_layout, measure_layout
from bookrecon.harness.hierarchical_vlm import (
    RelationalPageTelemetry,
    _page_setup_block,
    _prefer_candidate,
    _scoped_page,
    _verify_page_structural,
)
from bookrecon.harness.layout_fit import propose_table_inset, solve_book_leading
from bookrecon.util import file_hash


def grid(pitch: int, rows: int = 5):
    scan = np.full((1000, 700), 255, dtype=np.uint8)
    for i in range(rows + 1):
        y = 200 + pitch * i
        cv2.line(scan, (100, y), (600, y), 0, 2)
    for x in range(100, 601, 100):
        cv2.line(scan, (x, 200), (x, 200 + pitch * rows), 0, 2)
    return scan


def test_grid_metrics_and_inset():
    source = measure_layout(grid(80))
    render = measure_layout(grid(60))
    assert source.grid_rows == render.grid_rows == 5
    delta = compare_layout(source, render, {}, [])
    assert delta.bottom_pp == delta.grid_height_pp == -10
    assert "grid_height_pp" in delta.review()
    body = "#table(columns: (1fr, 1fr), inset: (x: 1.0pt, y: 2.0pt), [A], [B])"
    assert propose_table_inset(body, delta, 500) == body.replace("2.0pt", "7.00pt")
    assert not propose_table_inset(body + body, delta, 500)
    assert not propose_table_inset(
        body, compare_layout(source, measure_layout(grid(60, 4)), {}, []), 500
    )
    assert not propose_table_inset(body, compare_layout(render, source, {}, []), 500)
    assert not propose_table_inset(body.replace("2.0pt", "auto"), delta, 500)


def test_blank_and_intentional_whitespace():
    a = grid(50)
    a[930:935, 340:360] = 0
    ref = measure_layout(a)
    blank = measure_layout(np.full_like(a, 255))
    assert blank.extent is None
    assert ref.extent.bottom < 46
    assert compare_layout(ref, ref, {}, []).penalty == 0
    assert compare_layout(blank, blank, {}, []).review() == []
    assert compare_layout(ref, blank, {}, []).review() == ["ink_presence", "grid_unmatched"]


def line_evidence(dy=15, reflow=False):
    words = ["".join(chr(0x4E00 + 12 * i + j) for j in range(12)) for i in range(7)]
    page = {
        "width_bp": 200,
        "lines": [
            {"style_id": "body", "source_bbox_bp": [20, i * 16, 180, i * 16 + 11], "text": word}
            for i, word in enumerate(words)
        ],
    }
    if reflow:
        words[1], words[2] = words[1] + words[2][:1], words[2][1:]
    pdf = [{"text": word, "top": i * dy, "bottom": i * dy + 10} for i, word in enumerate(words)]
    shape = measure_layout(grid(60))
    return compare_layout(shape, shape, page, pdf)


def test_line_evidence_and_shared_pitch_solver():
    d = line_evidence()
    assert (d.eligible_breaks, d.matched_breaks, d.preserved_breaks) == (6, 6, 6)
    assert d.pitch_pairs == 5 and d.pitch_delta_pt == -1
    moved = line_evidence(reflow=True)
    assert moved.matched_breaks == 6 and moved.preserved_breaks == 5
    assert moved.penalty > d.penalty
    assert "breaks_or_alignment" in moved.review()
    theme = "#let BODY_LEADING = 6.00pt"
    assert solve_book_leading([d], 1, theme) is None
    assert solve_book_leading([d, line_evidence(17)], 1, theme) is None
    assert solve_book_leading([d, d], 1, theme) == 1.06
    assert solve_book_leading([line_evidence(17)] * 2, 1, theme) == 0.92
    assert solve_book_leading([line_evidence(16)] * 2, 1, theme) is None


def test_selection_refuses_content_loss_or_compression():
    a, b = measure_layout(grid(80)), measure_layout(grid(60))
    bad = RelationalPageTelemetry(
        page_number=1, compiled=True, cjk_recall=1, layout=compare_layout(a, b, {}, [])
    )
    good = bad.model_copy(update={"layout": compare_layout(a, a, {}, [])})
    assert _prefer_candidate(good, bad)
    assert not _prefer_candidate(bad.model_copy(update={"qa_defects_found": 1}), good)
    for change in (
        {"cjk_recall": 0.99},
        {"num_token_recall": 0.95},
        {"missing_tables": 1},
        {"formula_recall": 0.8},
    ):
        assert not _prefer_candidate(good.model_copy(update=change), bad)


def test_single_missing_formula_and_repeated_tags(tmp_path: Path):
    pdf = tmp_path / "tags.pdf"
    pdf.write_bytes(typst.compile(b"(1)", format="pdf"))
    tel = _verify_page_structural(
        pdf, 1, "", ["(1)", "(1)"], ["x=y"], [], "(1)", 1, 0, 0, expected_tables=1
    )
    assert tel.num_token_recall == 0.5
    assert tel.formula_recall == 0 and tel.missing_formulas
    assert tel.missing_tables == 1


def test_continuous_assembly_and_offline_audit(tmp_path: Path):
    theme = """#let BODY_LEADING = 10pt
#let PAR_SPACING = 10pt
#let FIG_SCALE_STATE = state("figure", 1)
#let LEAD_SCALE_STATE = state("lead", 1)
#set par(leading: BODY_LEADING, spacing: PAR_SPACING)
"""

    def sample(n, scale):
        setup = _page_setup_block(
            300,
            400,
            30,
            30,
            30,
            30,
            is_odd=n % 2 == 1,
            header_content=None,
            footer_content=None,
            header_ascent=10,
            footer_descent=10,
            micro_scale=scale,
        )
        return _scoped_page(n, setup, "Alpha\\\nBeta\\\nGamma\n\n$ x = y $\n\nDelta")

    def compile_pdf(name, pages):
        path = tmp_path / name
        path.write_bytes(
            typst.compile((theme + "\n#pagebreak(weak: true)\n".join(pages)).encode(), format="pdf")
        )
        return path

    single = compile_pdf("single.pdf", [sample(2, 1)])
    book = compile_pdf("book.pdf", [sample(1, 0.88), sample(2, 1), sample(3, 1)])
    with pdfplumber.open(single) as a, pdfplumber.open(book) as b:
        positions = [c["top"] for c in a.pages[0].chars]
        assert len(b.pages) == 3
        assert [c["top"] for c in b.pages[0].chars] != positions
        for page in b.pages[1:]:
            assert [c["top"] for c in page.chars] == pytest.approx(positions)
    program = tmp_path / "program.json"
    program.write_text(
        json.dumps(
            {
                "source_sha256": file_hash(book),
                "content": {"pages": [{"page_number": n} for n in (1, 2, 3)]},
            }
        )
    )
    assert audit_book(book, book, program)["review_pages"] == []
    with pytest.raises(ValueError, match="Cannot align"):
        audit_book(book, single, program)
    with pytest.raises(ValueError, match="hash"):
        audit_book(single, book, program)


def test_decoded_page_sequence():
    from bookrecon.v2_pipeline import _check_decoded_pages

    _check_decoded_pages([1, 3], [3, 1, 8], 2)
    with pytest.raises(ValueError, match="requested"):
        _check_decoded_pages([1, 8], [1, 3, 8], None)
    with pytest.raises(ValueError, match="duplicate"):
        _check_decoded_pages([1, 1], None, None)


def test_ambiguous_repeat_and_mismatched_rulings():
    a, b = measure_layout(grid(80)), measure_layout(grid(100, 4))
    lines = [
        {"text": "甲乙丙丁" * 3, "style_id": "body", "source_bbox_bp": [0, y, 90, y + 9]}
        for y in range(0, 75, 15)
    ]
    d = compare_layout(a, b, {"lines": lines, "width_bp": 100}, [])
    assert d.eligible_breaks == 0 and d.pitch_delta_pt is None
    assert "grid_rows" in d.review()
    assert propose_table_inset("#table(inset: (x: 1pt, y: 2pt), [A])", d, 500) is None


def test_partial_table_fit_and_geometry_hint():
    from bookrecon.harness.prompts import build_stage3b_relational_qa_prompt

    a, b = measure_layout(grid(80)), measure_layout(grid(60))
    delta = compare_layout(a, b, {}, [])
    body = "#table(inset: (x: 1pt, y: 2pt), [A])"
    assert "y: 4.50pt" in propose_table_inset(body, delta, 500, 0.5)
    msg = build_stage3b_relational_qa_prompt(
        rnd=2,
        pnum=1,
        hard_issues=[],
        cur_body=body,
        include_blockquote=False,
        layout_hint={"bottom_pp": delta.bottom_pp},
    )
    assert "Soft geometry" in msg and "bottom_pp" in msg
