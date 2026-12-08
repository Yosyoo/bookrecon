"""Unit tests for non-text detection, OTSL table parsing, pure-vector diagram tracing, and visual metrics."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pdfplumber

from bookrecon.bench.visual_metrics import evaluate_page_pair
from bookrecon.content.decoder import WordSlot
from bookrecon.content.inline_visual import (
    detect_line_underlines,
    format_text_with_explicit_gaps,
    inject_wavy_underlines_into_text,
)
from bookrecon.glyphs.retrieve import CandidateFont, prose_weight_penalty
from bookrecon.nontext import (
    detect_nontext_regions,
    parse_otsl_table,
    reconstruct_vector_diagram,
    render_table_latex,
)
from bookrecon.nontext.reconstruct import _estimate_table_col_geometry


def test_parse_otsl_table_and_render_styles():
    otsl = (
        "<ecel><fcel>1940年<fcel>1945年<nl>"
        "<fcel>贫雇农<fcel>83%<fcel>68.01%<nl>"
        "<fcel>合计<lcel><fcel>100%<nl>"
    )
    grid = parse_otsl_table(otsl)
    assert len(grid) == 3
    assert len(grid[0]) == 3
    assert grid[0][0].text == ""
    assert grid[1][1].text == "83%"
    assert grid[2][0].colspan == 2
    assert grid[2][1].covered is True

    tex_full = render_table_latex(grid, "full_grid", caption="表1-1 测试表", note="资料来源：测试。")
    assert r"\begin{tabularx}" in tex_full
    assert "|Y|Y|Y|" in tex_full
    assert r"83\%" in tex_full
    assert r"\multicolumn{2}{|c|}{合计}" in tex_full


def test_detect_table_and_vector_diagram_on_synthetic_page(tmp_path: Path):
    img = np.full((1600, 1200), 250, dtype=np.uint8)
    for y in (320, 380, 440, 500):
        cv2.line(img, (140, y), (1060, y), 20, 3)
    for x in (450, 760):
        cv2.line(img, (x, 320), (x, 500), 25, 2)

    cv2.line(img, (320, 1050), (880, 1050), 20, 3)
    cv2.line(img, (600, 780), (600, 1120), 20, 3)
    cv2.line(img, (400, 850), (600, 1050), 20, 3)
    cv2.line(img, (600, 1050), (800, 850), 20, 3)

    regions = detect_nontext_regions(
        img, body_pitch_px=38.0, margin_left_px=120.0, margin_right_px=1080.0, use_doclayout=False
    )
    assert len(regions) == 2
    tbl = next(r for r in regions if r.kind == "table")
    fig = next(r for r in regions if r.kind == "vector_diagram")
    assert tbl.table_style == "open_sides"
    assert tbl.n_horiz_rules == 4

    out_pdf = tmp_path / "diag.pdf"
    rec = reconstruct_vector_diagram(
        img, fig, scale_pt_per_px=0.24, output_pdf_path=out_pdf, caption="图1-1"
    )
    assert out_pdf.is_file()
    assert rec.caption == "图1-1"
    with pdfplumber.open(str(out_pdf)) as pdf:
        assert len(pdf.pages) == 1
        assert len(pdf.pages[0].images) == 0
        assert len(pdf.pages[0].curves) > 0 or len(pdf.pages[0].lines) > 0


def test_inline_wavy_underline_and_explicit_gaps():
    pitch = 40.0
    ink = np.zeros((160, 560), dtype=np.float32)
    chars = list("这函数称为绝对值函数。")
    words = [
        WordSlot(char=ch, conf=0.99, x0=20 + i * 40, y0=40, x1=56 + i * 40, y1=80)
        for i, ch in enumerate(chars)
    ]
    for x in range(220, 418):
        y = round(87.0 + 2.2 * float(np.sin((x - 220) * 2.0 * np.pi / 22.0)))
        ink[y - 1 : y + 2, x] = 0.95

    spans = detect_line_underlines(ink, words, body_pitch_px=pitch, next_line_y0_px=130.0)
    assert len(spans) == 1
    assert spans[0].kind == "uwave"
    assert spans[0].phrase == "绝对值函数"

    injected = inject_wavy_underlines_into_text("这函数称为绝对值函数。", spans)
    assert injected == r"这函数称为\uwave{绝对值函数}。"

    gapped = format_text_with_explicit_gaps("表2-21940—1949", [(4, 14.0)], min_gap_bp=6.5)
    assert gapped == "表2-2  1940—1949"


def test_table_col_alignment_weight_prior_and_visual_metrics():
    reg = CandidateFont(
        font_id="STSong-Reg",
        family="Songti SC",
        subfamily="Regular",
        postscript_name="STSongti-SC-Regular",
        path="/tmp/a.ttc",
        sha256="0",
    )
    bold = CandidateFont(
        font_id="STSong-Bold",
        family="Songti SC",
        subfamily="Bold",
        postscript_name="STSongti-SC-Bold",
        path="/tmp/a.ttc",
        sha256="0",
    )
    assert prose_weight_penalty(reg) == 0.0
    assert prose_weight_penalty(bold) > 0.025

    tbl = np.full((220, 600), 250, dtype=np.uint8)
    for y in (10, 60, 110, 160, 210):
        cv2.line(tbl, (10, y), (590, y), 20, 2)
    for x in (10, 210, 400, 590):
        cv2.line(tbl, (x, 10), (x, 210), 20, 2)
    for ry in (80, 130, 180):
        cv2.rectangle(tbl, (22, ry - 8), (80, ry + 8), 20, -1)
        cv2.rectangle(tbl, (275, ry - 8), (335, ry + 8), 20, -1)
        cv2.rectangle(tbl, (520, ry - 8), (578, ry + 8), 20, -1)
    widths, aligns = _estimate_table_col_geometry(tbl, 3)
    assert widths is not None and len(widths) == 3
    assert aligns == ["l", "c", "r"]

    pg = np.full((600, 420), 250, dtype=np.uint8)
    for y in range(80, 520, 28):
        cv2.rectangle(pg, (50, y), (370, y + 10), 25, -1)
    score, _hm = evaluate_page_pair(pg, pg, page_number=1)
    assert abs(score.leading_ratio - 1.0) < 0.05
    assert abs(score.ink_mass_ratio - 1.0) < 0.05
    assert score.worst_band_corr > 0.95
