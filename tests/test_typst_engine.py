"""Unit tests for BookRecon v5 Frame-Anchored Typst Precision Engine & Per-Block Visual Surgery."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bookrecon.program import BookProgram, BookSpecV2, GridSpec, LeadingRule
from bookrecon.tex.template import BookTemplate
from bookrecon.typst_engine.emitter import compile_book_typst, emit_book_typst
from bookrecon.typst_engine.ir import (
    BookTypstPalette,
    GridColumnCell,
    InlineStyleSpan,
    RichBookIR,
    RichFrame,
    RichPageIR,
    TableGridData,
    _dedup_and_resolve_frame_collisions,
)
from bookrecon.typst_engine.math_conv import latex_math_to_typst
from bookrecon.typst_engine.prose_norm import normalize_prose_typography
from bookrecon.typst_engine.rules import BookFolioSpec, invert_book_global_rules
from bookrecon.typst_engine.surgery import run_typst_visual_surgery_loop


def test_latex_math_to_typst_core_constructs() -> None:
    t_frac, tag = latex_math_to_typst(r"\frac{f(b)-f(a)}{F(b)-F(a)} = \frac{f'(\xi)}{F'(\xi)} \tag{1}")
    assert tag == "1"
    assert "frac(" in t_frac
    assert "xi" in t_frac

    # Top-level commas inside `cases` rows must be quoted as `","` so Typst doesn't split extra rows!
    t_cases, _ = latex_math_to_typst(
        r"f'(x) = \left\{\begin{aligned} 2x-3, & x \in (-3,1)\cup(2,4), \\ -2x+3, & x \in (1,2). \end{aligned}\right."
    )
    assert "cases(" in t_cases
    assert '","' in t_cases
    assert "union" in t_cases

    # Leading superscript / outer `$` must never raise `unexpected hat`
    t_hat, _ = latex_math_to_typst(r"$^\ast 18 + x^2^3$")
    assert '""^' in t_hat

    t_ub, _ = latex_math_to_typst(r"\underbrace{0.99\cdots 9}_{n\text{个}9}")
    assert "underbrace(" in t_ub
    assert '"个"' in t_ub

    # Unbalanced delimiters & bare CJK must never produce invalid Typst syntax
    t_unbal, _ = latex_math_to_typst(r"f(x) 在区间 [a, b 上连续")
    assert '"["' in t_unbal
    assert '"在区间"' in t_unbal


def test_dedup_and_resolve_frame_collisions() -> None:
    dm = RichFrame(
        frame_id="m1",
        kind="display_math",
        x_bp=50.0,
        y_bp=200.0,
        width_bp=300.0,
        height_bp=40.0,
        text="x^2 + y^2 = 1",
    )
    # Residual OCR line overlapping inside the display_math box should be dropped
    dup_prose = RichFrame(
        frame_id="p_dup",
        kind="prose",
        x_bp=80.0,
        y_bp=210.0,
        width_bp=200.0,
        height_bp=14.0,
        text="x^2 + y^2 = 1",
    )
    clean_prose = RichFrame(
        frame_id="p_ok",
        kind="prose",
        x_bp=50.0,
        y_bp=260.0,
        width_bp=300.0,
        height_bp=15.0,
        text="由上式可得结论。",
    )
    out = _dedup_and_resolve_frame_collisions([dm, dup_prose, clean_prose])
    ids = [f.frame_id for f in out]
    assert "m1" in ids
    assert "p_ok" in ids
    assert "p_dup" not in ids


def test_emit_compile_and_offline_surgery_pure_vector(tmp_path: Path) -> None:
    pal = BookTypstPalette(
        songti_family="Songti SC",
        heiti_family="Heiti SC",
        kaiti_family="Kaiti SC",
        fangsong_family="STFangsong",
        latin_family="STIX Two Text",
        math_family="STIX Two Math",
        header_family="Songti SC",
        footnote_family="Songti SC",
        font_dirs=[
            d
            for d in (
                "/System/Library/Fonts/Supplemental",
                "/Library/TeX/Root/texmf-dist/fonts/opentype/public/stix2-otf",
                str(Path.home() / "Library/Fonts"),
            )
            if Path(d).is_dir()
        ],
    )

    page = RichPageIR(
        page_number=1,
        width_bp=420.0,
        height_bp=595.0,
        margin_left_bp=50.0,
        margin_right_bp=370.0,
        frames=[
            RichFrame(
                frame_id="p0001-rule-001",
                kind="rule",
                x_bp=50.0,
                y_bp=52.0,
                width_bp=320.0,
                height_bp=0.45,
                stroke_width_bp=0.45,
            ),
            RichFrame(
                frame_id="p0001-prose-001",
                kind="prose",
                x_bp=50.0,
                y_bp=70.0,
                width_bp=320.0,
                height_bp=34.0,
                font_class="songti",
                size_pt=10.5,
                leading_pt=16.0,
                align="justify",
                first_line_indent_bp=21.0,
                text=r"例1 将 $\int u v' \mathrm{d}x$ 称为 \uwave{分部积分公式}，其中 $u,v$ 可导。",
                inline_styles=[InlineStyleSpan(start=0, end=2, font_class="heiti")],
                line_count=2,
            ),
            RichFrame(
                frame_id="p0001-math-001",
                kind="display_math",
                x_bp=50.0,
                y_bp=120.0,
                width_bp=320.0,
                height_bp=28.0,
                size_pt=10.5,
                text=r"\int u \mathrm{d}v = u v - \int v \mathrm{d}u",
                math_tag="1",
            ),
            RichFrame(
                frame_id="p0001-grid-001",
                kind="grid_row",
                x_bp=50.0,
                y_bp=162.0,
                width_bp=320.0,
                height_bp=18.0,
                size_pt=9.5,
                grid_cells=[
                    GridColumnCell(x_bp=50.0, width_bp=150.0, text=r"(1) $\sin x$"),
                    GridColumnCell(x_bp=210.0, width_bp=150.0, text=r"(2) $\cos x$"),
                ],
            ),
            RichFrame(
                frame_id="p0001-tbl-001",
                kind="table",
                x_bp=50.0,
                y_bp=200.0,
                width_bp=320.0,
                height_bp=90.0,
                size_pt=8.5,
                table_data=TableGridData(
                    table_style="open_sides",
                    col_widths_frac=[0.22, 0.26, 0.26, 0.26],
                    row_heights_frac=[0.45, 0.55],
                    col_alignments=["l", "c", "c", "r"],
                    rows=[
                        [
                            {"text": "类别", "colspan": 1, "rowspan": 1, "covered": False},
                            {"text": "民主讨论", "colspan": 1, "rowspan": 1, "covered": False},
                            {"text": "指标甲", "colspan": 1, "rowspan": 1, "covered": False},
                            {"text": "合计", "colspan": 1, "rowspan": 1, "covered": False},
                        ],
                        [
                            {"text": "十一区", "colspan": 1, "rowspan": 1, "covered": False},
                            {"text": "12", "colspan": 1, "rowspan": 1, "covered": False},
                            {"text": "34", "colspan": 1, "rowspan": 1, "covered": False},
                            {"text": "46", "colspan": 1, "rowspan": 1, "covered": False},
                        ],
                    ],
                ),
            ),
            RichFrame(
                frame_id="p0001-fn-001",
                kind="footnote",
                x_bp=50.0,
                y_bp=520.0,
                width_bp=320.0,
                height_bp=28.0,
                size_pt=8.0,
                leading_pt=11.0,
                first_line_indent_bp=12.8,
                text="① 注释第一条内容。\n② 注释第二条内容。",
                line_count=2,
            ),
        ],
    )
    ir = RichBookIR(palette=pal, pages=[page])
    src = emit_book_typst(ir)
    assert "#uwave[" in src
    assert "baseline: 3.4pt" in src
    assert "#table(" in src

    comp = compile_book_typst(src, pal, tmp_path / "compile", ppi=108.0)
    assert comp.page_count == 1
    assert comp.total_image_xobjects == 0
    assert comp.total_chars_extracted >= 30
    assert len(comp.page_images) == 1

    # Self-consistency check: feeding the compiled PNG as a synthetic scan must yield high IoU!
    import cv2

    scan_g = cv2.imread(comp.page_images[0], cv2.IMREAD_GRAYSCALE)
    assert scan_g is not None and isinstance(scan_g, np.ndarray)
    surg = run_typst_visual_surgery_loop(ir, {1: scan_g}, tmp_path / "surgery", vlm_config=None, ppi=108.0)
    assert surg.final_overflow_pages == 0
    assert surg.final_mean_row_corr >= 0.90
    assert surg.final_mean_ink_iou >= 0.70


def test_book_folio_spec_and_global_rules_offline() -> None:
    # Noisy OCR folios across 4 pages with front-matter offset -15 (printed = pdf - 15)
    # Odd printed pages -> right/recto, even printed pages -> left/verso
    spec = BookSpecV2(
        scale_pt_per_px=0.24,
        estimated_dpi=300.0,
        grid=GridSpec(
            n_chars=34,
            m_lines=32,
            leading_rule=LeadingRule(name="16pt", leading_pt=16.0),
        ),
        margins_odd_pt=(50.0, 370.0),
        margins_even_pt=(50.0, 370.0),
    )
    tmpl = BookTemplate(
        trim_width_bp=420.0,
        trim_height_bp=595.0,
        margin_inner_bp=50.0,
        margin_outer_bp=50.0,
        margin_top_bp=60.0,
        margin_bottom_bp=60.0,
        body_font_path="Songti.ttc",
        latin_font_path="STIX2Text.otf",
        math_font_path="STIX2Math.otf",
        body_size_pt=10.5,
        body_leading_pt=16.0,
        heading_size_pt=12.0,
    )
    prog = BookProgram(
        source_sha256="0" * 64,
        spec=spec,
        content={
            "pages": [
                {
                    "page_number": 41,
                    "width_bp": 420.0,
                    "height_bp": 595.0,
                    "lines": [
                        {"style_id": "folio", "text": "·26·", "source_bbox_bp": [50.0, 558.0, 74.0, 568.0]},
                        {"style_id": "body", "text": "设函数 $f(x)$ 在区间上连续。"},
                    ],
                },
                {
                    "page_number": 95,
                    "width_bp": 420.0,
                    "height_bp": 595.0,
                    "lines": [
                        {"style_id": "folio", "text": "·80.", "source_bbox_bp": [50.0, 558.0, 74.0, 568.0]},
                        {"style_id": "body", "text": "求导数 $f'(x)$ 的几何意义。"},
                    ],
                },
                {
                    "page_number": 198,
                    "width_bp": 420.0,
                    "height_bp": 595.0,
                    "lines": [
                        {"style_id": "folio", "text": "·183.", "source_bbox_bp": [340.0, 558.0, 368.0, 568.0]},
                    ],
                },
                {
                    "page_number": 280,
                    "width_bp": 420.0,
                    "height_bp": 595.0,
                    "lines": [
                        {"style_id": "folio", "text": "·265.", "source_bbox_bp": [340.0, 558.0, 368.0, 568.0]},
                    ],
                },
            ]
        },
    )
    rules = invert_book_global_rules(prog, tmpl, vlm_config=None)
    assert rules.book_domain == "stem_math"
    assert rules.math_inline_normalize is True
    assert rules.folio.offset == -15
    assert rules.folio.template == "· {n} ·"
    assert rules.folio.align_mode == "outer_mirror"
    # Printed page 26 (pdf 41, odd PDF but EVEN printed!) & 183 must format symmetrically
    assert rules.folio.format_folio(41) == "· 26 ·"
    assert rules.folio.format_folio(198) == "· 183 ·"
    assert isinstance(rules.folio, BookFolioSpec)


def test_normalize_prose_typography_humanities_and_stem() -> None:
    # Humanities: balanced parens + OCR digit/period cleanup, NO unwanted math conversion
    hum = normalize_prose_typography(
        "第二天有的披(扛）上锄头(1942年2月22日）。1。资料来源(单位：人），编号49-l-11，年份l942年。",
        math_mode=False,
    )
    assert "（扛）" in hum
    assert "（1942年2月22日）" in hum
    assert "（单位：人）" in hum
    assert "1. 资料来源" in hum
    assert "49-1-11" in hum
    assert "1942年" in hum

    # STEM math: promote bare inline math tokens while preserving existing $...$, \uwave{}, and units
    stem = normalize_prose_typography(
        r"函数 f(x) 在闭区间 [a, b] 上连续，在 x=0 及 x=-3 处有 \uwave{极值}，且点 M 处弦 AB 平行于 x轴，距离 100 km，共 3k 段。",
        math_mode=True,
    )
    assert "$f(x)$" in stem
    assert "$[a, b]$" in stem
    assert "$x = 0$" in stem or "$x=0$" in stem
    assert "$x = -3$" in stem or "$x=-3$" in stem
    assert r"\uwave{极值}" in stem
    assert "$x$轴" in stem
    assert "$3k$" in stem
    assert "100 km" in stem


def test_typst_explicit_par_first_line_indent_and_edge_syntax(tmp_path: Path) -> None:
    import pdfplumber

    pal = BookTypstPalette(
        songti_family="Songti SC",
        heiti_family="Heiti SC",
        kaiti_family="Kaiti SC",
        fangsong_family="STFangsong",
        latin_family="STIX Two Text",
        math_family="STIX Two Math",
        header_family="Songti SC",
        footnote_family="Songti SC",
        font_dirs=[
            d
            for d in (
                "/System/Library/Fonts/Supplemental",
                "/Library/TeX/Root/texmf-dist/fonts/opentype/public/stix2-otf",
                str(Path.home() / "Library/Fonts"),
            )
            if Path(d).is_dir()
        ],
    )
    page = RichPageIR(
        page_number=1,
        width_bp=420.0,
        height_bp=595.0,
        margin_left_bp=50.0,
        margin_right_bp=370.0,
        frames=[
            RichFrame(
                frame_id="p0001-indent-001",
                kind="prose",
                x_bp=50.0,
                y_bp=70.0,
                width_bp=220.0,
                height_bp=48.0,
                font_class="songti",
                size_pt=10.5,
                leading_pt=16.0,
                align="justify",
                first_line_indent_bp=21.0,
                text=(
                    r"这是一段测试首行缩进的较长中文正文，确保第一行缩进约两个汉字宽度而第二行自动回到左边界对齐。"
                    r"并且测试 \uwave{闭区间}.如果 紧接英文句点不报错。"
                ),
                line_count=3,
            ),
            RichFrame(
                frame_id="p0001-enum-002",
                kind="prose",
                x_bp=50.0,
                y_bp=150.0,
                width_bp=260.0,
                height_bp=24.0,
                font_class="songti",
                size_pt=9.5,
                leading_pt=14.0,
                align="justify",
                first_line_indent_bp=19.0,
                text="13. 设函数在闭区间上连续，验证带序号段首不会被吞掉。",
                line_count=1,
            ),
        ],
    )
    ir = RichBookIR(palette=pal, pages=[page])
    src = emit_book_typst(ir)
    assert "first-line-indent: (amount: 21.00pt, all: true)" in src
    assert r"13\. " in src
    assert "#uwave[闭区间];" in src

    comp = compile_book_typst(src, pal, tmp_path / "compile_indent", ppi=108.0)
    assert comp.page_count == 1
    assert comp.total_image_xobjects == 0

    with pdfplumber.open(comp.pdf_path) as pdf:
        words_text = pdf.pages[0].extract_text() or ""
        assert "13." in words_text
        assert "闭区间" in words_text
        assert "如果" in words_text
        # Verify physical first-line indent in PDF glyph coordinates:
        # Line 1 ("这") must start ~21pt right of Line 2's leftmost glyph inside the top prose frame!
        chars = [c for c in pdf.pages[0].chars if 65.0 <= c["top"] <= 135.0 and c["text"].strip()]
        # Group into visual lines by top coordinate
        lines_x0: list[tuple[float, float]] = []
        for c in sorted(chars, key=lambda x: (round(x["top"] / 4.0), x["x0"])):
            if not lines_x0 or abs(c["top"] - lines_x0[-1][0]) > 6.0:
                lines_x0.append((c["top"], c["x0"]))
        assert len(lines_x0) >= 2
        assert lines_x0[0][1] - lines_x0[1][1] >= 16.0

