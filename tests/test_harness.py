"""Unit tests for BookRecon v6 Agent Harness Engineering layer.

Covers:
  1. Immutable `BookDesignSystem` token binding & structural cohesion invariants.
  2. Deterministic Verifier Suite (`verify_page`): compiled-PDF glyph collisions,
     `RAW_MATH_SYNTAX_LEAK` across prose/grid/display_math, `NUMBERING_GAP`,
     `TRAPPED_FIGURE_CAPTION`, and `HEADING_WRONG_FONT`.
  3. End-to-end offline `run_harness_reconstruction_loop` observability (`trace.jsonl`,
     `design_system.json`, `harness_report.json`, `diff-p*.png`, 0 overflow, 0 raster images).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from bookrecon.harness import (
    apply_design_system_to_book,
    build_book_design_system,
    run_harness_reconstruction_loop,
    verify_page,
)
from bookrecon.typst_engine.emitter import compile_book_typst, emit_book_typst
from bookrecon.typst_engine.ir import (
    BookTypstPalette,
    GridColumnCell,
    RichBookIR,
    RichFrame,
    RichPageIR,
)


def _make_test_palette() -> BookTypstPalette:
    return BookTypstPalette(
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


def test_design_system_enforces_token_invariants_and_cohesion() -> None:
    pal = _make_test_palette()
    # Deliberately introduce drift: random indents (24.86pt, 12.84pt), inconsistent table notes,
    # broken theorem clause (Songti sandwiched between two Heiti clauses), and Songti heading.
    page = RichPageIR(
        page_number=1,
        width_bp=420.0,
        height_bp=595.0,
        margin_left_bp=50.0,
        margin_right_bp=370.0,
        frames=[
            RichFrame(
                frame_id="h1",
                kind="prose",
                style_id="body",
                x_bp=50.0,
                y_bp=60.0,
                width_bp=320.0,
                height_bp=16.0,
                font_class="songti",
                size_pt=10.5,
                leading_pt=15.0,
                text="习题 1-2",
            ),
            RichFrame(
                frame_id="th1",
                kind="prose",
                x_bp=50.0,
                y_bp=90.0,
                width_bp=320.0,
                height_bp=15.0,
                font_class="heiti",
                size_pt=10.5,
                leading_pt=15.0,
                first_line_indent_bp=24.86,
                text="（1）在闭区间上连续；",
            ),
            RichFrame(
                frame_id="th2_broken",
                kind="prose",
                x_bp=50.0,
                y_bp=108.0,
                width_bp=320.0,
                height_bp=15.0,
                font_class="songti",
                size_pt=10.5,
                leading_pt=15.0,
                first_line_indent_bp=23.10,
                text="（2）在开区间内可导；",
            ),
            RichFrame(
                frame_id="th3",
                kind="prose",
                x_bp=50.0,
                y_bp=126.0,
                width_bp=320.0,
                height_bp=15.0,
                font_class="heiti",
                size_pt=10.5,
                leading_pt=15.0,
                first_line_indent_bp=21.0,
                text="（3）导数不为零。",
            ),
            RichFrame(
                frame_id="tn1",
                kind="prose",
                x_bp=50.0,
                y_bp=200.0,
                width_bp=320.0,
                height_bp=24.0,
                font_class="songti",
                size_pt=8.0,
                leading_pt=11.0,
                first_line_indent_bp=16.0,
                text="注明：原始档案统计数字。",
            ),
            RichFrame(
                frame_id="tn2",
                kind="prose",
                x_bp=50.0,
                y_bp=240.0,
                width_bp=320.0,
                height_bp=14.0,
                font_class="kaiti",
                size_pt=9.5,
                leading_pt=13.0,
                first_line_indent_bp=12.84,
                text="资料来源：河北省档案馆。",
            ),
            RichFrame(
                frame_id="fn1",
                kind="footnote",
                x_bp=50.0,
                y_bp=520.0,
                width_bp=320.0,
                height_bp=18.0,
                size_pt=8.0,
                leading_pt=11.0,
                first_line_indent_bp=12.84,
                text="① 测试脚注。",
            ),
        ],
    )
    ir = RichBookIR(palette=pal, pages=[page])
    ds = build_book_design_system(ir, vlm_config=None)
    ds.leadin_bold_enabled = True
    apply_design_system_to_book(ir, ds)

    fmap = {f.frame_id: f for f in ir.pages[0].frames}
    assert fmap["h1"].style_token == "section_heading"
    assert fmap["h1"].font_class == "heiti"
    # Contiguous theorem cohesion heals the sandwiched Songti clause into `theorem`!
    assert fmap["th2_broken"].style_token == "theorem"
    assert fmap["th2_broken"].font_class == "heiti"
    # Exact 2em canonical indents (no noisy 24.86pt / 12.84pt!)
    assert fmap["th1"].first_line_indent_bp == round(2.0 * ds.tokens["theorem"].size_pt, 2)
    assert fmap["fn1"].first_line_indent_bp == round(2.0 * ds.tokens["footnote"].size_pt, 2)
    # Both table notes share IDENTICAL font_class and size_pt!
    assert fmap["tn1"].style_token == "table_note"
    assert fmap["tn2"].style_token == "table_note"
    assert fmap["tn1"].font_class == fmap["tn2"].font_class
    assert fmap["tn1"].size_pt == fmap["tn2"].size_pt


def test_deterministic_verifiers_catch_leaks_gaps_and_real_collisions(tmp_path: Path) -> None:
    pal = _make_test_palette()
    page = RichPageIR(
        page_number=1,
        width_bp=420.0,
        height_bp=595.0,
        margin_left_bp=50.0,
        margin_right_bp=370.0,
        frames=[
            # Two prose frames placed at almost identical y -> real compiled PDF glyph collision!
            RichFrame(
                frame_id="col_a",
                kind="prose",
                style_token="body",
                x_bp=50.0,
                y_bp=80.0,
                width_bp=320.0,
                height_bp=14.0,
                size_pt=10.5,
                leading_pt=15.0,
                text="这是一行必然发生重叠碰撞的测试中文正文。",
            ),
            RichFrame(
                frame_id="col_b",
                kind="prose",
                style_token="body",
                x_bp=50.0,
                y_bp=82.0,
                width_bp=320.0,
                height_bp=14.0,
                size_pt=10.5,
                leading_pt=15.0,
                text="这是一行必然发生重叠碰撞的测试中文正文。",
            ),
            # Raw LaTeX leak in prose + trapped figure caption
            RichFrame(
                frame_id="leak_p",
                kind="prose",
                style_token="body",
                x_bp=50.0,
                y_bp=130.0,
                width_bp=320.0,
                height_bp=16.0,
                size_pt=10.5,
                leading_pt=15.0,
                text=r"函数 \frac{1}{n} 的位置见图 3-14",
            ),
            # Raw Typst/CJK leak in display_math
            RichFrame(
                frame_id="leak_dm",
                kind="display_math",
                x_bp=50.0,
                y_bp=165.0,
                width_bp=320.0,
                height_bp=20.0,
                size_pt=10.5,
                text="integral v dif u 要比 integral u dif v 容易积出",
            ),
            # Grid sequence missing (2): (1), (3), (4)
            RichFrame(
                frame_id="g1",
                kind="grid_row",
                x_bp=50.0,
                y_bp=210.0,
                width_bp=320.0,
                height_bp=20.0,
                size_pt=10.0,
                grid_cells=[
                    GridColumnCell(x_bp=60.0, width_bp=140.0, text=r"(1) $\frac{1}{n}$"),
                    GridColumnCell(x_bp=210.0, width_bp=140.0, text=r"(3) $\frac{1}{n^2}$"),
                ],
            ),
            RichFrame(
                frame_id="g2",
                kind="grid_row",
                x_bp=50.0,
                y_bp=240.0,
                width_bp=320.0,
                height_bp=20.0,
                size_pt=10.0,
                grid_cells=[
                    GridColumnCell(x_bp=60.0, width_bp=140.0, text=r"(4) $n \uparrow 9$"),
                ],
            ),
        ],
    )
    ir = RichBookIR(palette=pal, pages=[page])
    ds = build_book_design_system(ir, vlm_config=None)
    src = emit_book_typst(ir)
    comp = compile_book_typst(src, pal, tmp_path / "compile", ppi=108.0)
    ren_g = cv2.imread(comp.page_images[0], cv2.IMREAD_GRAYSCALE)
    assert ren_g is not None

    report = verify_page(
        page,
        Path(comp.pdf_path),
        0,
        ds,
        ren_g,
        ren_g,
        expected_pages=1,
        actual_pages=comp.page_count,
        image_xobjects=comp.total_image_xobjects,
    )
    codes = {v.code for v in report.violations}
    assert "COLLISION_GLYPH_OVERLAP" in codes
    assert "RAW_MATH_SYNTAX_LEAK" in codes
    assert "TRAPPED_FIGURE_CAPTION" in codes
    assert "NUMBERING_GAP" in codes
    assert "MATH_OCR_GARBAGE" in codes
    assert report.p0_count >= 5


def test_harness_offline_loop_writes_observability_artifacts(tmp_path: Path) -> None:
    pal = _make_test_palette()
    page = RichPageIR(
        page_number=1,
        width_bp=420.0,
        height_bp=595.0,
        margin_left_bp=50.0,
        margin_right_bp=370.0,
        frames=[
            RichFrame(
                frame_id="p0001-prose-001",
                kind="prose",
                x_bp=50.0,
                y_bp=70.0,
                width_bp=320.0,
                height_bp=32.0,
                size_pt=10.5,
                leading_pt=15.0,
                first_line_indent_bp=21.0,
                text="这是一个干净的标准中文出版正文段落，用于验证无外部接口时 Harness 闭环与可观测日志产出。",
                line_count=2,
            ),
            RichFrame(
                frame_id="p0001-folio-001",
                kind="folio",
                x_bp=330.0,
                y_bp=555.0,
                width_bp=40.0,
                height_bp=12.0,
                size_pt=9.5,
                align="right",
                text="1",
            ),
        ],
    )
    ir = RichBookIR(palette=pal, pages=[page])
    # Generate synthetic ground-truth scan directly from clean Typst render
    src = emit_book_typst(ir)
    base_comp = compile_book_typst(src, pal, tmp_path / "gt", ppi=108.0)
    scan_g = cv2.imread(base_comp.page_images[0], cv2.IMREAD_GRAYSCALE)
    assert scan_g is not None and isinstance(scan_g, np.ndarray)

    out_dir = tmp_path / "harness_run"
    res = run_harness_reconstruction_loop(ir, {1: scan_g}, out_dir, vlm_config=None, max_rounds=2, ppi=108.0)

    assert res.final_overflow_pages == 0
    assert res.compile_result.total_image_xobjects == 0
    assert res.total_lint_p0_after == 0
    assert len(res.page_summaries) == 1
    assert res.page_summaries[0].final_style_purity == 1.0
    assert (out_dir / "design_system.json").is_file()
    assert (out_dir / "harness_report.json").is_file()
    assert (out_dir / "trace.jsonl").is_file()
    assert len(res.compare_images) == 1
    assert len(res.diff_images) == 1
    trace_lines = [json.loads(ln) for ln in (out_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(r["stage"] == "design_system_locked" for r in trace_lines)
    assert any(r["stage"] == "initial_audit" for r in trace_lines)


def test_open_composer_sandbox_and_deterministic_verifiers(tmp_path: Path) -> None:
    """Verify v7 Open-Layout AI Typst Harness sandbox, literal-`$` leak detector, and missing-line recall."""
    from bookrecon.harness.open_composer import (
        _sanitize_page_typst,
        _verify_compiled_open_page,
    )

    # 1. Sandbox strips fences & `#set page` / `#pagebreak`, blocks `#read` / `#import`
    cleaned, err = _sanitize_page_typst("```typst\n#set page(margin: 10pt)\n#pagebreak()\nHello Typst\n```")
    assert err is None
    assert cleaned == "Hello Typst"

    blocked, b_err = _sanitize_page_typst("#read(\"/etc/passwd\")")
    assert blocked == "" and b_err is not None

    blocked2, b_err2 = _sanitize_page_typst("#import \"@preview/foo:0.1.0\": *")
    assert blocked2 == "" and b_err2 is not None

    # 2. Deterministic verifier detects literal `$lambda$` leak and dropped CJK line on a compiled Typst PDF
    pal = _make_test_palette()
    typ_src = f"""\
#set page(width: 420pt, height: 595pt, margin: 40pt)
#set text(font: "{pal.songti_family}", size: 10.5pt)
#let thm(title) = box(stroke: 0.5pt, inset: 6pt)[*#title*]
#thm("$lambda$ 的重数等于其共轭的重数")

这里保留了第一段正常排版文本。
"""
    comp = compile_book_typst(typ_src, pal, tmp_path / "open_check", ppi=108.0)
    ren_g = cv2.imread(comp.page_images[0], cv2.IMREAD_GRAYSCALE)
    assert ren_g is not None

    ref_lines = [
        "的重数等于其共轭的重数",
        "这里保留了第一段正常排版文本。",
        "这是一行被漏掉的定理要点内容需要被精确捕捉。",
    ]
    ref_cjk = "".join(ch for ln in ref_lines for ch in ln if "\u4e00" <= ch <= "\u9fff")
    tel, _ps, _diff, _zoom = _verify_compiled_open_page(
        Path(comp.pdf_path),
        ren_g,
        ren_g,
        page_number=1,
        ref_cjk=ref_cjk,
        ref_lines=ref_lines,
        actual_pages=comp.page_count,
        image_xobjects=comp.total_image_xobjects,
    )
    assert tel.compiled is True
    assert tel.literal_dollar_leaks >= 1
    assert tel.cjk_recall < 0.85
    assert tel.bigram_recall < 0.85
    assert any("漏掉的定理要点" in ln for ln in tel.missing_lines)


def test_v8_multiscript_font_catalog_and_open_composer_invariants() -> None:
    """Verify v8 70+-family Multi-Script Font Catalog, slot splitting, LaTeX->Typst math sanitizer, and margin clamping."""
    from bookrecon.glyphs.font_catalog import discover_multiscript_catalog
    from bookrecon.harness.open_composer import (
        _detect_printed_parity,
        _measure_page_vertical_bands,
        _sanitize_page_typst,
        _split_page_slots,
    )
    from bookrecon.tex.template import BookTemplate

    # 1. Multi-script catalog covers CJK + Latin Serif/Sans/Mono + OpenType Math + multi-dir weights
    cat = discover_multiscript_catalog()
    assert len(cat.families) >= 50
    assert len(cat.by_category("cjk_songti")) >= 5
    assert len(cat.by_category("cjk_heiti")) >= 5
    assert len(cat.by_category("cjk_kaiti")) >= 5
    assert len(cat.by_category("cjk_fangsong")) >= 3
    assert len(cat.by_category("latin_serif")) >= 5
    assert len(cat.by_category("latin_sans")) >= 4
    assert len(cat.by_category("math")) >= 6
    assert cat.has_family("TeX Gyre Termes Math")
    assert cat.has_family("NewComputerModernMath")

    # 2. Balanced `#header-slot[...]` / `#footer-slot[...]` extraction
    raw_slots = "#header-slot[#page-header([第1章 [引言]], is_odd: IS_ODD_PAGE)]\n#footer-slot[#page-footer(130, is_odd: IS_ODD_PAGE)]\n正文开始。"
    hdr, ftr, body = _split_page_slots(raw_slots)
    assert hdr == "#page-header([第1章 [引言]], is_odd: IS_ODD_PAGE)"
    assert ftr == "#page-footer(130, is_odd: IS_ODD_PAGE)"
    assert body == "正文开始。"

    # 3. Sanitizer converts accidental LaTeX `\(...\)`, strips top-level leading overrides, and fixes nested font tuples
    dirty = (
        "#set par(first-line-indent: 2em, leading: 1.2em, justify: true)\n"
        "#text(font: (FONT_HEADING, \"TeX Gyre Heros\"))[标题]\n"
        "其中 \\(t\\) 为参数，点 \\((x, y)\\) 满足要求。"
    )
    clean, err = _sanitize_page_typst(dirty)
    assert err is None
    assert "leading: 1.2em" not in clean
    assert "font: FONT_HEADING" in clean
    assert "$t$" in clean and "$(x, y)$" in clean

    # 4. Printed-folio odd/even parity overrides frontmatter-shifted PDF page index
    prog_page = {
        "page_number": 145,  # PDF index is odd, but printed folio is 130 (EVEN!)
        "lines": [
            {"text": "· 130 ·", "style_id": "folio", "source_bbox_bp": [40.0, 580.0, 80.0, 592.0]},
            {"text": "正文短行", "style_id": "body", "source_bbox_bp": [45.0, 80.0, 380.0, 220.0]},
        ],
    }
    assert _detect_printed_parity(prog_page, 145, 615.0) is False

    # 5. Half-filled page bottom margin is safely clamped (<= 16% of page height, never 290pt!)
    tmpl = BookTemplate(
        trim_width_bp=440.0,
        trim_height_bp=620.0,
        margin_inner_bp=46.0,
        margin_outer_bp=46.0,
        margin_top_bp=55.0,
        margin_bottom_bp=295.0,
        body_font_path="dummy.ttf",
        latin_font_path="dummy.otf",
        math_font_path="dummy.otf",
        body_size_pt=10.5,
        body_leading_pt=15.0,
        heading_size_pt=14.0,
    )
    m_top, m_bot, _ha, _fd = _measure_page_vertical_bands(prog_page, tmpl, 620.0)
    assert 22.0 <= m_top <= 100.0
    assert 22.0 <= m_bot <= 100.0
