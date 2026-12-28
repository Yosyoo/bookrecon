"""Comprehensive unit tests for BookRecon v15 Whole-Book Layout Inversion, Complex Tables, and Diagram Trimming."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pdfplumber
import pytest

from bookrecon.config import VLMConfig
from bookrecon.harness import (
    BookHierarchySpec,
    StructuredTableSpec,
    TableCellSpec,
    compile_book_theme_typst,
    emit_complex_table_typst,
    repair_table_grid_deterministic,
    validate_table_grid,
)
from bookrecon.harness.hierarchical_vlm import HeaderMasterSpec
from bookrecon.nontext.detect import NonTextRegion
from bookrecon.nontext.reconstruct import reconstruct_vector_diagram
from bookrecon.program import BookProgram, BookSpecV2, GridSpec, LeadingRule, SizeCode, StyleV2
from bookrecon.spec import (
    BookTemplate,
    build_whole_book_detail_crops,
    build_whole_book_visual_boards,
    render_whole_book_exemplars,
    scan_whole_book_census,
)
from bookrecon.typst_engine.compiler import compile_book_typst
from bookrecon.typst_engine.palette import build_typst_palette


def _make_minimal_book_context() -> tuple[BookProgram, BookTemplate]:
    sz = SizeCode(system="hao", name="五号", size_pt=10.5)
    lr = LeadingRule(name="1.5x", leading_pt=15.75)
    spec_v2 = BookSpecV2(
        scale_pt_per_px=72.0 / 300.0,
        estimated_dpi=300.0,
        grid=GridSpec(n_chars=34, m_lines=30, leading_rule=lr),
        styles={"body": StyleV2(role="body", size=sz, leading_rule=lr)},
    )
    prog = BookProgram(source_sha256="0" * 64, spec=spec_v2, content={"pages": []})
    tmpl = BookTemplate(
        trim_width_bp=455.0,
        trim_height_bp=640.0,
        margin_inner_bp=56.0,
        margin_outer_bp=56.0,
        margin_top_bp=62.0,
        margin_bottom_bp=56.0,
        body_font_path="",
        latin_font_path="",
        math_font_path="",
        body_size_pt=10.5,
        body_leading_pt=15.75,
        heading_size_pt=14.0,
    )
    return prog, tmpl


def test_whole_book_census_synthetic_pdf(tmp_path: Path) -> None:
    """Verify scan_whole_book_census detects parity flip, flanking_short header, mirrored folios, footnotes & archetypes."""
    prog, tmpl = _make_minimal_book_context()
    pal = build_typst_palette(tmpl)
    spec = BookHierarchySpec(
        header=HeaderMasterSpec(
            present=True,
            has_folio=False,
            odd_align="right",
            even_align="left",
            rule_style="flanking_short",
        ),
    )
    spec.footer.present = True
    spec.footer.odd_align = "right"
    spec.footer.even_align = "left"
    spec.footnote.marker_style = "circled"
    theme = compile_book_theme_typst(spec, pal, tmpl, prog)

    prose = "这是一段用于测试全书版式普查功能的中文正文段落，涵盖奇偶页眉镜像、底端页码偏移以及多种页面结构原型。"
    pages_typ: list[str] = [theme]
    # PDF page 1 = frontmatter / opener (no header, no folio); PDF pages 2..8 = printed folios 1..7 -> parity_flip = 1!
    pages_typ.append(
        "#set page(width: 455pt, height: 640pt, margin: (left: 56pt, right: 56pt, top: 62pt, bottom: 56pt), header: none, footer: none)\n"
        "#v(80pt)\n#h1[第一章 绪论]\n" + ("\n\n".join([prose * 2] * 4))
    )
    for pdf_p in range(2, 9):
        folio = pdf_p - 1  # Printed folio 1..7 -> (pdf_p - folio) % 2 == 1!
        is_odd_s = "true" if (folio % 2 == 1) else "false"
        hdr_title = "第一章 绪论" if (folio % 2 == 1) else "测试书名全书普查"
        body_extra = ""
        if pdf_p == 4:
            # Table archetype
            body_extra = (
                "\n#table-block(caption: [表 1-1 测试统计表])[\n"
                "  #table(columns: (1.5fr, 1fr, 1fr, 1fr, 1fr), stroke: 0.5pt + black,\n"
                "    [项目], [甲], [乙], [丙], [合计],\n"
                "    [第一组], [12], [18], [20], [50],\n"
                "    [第二组], [15], [25], [30], [70],\n"
                "    [第三组], [10], [22], [18], [50],\n"
                "    [总计], [37], [65], [68], [170])\n]\n"
            )
        elif pdf_p == 5:
            # Indented Kaiti quote archetype
            body_extra = "\n#indent-quote[" + (prose * 3) + "\n\n" + (prose * 3) + "]\n"
        elif pdf_p in (3, 6):
            # Footnote archetype with circled markers
            body_extra = (
                "\n根据相关档案记载#fn[《华北解放区历史资料选编》第12页。]，"
                "各地村庄的组织动员呈现明显差异#fn[《冀中区党委工作报告》（1948年），河北省档案馆。]。\n"
            )
        pages_typ.append(
            "\n#pagebreak(weak: true)\n"
            f"#let IS_ODD_PAGE = {is_odd_s}\n"
            f"#set page(width: 455pt, height: 640pt, margin: (left: 56pt, right: 56pt, top: 62pt, bottom: 56pt), "
            f"header-ascent: 14pt, footer-descent: 14pt, "
            f"header: [#page-header([{hdr_title}], is_odd: IS_ODD_PAGE)], "
            f"footer: [#page-footer([{folio}], is_odd: IS_ODD_PAGE)])\n"
            + "\n\n".join([prose * 2] * 3)
            + body_extra
            + "\n\n"
            + prose * 2
        )

    res = compile_book_typst("\n".join(pages_typ), pal, tmp_path / "synth_book", ppi=144.0)
    assert res.page_count == 8

    census = scan_whole_book_census(res.pdf_path, max_sample_pages=8, max_exemplars=6)
    assert census.total_pages == 8
    assert census.pages_scanned == 8
    assert census.printed_parity_flip == 1
    assert census.is_printed_odd(2) is True  # PDF p.2 == printed folio 1 (ODD)
    assert census.is_printed_odd(3) is False  # PDF p.3 == printed folio 2 (EVEN)
    assert census.header_rule_style == "flanking_short"
    assert census.header_odd_align == "right"
    assert census.header_even_align == "left"
    assert census.footer_present is True
    assert census.footer_odd_align == "right"
    assert census.footer_even_align == "left"
    assert census.footnote_marker_style == "circled"
    assert len(census.exemplar_pages) >= 4
    assert "odd_body" in census.exemplar_roles.values()
    assert "even_body" in census.exemplar_roles.values()

    ex_grays = render_whole_book_exemplars(res.pdf_path, census, dpi=180.0)
    contact, hf = build_whole_book_visual_boards(ex_grays, census)
    details = build_whole_book_detail_crops(ex_grays, census)
    assert contact is not None and contact.shape[0] > 200
    assert hf is not None and hf.shape[0] > 100
    assert details is not None and details.shape[0] > 100


def test_table_grid_validator_and_16col_vcell_compile(tmp_path: Path) -> None:
    """Verify deterministic 2D colspan/rowspan validation, repair, and pure-vector 16-col `#vcell` compilation."""
    # 16-column 3-level merged vertical-header table (mirrors complex statistical tables like 表 3-14!)
    hdr0 = [
        TableCellSpec(text="县别", rowspan=3),
        TableCellSpec(text="兵员合计", colspan=3),
        TableCellSpec(text="新兵来源", colspan=6),
        TableCellSpec(text="复员归队", colspan=4),
        TableCellSpec(text="比率", colspan=2),
    ]
    hdr1 = [
        TableCellSpec(text="总数", rowspan=2, vertical=True),
        TableCellSpec(text="参军人数", colspan=2),
        TableCellSpec(text="贫雇农", colspan=3),
        TableCellSpec(text="中农", colspan=3),
        TableCellSpec(text="归队逃兵", colspan=2),
        TableCellSpec(text="退回重补", colspan=2),
        TableCellSpec(text="占人口%", rowspan=2, vertical=True),
        TableCellSpec(text="占青壮%", rowspan=2, vertical=True),
    ]
    hdr2 = [
        TableCellSpec(text=lbl, vertical=True)
        for lbl in [
            "青壮年", "干部", "男丁", "青妇", "民兵", "男丁", "民兵", "党员", "本区", "外区", "原村", "转区",
        ]
    ]
    data_rows = [
        [TableCellSpec(text=f"第{r}区")] + [TableCellSpec(text=str(10 * r + c)) for c in range(15)]
        for r in range(1, 7)
    ]
    spec = StructuredTableSpec(
        caption="表 3-14 复杂十六列三层合并竖排表头测试表",
        note="资料来源：合成测试统计表。",
        n_cols=16,
        n_header_rows=3,
        table_style="open_sides",
        rows=[hdr0, hdr1, hdr2, *data_rows],
    )
    ok, errs = validate_table_grid(spec)
    assert ok, f"Expected valid 16-col grid, got errors: {errs}"

    # Verify deliberately broken ragged grid is caught and deterministically repaired
    broken = spec.model_copy(
        update={
            "rows": [
                hdr0,
                hdr1[:-1],  # missing last column (frees col 16 on row 2 & 3)!
                hdr2 + [TableCellSpec(text="多余列1"), TableCellSpec(text="多余列2")],  # overflows by 1!
                *data_rows,
            ]
        }
    )
    ok_bad, errs_bad = validate_table_grid(broken)
    assert not ok_bad and len(errs_bad) >= 2
    repaired = repair_table_grid_deterministic(broken)
    ok_rep, errs_rep = validate_table_grid(repaired)
    assert ok_rep, f"Repaired grid still invalid: {errs_rep}"

    # Emit Typst snippet and compile cleanly to 1-page pure-vector PDF with 0 raster images!
    snippet, plain_texts = emit_complex_table_typst(spec, n_tables_on_page=2)
    assert '#vcell("总数")' in snippet
    assert "compact: true" in snippet
    assert "表 3-14" in plain_texts[0]

    prog, tmpl = _make_minimal_book_context()
    pal = build_typst_palette(tmpl)
    theme = compile_book_theme_typst(BookHierarchySpec(), pal, tmpl, prog)
    doc = (
        theme
        + "\n#set page(width: 455pt, height: 640pt, margin: (left: 42pt, right: 42pt, top: 48pt, bottom: 48pt))\n"
        + snippet
        + "\n"
        + snippet
    )
    res = compile_book_typst(doc, pal, tmp_path / "tbl16", ppi=144.0)
    assert res.page_count == 1
    assert res.total_image_xobjects == 0
    with pdfplumber.open(res.pdf_path) as pdf:
        txt = pdf.pages[0].extract_text() or ""
    assert "兵员合计" in txt
    assert "第1区" in txt and "第6区" in txt


def test_vector_diagram_boundary_rescue_and_caption_trim(tmp_path: Path) -> None:
    """Verify reconstruct_vector_diagram rescues border-clipped ink AND trims detached bottom captions."""
    # Draw clean synthetic diagram on 300-DPI white canvas: axes + curve + bottom caption "Fig. 2.1"
    canvas = np.full((600, 600), 255, dtype=np.uint8)
    # Axes and curve inside y=[80..320], x=[100..460]
    cv2.line(canvas, (120, 100), (120, 310), 0, 3)
    cv2.line(canvas, (120, 310), (450, 310), 0, 3)
    cv2.line(canvas, (120, 310), (420, 140), 0, 3)
    # Axis tick label "O" sitting right below y=310 (y=316..342)
    cv2.putText(canvas, "O", (112, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 0, 2, cv2.LINE_AA)
    # Detached bottom caption "Fig. 2.1" separated by whitespace gap (y=368..400)
    cv2.putText(canvas, "Fig. 2.1", (215, 396), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2, cv2.LINE_AA)

    scale_pt = 72.0 / 300.0
    # Case A: Clipped bbox cutting through "O" at y=322 -> must expand to rescue "O" WITHOUT swallowing "Fig. 2.1"!
    reg_clipped = NonTextRegion(region_index=0, kind="vector_diagram", bbox_px=(95, 85, 465, 322), score=0.95)
    rec_a = reconstruct_vector_diagram(
        canvas, reg_clipped, scale_pt, tmp_path / "diag_rescued.pdf", separate_text=False
    )
    assert rec_a.height_bp > (322 - 85) * scale_pt  # rescued clipped bottom ink!

    # Case B: Over-inclusive bbox swallowing "Fig. 2.1" (y=415) -> must strip "Fig. 2.1" & populate caption!
    reg_with_cap = NonTextRegion(region_index=1, kind="vector_diagram", bbox_px=(95, 85, 465, 415), score=0.95)
    rec_b = reconstruct_vector_diagram(
        canvas, reg_with_cap, scale_pt, tmp_path / "diag_trimmed.pdf", separate_text=False
    )
    assert rec_b.height_bp < (395 - 85) * scale_pt
    assert "2.1" in rec_b.caption or "Fig" in rec_b.caption


def test_book_spec_cache_roundtrip(tmp_path: Path) -> None:
    """Verify BookHierarchySpec + font palette cache write/read produces zero-drift identical specs."""
    from bookrecon.glyphs.font_catalog import InferredFontPalette
    from bookrecon.harness import run_hierarchical_vlm_harness

    prog, tmpl = _make_minimal_book_context()
    # Provide 1 synthetic page with empty VLMConfig (offline path -> exercises cache save + cache hit!)
    prog.content["pages"] = [
        {
            "page_number": 2,
            "width_bp": 455.0,
            "height_bp": 640.0,
            "lines": [],
            "nontext_blocks": [],
        }
    ]
    blank_scan = np.full((640, 455), 250, dtype=np.uint8)
    cache_dir = tmp_path / "book_cache"
    cfg = VLMConfig(api_key_env="__BOOKRECON_TEST_UNSET_KEY__", base_url="", model="")

    # Pre-seed cache with a distinctive locked spec and verify cache-hit loads it verbatim
    cache_dir.mkdir(parents=True, exist_ok=True)
    locked = BookHierarchySpec(
        book_genre="Locked Cached Monograph",
        period_style="fullwidth_dot",
        period_char="．",
        header=HeaderMasterSpec(rule_style="flanking_short", odd_align="right", even_align="left"),
    )
    from bookrecon.harness.hierarchical_vlm import compile_book_theme_typst
    from bookrecon.harness.theme_cache import publish_theme, theme_directory
    from bookrecon.typst_engine.compiler import mitex_available
    from bookrecon.typst_engine.palette import build_typst_palette

    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "hierarchy_spec.json").write_text(locked.model_dump_json(indent=2), encoding="utf-8")
    (seed / "font_palette.json").write_text(InferredFontPalette().model_dump_json(indent=2), encoding="utf-8")
    theme = compile_book_theme_typst(locked, build_typst_palette(tmpl), tmpl, prog, use_mitex=mitex_available())
    (seed / "book_theme.typ").write_text(theme, encoding="utf-8")
    publish_theme(seed, theme_directory(cache_dir, prog.source_sha256, cfg.model, mitex_available()), prog.source_sha256)

    # Calling run_hierarchical_vlm_harness with offline VLMConfig hits cache on Stage 0/1
    # (0 pages composed when VLM is unconfigured; compile may raise RuntimeError on empty book)
    res = None
    try:
        res = run_hierarchical_vlm_harness(
            prog,
            tmpl,
            {2: blank_scan},
            tmp_path / "run_out",
            vlm_config=cfg,
            max_rounds=1,
            book_spec_cache=cache_dir,
        )
    except RuntimeError as exc:
        assert "compile" in str(exc).lower() or "typst" in str(exc).lower() or "empty" in str(exc).lower()
    if res is not None:
        assert res.spec_cache_hit is True
    loaded = BookHierarchySpec.model_validate_json((tmp_path / "run_out" / "hierarchy_spec.json").read_text(encoding="utf-8"))
    assert loaded.book_genre == "Locked Cached Monograph"
    assert loaded.header.rule_style == "flanking_short"
    assert loaded.period_char == "．"


def test_auto_fix_unknown_math_var() -> None:
    """Verify zero-token deterministic fixer splits LaTeX-style adjacent math identifiers (`px`, `ax`, `xOy`, `dx`)."""
    from bookrecon.harness.hierarchical_vlm import _auto_fix_unknown_math_var

    src = "抛物线 $y^2 = 2px$ 在 $xOy$ 平面上的积分 $integral varphi(t) dx$ 中 px 不在数学模式里。"
    f1 = _auto_fix_unknown_math_var(src, "error: unknown variable: px")
    assert f1 is not None and "$y^2 = 2p x$" in f1 and "中 px 不在" in f1
    f2 = _auto_fix_unknown_math_var(f1, "error: unknown variable: xOy")
    assert f2 is not None and "$x O y$" in f2
    f3 = _auto_fix_unknown_math_var(f2, "error: unknown variable: dx")
    assert f3 is not None and "$integral varphi(t) dif x$" in f3
    f4 = _auto_fix_unknown_math_var(f3, "error: unknown variable: varphi")
    assert f4 is not None and "$integral phi(t) dif x$" in f4


def test_page_geometry_and_alignment_macros_pdf_coords(tmp_path: Path) -> None:
    """Verify book-wide asymmetric odd/even margins + center vs flush-left vs 2em-indent alignment coordinates."""
    from bookrecon.harness.hierarchical_vlm import HeadingLevelSpec, PageGeometrySpec
    from bookrecon.harness.page_metrology import _build_page_reference_manifest

    prog, tmpl = _make_minimal_book_context()
    pal = build_typst_palette(tmpl)
    spec = BookHierarchySpec(
        page_geometry=PageGeometrySpec(
            margin_inner_pt=64.0,
            margin_outer_pt=38.0,
            margin_top_pt=58.0,
            margin_bottom_pt=52.0,
        ),
        h2=HeadingLevelSpec(size_pt=11.5, align="left", indent_em=2.0),
    )
    theme = compile_book_theme_typst(spec, pal, tmpl, prog)
    assert "#let MARGIN_INNER = 64.00pt" in theme
    assert "#let MARGIN_OUTER = 38.00pt" in theme

    doc = (
        theme
        + "\n#set page(width: 455pt, height: 640pt, margin: (left: MARGIN_INNER, right: MARGIN_OUTER, top: MARGIN_TOP, bottom: MARGIN_BOTTOM))\n"
        + "#noindent[续行顶格无缩进内容。]\n\n"
        + "#h2[三、左缩进两字标题]\n\n"
        + "#h2(align: center)[习 题 6-2]\n\n"
        + "#center-line[资料来源：居中标注测试]\n"
    )
    res = compile_book_typst(doc, pal, tmp_path / "align_test", ppi=144.0)
    assert res.page_count == 1
    with pdfplumber.open(res.pdf_path) as pdf:
        words = pdf.pages[0].extract_words()
    by_txt = {w["text"]: w for w in words}
    # Flush-left continuation starts right at MARGIN_INNER (~64pt)
    x_flush = next(w["x0"] for w in words if w["text"].startswith("续行"))
    # 2em-indented h2 starts ~21pt to the right of MARGIN_INNER
    x_ind = next(w["x0"] for w in words if w["text"].startswith("三、"))
    # Centered h2 sits near the center of [64, 455-38=417] -> midpoint ~240.5pt
    x_cen_start = next(w["x0"] for w in words if w["text"].startswith("习"))
    assert abs(x_flush - 64.0) < 3.0
    assert x_ind - x_flush >= 16.0
    assert x_cen_start > x_ind + 60.0
    assert any("资料来源" in k for k in by_txt)

    # Also verify manifest alignment tagger classifies PARAGRAPH-LEVEL indentation & alignment accurately
    # (NEVER tagging wrapped lines 2..N of an indented paragraph as `[PAR-FLUSH-0em]`!)
    prog_page = {
        "page_number": 1,
        "width_bp": 455.0,
        "height_bp": 640.0,
        "body_size_pt": 10.5,
        "lines": [
            {"text": "页首续行顶格满行基准文本用于确立左右版心边界范围一", "source_bbox_bp": [56.0, 100.0, 400.0, 112.0], "baseline_y_bp": 110.0},
            {"text": "这是同一段的第二行折行不应被标成顶格新段测试二", "source_bbox_bp": [56.0, 118.0, 398.0, 130.0], "baseline_y_bp": 128.0},
            {"text": "y = f(x)", "source_bbox_bp": [190.0, 136.0, 260.0, 148.0], "baseline_y_bp": 146.0, "is_formula": True},
            {"text": "于是所求弧长为", "source_bbox_bp": [56.0, 156.0, 130.0, 168.0], "baseline_y_bp": 166.0},
            {"text": "三、平面曲线的弧长", "source_bbox_bp": [78.0, 182.0, 180.0, 195.0], "baseline_y_bp": 193.0},
            {"text": "习 题 6-2", "source_bbox_bp": [196.0, 210.0, 260.0, 224.0], "baseline_y_bp": 222.0},
            {"text": "1948年5月", "source_bbox_bp": [330.0, 240.0, 398.0, 252.0], "baseline_y_bp": 250.0},
        ],
        "nontext_blocks": [],
    }
    manifest, _, _ = _build_page_reference_manifest(prog_page, pal, tmp_path / "assets", 500.0, expected_body_x0=56.0)
    assert "[PAR-FLUSH-0em] 页首续行顶格" in manifest
    assert "[PAR-FLUSH-0em] 这是同一段的第二行" not in manifest  # wrapped line 2 must stay untagged!
    assert "[PAR-FLUSH-0em] 于是所求弧长为" in manifest
    assert "[PAR-INDENT-2em] 三、平面曲线的弧长" in manifest
    assert "[CENTER] 习 题 6-2" in manifest
    assert "[RIGHT] 1948年5月" in manifest

    # Verify Typst indentation trap fixes: escaped numbered exercises (`6. 求...` -> `6\. 求...`),
    # `#h2(indent: 2em)` overriding center default, and deterministic `unclosed delimiter` bracket repair
    from bookrecon.harness.hierarchical_vlm import (
        _auto_fix_unknown_math_var,
        enforce_page_hierarchy_constraints,
    )

    cleaned, _, err = enforce_page_hierarchy_constraints(
        "#exercise-block[\n6. 求摆线的一拱与横轴所围成的图形的面积。\n]",
        period_char="。",
    )
    assert err is None and r"6\. 求摆线" in cleaned
    fixed_delim = _auto_fix_unknown_math_var("#indent-quote[\n  #noindent[未闭合段落", "error: unclosed delimiter")
    assert fixed_delim is not None and fixed_delim.endswith("]]")

    spec_center_h2 = BookHierarchySpec(
        h2=HeadingLevelSpec(size_pt=11.5, align="center", indent_em=0.0),
    )
    theme_c = compile_book_theme_typst(spec_center_h2, pal, tmpl, prog)
    doc_ex = (
        theme_c
        + "\n#set page(width: 300pt, height: 220pt, margin: 36pt)\n"
        + "#h2(indent: 2em)[三、左缩进覆盖居中]\n\n"
        + "#theorem-inline[定理 光滑曲线弧是可求长的。]\n\n"
        + "#exercise-block[\n6\\. 求由摆线的一拱与横轴所围成的图形的面积，验证第二行回退到顶格对齐。\n]\n"
    )
    res_ex = compile_book_typst(doc_ex, pal, tmp_path / "indent_traps", ppi=144.0)
    assert res_ex.page_count == 1
    with pdfplumber.open(res_ex.pdf_path) as pdf:
        tlines = pdf.pages[0].extract_text_lines()
    x_h2 = next(ln["x0"] for ln in tlines if "左缩进" in ln["text"])
    x_thm = next(ln["x0"] for ln in tlines if "光滑曲线弧" in ln["text"])
    x_ex1 = next(ln["x0"] for ln in tlines if ln["text"].startswith("6."))
    x_ex2 = next(ln["x0"] for ln in tlines if "验证第二行" in ln["text"] or "顶格" in ln["text"])
    # Margin is 36pt; 2em indent sits around 54-58pt; line 2 of exercise wraps back to ~36pt!
    assert 50.0 <= x_h2 <= 65.0, f"Expected 2em left-indented h2, got x0={x_h2}"
    assert 50.0 <= x_thm <= 65.0, f"Expected 2em indented theorem-inline, got x0={x_thm}"
    assert x_ex1 - x_ex2 >= 15.0, f"Expected exercise line 1 indented 2em over line 2 wrap: {x_ex1} vs {x_ex2}"


def test_v15_2_cjk_punctuation_slanted_ineq_arc_and_gray_vector_shading(tmp_path: Path) -> None:
    """Verify v15.2 typography invariants: CJK punctuation ownership, slanted GB <=/>=, vector #arc, and 2-layer gray shading."""
    from bookrecon.harness.hierarchical_vlm import FootnoteSpec

    prog, tmpl = _make_minimal_book_context()
    pal = build_typst_palette(tmpl)
    spec = BookHierarchySpec(
        ineq_style="slanted",
        body_leading_scale=1.25,  # must clamp to <=1.06 (no S2 double-counting!)
        figure_caption_bold=True,
        footnote=FootnoteSpec(marker_style="circled"),
    )
    theme = compile_book_theme_typst(spec, pal, tmpl, prog)
    assert 'covers: "latin-in-cjk"' in theme
    assert "#show sym.lt.eq: sym.lt.eq.slant" in theme
    assert "#show sym.gt.eq: sym.gt.eq.slant" in theme
    assert "math.attach(math.limits($#body$)" in theme
    assert "size: 0.62em" in theme
    # Leading must be clamped (<= 1.06x exact S2 leading measured against active font's Typst linebox, NOT 1.25x)
    from bookrecon.typst_engine.compiler import measure_typst_linebox_ratio

    lb_ratio = measure_typst_linebox_ratio(pal.songti_family, tuple(pal.font_dirs), is_cjk=True)
    raw_lead = tmpl.body_leading_pt - lb_ratio * tmpl.body_size_pt
    assert f"#let BODY_LEADING = {round(raw_lead * 1.06, 2):.2f}pt" in theme

    doc = (
        theme
        + "\n#set page(width: 420pt, height: 260pt, margin: 36pt)\n"
        + '他说：“1947年——测试……中间点·与脚注”#fn[注释内容]。\n\n'
        + "在弧 $arc(A B)$ 与 $arc(M_(i-1) M_i)$ 上满足 $alpha <= t <= beta$ 且 $y >= 0$。\n"
    )
    res = compile_book_typst(doc, pal, tmp_path / "v152_typog", ppi=144.0)
    assert res.page_count == 1
    assert res.total_image_xobjects == 0
    with pdfplumber.open(res.pdf_path) as pdf:
        chars = pdf.pages[0].chars or []
    # Verify CJK quotes/dashes/middle-dot are NOT hijacked by TeX Gyre Termes
    cjk_punct_fonts = {c["fontname"] for c in chars if c["text"] in ("“", "”", "—", "…", "·")}
    assert cjk_punct_fonts, "Expected Chinese punctuation chars in compiled PDF"
    assert all("Termes" not in fn for fn in cjk_punct_fonts), f"Latin font hijacked CJK punct: {cjk_punct_fonts}"

    # Verify two-layer pure-vector gray shading on a synthetic shaded geometry diagram (0 raster images!)
    canvas = np.full((360, 360), 255, dtype=np.uint8)
    # Smooth light-gray shaded triangle (intensity 180) + crisp black outline & axes (intensity 10)
    pts = np.array([[100, 260], [260, 260], [200, 90]], dtype=np.int32)
    cv2.fillPoly(canvas, [pts], 180)
    cv2.polylines(canvas, [pts], True, 10, 3)
    cv2.line(canvas, (60, 260), (310, 260), 10, 3)
    cv2.line(canvas, (100, 300), (100, 50), 10, 3)

    reg = NonTextRegion(region_index=0, kind="vector_diagram", bbox_px=(45, 35, 325, 315), score=0.95)
    fig_pdf = tmp_path / "shaded_vec.pdf"
    rec = reconstruct_vector_diagram(canvas, reg, 72.0 / 300.0, fig_pdf, separate_text=False)
    assert rec.asset_path == str(fig_pdf)
    assert fig_pdf.is_file() and fig_pdf.stat().st_size > 200
    # Verify pure vector (0 embedded raster images in the reconstructed diagram PDF!)
    with pdfplumber.open(fig_pdf) as fpdf:
        assert len(fpdf.pages[0].images) == 0
    # Verify the rendered diagram actually preserved smooth gray shading (mid-gray pixels present!)
    import pypdfium2 as pdfium

    r_doc = pdfium.PdfDocument(str(fig_pdf))
    r_gray = np.asarray(r_doc[0].render(scale=2.0).to_pil().convert("L"))
    gray_frac = float(((r_gray >= 150) & (r_gray <= 220)).mean())
    black_frac = float((r_gray < 80).mean())
    assert gray_frac > 0.05, f"Expected smooth vector gray fill, got gray_frac={gray_frac:.4f}"
    assert black_frac > 0.01, f"Expected crisp black strokes over gray fill, got black_frac={black_frac:.4f}"


def test_deterministic_blockquote_gating_and_paragraph_indentation_enforcement() -> None:
    """Verify code deterministically strips illicit blockquotes & enforces measured 2em vs 0em indentation."""
    from bookrecon.harness.hierarchical_vlm import enforce_page_hierarchy_constraints
    from bookrecon.harness.prompts import build_theme_api_doc

    assert "#blockquote" not in build_theme_api_doc(include_blockquote=False)
    assert "#blockquote" in build_theme_api_doc(include_blockquote=True)

    # Simulate a VLM page that wrongly wrapped body prose in `#indent-quote` and mis-applied `#noindent`
    bad_typst = (
        "#indent-quote[\n"
        "  #noindent[第一段正常首行缩进正文测试内容。]\n\n"
        "  #noindent[第二段也是正常首行缩进的正文。]\n"
        "]\n\n"
        "$ y = f(x) $\n\n"
        "公式后的顶格续行漏掉了无缩进包装。\n\n"
        "#noindent[新段落本该空两格却被错包了顶格。]\n"
    )
    truth = [
        ("第一段正常首行缩进正文", "indent_2em"),
        ("第二段也是正常首行缩进", "indent_2em"),
        ("公式后的顶格续行漏掉了", "flush_0em"),
        ("新段落本该空两格却被错", "indent_2em"),
    ]
    fixed, viol, err = enforce_page_hierarchy_constraints(
        bad_typst,
        period_char="。",
        allow_blockquote=False,
        par_indent_truth=truth,
    )
    assert err is None
    assert viol >= 1
    assert "#indent-quote" not in fixed and "#blockquote" not in fixed
    assert "#noindent[第一段" not in fixed and "第一段正常首行缩进正文测试内容。" in fixed
    assert "#noindent[第二段" not in fixed and "第二段也是正常首行缩进的正文。" in fixed
    assert "#noindent[公式后的顶格续行漏掉了无缩进包装。]" in fixed
    assert "#noindent[新段落本该空两格" not in fixed and "新段落本该空两格却被错包了顶格。" in fixed


def test_onnx_font_label_classifier_and_graceful_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify ONNX label taxonomy mapping and clean fallback when local weights are absent."""
    from bookrecon.glyphs.font_detector_onnx import (
        classify_book_role_scripts_onnx,
        classify_font_label,
        get_onnx_font_detector,
        script_to_font_role,
    )

    assert classify_font_label("方正新书宋_GBK.ttf", 1) == ("songti", "regular")
    assert classify_font_label("华康黑体W7(P).TTF", 0) == ("heiti", "bold")
    assert classify_font_label("MHei PRC Light.ttf", 0) == ("heiti", "light")
    assert classify_font_label("楷体_GB2312.TTF", 1) == ("kaiti", "regular")
    assert classify_font_label("仿宋_GB2312.ttf", 1) == ("fangsong", "regular")

    assert script_to_font_role("songti", "songti") == "body"
    assert script_to_font_role("heiti", "songti") == "heading"
    assert script_to_font_role("kaiti", "songti") == "secondary"
    assert script_to_font_role("fangsong", "songti") == "fangsong"

    # Graceful offline fallback when weights directory is absent
    prog, _ = _make_minimal_book_context()
    monkeypatch.setenv("BOOKRECON_FONT_ONNX_DIR", str(tmp_path / "nonexistent_weights"))
    get_onnx_font_detector.cache_clear()
    try:
        assert get_onnx_font_detector() is None
        assert classify_book_role_scripts_onnx(prog, {}) == {}
    finally:
        monkeypatch.delenv("BOOKRECON_FONT_ONNX_DIR", raising=False)
        get_onnx_font_detector.cache_clear()


def test_onnx_line_font_manifest_gating_and_header_weight(tmp_path: Path) -> None:
    """Verify ONNX per-line font hints drive blockquote detection, [SCRIPT:...] tags, and header weight."""
    from bookrecon.glyphs.font_detector_onnx import LineFontPrediction, get_onnx_font_detector
    from bookrecon.harness.page_metrology import _build_page_reference_manifest

    prog, tmpl = _make_minimal_book_context()
    pal = build_typst_palette(tmpl)

    # Verify HeaderMasterSpec.weight propagates cleanly into locked book_theme.typ
    spec = BookHierarchySpec(
        header=HeaderMasterSpec(font_role="heading", weight="light", size_pt=8.0),
    )
    theme = compile_book_theme_typst(spec, pal, tmpl, prog)
    assert 'weight: "light"' in theme

    # Verify ONNX per-line predictions detect unindented multi-line Kaiti quotes & tag Heiti headings
    prog_page = {
        "page_number": 1,
        "width_bp": 455.0,
        "height_bp": 640.0,
        "body_size_pt": 10.5,
        "lines": [
            {"text": "正文基准段第一行用来建立版心左边界坐标基准线一", "source_bbox_bp": [56.0, 100.0, 400.0, 112.0], "baseline_y_bp": 110.0},
            {"text": "一、黑体粗体小节标题", "source_bbox_bp": [78.0, 130.0, 220.0, 143.0], "baseline_y_bp": 141.0},
            {"text": "未缩进楷体引文第一行内容测试样例一二三四五六七", "source_bbox_bp": [56.0, 160.0, 400.0, 172.0], "baseline_y_bp": 170.0},
            {"text": "未缩进楷体引文第二行连续内容测试样例八九十十一", "source_bbox_bp": [56.0, 178.0, 398.0, 190.0], "baseline_y_bp": 188.0},
        ],
        "nontext_blocks": [],
    }
    mock_preds = {
        0: LineFontPrediction(script_class="songti", weight_class="regular", confidence=0.98, top_font_name="Song"),
        1: LineFontPrediction(script_class="heiti", weight_class="bold", confidence=0.99, top_font_name="HeiBold"),
        2: LineFontPrediction(script_class="kaiti", weight_class="regular", confidence=0.96, top_font_name="Kai"),
        3: LineFontPrediction(script_class="kaiti", weight_class="regular", confidence=0.97, top_font_name="Kai"),
    }
    manifest, _, _ = _build_page_reference_manifest(
        prog_page,
        pal,
        tmp_path / "assets",
        500.0,
        expected_body_x0=56.0,
        line_fonts=mock_preds,
        body_script="songti",
    )
    assert "[SCRIPT:Heiti/Bold]" in manifest
    assert "[QUOTE-CONT]" in manifest or "[QUOTE-NEW-PAR]" in manifest

    # Conditional live ONNX smoke check when local weights are staged in models/
    det = get_onnx_font_detector()
    if det is not None:
        import pypdfium2 as pdfium

        crops: list[np.ndarray] = []
        samples = [
            ('FZShuSong-Z01', 'regular', '传统学术书籍正文排版样例测试字符'),
            ('FandolHei', 'bold', '第三章 线性空间与线性变换标题'),
            ('FZKai-Z03', 'regular', '资料来源：历史档案文献引文楷体测试'),
        ]
        for idx, (fam, wt, txt) in enumerate(samples):
            src = f'#set page(width: 320pt, height: 40pt, margin: 6pt)\n#text(font: "{fam}", weight: "{wt}", size: 12pt)[{txt}]\n'
            r = compile_book_typst(src, pal, tmp_path / f"onnx_syn_{idx}", ppi=240.0)
            pdoc = pdfium.PdfDocument(str(r.pdf_path))
            crops.append(np.asarray(pdoc[0].render(scale=300.0 / 72.0).to_pil().convert("L")))
            pdoc.close()
        preds = det.predict_batch(crops)
        assert preds[0].script_class == "songti"
        assert preds[1].script_class == "heiti"
        assert preds[2].script_class == "kaiti"


def test_zero_overfit_generalization_and_vlm_local_feature_delegation() -> None:
    """Verify anti-overfit fixes: safe math regexes, op() preservation, footer-only circled footnotes, and stylesheet derivation."""
    from bookrecon.facsimile.residual_healer import _RE_MATH_FRAG_SIGNAL
    from bookrecon.facsimile.stylesheet import build_book_stylesheet
    from bookrecon.glyphs.font_catalog import InferredFontPalette
    from bookrecon.harness.hierarchical_vlm import (
        _auto_fix_unknown_math_var,
        _detect_circled_footnotes,
        enforce_page_hierarchy_constraints,
    )
    from bookrecon.typst_engine.compiler import _escape_typst_text

    # 1. Math normalization must NOT break `sinX`/`minA` while still fixing `0inU_1`
    cleaned, _, err = enforce_page_hierarchy_constraints("函数 $sinX + minA$ 与 $0inU_1$ 测试。", period_char="。")
    assert err is None
    assert "sinX" in cleaned and "minA" in cleaned and "0 in U_1" in cleaned

    # 2. Unknown math operator fixer must emit `op("rank")` (NOT `r a n k`) and NOT turn `df` into `dif f`
    assert _auto_fix_unknown_math_var("$rank(A) = 2$", "error: unknown variable: rank") == '$op("rank")(A) = 2$'
    assert _auto_fix_unknown_math_var("$t = df - 1$", "error: unknown variable: df") == "$t = d f - 1$"
    assert _auto_fix_unknown_math_var("$integral x dx$", "error: unknown variable: dx") == "$integral x dif x$"

    # 3. Inline body prose `①②③` enumerations must NOT trigger circled-footnote detection or forced superscript
    prog, tmpl = _make_minimal_book_context()
    prog.content["pages"] = [
        {
            "page_number": 1,
            "width_bp": 455.0,
            "height_bp": 640.0,
            "lines": [
                {"text": "本段有两点：① 保持通用性；② 避免误伤正文列表。", "source_bbox_bp": [56.0, 180.0, 380.0, 192.0], "style_id": "body"},
                {"text": "③ 第三点也在正文区中段。", "source_bbox_bp": [56.0, 210.0, 320.0, 222.0], "style_id": "body"},
            ],
        }
    ]
    assert _detect_circled_footnotes(prog) is False
    assert "#super" not in _escape_typst_text("① 第一点；② 第二点")

    # Footer-zone circled note DOES register as a footnote hint
    prog.content["pages"][0]["lines"].append(
        {"text": "① 页底真实脚注示例。", "source_bbox_bp": [56.0, 520.0, 240.0, 530.0], "style_id": "body"}
    )
    assert _detect_circled_footnotes(prog) is True

    # 4. English prose lines without math operators must NOT be mistaken for math fragments
    assert _RE_MATH_FRAG_SIGNAL.search("This chapter studies") is None
    assert _RE_MATH_FRAG_SIGNAL.search("y = ax + b") is not None

    # 5. BookStyleSheet derives role fonts from InferredFontPalette rather than hardcoded defaults
    pal_inf = InferredFontPalette(
        header_cjk_role="heading",
        header_cjk_weight="bold",
        footnote_cjk_role="fangsong",
        caption_cjk_role="body",
        quote_cjk_role="secondary",
    )
    ss = build_book_stylesheet(prog, tmpl, pal_inf, {})
    assert ss.styles["header"].font_role == "heading" and ss.styles["header"].bold is True
    assert ss.styles["footnote"].font_role == "fangsong"
    assert ss.styles["caption"].font_role == "body" and ss.styles["caption"].bold is False
    assert ss.styles["sidebar"].font_role == "secondary"


def test_doclayout_25_class_manifest_and_onnx_formula_recognizer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify PP-DocLayoutV3 25-class role tagging, stamp filtering, and PP-FormulaNet+ ONNX fallback/inference."""
    from bookrecon.content.formula_onnx import (
        RecognizedFormula,
        get_onnx_formula_recognizer,
        prep_formula_tensor,
        recognize_page_display_formulas_onnx,
    )
    from bookrecon.harness.page_metrology import (
        _build_page_reference_manifest,
        parse_manifest_paragraph_truth,
    )
    from bookrecon.nontext.layout import DOCLAYOUT_ROLE_MAP

    assert DOCLAYOUT_ROLE_MAP["vision_footnote"] == "source_note"
    assert DOCLAYOUT_ROLE_MAP["footnote"] == "footnote"
    assert DOCLAYOUT_ROLE_MAP["seal"] == "stamp_or_seal"
    assert DOCLAYOUT_ROLE_MAP["header_image"] == "stamp_or_seal"
    assert DOCLAYOUT_ROLE_MAP["display_formula"] == "display_formula"

    _, tmpl = _make_minimal_book_context()
    pal = build_typst_palette(tmpl)
    prog_page = {
        "page_number": 1,
        "width_bp": 455.0,
        "height_bp": 640.0,
        "body_size_pt": 10.5,
        "lines": [
            {"text": "装饰印章噪点", "source_bbox_bp": [40.0, 22.0, 72.0, 38.0], "baseline_y_bp": 34.0},
            {"text": "第一节 视觉版面分析", "source_bbox_bp": [78.0, 90.0, 210.0, 104.0], "baseline_y_bp": 102.0},
            {"text": "正文首段首行空两格测试内容用于确立版心边界范围一", "source_bbox_bp": [78.0, 120.0, 400.0, 132.0], "baseline_y_bp": 130.0},
            {"text": "资料来源：通用档案统计表。", "source_bbox_bp": [78.0, 420.0, 260.0, 430.0], "baseline_y_bp": 428.0},
            {"text": "① 页底脚注样例测试文本。", "source_bbox_bp": [78.0, 560.0, 260.0, 570.0], "baseline_y_bp": 568.0},
        ],
        "nontext_blocks": [],
    }
    layout_boxes = [
        {"label": "header_image", "role": "stamp_or_seal", "score": 0.91, "bbox_bp": [38.0, 20.0, 74.0, 40.0]},
        {"label": "paragraph_title", "role": "title", "score": 0.94, "bbox_bp": [75.0, 88.0, 215.0, 106.0]},
        {"label": "vision_footnote", "role": "source_note", "score": 0.89, "bbox_bp": [75.0, 418.0, 265.0, 432.0]},
        {"label": "footnote", "role": "footnote", "score": 0.92, "bbox_bp": [75.0, 558.0, 265.0, 572.0]},
    ]
    frefs = [RecognizedFormula(bbox_bp=(140.0, 220.0, 310.0, 252.0), latex=r"y = \int_0^1 x^2 \mathrm{d}x", score=0.95)]
    manifest, _, _ = _build_page_reference_manifest(
        prog_page,
        pal,
        tmp_path / "assets",
        500.0,
        expected_body_x0=56.0,
        layout_boxes=layout_boxes,
        formula_refs=frefs,
    )
    assert "装饰印章噪点" not in manifest
    assert "[LAYOUT:Title]" in manifest
    assert "[LAYOUT:SourceNote]" in manifest
    assert "[LAYOUT:Footnote]" in manifest
    assert "[FORMULA #1]" in manifest and r"\int_0^1" in manifest

    par_truth, _ = parse_manifest_paragraph_truth(manifest)
    # Only the body prose paragraph enters `par_truth` (Title/SourceNote/Footnote excluded!)
    assert any(p.startswith("正文首段") for p, _ in par_truth)
    assert not any("视觉版面" in p or "资料来源" in p or "页底脚注" in p for p, _ in par_truth)

    # Preprocessing tensor shape & offline fallback check
    blank = np.full((64, 180), 255, dtype=np.uint8)
    blank[20:44, 30:150] = 20
    ten = prep_formula_tensor(blank)
    assert ten.shape == (1, 1, 384, 384) and ten.dtype == np.float32

    monkeypatch.setenv("BOOKRECON_FORMULA_ONNX_DIR", str(tmp_path / "missing_formula_weights"))
    get_onnx_formula_recognizer.cache_clear()
    try:
        assert get_onnx_formula_recognizer() is None
        assert recognize_page_display_formulas_onnx(blank, layout_boxes, 455.0, 640.0) == []
    finally:
        monkeypatch.delenv("BOOKRECON_FORMULA_ONNX_DIR", raising=False)
        get_onnx_formula_recognizer.cache_clear()

    # Conditional live ONNX smoke check when local PP-FormulaNet+ weights are staged
    rec = get_onnx_formula_recognizer()
    if rec is not None:
        import pypdfium2 as pdfium

        src = '#set page(width: 240pt, height: 55pt, margin: 6pt)\n$ y = integral_0^1 x^2 dif x $\n'
        r = compile_book_typst(src, pal, tmp_path / "formula_syn", ppi=240.0)
        pdoc = pdfium.PdfDocument(str(r.pdf_path))
        crop = np.asarray(pdoc[0].render(scale=300.0 / 72.0).to_pil().convert("L"))
        pdoc.close()
        latex = rec.recognize_crop(crop)
        assert "\\int" in latex and "x" in latex


def test_master_header_logo_vector_extraction_and_cross_page_header_consensus(tmp_path: Path) -> None:
    """Verify cross-page master logo discovery (pure-vector SVG, 0 raster XObjects), single-page seal rejection, and header consensus."""
    from bookrecon.harness.master_ornament import (
        HeaderLogoSpec,
        _consensus_cluster_headers,
        extract_book_header_master_assets,
    )

    # 1. Cross-page header consensus smooths single-page OCR typos while preserving distinct chapter titles
    per_pg, dom = _consensus_cluster_headers(
        {
            2: "书名测试样例",
            4: "书名测试样例",
            6: "误书名测试样例",
        }
    )
    assert dom == "书名测试样例"
    assert per_pg == {2: "书名测试样例", 4: "书名测试样例", 6: "书名测试样例"}

    # Distinct chapter titles across chapters must NOT be merged into one another
    per_ch, dom_ch = _consensus_cluster_headers(
        {
            1: "第一章 绪论与背景",
            3: "第一章 绪论与背景",
            5: "第二章 实验方法与分析",
            7: "第二章 实验方法与分析",
        }
    )
    assert dom_ch is None
    assert per_ch[1] == "第一章 绪论与背景"
    assert per_ch[5] == "第二章 实验方法与分析"

    # 2. Synthetic 3-even-page book with recurring header emblem vs 1-odd-page stray stamp
    prog, tmpl = _make_minimal_book_context()
    pal = build_typst_palette(tmpl)
    pw, ph = 440.0, 620.0
    sh, sw = 1240, 880

    def _make_logo_patch(seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        patch = np.full((60, 96), 248, dtype=np.uint8)
        cv2.rectangle(patch, (4, 6), (44, 52), 75, -1)
        cv2.rectangle(patch, (14, 16), (34, 42), 248, -1)
        cv2.rectangle(patch, (52, 12), (90, 54), 75, -1)
        cv2.line(patch, (56, 46), (86, 20), 248, 5)
        noise = rng.integers(-6, 7, size=patch.shape)
        return np.clip(patch.astype(np.int32) + noise, 0, 255).astype(np.uint8)

    scan_grays: dict[int, np.ndarray] = {}
    layout_boxes_by_page: dict[int, list[dict]] = {}
    printed_parities: dict[int, bool] = {}
    prog.content["pages"] = []

    for idx, pnum in enumerate((2, 4, 6)):
        g = np.full((sh, sw), 252, dtype=np.uint8)
        g[60:120, 100:196] = _make_logo_patch(idx)
        scan_grays[pnum] = g
        printed_parities[pnum] = False
        layout_boxes_by_page[pnum] = [
            {"label": "header_image", "role": "stamp_or_seal", "score": 0.9, "bbox_bp": [50.0, 30.0, 98.0, 60.0]},
            {"label": "header", "role": "header", "score": 0.9, "bbox_bp": [102.0, 34.0, 240.0, 52.0]},
        ]
        prog.content["pages"].append(
            {
                "page_number": pnum,
                "width_bp": pw,
                "height_bp": ph,
                "lines": [
                    {"text": "统一书名页眉", "source_bbox_bp": [103.0, 35.0, 238.0, 50.0], "style_id": "header"},
                ],
            }
        )

    # Add 2 odd pages where only ONE has a stray stamp -> must NOT become odd_logo!
    for pnum, has_stray in ((3, True), (5, False)):
        g = np.full((sh, sw), 252, dtype=np.uint8)
        lboxes = [{"label": "header", "role": "header", "score": 0.9, "bbox_bp": [200.0, 34.0, 360.0, 52.0]}]
        if has_stray:
            g[60:120, 100:196] = _make_logo_patch(99)
            lboxes.append({"label": "header_image", "role": "stamp_or_seal", "score": 0.8, "bbox_bp": [50.0, 30.0, 98.0, 60.0]})
        scan_grays[pnum] = g
        printed_parities[pnum] = True
        layout_boxes_by_page[pnum] = lboxes
        prog.content["pages"].append(
            {
                "page_number": pnum,
                "width_bp": pw,
                "height_bp": ph,
                "lines": [
                    {"text": "第一章 章节标题", "source_bbox_bp": [202.0, 35.0, 358.0, 50.0], "style_id": "header"},
                ],
            }
        )

    asset_dir = tmp_path / "assets"
    assets = extract_book_header_master_assets(
        prog, scan_grays, layout_boxes_by_page, printed_parities, asset_dir, default_pw_bp=pw, default_ph_bp=ph
    )
    assert assets.even_logo is not None
    assert assets.odd_logo is None  # single-page stray stamp rejected!
    assert (asset_dir / "master_header_logo_even.svg").is_file()
    assert assets.even_logo.side == "left"
    assert assets.even_consensus_title == "统一书名页眉"

    # 3. Compile book_theme.typ with embedded vector SVG logo -> verify 0 raster image XObjects in PDF!
    spec = BookHierarchySpec(
        header=HeaderMasterSpec(
            rule_style="flanking_short",
            even_align="left",
            odd_align="right",
            even_logo=HeaderLogoSpec(**assets.even_logo.model_dump()),
        )
    )
    theme = compile_book_theme_typst(spec, pal, tmpl, prog)
    assert "master_header_logo_even.svg" in theme
    work_dir = tmp_path / "compile_logo"
    work_dir.mkdir(exist_ok=True)
    (work_dir / "assets").mkdir(exist_ok=True)
    (work_dir / "assets" / "master_header_logo_even.svg").write_text(
        (asset_dir / "master_header_logo_even.svg").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    doc = (
        theme
        + '\n#set page(width: 440pt, height: 180pt, margin: (left: 48pt, right: 48pt, top: 64pt, bottom: 40pt), '
        + 'header: [#page-header([统一书名页眉], is_odd: false)])\n'
        + "正文内容测试。\n"
    )
    comp = compile_book_typst(doc, pal, work_dir, ppi=144.0)
    assert comp.page_count == 1
    assert comp.total_image_xobjects == 0


def test_quote_line_grid_measurement_weak_spacing_and_symmetric_blockquote_gate(tmp_path: Path) -> None:
    """Verify per-role quote line-grid measurement, weak boundary spacing, and symmetric missing_blockquote penalty."""
    from bookrecon.harness.hierarchical_vlm import (
        IndentQuoteSpec,
        RelationalPageTelemetry,
        _measure_indent_quote_line_grid,
        _structural_score,
    )

    prog, tmpl = _make_minimal_book_context()
    pal = build_typst_palette(tmpl)
    # Build 6 synthetic quote lines at dy=16.6pt, width=326pt, 31 CJK chars -> pitch ~10.52pt (tracking ~0.052em)
    sample_line = "一二三四五六七八九十甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌"
    assert len(sample_line) == 31
    prog.content["pages"] = [
        {
            "page_number": 1,
            "width_bp": 444.0,
            "height_bp": 648.0,
            "lines": [
                {
                    "text": sample_line,
                    "source_bbox_bp": [74.0, 80.0 + i * 16.6, 400.0, 90.0 + i * 16.6],
                    "style_id": "secondary_2",
                }
                for i in range(6)
            ],
        }
    ]
    q_lead, q_track = _measure_indent_quote_line_grid(prog, 10.0)
    assert q_lead is not None and 7.5 <= q_lead <= 8.4
    assert q_track is not None and 0.04 <= q_track <= 0.07

    # Compile theme with measured quote line-grid -> must emit weak boundary v() + LEAD_SCALE_STATE
    spec = BookHierarchySpec(
        indent_quote=IndentQuoteSpec(leading_pt=q_lead, tracking_em=q_track),
    )
    theme = compile_book_theme_typst(spec, pal, tmpl, prog)
    assert "weak: true" in theme
    assert "LEAD_SCALE_STATE" in theme
    doc = theme + "\n#set page(width: 444pt, height: 220pt, margin: 48pt)\n#blockquote[\n#noindent[测试弱边界引文。]\n]\n"
    comp = compile_book_typst(doc, pal, tmp_path / "quote_grid_test", ppi=144.0)
    assert comp.page_count == 1

    # Symmetric blockquote gate: dropping `#blockquote` when required must incur a steep penalty (-140)
    t_ok = RelationalPageTelemetry(page_number=1, compiled=True, page_count=1, cjk_recall=0.99, bigram_recall=0.99, missing_blockquote=False)
    t_cheated = RelationalPageTelemetry(page_number=1, compiled=True, page_count=1, cjk_recall=0.99, bigram_recall=0.99, missing_blockquote=True)
    assert _structural_score(t_ok) - _structural_score(t_cheated) >= 135.0


def test_v16_manifest_legend_not_quote_and_non_body_exempt() -> None:
    """Manifest legend `[QUOTE-CONT]` must NEVER trigger has_quote_blocks; TOC/Reference exempt from indent truth."""
    from bookrecon.harness.page_metrology import parse_manifest_paragraph_truth

    manifest = (
        "=== HIGH-RECALL OCR / PADDLE-VL REFERENCE TRANSCRIPT "
        "(`[QUOTE-CONT]`/`[QUOTE-NEW-PAR]`=indented blockquote lines) ===\n"
        "  (x=56..390, y=100) [body] [PAR-INDENT-2em] 普通正文第一段开头测试。\n"
        "  (x=56..380, y=130) [body] [PAR-FLUSH-0em] [LAYOUT:Reference] [1] 参考文献条目悬挂缩进示例。\n"
        "  (x=76..380, y=160) [body] [PAR-INDENT-2em] [LAYOUT:TOC] 第一节 目录条目示例 12"
    )
    par_truth, has_quotes = parse_manifest_paragraph_truth(manifest)
    assert has_quotes is False
    assert len(par_truth) == 1
    assert par_truth[0][1] == "indent_2em"


def test_v16_table_single_divider_measured_weights_and_mitex(tmp_path: Path) -> None:
    """2-col single-divider open-sides table must be detected with exact 1:3 col_weights & inline math support."""
    from bookrecon.harness.table_builder import (
        StructuredTableSpec,
        TableCellSpec,
        _detect_table_grid_and_annotate,
        emit_complex_table_typst,
    )

    # Draw a clean synthetic 2-column open-sides table (top/header/bottom h-rules + 1 internal v-rule at 25%)
    img = np.full((260, 440), 255, dtype=np.uint8)
    img[30:33, 20:420] = 20  # top rule
    img[75:77, 20:420] = 20  # header rule
    img[220:223, 20:420] = 20  # bottom rule
    img[30:223, 120:122] = 20  # 1 internal vertical divider at x=120 -> col1=100px, col2=300px (1:3)

    _, cv_cols, cv_rows, cv_style, cv_weights = _detect_table_grid_and_annotate(img, 24, 230)
    assert cv_style == "open_sides"
    assert cv_cols == 2
    assert cv_rows == 2
    assert cv_weights is not None and len(cv_weights) == 2
    assert 2.6 <= cv_weights[1] / cv_weights[0] <= 3.4

    spec = StructuredTableSpec(
        caption="续表",
        caption_align="left",
        n_cols=2,
        n_header_rows=1,
        table_style="open_sides",
        col_weights=cv_weights,
        rows=[
            [TableCellSpec(text="类别"), TableCellSpec(text="对应公式")],
            [TableCellSpec(text="单实根 $r$"), TableCellSpec(text="给出一项 $C e^{r x}$")],
        ],
    )
    snippet, _ = emit_complex_table_typst(spec, box_height_bp=120.0, box_width_bp=360.0, use_mitex=True)
    assert "caption-align: left" in snippet
    assert '#mi("C e^{r x}")' in snippet
    assert "1.00fr, 3.00fr" in snippet or "1.00fr, 2.9" in snippet or "1.00fr, 3.0" in snippet


def test_v16_math_nth_root_custom_theme_and_compile_error_context(tmp_path: Path) -> None:
    """Verify sqrt(n, x)->root(n, x), backtick period protection, open theme validation, and error context."""
    from bookrecon.harness.hierarchical_vlm import (
        BookHierarchySpec,
        _format_typst_compile_error,
        _sanitize_and_validate_custom_theme,
        compile_book_theme_typst,
        enforce_page_hierarchy_constraints,
    )
    from bookrecon.typst_engine.compiler import compile_book_typst
    from bookrecon.typst_engine.palette import build_typst_palette

    cleaned, _, err = enforce_page_hierarchy_constraints(
        "计算 $sqrt(3, 360) approx 7.11$ 与 #mi(`x + 1.`).",
        period_char="。",
    )
    assert err is None
    assert "root(3, 360)" in cleaned
    assert "#mi(`x + 1.`)" in cleaned

    prog, tmpl = _make_minimal_book_context()
    pal = build_typst_palette(tmpl)
    base_theme = compile_book_theme_typst(BookHierarchySpec(), pal, tmpl, prog, use_mitex=False)

    # Safe open theme extension compiles cleanly; unsafe `#set page` is rejected
    ok_code, ok_rej = _sanitize_and_validate_custom_theme(
        base_theme,
        "#let custom-tag(body) = text(font: FONT_HEADING, weight: \"bold\")[#body]",
        pal,
        tmp_path,
    )
    assert ok_rej is None and "#let custom-tag" in ok_code
    bad_code, bad_rej = _sanitize_and_validate_custom_theme(
        base_theme,
        "#set page(margin: 10pt)",
        pal,
        tmp_path,
    )
    assert bad_code == "" and bad_rej is not None

    # Orthogonal primitives (`#hanging`, `#leader-row`, `#eq-tag`) compile cleanly in Typst 0.15
    full_theme = compile_book_theme_typst(
        BookHierarchySpec(custom_theme_typst=ok_code), pal, tmpl, prog, use_mitex=False
    )
    doc = (
        full_theme
        + "\n#set page(width: 420pt, height: 300pt, margin: 40pt)\n"
        + '#leader-row(indent: 1em, fill: ".")[第一章 绪论][(1)]\n'
        + "#hanging(indent: 2em)[[1] 作者：《书名》，出版社，2020 年版。]\n"
        + "#eq-tag(tag: [(1-1)])[$ a^2 + b^2 = c^2 $]\n"
        + "#custom-tag[标签]\n"
    )
    comp = compile_book_typst(doc, pal, tmp_path / "v16_prims", ppi=144.0)
    assert comp.page_count == 1

    # Exact relative line-number error formatting
    formatted = _format_typst_compile_error("book.typ:103:5: error: unexpected argument", "a\nb\nc\nd\ne", 100)
    assert "line 3, col 5" in formatted
    assert ">>>   3: c" in formatted


def test_v16_unsupervised_heading_tier_clustering() -> None:
    """Unsupervised visual heading tier clustering separates distinct title heights cleanly."""
    from bookrecon.harness.page_metrology import cluster_book_heading_tiers

    # Synthetic 400x600 scan (1px = 1pt) with one 20pt centered title and two 11pt left titles
    scan = np.full((600, 400), 255, dtype=np.uint8)
    scan[80:99, 130:270] = 20  # ~19px ink band centered -> ~20.5pt
    scan[180:190, 50:180] = 20  # ~10px ink band left -> ~10.8pt
    scan[300:310, 50:190] = 20  # ~10px ink band left -> ~10.8pt

    layout_boxes = {
        1: [
            {"label": "doc_title", "bbox_bp": [125.0, 76.0, 275.0, 102.0]},
            {"label": "paragraph_title", "bbox_bp": [46.0, 177.0, 185.0, 193.0]},
            {"label": "paragraph_title", "bbox_bp": [46.0, 297.0, 195.0, 313.0]},
        ]
    }
    tiers = cluster_book_heading_tiers(layout_boxes, {1: scan}, default_pw_bp=400.0, default_ph_bp=600.0)
    assert len(tiers) == 2
    assert tiers[0]["median_size_pt"] > tiers[1]["median_size_pt"] + 5.0
    assert tiers[0]["align"] == "center" and tiers[0]["count"] == 1
    assert tiers[1]["align"] == "left" and tiers[1]["count"] == 2


def test_v16_mitex_quoted_latex_sanitizer() -> None:
    """Single-escaped LaTeX inside double-quoted `#mi("...")` converts cleanly to raw backticks."""
    from bookrecon.harness.hierarchical_vlm import enforce_page_hierarchy_constraints

    cleaned, _, err = enforce_page_hierarchy_constraints(
        '计算 #mi("\\frac{1}{2} + \\sqrt[3]{360}") 与 #mitex("\\begin{cases} 1 \\\\ 0 \\end{cases}")。',
        period_char="。",
    )
    assert err is None
    assert "#mi(`\\frac{1}{2} + \\sqrt[3]{360}`)" in cleaned
    assert "#mitex(`\\begin{cases} 1 \\\\ 0 \\end{cases}`)" in cleaned


def test_v16_uvdoc_curvature_gate_and_offline_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Curvature gate skips flat pages (0ms), detects curved baselines, and degrades gracefully offline."""
    import cv2

    from bookrecon.measure.dewarp import (
        dewarp_page_if_curved,
        estimate_page_baseline_curvature,
        get_onnx_uvdoc_dewarper,
    )

    # 1. Synthetic flat page with 10 clean horizontal text bars
    h, w = 800, 600
    flat = np.full((h, w), 250, dtype=np.uint8)
    for y in range(100, 700, 56):
        cv2.rectangle(flat, (80, y), (520, y + 12), 20, -1)

    c_flat, n_flat = estimate_page_baseline_curvature(flat)
    assert n_flat >= 6
    assert c_flat < 0.001
    out_flat, res_flat = dewarp_page_if_curved(flat)
    assert res_flat.applied is False
    assert res_flat.reason == "flat_skip"
    assert out_flat is flat

    # 2. Synthetic curved thick-spine page (36px smooth parabolic bow across page width)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    dx_n = (xx - w * 0.5) / (w * 0.5)
    curved = cv2.remap(flat, xx, yy + 36.0 * (1.0 - dx_n**2), interpolation=cv2.INTER_LINEAR, borderValue=250)
    c_curv, n_curv = estimate_page_baseline_curvature(curved)
    assert n_curv >= 6
    assert c_curv >= 0.01

    # 3. Graceful offline fallback when env var points to nonexistent path
    get_onnx_uvdoc_dewarper.cache_clear()
    monkeypatch.setenv("BOOKRECON_UVDOC_ONNX_DIR", "/nonexistent/bookrecon_uvdoc_dir")
    assert get_onnx_uvdoc_dewarper() is None
    out_off, res_off = dewarp_page_if_curved(curved)
    assert res_off.applied is False
    assert res_off.reason == "model_unavailable"
    assert out_off is curved

    # 4. Conditional live UVDoc ONNX smoke test when local weights are staged in models/uvdoc/
    monkeypatch.delenv("BOOKRECON_UVDOC_ONNX_DIR", raising=False)
    get_onnx_uvdoc_dewarper.cache_clear()
    dewarper = get_onnx_uvdoc_dewarper()
    if dewarper is not None:
        rect = dewarper.dewarp_gray(curved)
        assert rect.shape == curved.shape
        assert rect.dtype == np.uint8


def test_v16_exemplar_heading_font_supplementation(tmp_path: Path) -> None:
    """Whole-book exemplar `title` boxes supplement ONNX heading voting even when target slice has no headings."""
    from bookrecon.glyphs.font_detector_onnx import (
        classify_book_role_scripts_onnx,
        get_onnx_font_detector,
    )

    det = get_onnx_font_detector()
    if det is None:
        pytest.skip("Optional local ONNX font detector weights not staged")

    import pypdfium2 as pdfium

    from bookrecon.typst_engine.compiler import compile_book_typst
    from bookrecon.typst_engine.palette import build_typst_palette

    prog, tmpl = _make_minimal_book_context()
    pal = build_typst_palette(tmpl)
    # Target page 10 has ONLY an empty/table-like page (0 heading lines!)
    prog.content["pages"] = [
        {"page_number": 10, "width_bp": 420.0, "height_bp": 595.0, "lines": [], "nontext_blocks": []}
    ]
    # Whole-book exemplar page 99 has a bold Heiti heading strip
    src = '#set page(width: 420pt, height: 120pt, margin: 24pt)\n#text(font: "FandolHei", weight: "bold", size: 14pt)[第三章 历史结构与方法分析]\n'
    comp = compile_book_typst(src, pal, tmp_path / "ex_heading", ppi=240.0)
    pdoc = pdfium.PdfDocument(str(comp.pdf_path))
    ex_gray = np.asarray(pdoc[0].render(scale=240.0 / 72.0).to_pil().convert("L"))
    pdoc.close()

    votes = classify_book_role_scripts_onnx(
        prog,
        {10: np.full((595, 420), 250, dtype=np.uint8), 99: ex_gray},
        layout_boxes_by_page={
            10: [],
            99: [{"label": "paragraph_title", "role": "title", "bbox_bp": [20.0, 18.0, 260.0, 42.0]}],
        },
    )
    assert "heading" in votes
    assert votes["heading"].script_class == "heiti"


def test_v16_dynamic_linebox_language_detection_and_latin_recall(tmp_path: Path) -> None:
    """Verify dynamic Typst font linebox probing, auto zh/en lang detection, Latin recall, and hanging/leader protection."""
    from bookrecon.harness.hierarchical_vlm import (
        BookHierarchySpec,
        _detect_book_language,
        _enforce_paragraph_indentation,
        _verify_page_structural,
        compile_book_theme_typst,
    )
    from bookrecon.typst_engine.compiler import compile_book_typst, measure_typst_linebox_ratio
    from bookrecon.typst_engine.palette import build_typst_palette

    # 1. Exact Typst zero-leading linebox ratio varies cleanly by font (Latin serif vs CJK Songti)
    r_lat = measure_typst_linebox_ratio("TeX Gyre Termes", is_cjk=False)
    assert 0.58 <= r_lat <= 0.78

    # 2. English book auto-detects `en` and does NOT lock `lang: "zh", region: "cn"`
    prog, tmpl = _make_minimal_book_context()
    pal = build_typst_palette(tmpl)
    prog.content["pages"] = [
        {
            "page_number": 1,
            "width_bp": 420.0,
            "height_bp": 595.0,
            "lines": [
                {"text": "Chapter One: Vector Spaces and Linear Maps over Arbitrary Fields.", "source_bbox_bp": [56.0, 100.0, 360.0, 112.0]},
                {"text": "Every finite-dimensional vector space admits a basis of linearly independent vectors.", "source_bbox_bp": [56.0, 120.0, 360.0, 132.0]},
            ],
        }
    ]
    assert _detect_book_language(prog) == "en"
    prog.spec.styles["body"].tracking_em = 0.075
    en_theme = compile_book_theme_typst(BookHierarchySpec(), pal, tmpl, prog, use_mitex=False)
    assert 'lang: "en"' in en_theme
    assert 'region: "cn"' not in en_theme
    assert "#let BODY_TRACKING = 0.0000em" in en_theme
    prog.content["pages"] = [{"lines": [{"text": "甲乙丙丁" * 8}]}]
    zh_theme = compile_book_theme_typst(BookHierarchySpec(), pal, tmpl, prog, use_mitex=False)
    assert "#let BODY_TRACKING = 0.0750em" in zh_theme

    # 3. Non-CJK page recall genuinely measures Latin word retention (catches dropped English text!)
    en_doc = '#set page(width: 300pt, height: 120pt, margin: 20pt)\nVector spaces admit basis.\n'
    comp = compile_book_typst(en_doc, pal, tmp_path / "en_rec", ppi=144.0)
    tel_drop = _verify_page_structural(
        Path(comp.pdf_path),
        1,
        "",
        ["Vector spaces admit a basis of linearly independent orthogonal vectors."],
        [],
        [],
        en_doc,
        1,
        0,
        0,
    )
    assert tel_drop.cjk_recall < 0.75

    # 4. Orthogonal `#hanging` and `#leader-row` macros are never altered by body indent enforcement
    src = '#hanging(indent: 2em)[[1] 参考条目测试文本示例。]\n#leader-row(fill: ".")[第一章 绪论][(1)]'
    fixed, n_fix = _enforce_paragraph_indentation(src, [("参考条目测试文本", "indent_2em"), ("第一章绪论", "flush_0em")])
    assert n_fix == 0
    assert fixed == src


def test_v16_table_pixel_font_size_measurement() -> None:
    """Table cell glyph heights are measured directly in points from interior pixels after stripping rules."""
    import cv2

    from bookrecon.harness.table_builder import (
        StructuredTableSpec,
        TableCellSpec,
        _measure_table_cell_font_pt,
        emit_complex_table_typst,
    )

    # Synthetic 300-DPI (4.167 px/pt) ruled table with ~6.8pt tall glyph blocks inside cells
    px_per_pt = 4.0
    img = np.full((320, 480), 250, dtype=np.uint8)
    # Draw outer & inner gridlines
    img[20:23, 20:460] = 20
    img[290:293, 20:460] = 20
    img[20:293, 20:23] = 20
    img[20:293, 457:460] = 20
    img[20:293, 240:242] = 20
    # Draw 18 glyph squares of height 25px (= 6.25pt -> *1.08 ~= 6.8pt) inside cells
    for r in range(3):
        for c in range(6):
            gx = 45 + c * 62
            gy = 55 + r * 72
            cv2.rectangle(img, (gx, gy), (gx + 22, gy + 24), 25, -1)

    est = _measure_table_cell_font_pt(img, 16, 298, px_per_pt=px_per_pt)
    assert est is not None
    assert 6.0 <= est <= 7.8

    spec = StructuredTableSpec(
        n_cols=2,
        n_header_rows=1,
        measured_font_pt=est,
        rows=[
            [TableCellSpec(text="列一"), TableCellSpec(text="列二")],
            [TableCellSpec(text="数值甲"), TableCellSpec(text="数值乙")],
        ],
    )
    snippet, _ = emit_complex_table_typst(spec)
    assert f"size: {est:.1f}pt" in snippet












def test_leaders_and_literal_listings(tmp_path: Path) -> None:
    from bookrecon.harness.hierarchical_vlm import enforce_page_hierarchy_constraints
    from bookrecon.harness.page_plan import PagePlan, unwrap_plan_response

    prog, tmpl = _make_minimal_book_context()
    pal = build_typst_palette(tmpl)
    theme = compile_book_theme_typst(BookHierarchySpec(), pal, tmpl, prog, use_mitex=False)
    rows = [f"#leader-row(indent: {i % 3}em)[Test][{i}]" for i in range(12)]
    plain = PagePlan.compose("@@rich\n" + "\n".join(rows), {}).compile()
    with_breaks = PagePlan.compose("@@rich\n" + (" " + chr(92) + "\n").join(rows), {}).compile()
    assert plain == with_breaks
    listing = '@@rich\n```text\n<item>\n#pagebreak()\n```\n@@paragraph\nAfter'
    raw = PagePlan.compose(unwrap_plan_response(listing), {}).compile()
    assert "#pagebreak()" not in raw
    cleaned, _, err = enforce_page_hierarchy_constraints(plain + "\n\n" + raw, period_char="。")
    assert err is None
    result = compile_book_typst(theme + "\n" + cleaned, pal, tmp_path, ppi=72)
    with pdfplumber.open(result.pdf_path) as pdf:
        assert len(pdf.pages) == 1
        text = pdf.pages[0].extract_text()
        assert "<item>" in text and "#pagebreak()" in text and "After" in text
        tops = [c["top"] for c in pdf.pages[0].chars if c["text"] == "T"]
        assert len(tops) == len(rows)
        assert max(np.diff(tops)) <= tmpl.body_leading_pt * 1.1
    with pytest.raises(ValueError, match="Malformed code fence"):
        unwrap_plan_response(listing.replace("\n```\n", "\n"))


def test_empty_rich_page_preserves_physical_page(tmp_path: Path) -> None:
    from bookrecon.harness.hierarchical_vlm import _scoped_page, enforce_page_hierarchy_constraints
    from bookrecon.harness.page_plan import PagePlan

    prog, tmpl = _make_minimal_book_context()
    pal = build_typst_palette(tmpl)
    theme = compile_book_theme_typst(BookHierarchySpec(), pal, tmpl, prog, use_mitex=False)
    plan = PagePlan.compose("@@rich\nDescription", {}).patch("@@B1 rich\n#box[]")
    clean, _, error = enforce_page_hierarchy_constraints(plan.compile(), period_char="。")
    assert error is None
    body = "\n#pagebreak(weak: true)\n".join(
        _scoped_page(i, "", text) for i, text in enumerate(["A", clean, "B"], 1)
    )
    result = compile_book_typst(theme + "\n" + body, pal, tmp_path, ppi=72)
    with pdfplumber.open(result.pdf_path) as pdf:
        assert len(pdf.pages) == 3
        assert not pdf.pages[1].chars


def test_operators_alone_do_not_require_math_typesetting() -> None:
    from bookrecon.harness.hierarchical_vlm import _has_formula_evidence

    for text in ('<tag x="a" y="b">', "if a==b", "https://host/?x=3&y=1", "p -> q -> r"):
        assert not _has_formula_evidence({"text": text})
    assert _has_formula_evidence({"text": "x=y", "is_formula": True})
    assert _has_formula_evidence({"text": r"\frac{a}{b}"})
    assert _has_formula_evidence({"text": "$a=b$"})


def test_centered_header_keeps_explicit_folio_on_outer_edge(tmp_path: Path) -> None:
    import pdfplumber

    from bookrecon.harness.hierarchical_vlm import (
        BookHierarchySpec,
        HeaderMasterSpec,
        compile_book_theme_typst,
    )
    from bookrecon.typst_engine.palette import BookTypstPalette

    prog, tmpl = _make_minimal_book_context()
    for rule in ("none", "full_below", "double_below", "flanking_short", "box_frame"):
        spec = BookHierarchySpec(header=HeaderMasterSpec(
            rule_style=rule, odd_align="center", even_align="center", has_folio=True,
        ))
        pal = BookTypstPalette()
        theme = compile_book_theme_typst(spec, pal, tmpl, prog, use_mitex=False)
        src = theme + """
#set page(width: 340pt, height: 170pt, margin: 20pt)
#page-header([Title], folio: [027])
#page-header([Title], folio: [028], is_odd: false)
#page-header([Title])
"""
        res = compile_book_typst(src, pal, tmp_path / rule, ppi=96)
        with pdfplumber.open(res.pdf_path) as pdf:
            page, = pdf.pages
            words = page.extract_words()
            assert len(words) == 5
            titles = [w for w in words if w["text"] == "Title"]
            odd, = [w for w in words if w["text"] == "027"]
            even, = [w for w in words if w["text"] == "028"]
            assert len(titles) == 3
            assert even["x1"] < titles[1]["x0"] and odd["x0"] > titles[0]["x1"]
            assert all(abs((w["x0"] + w["x1"]) / 2 - 170) < 1 for w in titles)
