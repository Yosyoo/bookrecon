"""Synthetic unit tests for P2 constrained standalone-page spacing variant."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import pdfplumber
import pytest

from bookrecon.bench.layout import measure_layout
from bookrecon.config import VLMConfig
from bookrecon.harness import (
    BookHierarchySpec,
    PageGeometrySpec,
    compile_book_theme_typst,
    run_hierarchical_vlm_harness,
)
from bookrecon.harness import hierarchical_vlm as hvlm
from bookrecon.harness.hierarchical_vlm import (
    _compare_char_positions,
    _content_regressed,
    _page_setup_block,
    _verify_page_structural,
)
from bookrecon.harness.page_plan import PagePlan
from bookrecon.harness.standalone_spacing import try_standalone_spacing_variant
from bookrecon.harness.text_regions import extract_text_regions
from bookrecon.program import BookProgram, BookSpecV2, GridSpec, LeadingRule, SizeCode, StyleV2
from bookrecon.spec import BookTemplate
from bookrecon.typst_engine.compiler import compile_book_typst
from bookrecon.typst_engine.palette import build_typst_palette


def _make_book_context(
    pw: float = 450.0,
    ph: float = 640.0,
    m_l: float = 52.0,
    m_r: float = 48.0,
    m_top: float = 68.0,
    m_bot: float = 56.0,
) -> tuple[BookProgram, BookTemplate, BookHierarchySpec]:
    sz = SizeCode(system="hao", name="五号", size_pt=10.5)
    lr = LeadingRule(name="1.5x", leading_pt=15.75)
    spec_v2 = BookSpecV2(
        scale_pt_per_px=72.0 / 300.0,
        estimated_dpi=300.0,
        grid=GridSpec(n_chars=32, m_lines=30, leading_rule=lr),
        styles={"body": StyleV2(role="body", size=sz, leading_rule=lr)},
    )
    prog = BookProgram(source_sha256="1" * 64, spec=spec_v2, content={"pages": []})
    tmpl = BookTemplate(
        trim_width_bp=pw,
        trim_height_bp=ph,
        margin_inner_bp=m_l,
        margin_outer_bp=m_r,
        margin_top_bp=m_top,
        margin_bottom_bp=m_bot,
        body_font_path="",
        latin_font_path="",
        math_font_path="",
        body_size_pt=10.5,
        body_leading_pt=15.75,
        heading_size_pt=14.0,
    )
    hspec = BookHierarchySpec(
        page_geometry=PageGeometrySpec(
            margin_inner_pt=m_l,
            margin_outer_pt=m_r,
            margin_top_pt=m_top,
            margin_bottom_pt=m_bot,
            header_ascent_pt=16.0,
            footer_descent_pt=16.0,
        )
    )
    return prog, tmpl, hspec


def _build_synthetic_source(
    tmp_path: Path,
    *,
    theme: str,
    palette: Any,
    pw: float,
    ph: float,
    m_l: float,
    m_r: float,
    src_top: float,
    src_bot: float,
    src_body: str,
) -> tuple[dict[str, Any], Any, Any]:
    """Render a synthetic ground-truth scan PDF and extract physical lines + grayscale scan."""
    src_setup = _page_setup_block(
        pw,
        ph,
        m_l,
        m_r,
        src_top,
        src_bot,
        is_odd=True,
        header_content=None,
        footer_content=None,
        header_ascent=16.0,
        footer_descent=16.0,
    )
    src_res = compile_book_typst(theme + "\n" + src_setup + "\n" + src_body + "\n", palette, tmp_path / "src_gt", ppi=144.0)
    assert src_res.page_count == 1
    scan_g = cv2.imread(src_res.page_images[0], cv2.IMREAD_GRAYSCALE)
    assert scan_g is not None
    with pdfplumber.open(src_res.pdf_path) as pdf:
        pdf_lines = pdf.pages[0].extract_text_lines(return_chars=True)
    lines: list[dict[str, Any]] = []
    for idx, ln in enumerate(pdf_lines, 1):
        txt = str(ln.get("text") or "").strip()
        if not txt:
            continue
        lines.append(
            {
                "line_id": f"L{idx}",
                "text": txt,
                "source_bbox_bp": [
                    round(float(ln["x0"]), 2),
                    round(float(ln["top"]), 2),
                    round(float(ln["x1"]), 2),
                    round(float(ln["bottom"]), 2),
                ],
                "baseline_y_bp": round(float(ln["bottom"]), 2),
                "style_id": "body",
            }
        )
    source_page = {
        "page_number": 1,
        "width_bp": pw,
        "height_bp": ph,
        "lines": lines,
        "nontext_blocks": [],
    }
    return source_page, scan_g, measure_layout(scan_g)


def _run_variant_helper(
    tmp_path: Path,
    *,
    plan: PagePlan,
    theme: str,
    palette: Any,
    pw: float,
    ph: float,
    m_l: float,
    m_r: float,
    m_top: float,
    m_bot: float,
    source_page: dict[str, Any],
    source_layout: Any,
    text_regions: dict[str, Any],
    hdr_c: str | None = None,
    ftr_c: str | None = None,
    expected_figs: list[str] | None = None,
    expected_tables: int = 0,
    ref_formulas: list[str] | None = None,
    body_override: str | None = None,
) -> tuple[str | None, str | None, Any, Any, Path]:
    clean_body = body_override if body_override is not None else plan.compile()
    base_setup = _page_setup_block(
        pw,
        ph,
        m_l,
        m_r,
        m_top,
        m_bot,
        is_odd=True,
        header_content=hdr_c,
        footer_content=ftr_c,
        header_ascent=16.0,
        footer_descent=16.0,
    )
    p_work = tmp_path / "p_work"
    p_work.mkdir(parents=True, exist_ok=True)
    base_res = compile_book_typst(theme + "\n" + base_setup + "\n" + clean_body + "\n", palette, p_work, ppi=144.0)
    assert base_res.page_count == 1

    ref_lines = [str(ln["text"]) for ln in source_page["lines"]]
    ref_cjk = "".join(re.findall(r"[\u4e00-\u9fff]", "".join(ref_lines)))

    sp_body, sp_setup, sp_res, outcome = try_standalone_spacing_variant(
        plan=plan,
        clean_body=clean_body,
        hdr_c=hdr_c,
        ftr_c=ftr_c,
        base_setup=base_setup,
        base_res=base_res,
        cur_theme_typ=theme,
        palette=palette,
        p_work=p_work,
        ppi=144.0,
        pw=pw,
        ph=ph,
        m_l=m_l,
        m_r=m_r,
        m_top=m_top,
        m_bot=m_bot,
        hdr_asc=16.0,
        ftr_desc=16.0,
        is_odd=True,
        source_layout=source_layout,
        source_page=source_page,
        text_regions=text_regions,
        expected_figs=expected_figs or [],
        expected_tables=expected_tables,
        ref_formulas=ref_formulas or [],
        body_pitch_pt=15.75,
        make_page_setup=_page_setup_block,
        verify_structural=lambda pdf_p, body_txt, actual_pages, img_xobjs: _verify_page_structural(
            pdf_p,
            1,
            ref_cjk,
            ref_lines,
            ref_formulas or [],
            expected_figs or [],
            body_txt,
            actual_pages,
            img_xobjs,
            0,
            require_blockquote=False,
            expected_tables=expected_tables,
        ),
        content_regressed=_content_regressed,
        compare_char_positions=_compare_char_positions,
    )
    return sp_body, sp_setup, sp_res, outcome, p_work


_HEADING_TEXT = "合成独立版式页首标题"
_REG1_TEXT = (
    "第一组独立区域采用较紧凑的局部版框进行排版，用于验证页首整体偏移与区域内容匹配核验，"
    "确保多行中文排布稳定且在页面顶部形成清晰可测量的连续行群，同时保持自然断行与字距一致。"
)
_REG2_TEXT = (
    "第二组独立区域在来源页面下方保留明显组间空白，用于检验受约束的正向竖直间距补偿机制，"
    "能够根据累计改变量去重并在对应区域宏前插入有界间距，既不改变左右边距也不触发超页溢出。"
)
_REG3_TEXT = (
    "第三组紧随第二组之后排布而无额外大留白，用于验证累计偏移去重逻辑不会重复叠加间距，"
    "从而保持下方连续文字组的相对位置稳定并与来源版面保持一致的几何分布特征。"
)
_UNBOUND_MID_TEXT = "此处为两组绑定区域之间穿插的一段普通未绑定说明文字。"


@pytest.mark.parametrize(
    ("pw", "ph", "m_top", "src_top", "gap_pt"),
    [
        (450.0, 640.0, 72.0, 28.0, 110.0),
        (380.0, 540.0, 64.0, 24.0, 82.0),
        (520.0, 760.0, 82.0, 32.0, 145.0),
    ],
)
def test_standalone_spacing_top_down_and_lower_group_up_across_sizes(
    tmp_path: Path,
    pw: float,
    ph: float,
    m_top: float,
    src_top: float,
    gap_pt: float,
) -> None:
    """Fixes top block shifted down + lower group shifted up across different trim sizes."""
    m_l, m_r, m_bot = round(0.115 * pw, 2), round(0.105 * pw, 2), round(0.09 * ph, 2)
    prog, tmpl, hspec = _make_book_context(pw=pw, ph=ph, m_l=m_l, m_r=m_r, m_top=m_top, m_bot=m_bot)
    pal = build_typst_palette(tmpl)
    theme = compile_book_theme_typst(hspec, pal, tmpl, prog, use_mitex=False)

    reg_w = round(0.58 * pw, 2)
    src_body = (
        f"#h1(align: center)[{_HEADING_TEXT}]\n\n"
        f"#text-region(left: 16.00pt, width: {reg_w:.2f}pt, size: 9.20pt, pitch: 13.80pt, indent: 0.00em)[\n"
        f"{_REG1_TEXT}\n]\n\n"
        f"#v({gap_pt:.2f}pt)\n"
        f"#text-region(left: 16.00pt, width: {reg_w:.2f}pt, size: 9.20pt, pitch: 13.80pt, indent: 0.00em)[\n"
        f"{_REG2_TEXT}\n]"
    )
    source_page, _scan_g, source_layout = _build_synthetic_source(
        tmp_path,
        theme=theme,
        palette=pal,
        pw=pw,
        ph=ph,
        m_l=m_l,
        m_r=m_r,
        src_top=src_top,
        src_bot=m_bot,
        src_body=src_body,
    )
    regions = extract_text_regions(
        source_page,
        body_x0=m_l,
        body_width=pw - m_l - m_r,
        body_size_pt=tmpl.body_size_pt,
        body_pitch_pt=tmpl.body_leading_pt,
    )
    assert len(regions) >= 2
    r1_id, r2_id = list(regions.keys())[:2]
    plan = PagePlan.compose(
        f"@@page-type frontmatter\n"
        f"@@heading\n#h1(align: center)[{_HEADING_TEXT}]\n"
        f"@@paragraph {r1_id}\n{_REG1_TEXT}\n"
        f"@@paragraph {r2_id}\n{_REG2_TEXT}\n",
        {},
        regions,
    )

    sp_body, sp_setup, sp_res, outcome, _p_work = _run_variant_helper(
        tmp_path,
        plan=plan,
        theme=theme,
        palette=pal,
        pw=pw,
        ph=ph,
        m_l=m_l,
        m_r=m_r,
        m_top=m_top,
        m_bot=m_bot,
        source_page=source_page,
        source_layout=source_layout,
        text_regions=regions,
    )

    assert outcome.applied is True, f"Expected accepted variant, got: {outcome}"
    assert outcome.reason == "accepted"
    assert sp_body is not None and sp_setup is not None and sp_res is not None
    assert sp_res.page_count == 1
    assert outcome.trial_m_top_pt < outcome.base_m_top_pt
    assert f"left: {m_l:.2f}pt, right: {m_r:.2f}pt" in sp_setup
    assert len(outcome.inter_region_gaps) == 1
    assert outcome.inter_region_gaps[0]["region_id"] == r2_id
    assert outcome.inter_region_gaps[0]["v_pt"] > 0.0
    assert "#v(-" not in sp_body
    assert re.search(r"#v\(\d+\.\d{2}pt\)\n#text-region\(", sp_body)
    assert outcome.supports_improved >= 2
    assert outcome.base_char_p50_pt is not None and outcome.trial_char_p50_pt is not None
    assert outcome.trial_char_p50_pt < outcome.base_char_p50_pt


def test_standalone_spacing_deep_top_unbound_mid_bottom_space_and_dedup(tmp_path: Path) -> None:
    """Deep top inset + unbound text between regions + conservative bottom margin + cumulative dedup."""
    pw, ph = 450.0, 640.0
    m_l, m_r, m_top, m_bot = 52.0, 48.0, 56.0, 82.0
    prog, tmpl, hspec = _make_book_context(pw=pw, ph=ph, m_l=m_l, m_r=m_r, m_top=m_top, m_bot=m_bot)
    pal = build_typst_palette(tmpl)
    theme = compile_book_theme_typst(hspec, pal, tmpl, prog, use_mitex=False)

    # Source starts deeply inset (128pt), has R1, an unbound line, a large gap, then R2 & R3 near page bottom (src_bot=28pt < m_bot=82pt)
    src_body = (
        f"#h1(align: center)[{_HEADING_TEXT}]\n\n"
        f"#text-region(left: 16.00pt, width: 260.00pt, size: 9.20pt, pitch: 13.80pt, indent: 0.00em)[\n"
        f"{_REG1_TEXT}\n]\n\n"
        f"#noindent[{_UNBOUND_MID_TEXT}]\n\n"
        f"#v(210.00pt)\n"
        f"#text-region(left: 16.00pt, width: 260.00pt, size: 9.20pt, pitch: 13.80pt, indent: 0.00em)[\n"
        f"{_REG2_TEXT}\n]\n\n"
        f"#text-region(left: 58.00pt, width: 215.00pt, size: 9.20pt, pitch: 13.80pt, indent: 0.00em)[\n"
        f"{_REG3_TEXT}\n]"
    )
    source_page, _scan_g, source_layout = _build_synthetic_source(
        tmp_path,
        theme=theme,
        palette=pal,
        pw=pw,
        ph=ph,
        m_l=m_l,
        m_r=m_r,
        src_top=128.0,
        src_bot=28.0,
        src_body=src_body,
    )
    regions = extract_text_regions(
        source_page,
        body_x0=m_l,
        body_width=pw - m_l - m_r,
        body_size_pt=tmpl.body_size_pt,
        body_pitch_pt=tmpl.body_leading_pt,
    )
    # Locate the 3 distinct bound regions (skipping single-line unbound text if any)
    rids = list(regions.keys())
    assert len(rids) >= 3
    r1_id, r2_id, r3_id = rids[0], rids[1], rids[2]
    plan = PagePlan.compose(
        f"@@page-type colophon\n"
        f"@@heading\n#h1(align: center)[{_HEADING_TEXT}]\n"
        f"@@paragraph {r1_id}\n{_REG1_TEXT}\n"
        f"@@paragraph\n#noindent[{_UNBOUND_MID_TEXT}]\n"
        f"@@paragraph {r2_id}\n{_REG2_TEXT}\n"
        f"@@paragraph {r3_id}\n{_REG3_TEXT}\n",
        {},
        regions,
    )

    sp_body, sp_setup, sp_res, outcome, _p_work = _run_variant_helper(
        tmp_path,
        plan=plan,
        theme=theme,
        palette=pal,
        pw=pw,
        ph=ph,
        m_l=m_l,
        m_r=m_r,
        m_top=m_top,
        m_bot=m_bot,
        source_page=source_page,
        source_layout=source_layout,
        text_regions=regions,
    )

    assert outcome.applied is True, f"Expected accepted variant, got: {outcome}"
    assert sp_body is not None and sp_setup is not None and sp_res is not None
    assert sp_res.page_count == 1
    assert outcome.trial_m_top_pt > outcome.base_m_top_pt
    # Conservative bottom margin stays >= safe floor and prevents overflow
    assert outcome.trial_m_bot_pt <= outcome.base_m_bot_pt
    assert outcome.trial_m_bot_pt >= 12.0
    # Cumulative dedup: gap inserted before R2 only, NOT duplicated before R3
    gap_rids = [g["region_id"] for g in outcome.inter_region_gaps]
    assert gap_rids == [r2_id]
    assert outcome.trial_char_p50_pt is not None and outcome.base_char_p50_pt is not None
    assert outcome.trial_char_p50_pt < outcome.base_char_p50_pt


def test_standalone_spacing_rejections_and_clean_workdir(tmp_path: Path) -> None:
    """Rejects body pages, headers/footers, assets/formulas/tables, unverified headings, and never pollutes p_work."""
    pw, ph = 450.0, 640.0
    m_l, m_r, m_top, m_bot = 52.0, 48.0, 72.0, 56.0
    prog, tmpl, hspec = _make_book_context(pw=pw, ph=ph, m_l=m_l, m_r=m_r, m_top=m_top, m_bot=m_bot)
    pal = build_typst_palette(tmpl)
    theme = compile_book_theme_typst(hspec, pal, tmpl, prog, use_mitex=False)

    src_body = (
        f"#h1(align: center)[{_HEADING_TEXT}]\n\n"
        f"#text-region(left: 16.00pt, width: 260.00pt, size: 9.20pt, pitch: 13.80pt, indent: 0.00em)[\n"
        f"{_REG1_TEXT}\n]\n\n"
        f"#v(100.00pt)\n"
        f"#text-region(left: 16.00pt, width: 260.00pt, size: 9.20pt, pitch: 13.80pt, indent: 0.00em)[\n"
        f"{_REG2_TEXT}\n]"
    )
    source_page, _scan_g, source_layout = _build_synthetic_source(
        tmp_path,
        theme=theme,
        palette=pal,
        pw=pw,
        ph=ph,
        m_l=m_l,
        m_r=m_r,
        src_top=28.0,
        src_bot=m_bot,
        src_body=src_body,
    )
    regions = extract_text_regions(
        source_page,
        body_x0=m_l,
        body_width=pw - m_l - m_r,
        body_size_pt=tmpl.body_size_pt,
        body_pitch_pt=tmpl.body_leading_pt,
    )
    r1_id, r2_id = list(regions.keys())[:2]

    # 1. Body page type -> rejected
    plan_body = PagePlan.compose(
        f"@@page-type body\n"
        f"@@heading\n#h1(align: center)[{_HEADING_TEXT}]\n"
        f"@@paragraph {r1_id}\n{_REG1_TEXT}\n"
        f"@@paragraph {r2_id}\n{_REG2_TEXT}\n",
        {},
        regions,
    )
    sp_b, sp_s, sp_r, out1, _ = _run_variant_helper(
        tmp_path / "case_body",
        plan=plan_body,
        theme=theme,
        palette=pal,
        pw=pw,
        ph=ph,
        m_l=m_l,
        m_r=m_r,
        m_top=m_top,
        m_bot=m_bot,
        source_page=source_page,
        source_layout=source_layout,
        text_regions=regions,
    )
    assert sp_b is None and sp_s is None and sp_r is None
    assert out1.applied is False and out1.reason == "ineligible_page_type"

    # 2. Header present -> rejected
    plan_ok = PagePlan.compose(
        f"@@page-type copyright\n"
        f"@@heading\n#h1(align: center)[{_HEADING_TEXT}]\n"
        f"@@paragraph {r1_id}\n{_REG1_TEXT}\n"
        f"@@paragraph {r2_id}\n{_REG2_TEXT}\n",
        {},
        regions,
    )
    sp_b, _, _, out2, _ = _run_variant_helper(
        tmp_path / "case_hdr",
        plan=plan_ok,
        theme=theme,
        palette=pal,
        pw=pw,
        ph=ph,
        m_l=m_l,
        m_r=m_r,
        m_top=m_top,
        m_bot=m_bot,
        source_page=source_page,
        source_layout=source_layout,
        text_regions=regions,
        hdr_c="#page-header([页眉], is_odd: IS_ODD_PAGE)",
    )
    assert sp_b is None and out2.reason == "has_header_or_footer"

    # 3. Formula / table / asset present -> rejected
    sp_b, _, _, out3, _ = _run_variant_helper(
        tmp_path / "case_tbl",
        plan=plan_ok,
        theme=theme,
        palette=pal,
        pw=pw,
        ph=ph,
        m_l=m_l,
        m_r=m_r,
        m_top=m_top,
        m_bot=m_bot,
        source_page=source_page,
        source_layout=source_layout,
        text_regions=regions,
        expected_tables=1,
    )
    assert sp_b is None and out3.reason == "ambiguous_nontext_or_assets"

    # 4. Relative asset path in body -> skipped safely
    sp_b, _, _, out4, _ = _run_variant_helper(
        tmp_path / "case_asset",
        plan=plan_ok,
        theme=theme,
        palette=pal,
        pw=pw,
        ph=ph,
        m_l=m_l,
        m_r=m_r,
        m_top=m_top,
        m_bot=m_bot,
        source_page=source_page,
        source_layout=source_layout,
        text_regions=regions,
        body_override=plan_ok.compile() + '\n// assets/demo.svg',
    )
    assert sp_b is None and out4.reason == "ambiguous_nontext_or_assets"

    # 5. Unverified heading text -> rejected and trial dir not left behind
    plan_bad_h = PagePlan.compose(
        f"@@page-type title\n"
        f"@@heading\n#h1(align: center)[完全不同的未知标题]\n"
        f"@@paragraph {r1_id}\n{_REG1_TEXT}\n"
        f"@@paragraph {r2_id}\n{_REG2_TEXT}\n",
        {},
        regions,
    )
    sp_b, _, _, out5, p_work5 = _run_variant_helper(
        tmp_path / "case_bad_h",
        plan=plan_bad_h,
        theme=theme,
        palette=pal,
        pw=pw,
        ph=ph,
        m_l=m_l,
        m_r=m_r,
        m_top=m_top,
        m_bot=m_bot,
        source_page=source_page,
        source_layout=source_layout,
        text_regions=regions,
    )
    assert sp_b is None and out5.reason == "first_heading_unverified"
    assert not list(p_work5.glob("_standalone_spacing_trial*"))


def test_standalone_spacing_internal_exception_abstains_and_preserves_workdir(tmp_path: Path) -> None:
    """Internal trial error abstains cleanly, never deletes pre-existing dirs, and cleans its own tempdir."""
    pw, ph = 450.0, 640.0
    m_l, m_r, m_top, m_bot = 52.0, 48.0, 72.0, 56.0
    prog, tmpl, hspec = _make_book_context(pw=pw, ph=ph, m_l=m_l, m_r=m_r, m_top=m_top, m_bot=m_bot)
    pal = build_typst_palette(tmpl)
    theme = compile_book_theme_typst(hspec, pal, tmpl, prog, use_mitex=False)

    src_body = (
        f"#h1(align: center)[{_HEADING_TEXT}]\n\n"
        f"#text-region(left: 16.00pt, width: 260.00pt, size: 9.20pt, pitch: 13.80pt, indent: 0.00em)[\n"
        f"{_REG1_TEXT}\n]\n\n"
        f"#v(100.00pt)\n"
        f"#text-region(left: 16.00pt, width: 260.00pt, size: 9.20pt, pitch: 13.80pt, indent: 0.00em)[\n"
        f"{_REG2_TEXT}\n]"
    )
    source_page, _scan_g, source_layout = _build_synthetic_source(
        tmp_path,
        theme=theme,
        palette=pal,
        pw=pw,
        ph=ph,
        m_l=m_l,
        m_r=m_r,
        src_top=28.0,
        src_bot=m_bot,
        src_body=src_body,
    )
    regions = extract_text_regions(
        source_page,
        body_x0=m_l,
        body_width=pw - m_l - m_r,
        body_size_pt=tmpl.body_size_pt,
        body_pitch_pt=tmpl.body_leading_pt,
    )
    r1_id, r2_id = list(regions.keys())[:2]
    plan = PagePlan.compose(
        f"@@page-type frontmatter\n"
        f"@@heading\n#h1(align: center)[{_HEADING_TEXT}]\n"
        f"@@paragraph {r1_id}\n{_REG1_TEXT}\n"
        f"@@paragraph {r2_id}\n{_REG2_TEXT}\n",
        {},
        regions,
    )
    clean_body = plan.compile()
    base_setup = _page_setup_block(
        pw,
        ph,
        m_l,
        m_r,
        m_top,
        m_bot,
        is_odd=True,
        header_content=None,
        footer_content=None,
        header_ascent=16.0,
        footer_descent=16.0,
    )
    p_work = tmp_path / "case_exc" / "p_work"
    p_work.mkdir(parents=True, exist_ok=True)
    # Pre-existing directory with the legacy fixed name must never be touched or deleted
    sentinel_dir = p_work / "_standalone_spacing_trial"
    sentinel_dir.mkdir()
    sentinel_file = sentinel_dir / "keep.txt"
    sentinel_file.write_text("keep", encoding="utf-8")

    base_res = compile_book_typst(theme + "\n" + base_setup + "\n" + clean_body + "\n", pal, p_work, ppi=144.0)
    assert base_res.page_count == 1

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("injected trial failure")

    sp_b, sp_s, sp_r, outcome = try_standalone_spacing_variant(
        plan=plan,
        clean_body=clean_body,
        hdr_c=None,
        ftr_c=None,
        base_setup=base_setup,
        base_res=base_res,
        cur_theme_typ=theme,
        palette=pal,
        p_work=p_work,
        ppi=144.0,
        pw=pw,
        ph=ph,
        m_l=m_l,
        m_r=m_r,
        m_top=m_top,
        m_bot=m_bot,
        hdr_asc=16.0,
        ftr_desc=16.0,
        is_odd=True,
        source_layout=source_layout,
        source_page=source_page,
        text_regions=regions,
        expected_figs=[],
        expected_tables=0,
        ref_formulas=[],
        body_pitch_pt=15.75,
        make_page_setup=_page_setup_block,
        verify_structural=_boom,
        content_regressed=_content_regressed,
        compare_char_positions=_compare_char_positions,
    )
    assert sp_b is None and sp_s is None and sp_r is None
    assert outcome.applied is False
    assert outcome.reason == "trial_internal_error"
    assert sentinel_file.is_file()
    assert not list(p_work.glob("_standalone_spacing_trial_*"))


def test_standalone_spacing_heading_region_direction_conflict_no_top_change(tmp_path: Path) -> None:
    """When heading & first region disagree in shift direction, top inset must NOT be altered."""
    pw, ph = 450.0, 640.0
    m_l, m_r, m_top, m_bot = 52.0, 48.0, 68.0, 56.0
    prog, tmpl, hspec = _make_book_context(pw=pw, ph=ph, m_l=m_l, m_r=m_r, m_top=m_top, m_bot=m_bot)
    pal = build_typst_palette(tmpl)
    theme = compile_book_theme_typst(hspec, pal, tmpl, prog, use_mitex=False)

    # Source has heading higher than default (y0~28pt -> render dy > 0), but huge gap before R1 (render dy < 0)!
    src_body = (
        f"#h1(align: center)[{_HEADING_TEXT}]\n\n"
        f"#v(80.00pt)\n"
        f"#text-region(left: 16.00pt, width: 260.00pt, size: 9.20pt, pitch: 13.80pt, indent: 0.00em)[\n"
        f"{_REG1_TEXT}\n]\n\n"
        f"#text-region(left: 58.00pt, width: 215.00pt, size: 9.20pt, pitch: 13.80pt, indent: 0.00em)[\n"
        f"{_REG2_TEXT}\n]"
    )
    source_page, _scan_g, source_layout = _build_synthetic_source(
        tmp_path,
        theme=theme,
        palette=pal,
        pw=pw,
        ph=ph,
        m_l=m_l,
        m_r=m_r,
        src_top=28.0,
        src_bot=m_bot,
        src_body=src_body,
    )
    regions = extract_text_regions(
        source_page,
        body_x0=m_l,
        body_width=pw - m_l - m_r,
        body_size_pt=tmpl.body_size_pt,
        body_pitch_pt=tmpl.body_leading_pt,
    )
    assert len(regions) >= 2
    r1_id, r2_id = list(regions.keys())[:2]
    plan = PagePlan.compose(
        f"@@page-type frontmatter\n"
        f"@@heading\n#h1(align: center)[{_HEADING_TEXT}]\n"
        f"@@paragraph {r1_id}\n{_REG1_TEXT}\n"
        f"@@paragraph {r2_id}\n{_REG2_TEXT}\n",
        {},
        regions,
    )

    sp_b, _, _, outcome, _ = _run_variant_helper(
        tmp_path,
        plan=plan,
        theme=theme,
        palette=pal,
        pw=pw,
        ph=ph,
        m_l=m_l,
        m_r=m_r,
        m_top=m_top,
        m_bot=m_bot,
        source_page=source_page,
        source_layout=source_layout,
        text_regions=regions,
    )
    assert sp_b is None
    assert outcome.applied is False
    assert outcome.trial_m_top_pt == outcome.base_m_top_pt


def test_standalone_spacing_end_to_end_harness_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end harness check: book.typ, plan-p0001.json, trace.jsonl (zero raw text), and report stay consistent."""
    pw, ph = 450.0, 640.0
    m_l, m_r, m_top, m_bot = 52.0, 48.0, 72.0, 56.0
    prog, tmpl, hspec = _make_book_context(pw=pw, ph=ph, m_l=m_l, m_r=m_r, m_top=m_top, m_bot=m_bot)
    pal = build_typst_palette(tmpl)
    theme = compile_book_theme_typst(hspec, pal, tmpl, prog, use_mitex=False)

    src_body = (
        f"#h1(align: center)[{_HEADING_TEXT}]\n\n"
        f"#text-region(left: 16.00pt, width: 260.00pt, size: 9.20pt, pitch: 13.80pt, indent: 0.00em)[\n"
        f"{_REG1_TEXT}\n]\n\n"
        f"#v(105.00pt)\n"
        f"#text-region(left: 16.00pt, width: 260.00pt, size: 9.20pt, pitch: 13.80pt, indent: 0.00em)[\n"
        f"{_REG2_TEXT}\n]"
    )
    source_page, scan_g, _ = _build_synthetic_source(
        tmp_path,
        theme=theme,
        palette=pal,
        pw=pw,
        ph=ph,
        m_l=m_l,
        m_r=m_r,
        src_top=28.0,
        src_bot=m_bot,
        src_body=src_body,
    )
    prog.content["pages"] = [source_page]
    regions = extract_text_regions(
        source_page,
        body_x0=m_l,
        body_width=pw - m_l - m_r,
        body_size_pt=tmpl.body_size_pt,
        body_pitch_pt=tmpl.body_leading_pt,
    )
    r1_id, r2_id = list(regions.keys())[:2]

    from bookrecon.harness.theme_cache import publish_theme, theme_directory

    cfg = VLMConfig(model="synthetic")
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "hierarchy_spec.json").write_text(hspec.model_dump_json(), encoding="utf-8")
    (seed / "font_palette.json").write_text(hvlm.InferredFontPalette().model_dump_json(), encoding="utf-8")
    (seed / "book_theme.typ").write_text(theme, encoding="utf-8")
    cache = tmp_path / "cache"
    publish_theme(
        seed, theme_directory(cache, prog.source_sha256, cfg.model, False), prog.source_sha256
    )

    # Keep test fast and fully offline
    monkeypatch.setattr(hvlm, "run_doclayout_bp", lambda *args, **kwargs: [])
    monkeypatch.setattr(hvlm, "recognize_page_display_formulas_onnx", lambda *args, **kwargs: [])
    monkeypatch.setattr(hvlm, "classify_page_lines_onnx", lambda *args, **kwargs: {})
    monkeypatch.setattr(hvlm, "mitex_available", lambda: False)
    monkeypatch.setattr(hvlm, "discover_multiscript_catalog", lambda: None)
    monkeypatch.setattr(hvlm, "_merge_inferred_fonts_into_palette", lambda base, *args: base)

    stage2_reply = (
        f"@@page-type copyright\n"
        f"@@heading\n#h1(align: center)[{_HEADING_TEXT}]\n"
        f"@@paragraph {r1_id}\n{_REG1_TEXT}\n"
        f"@@paragraph {r2_id}\n{_REG2_TEXT}\n"
    )
    calls: list[str] = []

    def _fake_vlm(prompt: str, *_args: Any, **_kwargs: Any) -> str:
        calls.append(prompt)
        return "NO DEFECTS" if "Review assembled PDF" in prompt else stage2_reply

    monkeypatch.setattr(hvlm, "vlm_is_configured", lambda cfg: True)
    monkeypatch.setattr(hvlm, "call_mllm_vision", _fake_vlm)

    out_dir = tmp_path / "harness_out"
    res = run_hierarchical_vlm_harness(
        prog,
        tmpl,
        {1: scan_g},
        out_dir,
        vlm_config=cfg,
        max_rounds=1,
        book_spec_cache=cache,
        enable_table_subinspector=False,
    )

    assert res.spec_cache_hit is True
    assert len(calls) == 2 and "Review assembled PDF" in calls[1]
    assert res.pages == 1
    assert res.overflow_pages == 0

    trace_lines = [json.loads(ln) for ln in (out_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    sp_events = [ev for ev in trace_lines if ev.get("stage") == "standalone_spacing_trial"]
    assert len(sp_events) == 1
    ev = sp_events[0]
    assert ev["applied"] is True
    assert ev["reason"] == "accepted"
    assert ev["trial_m_top_pt"] < ev["base_m_top_pt"]
    # Zero raw page text leaked into trace
    ev_dump = json.dumps(ev, ensure_ascii=False)
    assert _HEADING_TEXT not in ev_dump
    assert "第一组独立区域" not in ev_dump

    book_typ = (out_dir / "book.typ").read_text(encoding="utf-8")
    plan_json = json.loads((out_dir / "plan-p0001.json").read_text(encoding="utf-8"))
    assert f"top: {ev['trial_m_top_pt']:.2f}pt" in book_typ
    gap_v = ev["inter_region_gaps"][0]["v_pt"]
    assert f"#v({gap_v:.2f}pt)" in book_typ
    assert f"#v({gap_v:.2f}pt)" in plan_json["compiled_body"]
    assert res.page_telemetry[0].layout is not None
    assert res.page_telemetry[0].layout.char_pos is not None
    assert res.page_telemetry[0].layout.char_pos.p50_pt is not None
    assert res.page_telemetry[0].layout.char_pos.p50_pt <= ev["trial_char_p50_pt"] + 1.0
