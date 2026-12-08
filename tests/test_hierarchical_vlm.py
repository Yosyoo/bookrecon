"""Unit tests for BookRecon v14 Global Book-Hierarchy Constrained VLM Engine (`hierarchical_vlm.py`)."""

from __future__ import annotations

from pathlib import Path

from bookrecon.harness.hierarchical_vlm import (
    BookHierarchySpec,
    ExampleBlockSpec,
    FooterMasterSpec,
    FootnoteSpec,
    HeaderMasterSpec,
    ProofBlockSpec,
    compile_book_theme_typst,
    enforce_page_hierarchy_constraints,
)
from bookrecon.program import BookProgram, BookSpecV2, GridSpec, LeadingRule, SizeCode, StyleV2
from bookrecon.spec.template import BookTemplate
from bookrecon.typst_engine.compiler import compile_book_typst
from bookrecon.typst_engine.palette import build_typst_palette


def _minimal_program_and_template() -> tuple[BookProgram, BookTemplate]:
    sz = SizeCode(system="hao", name="五号", size_pt=10.5)
    lr = LeadingRule(name="1.5x", leading_pt=16.0)
    spec_v2 = BookSpecV2(
        scale_pt_per_px=72.0 / 300.0,
        estimated_dpi=300.0,
        grid=GridSpec(n_chars=36, m_lines=34, leading_rule=lr),
        styles={"body": StyleV2(role="body", size=sz, leading_rule=lr)},
    )
    prog = BookProgram(source_sha256="0" * 64, spec=spec_v2, content={"pages": [{"page_number": 1, "lines": []}]})
    tmpl = BookTemplate(
        trim_width_bp=444.0,
        trim_height_bp=690.0,
        margin_inner_bp=42.0,
        margin_outer_bp=38.0,
        margin_top_bp=54.0,
        margin_bottom_bp=48.0,
        body_font_path="",
        latin_font_path="",
        math_font_path="",
        body_size_pt=10.5,
        body_leading_pt=16.0,
        heading_size_pt=14.0,
    )
    return prog, tmpl


def test_v14_enforce_page_hierarchy_constraints_blocks_style_hacks_and_fixes_math() -> None:
    """Page constraint enforcer must block `#set par/text/page` and negative `#v`, and fix Typst math/period slips."""
    raw = """```typst
#set page(margin: 10pt)
#set par(first-line-indent: (amount: 2em, all: true), leading: 1.2em, spacing: 0pt)
#set text(font: FONT_BODY, size: 8pt)
#v(-6pt)
#header-slot[#page-header([第七节 无穷小的比较]， is_odd: IS_ODD_PAGE)]
#footer-slot[#page-footer([· 55 ·], is_odd: IS_ODD_PAGE)]
#theorem-box(title: [1.39 子空间的和])[设 $0inU_1 + \\cdots + U_m$，且 $\\varepsilon > 0$，$bar(lambda)$ 与 $arepsilon$ 满足 $x = 3.14$。]
#two-col[(1) $arctan x tilde x$；][(2) $sec x - 1 tilde$ frac(x^2, 2)。]
正文一句#fn[① 注释正文。]
```"""
    cleaned, viols, err = enforce_page_hierarchy_constraints(raw, period_char="．")
    assert err is None
    assert viols >= 4
    assert "#set page" not in cleaned
    assert "#set par" not in cleaned
    assert "#set text" not in cleaned
    assert "#v(-" not in cleaned
    assert "0 in U_1" in cleaned
    assert "dots.c" in cleaned
    assert "overline(lambda)" in cleaned
    assert "arepsilon" not in cleaned
    assert "$frac(x^2, 2)$" in cleaned
    assert "#page-footer([55]" in cleaned
    assert "#fn[注释正文" in cleaned
    assert "3.14" in cleaned
    assert "。" not in cleaned
    assert "．" in cleaned
    # Fullwidth comma inside `#page-header(...)` converted to ASCII `,`
    assert "[第七节 无穷小的比较], is_odd:" in cleaned


def test_v14_compile_book_theme_and_mixed_layout_primitives_compile_cleanly(tmp_path: Path) -> None:
    """Locked `book_theme.typ` compiled from `BookHierarchySpec` must render all hierarchy & wrap primitives cleanly."""
    prog, tmpl = _minimal_program_and_template()
    palette = build_typst_palette(tmpl)
    spec = BookHierarchySpec(
        period_style="fullwidth_dot",
        period_char="．",
        header=HeaderMasterSpec(present=True, has_folio=True, odd_align="right", even_align="left", rule_style="none"),
        footer=FooterMasterSpec(present=True, odd_align="right", even_align="left", decoration="dots"),
        example_block=ExampleBlockSpec(has_top_rule=True, has_bottom_rule=True),
        proof_block=ProofBlockSpec(qed_style="solid_square"),
        footnote=FootnoteSpec(marker_style="circled"),
    )
    theme = compile_book_theme_typst(spec, palette, tmpl, prog)

    page_doc = (
        theme
        + "\n#set page(width: PAGE_W, height: PAGE_H, margin: 42pt, "
        + "header: [#page-header([第 1 章 向量空间], folio: [18], is_odd: false)], "
        + "footer: [#page-footer([18], is_odd: false)])\n"
        + """
#h1[第一章]
#h2[直和]
#theorem-box(title: [1.39 子空间的和])[设 $U_1, dots, U_m$ 都是 $V$ 的子空间．]
#wrap-box(
  side: left,
  width: 38%,
  note: [在向量空间理论中，子空间的和类似于集合论中子集的并．],
  beside: [#lead[证明] 容易看出 $0 in U_1 + dots.c + U_m$．],
  below: [$U_1, dots, U_m$ 的子空间一定都包含 $U_1 + dots.c + U_m$．#qed],
)
#theorem-inline[定理 3 如果数列 ${x_n}$ 收敛，其#uwave[子数列]也收敛．]
#example-block[#lead[1.41 例] 设 $U = {(x, y, 0) in bold(upright(F))^3}$．]
#quote-box[一段引文测试#fn[测试圆圈脚注．]]
#exercise-block[#two-col[(1) $arctan x tilde x$；][(2) $sec x - 1 tilde frac(x^2, 2)$．]]
"""
    )
    res = compile_book_typst(page_doc, palette, tmp_path / "theme_smoke", ppi=96.0)
    assert res.page_count == 1
    assert res.total_image_xobjects == 0
    assert Path(res.pdf_path).is_file()


def test_v2_pipeline_accepts_only_hierarchy_and_facsimile(tmp_path: Path) -> None:
    """Streamlined pipeline must reject retired engines and require VLM config for hierarchy."""
    import pytest

    from bookrecon.v2_pipeline import run_v2_book_pipeline

    dummy_pdf = tmp_path / "dummy.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4\n")

    for retired in ("tex", "typst", "open"):
        with pytest.raises(ValueError, match="Unsupported engine"):
            run_v2_book_pipeline(dummy_pdf, tmp_path / "out", engine=retired)

    with pytest.raises(RuntimeError, match="requires a configured multimodal VLM"):
        run_v2_book_pipeline(dummy_pdf, tmp_path / "out", engine="hierarchy", vlm_config=None)

