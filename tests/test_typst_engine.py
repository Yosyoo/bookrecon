"""Unit tests for Typst 0.15 runtime: LaTeX-to-Typst math, font catalog, palette, and compiler."""

from __future__ import annotations

from pathlib import Path

from bookrecon.glyphs.font_catalog import discover_multiscript_catalog
from bookrecon.spec.template import BookTemplate
from bookrecon.typst_engine.compiler import compile_book_typst
from bookrecon.typst_engine.math_conv import latex_math_to_typst
from bookrecon.typst_engine.palette import build_typst_palette


def test_latex_math_to_typst_core_constructs() -> None:
    t_frac, tag = latex_math_to_typst(
        r"\frac{f(b)-f(a)}{F(b)-F(a)} = \frac{f'(\xi)}{F'(\xi)} \tag{1}"
    )
    assert tag == "1"
    assert "frac(" in t_frac
    assert "xi" in t_frac

    t_cases, _ = latex_math_to_typst(
        r"f'(x) = \left\{\begin{aligned} 2x-3, & x \in (-3,1)\cup(2,4), \\ -2x+3, & x \in (1,2). \end{aligned}\right."
    )
    assert "cases(" in t_cases
    assert '","' in t_cases
    assert "union" in t_cases

    t_hat, _ = latex_math_to_typst(r"$^\ast 18 + x^2^3$")
    assert '""^' in t_hat

    t_ub, _ = latex_math_to_typst(r"\underbrace{0.99\cdots 9}_{n\text{个}9}")
    assert "underbrace(" in t_ub
    assert '"个"' in t_ub

    t_unbal, _ = latex_math_to_typst(r"f(x) 在区间 [a, b 上连续")
    assert '"["' in t_unbal
    assert '"在区间"' in t_unbal


def test_multiscript_font_catalog_and_typst_compile_pure_vector(tmp_path: Path) -> None:
    cat = discover_multiscript_catalog()
    assert len(cat.by_category("cjk_songti")) >= 1
    assert len(cat.by_category("latin_serif")) >= 1
    assert len(cat.by_category("math")) >= 1

    tmpl = BookTemplate(
        trim_width_bp=420.0,
        trim_height_bp=600.0,
        margin_inner_bp=40.0,
        margin_outer_bp=38.0,
        margin_top_bp=48.0,
        margin_bottom_bp=48.0,
        body_font_path="",
        latin_font_path="",
        math_font_path="",
        body_size_pt=10.5,
        body_leading_pt=16.0,
        heading_size_pt=14.0,
    )
    pal = build_typst_palette(tmpl)
    src = f"""
#set page(width: 420pt, height: 600pt, margin: 40pt)
#set text(font: ("{pal.latin_family}", "{pal.songti_family}", "Songti SC"), size: 10.5pt, lang: "zh", region: "cn")
#show math.equation: set text(font: "{pal.math_family}")
设 $U_1 + dots.c + U_m$ 是向量空间 $V$ 的直和．
"""
    res = compile_book_typst(src, pal, tmp_path / "compile_smoke", ppi=96.0)
    assert res.page_count == 1
    assert res.total_image_xobjects == 0
    assert res.total_chars_extracted >= 10
