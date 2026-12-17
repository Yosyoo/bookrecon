"""Unit tests for BookRecon v14.5 Global Book-Hierarchy Constrained VLM Engine."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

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
from bookrecon.harness.page_metrology import (
    _analyze_book_rule_geometry,
    _detect_printed_parity,
    _infer_book_printed_parities,
)
from bookrecon.program import BookProgram, BookSpecV2, GridSpec, LeadingRule, SizeCode, StyleV2
from bookrecon.spec.template import BookTemplate
from bookrecon.typst_engine.compiler import compile_book_typst
from bookrecon.typst_engine.palette import build_typst_palette
from bookrecon.v2_pipeline import run_v2_book_pipeline


def _minimal_program_and_template() -> tuple[BookProgram, BookTemplate]:
    sz = SizeCode(system="hao", name="五号", size_pt=10.5)
    lr = LeadingRule(name="1.5x", leading_pt=16.0)
    spec_v2 = BookSpecV2(
        scale_pt_per_px=72.0 / 300.0,
        estimated_dpi=300.0,
        grid=GridSpec(n_chars=36, m_lines=34, leading_rule=lr),
        styles={"body": StyleV2(role="body", size=sz, leading_rule=lr)},
    )
    prog = BookProgram(
        source_sha256="0" * 64, spec=spec_v2, content={"pages": [{"page_number": 1, "lines": []}]}
    )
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
    """Constraint enforcer blocks top-level `#set`, preserves table cells, escapes `*定理`, and fixes math."""
    raw = """```typst
#set page(margin: 10pt)
#set par(first-line-indent: (amount: 2em, all: true), leading: 1.2em, spacing: 0pt)
#set text(font: FONT_BODY, size: 8pt)
#v(-6pt)
#header-slot[#page-header([第七节 无穷小的比较]， is_odd: IS_ODD_PAGE)]
#footer-slot[#page-footer([· 55 ·], is_odd: IS_ODD_PAGE)]
#theorem-inline[*定理 4（收敛准则） 设 $U_1 + dots + U_m$ 且 $0inU_1$，$x \\neq 0$，$integral f(x) diff x$。]
#noindent #lead[证] 直接证明。
#theorem-box(title: [1.39 子空间的和])[设 $\\varepsilon > 0$，$bar(lambda)$ 与 $arepsilon$ 满足 $x = 3.14$。]
#two-col[(1) $arctan x tilde x$；][(2) $sec x - 1 tilde$ frac(x^2, 2)。]
#table-block(caption: [表 1])[
#table(
  columns: (60pt, 120pt),
  [项目], [#set par(leading: 0.24em); 说明文字。],
)
]
正文一句#fn[① 注释正文。]
```"""
    cleaned, viols, err = enforce_page_hierarchy_constraints(raw, period_char="．")
    assert err is None
    assert viols >= 4
    assert "#set page" not in cleaned
    assert "#set text" not in cleaned
    assert "#v(-" not in cleaned
    # Table cell formatting preserved while top-level `#set par` was stripped!
    assert "#set par(leading: 0.24em)" in cleaned
    assert "first-line-indent" not in cleaned
    # Math & punctuation repairs
    assert "0 in U_1" in cleaned
    assert "U_1 + dots.c + U_m" in cleaned
    assert "dif x" in cleaned
    assert "!=" in cleaned
    assert "overline(lambda)" in cleaned
    assert "arepsilon" not in cleaned
    assert "$frac(x^2, 2)$" in cleaned
    # Leading optional theorem asterisk escaped so Typst never swallows `*`!
    assert r"#theorem-inline[\*定理 4" in cleaned
    assert "#noindent[#lead[证] 直接证明．]" in cleaned
    assert "#page-footer([55]" in cleaned
    assert "#fn[注释正文" in cleaned
    assert "3.14" in cleaned
    assert "。" not in cleaned
    assert "．" in cleaned
    assert "[第七节 无穷小的比较], is_odd:" in cleaned


def test_v14_compile_book_theme_and_universal_primitives_compile_cleanly(tmp_path: Path) -> None:
    """Locked `book_theme.typ` compiles ALL universal primitives (flanking header, baseline circled footnotes, eq-tag, indent-quote, table-block, figure-row, multi-col)."""
    prog, tmpl = _minimal_program_and_template()
    palette = build_typst_palette(tmpl)
    spec = BookHierarchySpec(
        period_style="hollow_circle",
        period_char="。",
        header=HeaderMasterSpec(
            present=True,
            has_folio=False,
            odd_align="right",
            even_align="left",
            rule_style="flanking_short",
        ),
        footer=FooterMasterSpec(present=True, odd_align="right", even_align="left", decoration="plain"),
        example_block=ExampleBlockSpec(has_top_rule=True, has_bottom_rule=True),
        proof_block=ProofBlockSpec(qed_style="solid_square"),
        footnote=FootnoteSpec(marker_style="circled"),
    )
    theme = compile_book_theme_typst(spec, palette, tmpl, prog)

    page_doc = (
        theme
        + "\n#set page(width: PAGE_W, height: PAGE_H, margin: 42pt, "
        + "header: [#page-header([第二章 农民参军], is_odd: true)], "
        + "footer: [#page-footer([045], is_odd: true)])\n"
        + r"""
#h1[习题答案与提示]
#h2[第 一 章]
#h3[习题 1-1（第 16 页）]
#theorem-box(title: [1.39 子空间的和])[设 $U_1, dots, U_m$ 都是 $V$ 的子空间。]
#eq-tag(tag: [(6-11)])[$ y_1 v'_1 + y_2 v'_2 = 0, $]
#wrap-box(
  side: left,
  width: 38%,
  note: [侧栏注释文字。],
  beside: [#lead[证明] 容易看出 $0 in U_1 + dots.c + U_m$。],
  below: [返回通栏的续行正文：
$ s = integral_a^b sqrt(1 + x) dif x. $
#qed],
)
#noindent[$ limits(lim) frac(beta, alpha) = limits(lim) frac(tilde(beta), tilde(alpha)). $]
#theorem-inline[\*定理 4 如果数列 ${x_n}$ 收敛，其#uwave[子数列]也收敛。]
#example-block[#lead[1.41 例] 设 $W = mat(delim: "|", y_1, y_2; y'_1, y'_2) != 0$。]
#indent-quote[这是一段无边框缩进楷体档案引文#fn[测试基线圆圈脚注。]]
#callout-box(title: [算法 1])[输入扫描页，输出矢量排版源码。]
#table-block(caption: [表 1 测试表], note: [资料来源：测试。])[
  #table(columns: (80pt, 80pt), [年份], [人数], [1945], [120])
]
#exercise-block[#three-col[(1) $arctan x tilde x$][(2) $sec x - 1 tilde frac(x^2, 2)$][(3) $e^x - 1 tilde x$]]
"""
    )
    res = compile_book_typst(page_doc, palette, tmp_path / "theme_smoke", ppi=96.0)
    assert res.page_count >= 1
    assert res.total_image_xobjects == 0
    assert Path(res.pdf_path).is_file()
    # Verify display equations inside `#noindent[...]` and `below: [...]` were NOT swallowed by Typst `par`!
    import pdfplumber

    with pdfplumber.open(res.pdf_path) as pdf:
        txt_all = "\n".join(pg.extract_text() or "" for pg in pdf.pages)
    assert "lim" in txt_all
    assert "∫" in txt_all or "dx" in txt_all or "x" in txt_all


def test_v14_5_printed_parity_ignores_footnote_digits_and_rule_geometry_detects_flanking() -> None:
    """Printed parity must ignore footnote archive codes (`12-8。`) and geometry detector must distinguish flanking vs full_below."""
    prog_page = {
        "page_number": 50,
        "height_bp": 648.0,
        "lines": [
            {"style_id": "secondary_1", "source_bbox_bp": [51.0, 578.0, 76.0, 589.0], "text": "12-8。"},
            {"style_id": "folio", "source_bbox_bp": [390.0, 606.0, 404.0, 618.0], "text": "045"},
        ],
    }
    assert _detect_printed_parity(prog_page, 50, 648.0) is True  # 045 is ODD!
    # Also handle OCR dot-flanked folios like `.4.` (EVEN) and `·335.` (ODD)
    p19 = {
        "page_number": 19,
        "height_bp": 628.0,
        "lines": [{"style_id": "folio", "source_bbox_bp": [60.0, 595.0, 85.0, 608.0], "text": ".4."}],
    }
    p350 = {
        "page_number": 350,
        "height_bp": 628.0,
        "lines": [{"style_id": "folio", "source_bbox_bp": [377.0, 591.0, 410.0, 604.0], "text": "·335."}],
    }
    assert _detect_printed_parity(p19, 19, 628.0) is False
    assert _detect_printed_parity(p350, 350, 628.0) is True

    prog, _tmpl = _minimal_program_and_template()
    prog.content["pages"] = [prog_page]
    parities = _infer_book_printed_parities(prog, 648.0)
    assert parities[50] is True

    # Synthesize a crisp 1000x700 page with `flanking_short` header (odd right-aligned) + bottom-right folio
    g = np.full((1000, 700), 252, dtype=np.uint8)
    # Flanking header rules on same y=62 baseline as header text [420..610, y=50..64]
    cv2.line(g, (60, 62), (405, 62), 40, 2)
    cv2.rectangle(g, (420, 50), (610, 64), 30, -1)
    cv2.line(g, (620, 62), (655, 62), 40, 2)
    # Body prose block
    for y in range(150, 820, 28):
        cv2.rectangle(g, (70, y), (630, y + 10), 40, -1)
    # Bottom-right folio
    cv2.rectangle(g, (610, 935), (645, 952), 30, -1)

    geom = _analyze_book_rule_geometry(prog, {50: g}, {50: True})
    assert geom["header_rule_style"] == "flanking_short"
    assert geom["header_odd_align"] == "right"
    assert geom["footer_present"] is True
    assert geom["footer_odd_align"] == "right"


def test_v2_pipeline_accepts_only_hierarchy_and_facsimile(tmp_path: Path) -> None:
    """Streamlined pipeline must reject retired engines and require VLM config for hierarchy."""
    dummy_pdf = tmp_path / "dummy.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4\n")

    for retired in ("tex", "typst", "open"):
        with pytest.raises(ValueError, match="Unsupported engine"):
            run_v2_book_pipeline(dummy_pdf, tmp_path / "out", engine=retired)

    with pytest.raises(RuntimeError, match="requires a configured multimodal VLM"):
        run_v2_book_pipeline(dummy_pdf, tmp_path / "out", engine="hierarchy", vlm_config=None)


def test_recompose_from_scan_then_patch_only_selected_block(tmp_path, monkeypatch):
    import json

    from bookrecon.harness import hierarchical_vlm as engine
    from bookrecon.harness.theme_cache import publish_theme, theme_directory

    prog, tmpl = _minimal_program_and_template()
    prog.content["pages"][0]["lines"] = [
        {"text": "First", "source_bbox_bp": [63.0, 60.0, 120.0, 72.0]},
        {"text": "Right", "source_bbox_bp": [63.0, 80.0, 120.0, 92.0]},
    ]
    cfg = engine.VLMConfig(model="synthetic")
    seed = tmp_path / "seed"
    seed.mkdir()
    spec = BookHierarchySpec()
    (seed / "hierarchy_spec.json").write_text(spec.model_dump_json())
    (seed / "font_palette.json").write_text(engine.InferredFontPalette().model_dump_json())
    theme = compile_book_theme_typst(spec, build_typst_palette(tmpl), tmpl, prog, use_mitex=False)
    (seed / "book_theme.typ").write_text(theme)
    cache = tmp_path / "cache"
    publish_theme(
        seed, theme_directory(cache, prog.source_sha256, cfg.model, False), prog.source_sha256
    )
    monkeypatch.setattr(engine, "mitex_available", lambda: False)
    monkeypatch.setattr(engine, "run_doclayout_bp", lambda *a, **kw: [])
    monkeypatch.setattr(engine, "discover_multiscript_catalog", lambda: None)
    monkeypatch.setattr(engine, "_merge_inferred_fonts_into_palette", lambda base, *args: base)
    manifest = engine.file_hash(
        theme_directory(cache, prog.source_sha256, cfg.model, False) / "manifest.json"
    )
    responses = iter(
        [None, "@@paragraph\nFirst\n@@paragraph\nWrong", "@@B2 paragraph\nRight", "NO DEFECTS"]
    )
    prompts = []

    def respond(prompt, images, *args, **kwargs):
        assert images
        prompts.append(prompt)
        return next(responses)

    monkeypatch.setattr(engine, "call_mllm_vision", respond)
    run = tmp_path / "run"
    res = engine.run_hierarchical_vlm_harness(
        prog,
        tmpl,
        {1: np.full((690, 444), 255, dtype=np.uint8)},
        run,
        vlm_config=cfg,
        max_rounds=4,
        book_spec_cache=cache,
        ppi=72,
        frozen_manifest=manifest,
    )
    assert res.theme_manifest_sha256 == manifest
    assert (run / "book_theme.typ").read_text() == theme
    assert res.spec_cache_hit and len(prompts) == 4
    assert prompts[0] == prompts[1] and "@@B2 paragraph" in prompts[2]
    assert "Right" in prompts[3] and "Wrong" not in prompts[3]
    assert res.page_telemetry[0].visual_verified
    assert not res.page_telemetry[0].compiled_via_fallback
    plan = json.loads((run / "plan-p0001.json").read_text())
    assert [b["text"] for b in plan["blocks"]] == ["First", "Right"]
    assert (run / "book_theme.typ").read_text() == theme
