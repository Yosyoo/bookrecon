from pathlib import Path

import pytest
import typst

from bookrecon.harness.hierarchical_vlm import (
    RelationalPageTelemetry,
    _format_typst_compile_error,
    _prefer_candidate,
)
from bookrecon.harness.page_plan import Figure, PagePlan, fix_spacing_call, typst_error
from bookrecon.harness.theme_cache import (
    publish_theme,
    require_manifest,
    theme_directory,
    valid_theme,
)
from bookrecon.quality import assess_report
from bookrecon.util import file_hash


def test_binding_preserves_identity_and_source_geometry():
    catalog = {
        "F1": Figure(path="assets/b.pdf", box=(90, 10, 117, 68), caption="right"),
        "F2": Figure(path="assets/a.pdf", box=(12, 21, 63.5, 65), caption="left"),
    }
    p = PagePlan.compose("@@row F1 F2\n@@paragraph\nAlpha\n@@equation\nx^2", catalog)
    code = p.compile()
    assert code.index("a.pdf") < code.index("[left]") < code.index("b.pdf") < code.index("[right]")
    assert "width: 51.50pt" in code and "width: 27.00pt" in code
    assert p.evidence()["formulas"][0]["id"] == "B3.M1"
    revised = p.patch("@@B2 paragraph\nBeta")
    assert revised.compile() == code.replace("Alpha", "Beta")
    assert "Alpha" in p.compile()
    assert PagePlan.compose("@@side-right F2\nAside", catalog).compile().endswith(")[Aside]")
    for bad in ["@@figure F3", "@@row F1 F1", "@@figure F1\nextra", '@@paragraph\n#image("bad")']:
        with pytest.raises(ValueError):
            PagePlan.compose(bad, catalog).compile()
    with pytest.raises(ValueError):
        p.patch("@@B9 rich\noops")


def test_error_context_and_safe_spacing():
    body = "#h(1.5em)(a) `#h(1em)(b)`"
    repaired = fix_spacing_call(body)
    assert repaired == "#h(1.5em);(a) `#h(1em)(b)`"
    assert typst.compile(repaired.encode(), format="pdf").startswith(b"%PDF")
    with pytest.raises(typst.TypstError) as exc:
        typst.compile(
            ('#set text(font: "Missing Family For Test")\n' + body).encode(), format="pdf"
        )
    message = typst_error(exc.value)
    assert "line 1," in _format_typst_compile_error(message, body, 1)


def test_transcription_never_wins_against_semantic_plan():
    fallback = RelationalPageTelemetry(
        page_number=1,
        compiled=True,
        compiled_via_fallback=True,
        cjk_recall=1,
        bigram_recall=1,
        formula_recall=0,
        figure_recall=0,
    )
    recovered = fallback.model_copy(
        update={
            "compiled_via_fallback": False,
            "cjk_recall": 0.993,
            "formula_recall": 0.8,
            "figure_recall": 1,
        }
    )
    assert _prefer_candidate(recovered, fallback)
    assert not _prefer_candidate(fallback, recovered)
    assert not _prefer_candidate(
        recovered.model_copy(update={"missing_figures": ["lost"]}), recovered
    )
    assert _prefer_candidate(
        recovered, recovered.model_copy(update={"cjk_recall": 1, "formula_recall": 0.4})
    )


def test_quality_requires_evidence():
    tel = RelationalPageTelemetry(
        page_number=3, compiled=True, cjk_recall=1, bigram_recall=1, visual_verified=True
    )

    def state(**kwargs):
        return assess_report(
            {"page_telemetry": [tel.model_copy(update=kwargs).model_dump()], "pages": 1}
        )["state"]

    assert state() == "done"
    assert state(visual_verified=False) == "review"
    assert state(formula_recall=0.7) == "review"
    for change in (
        {"compiled_via_fallback": True},
        {"formula_recall": 0},
        {"missing_tables": 1},
        {"figure_recall": 0},
        {"page_count": 2},
    ):
        assert state(**change) == "diagnostic"


def test_cache_is_bound_to_input_and_validates_bytes(tmp_path: Path):
    folder = theme_directory(tmp_path, "a", "model", True)
    assert folder != theme_directory(tmp_path, "b", "model", True)
    assert folder != theme_directory(tmp_path, "a", "model", False)
    for name in ("book_theme.typ", "hierarchy_spec.json", "font_palette.json"):
        (tmp_path / name).write_text("content")
    publish_theme(tmp_path, folder, "a")
    assert valid_theme(folder, "a") and not valid_theme(folder, "b")
    digest = file_hash(folder / "manifest.json")
    require_manifest(folder, "a", digest)
    for malformed in [None, tmp_path / "missing", theme_directory(tmp_path, "a", "other", True)]:
        with pytest.raises(ValueError, match="Frozen theme"):
            require_manifest(malformed, "a", digest)
    with pytest.raises(ValueError, match="Frozen theme"):
        require_manifest(folder, "a", "old")
    (folder / "book_theme.typ").write_text("modified")
    with pytest.raises(ValueError, match="Frozen theme"):
        require_manifest(folder, "a", digest)
    assert not valid_theme(folder, "a")


def test_scoped_equation_and_parallel_roles():
    plan = PagePlan.compose(
        "@@columns\n#mi(`a`)\n||\n#mi(`b`)\n@@equation\nx\n@@exercise\nItem", {}
    )
    assert plan.compile().startswith("#two-col[")
    assert "#exercise-block[Item]" in plan.compile()
    patched = plan.patch("@@B1.M2 latex\nb^2")
    assert patched.compile() == plan.compile().replace("`b`", "`b^2`")
    assert "#mitex(`t`)" in patched.patch("@@B2.M1 latex\nt").compile()
    with pytest.raises(ValueError):
        plan.patch("@@B1.M3 latex\ny")
    with pytest.raises(ValueError):
        PagePlan.compose("@@columns\nSingle", {}).compile()


def _write_rect_svg(path: Path, width: float, height: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}">'
        f'<rect x="0" y="0" width="{width:.0f}" height="{height:.0f}" fill="#333333"/>'
        f"</svg>",
        encoding="utf-8",
    )


def _compile_figure_row_doc(tmp_path: Path, body: str, *, page_w: float = 444.0) -> tuple[Path, int]:
    from bookrecon.harness.hierarchical_vlm import BookHierarchySpec, compile_book_theme_typst
    from bookrecon.program import BookProgram, BookSpecV2, GridSpec, LeadingRule, SizeCode, StyleV2
    from bookrecon.spec.template import BookTemplate
    from bookrecon.typst_engine.compiler import compile_book_typst
    from bookrecon.typst_engine.palette import build_typst_palette

    sz = SizeCode(system="hao", name="五号", size_pt=10.5)
    lr = LeadingRule(name="1.5x", leading_pt=16.0)
    prog = BookProgram(
        source_sha256="0" * 64,
        spec=BookSpecV2(
            scale_pt_per_px=72.0 / 300.0,
            estimated_dpi=300.0,
            grid=GridSpec(n_chars=36, m_lines=34, leading_rule=lr),
            styles={"body": StyleV2(role="body", size=sz, leading_rule=lr)},
        ),
        content={"pages": [{"page_number": 1, "lines": []}]},
    )
    tmpl = BookTemplate(
        trim_width_bp=page_w,
        trim_height_bp=420.0,
        margin_inner_bp=42.0,
        margin_outer_bp=42.0,
        margin_top_bp=42.0,
        margin_bottom_bp=42.0,
        body_font_path="",
        latin_font_path="",
        math_font_path="",
        body_size_pt=10.5,
        body_leading_pt=16.0,
        heading_size_pt=14.0,
    )
    palette = build_typst_palette(tmpl)
    theme = compile_book_theme_typst(BookHierarchySpec(), palette, tmpl, prog, use_mitex=False)
    doc = (
        theme
        + f"\n#set page(width: {page_w:.2f}pt, height: 420.00pt, margin: 42.00pt)\n"
        + body
        + "\n"
    )
    res = compile_book_typst(doc, palette, tmp_path, ppi=72.0)
    assert res.page_count == 1
    assert res.total_image_xobjects == 0
    return Path(res.pdf_path), res.page_count


def test_figure_row_exact_spacing_two_three_out_of_order_overlap_and_legacy(tmp_path: Path):
    import pdfplumber

    # 1. Two figures referenced out of order: F1 is on the right, F2 is on the left
    w_dir = tmp_path / "two_fig"
    _write_rect_svg(w_dir / "assets/left.svg", 60, 40)
    _write_rect_svg(w_dir / "assets/right.svg", 80, 65)
    cat2 = {
        "F1": Figure(path="assets/right.svg", box=(100.0, 20.0, 180.0, 85.0), caption="FigRight"),
        "F2": Figure(path="assets/left.svg", box=(20.0, 30.0, 80.0, 70.0), caption="FigLeft"),
    }
    code2 = PagePlan.compose("@@row F1 F2", cat2).compile()
    assert "widths: (60.00pt, 80.00pt,)" in code2
    assert "gaps: (20.00pt,)" in code2
    assert code2.index("left.svg") < code2.index("right.svg")
    pdf2, _ = _compile_figure_row_doc(w_dir, code2)
    with pdfplumber.open(pdf2) as pdf:
        words2 = {w["text"]: w for w in pdf.pages[0].extract_words()}
    assert "FigLeft" in words2 and "FigRight" in words2
    c_left = 0.5 * (words2["FigLeft"]["x0"] + words2["FigLeft"]["x1"])
    c_right = 0.5 * (words2["FigRight"]["x0"] + words2["FigRight"]["x1"])
    # Center-to-center distance = 60/2 + 20 + 80/2 = 90pt (equal-width 1fr would be ~186pt!)
    assert abs((c_right - c_left) - 90.0) < 2.0
    assert abs(words2["FigLeft"]["bottom"] - words2["FigRight"]["bottom"]) < 1.5

    # 2. Three figures with asymmetric widths & gaps, out-of-order refs
    w_dir3 = tmp_path / "three_fig"
    _write_rect_svg(w_dir3 / "assets/a.svg", 50, 35)
    _write_rect_svg(w_dir3 / "assets/b.svg", 70, 60)
    _write_rect_svg(w_dir3 / "assets/c.svg", 60, 45)
    cat3 = {
        "F1": Figure(path="assets/c.svg", box=(200.0, 20.0, 260.0, 65.0), caption="CapC"),
        "F2": Figure(path="assets/a.svg", box=(20.0, 25.0, 70.0, 60.0), caption="CapA"),
        "F3": Figure(path="assets/b.svg", box=(86.0, 10.0, 156.0, 70.0), caption="CapB"),
    }
    code3 = PagePlan.compose("@@row F1 F2 F3", cat3).compile()
    assert "widths: (50.00pt, 70.00pt, 60.00pt,)" in code3
    assert "gaps: (16.00pt, 44.00pt,)" in code3
    pdf3, _ = _compile_figure_row_doc(w_dir3, code3)
    with pdfplumber.open(pdf3) as pdf:
        words3 = {w["text"]: w for w in pdf.pages[0].extract_words()}
    assert {"CapA", "CapB", "CapC"}.issubset(words3)
    ca = 0.5 * (words3["CapA"]["x0"] + words3["CapA"]["x1"])
    cb = 0.5 * (words3["CapB"]["x0"] + words3["CapB"]["x1"])
    cc = 0.5 * (words3["CapC"]["x0"] + words3["CapC"]["x1"])
    assert abs((cb - ca) - (25.0 + 16.0 + 35.0)) < 2.0
    assert abs((cc - cb) - (35.0 + 44.0 + 30.0)) < 2.0
    assert abs(words3["CapA"]["bottom"] - words3["CapB"]["bottom"]) < 1.5
    assert abs(words3["CapB"]["bottom"] - words3["CapC"]["bottom"]) < 1.5

    # 3. Overlapping x or disjoint y falls back to legacy equal-width call (no widths/gaps)
    cat_overlap_x = {
        "F1": Figure(path="assets/left.svg", box=(20.0, 20.0, 90.0, 70.0), caption="Cap1"),
        "F2": Figure(path="assets/right.svg", box=(80.0, 25.0, 150.0, 75.0), caption="Cap2"),
    }
    code_ox = PagePlan.compose("@@row F1 F2", cat_overlap_x).compile()
    assert "widths:" not in code_ox and "gaps:" not in code_ox
    pdf_ox, _ = _compile_figure_row_doc(w_dir, code_ox)
    with pdfplumber.open(pdf_ox) as pdf:
        txt_ox = pdf.pages[0].extract_text() or ""
    assert "Cap1" in txt_ox and "Cap2" in txt_ox

    cat_disjoint_y = {
        "F1": Figure(path="assets/left.svg", box=(20.0, 10.0, 80.0, 50.0), caption="TopFig"),
        "F2": Figure(path="assets/right.svg", box=(100.0, 60.0, 180.0, 100.0), caption="BotFig"),
    }
    code_dy = PagePlan.compose("@@row F1 F2", cat_disjoint_y).compile()
    assert "widths:" not in code_dy and "gaps:" not in code_dy

    # 4. Total width exceeding content width falls back cleanly via Typst layout(size => ...)
    w_dir_ov = tmp_path / "overflow_fallback"
    _write_rect_svg(w_dir_ov / "assets/left.svg", 60, 40)
    _write_rect_svg(w_dir_ov / "assets/right.svg", 80, 65)
    pdf_ov, _ = _compile_figure_row_doc(w_dir_ov, code2, page_w=220.0)  # content width = 136pt < 160pt
    with pdfplumber.open(pdf_ov) as pdf:
        txt_ov = pdf.pages[0].extract_text() or ""
    assert "FigLeft" in txt_ov and "FigRight" in txt_ov

    # 5. Legacy call without widths/gaps remains compatible and preserves captions
    legacy_code = '#figure-row(items: ((fig: "assets/left.svg", width: 60.00pt, caption: [LegA]), (fig: "assets/right.svg", width: 80.00pt, caption: [LegB]),))'
    pdf_leg, _ = _compile_figure_row_doc(w_dir, legacy_code)
    with pdfplumber.open(pdf_leg) as pdf:
        txt_leg = pdf.pages[0].extract_text() or ""
    assert "LegA" in txt_leg and "LegB" in txt_leg
