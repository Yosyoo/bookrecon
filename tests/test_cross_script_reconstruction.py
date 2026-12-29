"""Synthetic OCR, semantic plan, retry and real Typst checks."""

from types import SimpleNamespace

import numpy as np
import pytest
import typst

from bookrecon.content import decoder
from bookrecon.formula_markup import raw_latex
from bookrecon.harness.hierarchical_vlm import (
    _needs_fresh_composition,
    _verify_page_structural,
    enforce_page_hierarchy_constraints,
)
from bookrecon.harness.omissions import omission_crops
from bookrecon.harness.page_metrology import _build_page_reference_manifest
from bookrecon.harness.page_plan import Figure, PagePlan
from bookrecon.harness.prompts import notation_hints, omission_evidence_prompt
from bookrecon.ir import page_plan_to_ir
from bookrecon.typst_engine.compiler import mitex_available
from bookrecon.typst_engine.ir_compiler import compile_page_ir
from bookrecon.typst_engine.palette import BookTypstPalette


@pytest.mark.parametrize(("text", "expected"), [
    ("sea air", "sea air"), (" sea   air ", "sea air"), ("see air", "seaair"),
    ("seaair", "seaair"), ("", "seaair"),
])
def test_transfer_only_explicit_aligned_spaces(monkeypatch, text, expected):
    def token(word, x):
        return word, 1.0, [[x, 4], [x+15, 4], [x+15, 14], [x, 14]]

    res = SimpleNamespace(txts=[text], word_results=[[token("sea", 0), token("air", 14)]])
    monkeypatch.setattr(decoder, "_get_rapidocr_engine", lambda: lambda *a, **k: res)
    line, = decoder._extract_ocr_boxes(np.zeros((20, 30), np.uint8))
    assert line.text == expected
    assert all(w.x1 >= w.x0 for w in line.words)
    assert [w.x0 for w in line.words if w.char.isalpha()] == [0, 5, 10, 14, 19, 24]
    assert decoder._decode_line_slots(line.words, np.zeros((20, 30)), None, 10)[0] == expected


def test_no_new_cjk_grid_cells_or_structural_gaps():
    slots = [decoder.WordSlot(c, 1, i*10, 0, i*10+10, 10) for i, c in enumerate("甲乙")]
    assert decoder._restore_word_spaces(slots, "甲 乙") == slots


@pytest.mark.parametrize("mitex", [False, True])
def test_math_dialect_roundtrip_and_real_render(mitex, tmp_path):
    if mitex and not mitex_available():
        pytest.skip("MiTeX unavailable")
    plan = PagePlan.compose(
        "@@paragraph\nStart #mi(`overline(theta) in bold(upright(F))`).\n"
        "@@equation\nU^perp subset.eq V\n@@paragraph\nEnd", {}
    )
    assert [f["latex"] for f in plan.evidence()["formulas"]] == [
        r"\overline{\theta} \in \mathbf{F}", r"U^{\perp} \subseteq V",
    ]
    revised = plan.patch("@@B1.M1 latex\nalpha in bold(upright(K))")
    assert revised.evidence()["formulas"][0]["latex"] == r"\alpha \in \mathbf{K}"
    body = compile_page_ir(page_plan_to_ir(plan), use_mitex=mitex)
    body, _, err = enforce_page_hierarchy_constraints(body, period_char=None)
    assert not err and "。" not in body
    assert ("#mi(" in body) == mitex and ("#mitex(" in body) == mitex
    prefix = '#import "@preview/mitex:0.2.6": mi, mitex\n' if mitex else ""
    path = tmp_path / "out.pdf"
    path.write_bytes(typst.compile((prefix + body).encode()))
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        page, = pdf.pages
        text = "".join(c["text"] for c in page.chars)
        assert "Start" in text and "End" in text
        assert all(t not in text for t in ["perp", "bold", "theta", "subset", "overline"])
        assert not page.images


def test_literal_formula_and_fallback_tag():
    for raw in [r"\text{pi in bold(upright(B))}", "spin", "mu", "pi", "x<-2", "a+b"]:
        assert raw_latex(raw) == raw
    code = "#mi(`overline(theta)`)"
    plan = PagePlan.compose("@@code\n" + code + "\n@@equation\nx^2\\tag{17}", {})
    assert not plan.blocks[0].formulas()
    src = compile_page_ir(page_plan_to_ir(plan), use_mitex=False)
    assert code in src and "#eq-tag(tag: [17])" in src
    hint, period = notation_hints("bold_upright", None, True)
    assert r"\mathbf" in hint and "upright(" not in hint and not period
    assert "。" in notation_hints("bold_upright", "。", False)[1]


@pytest.mark.parametrize("marker", ["figure F1", "row F1 F2"])
def test_displaced_text_kept_once_and_editable(marker):
    figs = {f"F{i}": Figure(path=f"{i}.pdf", box=(30*i, 0, 30*i+15, 20), caption="") for i in (1, 2)}
    plan = PagePlan.compose(f"@@{marker}\nkept\n@@paragraph\ntail", figs)
    with pytest.raises(ValueError, match="Unexpected figure text"):
        page_plan_to_ir(plan)
    fixed = plan.separate_figure_text()
    assert fixed.separate_figure_text() is fixed
    src = compile_page_ir(page_plan_to_ir(fixed), figures=figs)
    assert src.count("kept") == src.count("1.pdf") == src.count("tail") == 1
    assert src.index("1.pdf") < src.index("kept") < src.index("tail")
    assert fixed.patch("@@B2 paragraph\ncorrected").blocks[1].text == "corrected"


def test_omissions_use_source_indices_after_sort_filter_and_header(tmp_path):
    def line(text, y, **kwargs):
        return dict(text=text, source_bbox_bp=(10, y, 150, y+10), baseline_y_bp=y+9, **kwargs)
    page = {"height_bp": 300, "width_bp": 170, "lines": [
        line("quiet deep waters", 190), line("wrong", 135, is_watermark_artifact=True),
        line("shown here", 40), line("quiet deep waters", 80),
        line("rain over mountain", 96), line("snow below valley", 204),
    ]}
    mapping = {}
    _, _, refs = _build_page_reference_manifest(
        page, BookTypstPalette(), tmp_path, 220, clean_header_title="shown", ref_to_source=mapping,
    )
    assert mapping == {1: 2, 2: 3, 3: 4, 4: 0, 5: 5}
    pdf = tmp_path / "out.pdf"
    pdf.write_bytes(typst.compile(b"shown here"))
    tel = _verify_page_structural(pdf, 1, "", refs, [], [], "shown here", 1, 0, 0)
    assert tel.missing_ref_indices == [2, 3, 4, 5]
    assert _needs_fresh_composition(tel, refs)
    scan = np.arange(600*340).reshape(600, 340)
    crops, bands = omission_crops(scan, page, mapping, tel.missing_ref_indices)
    assert [b["line_ids"] for b in bands] == [["L4", "L5"], ["L1", "L6"]]
    assert np.array_equal(crops[0], scan[140:232])
    assert "70" in omission_evidence_prompt(bands)
    assert omission_crops(scan, page, mapping, [0]) == ([], [])
    assert omission_crops(scan, {}, mapping, [1]) == ([], [])


def test_math_italic_syntax_leak_blocks_acceptance():
    from bookrecon.harness.hierarchical_vlm import (
        RelationalPageTelemetry,
        _classify_page_status,
        _math_markup_leaks,
        _prefer_candidate_with_reason,
    )

    assert _math_markup_leaks("𝑥𝑠𝑢𝑏𝑠𝑒𝑡.𝑒𝑞𝑦 𝑜𝑣𝑒𝑟𝑙𝑖𝑛𝑒(𝑎)") == 2
    assert _math_markup_leaks("𝛼 ∈ ℝ") == 0
    assert _math_markup_leaks("𝑎𝑑𝑜𝑡.𝑐𝑏 + 𝑑𝑜𝑡𝑠.𝑐 + 𝑑𝑜𝑡𝑠.𝑣") == 3
    assert _math_markup_leaks("dot.c dots.com 𝑎·𝑏 ⋯") == 0
    ok = RelationalPageTelemetry(page_number=1, compiled=True, visual_verified=True,
                                 cjk_recall=1, bigram_recall=1)
    bad = ok.model_copy(update={"bare_math_leaks": 2})
    assert _classify_page_status(bad) == "review_required"
    assert not _prefer_candidate_with_reason(bad, ok)[0]
    assert _prefer_candidate_with_reason(ok, bad)[0]


def test_legacy_glued_reference_and_source_currency_do_not_trigger_retry(tmp_path):
    pdf = tmp_path / "price.pdf"
    pdf.write_bytes(typst.compile(rb"Sea air, cool wind. Price \$30"))
    refs = ["Seaair,coolwind.Price", "$30"]
    tel = _verify_page_structural(pdf, 1, "", refs, [], [], "", 1, 0, 0)
    assert tel.literal_dollar_leaks == 0
    assert not tel.missing_lines
    assert tel.cjk_recall < 1  # keep the independent token metric
    extra = _verify_page_structural(pdf, 1, "", ["Sea air"], [], [], "", 1, 0, 0)
    assert extra.literal_dollar_leaks == 1


@pytest.mark.parametrize("mitex", [True, False])
@pytest.mark.parametrize("tag", ["(A.4)", "IV-2"])
def test_display_tag_and_command_spans_round_trip(tag, mitex, tmp_path):
    raw = ("@@paragraph\n" + r"Cost \$5. $\sqrt{a+b}$ and $a+b$." +
           "\n@@equation\n" + f"#eq-tag(tag: [{tag}])[#mitex(`y=z`)]")
    plan = PagePlan.compose(raw, {})
    assert plan.blocks[0].formulas() == [(False, r"\sqrt{a+b}")]
    assert plan.blocks[1].formulas() == [(True, "y=z" + r"\tag{" + tag + "}")]
    assert plan.patch(plan.numbered()) == plan
    src = compile_page_ir(page_plan_to_ir(plan), use_mitex=mitex)
    assert src.count("#eq-tag(") == 1 and r"\tag" not in src and r"\$5" in src
    prefix = '#import "@preview/mitex:0.2.6": mi, mitex\n' if mitex else ""
    path = tmp_path / "tag.pdf"
    path.write_bytes(typst.compile((prefix + "#let eq-tag(tag: none, body) = [#body #tag]\n" + src).encode()))
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        text = "".join(c["text"] for c in pdf.pages[0].chars)
        assert text.count(tag) == 1 and "qrt" not in text


def test_formula_conversion_leaves_code_and_rejects_ambiguous_tags():
    raw = r"Literal `$\alpha$` and $a/b$"
    assert PagePlan.compose("@@paragraph\n" + raw, {}).blocks[0].text == raw
    with pytest.raises(ValueError):
        PagePlan.compose("@@equation\n" + r"#eq-tag(tag: [1])[#mitex(`z\tag{2}`)]", {})


def test_tex_delimiters_preserve_commands_and_slot_edits():
    raw = r"@@paragraph" + "\n" + r"Test \(\widetilde{U}\), \(y\) and \[\mathbb{Q}\]."
    plan = PagePlan.compose(raw, {})
    assert plan.blocks[0].formulas() == [(False, r"\widetilde{U}"), (False, "y"), (True, r"\mathbb{Q}")]
    assert plan.patch("@@B1.M2 latex\nz").compile() == plan.compile().replace("`y`", "`z`")
    assert r"#mi(`\widetilde{U}`)" in plan.compile()
