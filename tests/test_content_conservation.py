"""Cross-script and geometry invariants for candidate selection and reflow."""

from types import SimpleNamespace

import numpy as np
import pytest
import typst
from PIL import Image

from bookrecon.content import decoder
from bookrecon.harness.figure_verify import verify_pdf_vector_figures
from bookrecon.harness.hierarchical_vlm import (
    RelationalPageTelemetry,
    _prefer_candidate_with_reason,
    _verify_page_structural,
)
from bookrecon.harness.page_plan import Figure, PagePlan, recover_plan_references
from bookrecon.ir import page_plan_to_ir
from bookrecon.ir.spatial import spatial_hints
from bookrecon.solver.typography_fit import TypesetCandidateEval, solve_page_typography_fit
from bookrecon.typst_engine.ir_compiler import compile_page_ir
from bookrecon.verification.feedback_router import inject_missing_figures_into_ir


def telemetry(**kw):
    return RelationalPageTelemetry(page_number=1, compiled=True, **kw)


@pytest.mark.parametrize("loss", [
    {"missing_figures": ["a"]}, {"unverified_figures": ["a"]}, {"missing_lines": ["alpha"]},
    {"missing_formulas": ["beta"]}, {"missing_tables": 1}, {"text_deficits": {"甲": 1}},
    {"text_deficits": {"x": 2}}, {"cjk_recall": 0.9999},
])
def test_spill_with_restored_content_wins_in_both_orders(loss):
    spill = telemetry(page_count=2, cjk_recall=1)
    short = telemetry(**{"cjk_recall": 1, **loss})
    assert _prefer_candidate_with_reason(spill, short) == (True, "content_restored")
    assert _prefer_candidate_with_reason(short, spill) == (False, "content_regressed")
    same = spill.model_copy(update={"page_count": 1})
    assert _prefer_candidate_with_reason(same, spill) == (True, "overflow_reduced")
    assert _prefer_candidate_with_reason(spill, same) == (False, "overflow_regressed")


@pytest.mark.parametrize("field", ["missing_figures", "missing_lines", "missing_formulas", "unverified_figures"])
def test_cannot_trade_one_omission_for_another(field):
    prev = telemetry(page_count=2, **{field: ["one", "one"]})
    for changed in (["one", "two"], ["two"]):
        assert _prefer_candidate_with_reason(telemetry(**{field: changed}), prev) == (False, "content_regressed")
    assert not _prefer_candidate_with_reason(telemetry(text_deficits={"z": 1}), prev)[0]


def test_solver_rejects_shorter_layout_with_lower_content_coverage():
    def evaluate(params):
        first = params.leading_scale == 1 and params.block_gap_scale == 1
        return TypesetCandidateEval(params=params, compiled=True, page_count=2 if first else 1,
                                    content_preserved=first, overflow_pt=70 if first else 0)
    result = solve_page_typography_fit(evaluate)
    assert any(not t.content_preserved for t in result.history)
    assert result.best.page_count == 2


def test_final_pdf_range_counts_exact_pixels_and_repeated_letters(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    for color in ("blue", "red"):
        Image.new("RGB", (32, 36), color).save(assets / f"{color}.png")
    text = 'ab\n#pagebreak()\nabbb\n#image("assets/blue.png", width: 30pt)'
    path = tmp_path / "case.typ"
    path.write_text(text)
    pdf = tmp_path / "case.pdf"
    pdf.write_bytes(typst.compile(str(path)))
    ref = "assets/blue.png"

    def check(pages):
        return _verify_page_structural(pdf, 1, "", ["abbb"], [], [ref], text, len(pages), 0, 0,
                                       output_page_indices=pages)
    first, other, both = check([0]), check([1]), check([0, 1])
    assert first.text_deficits == {"b": 2} and first.missing_figures == [ref]
    assert other.figure_verifications[0].output_page == 2 and not other.text_deficits
    assert both.figure_recall == 1 and not both.text_deficits
    double = verify_pdf_vector_figures(pdf, [ref, ref], text)
    assert double.figure_recall == 0.5
    different = "assets/red.png"
    assert verify_pdf_vector_figures(pdf, [different], different).unverified_figures == [different]


def test_recovery_is_editable_and_source_ordered():
    figs = {"F1": Figure(path="fig.pdf", box=(100, 80, 130, 100), caption="")}
    page = {"lines": [
        {"text": "first", "source_bbox_bp": (20, 60, 80, 70)},
        {"text": "middle", "source_bbox_bp": (20, 82, 80, 94)},
        {"text": "last", "source_bbox_bp": (20, 120, 80, 130)},
    ]}
    plan = PagePlan.compose("@@header\nstart\n@@paragraph\nfirst\n@@paragraph\nlast\n@@footer\nend", figs)
    original = page_plan_to_ir(plan, source_page=page)
    repaired, added = inject_missing_figures_into_ir(original, figs, page)
    assert added == ["F1"]
    rebound = plan.with_recovered_figures(repaired.root_nodes)
    assert [b.role for b in rebound.blocks] == ["header", "paragraph", "figure", "paragraph", "footer"]
    assert "@@B3 figure F1" in rebound.numbered()
    assert "text on left: middle" in spatial_hints(page, figs)
    edited = rebound.patch("@@B3 side-right F1\nmiddle")
    src = compile_page_ir(page_plan_to_ir(edited), figures=figs)
    assert src.count("fig.pdf") == 1 and src.index("first") < src.index("middle") < src.index("last")
    assert len(original.root_nodes) == 2 and len(plan.blocks) == 4


def test_reference_repair_keeps_displaced_text():
    figs = {"F1": Figure(path="fig.pdf", box=(110, 20, 200, 30), caption="")}
    plan, _ = recover_plan_references(PagePlan.compose("@@row F1 F1\nretained", figs))
    assert plan.compile().count("retained") == 1


@pytest.mark.parametrize("lengths", [(4, 10), (9, 5), (4, 7, 5)])
def test_merged_ocr_gutters_require_independent_unique_support(lengths):
    rows = []
    cells = [""] * len(lengths)
    for j in range(2):
        parts = [chr(0x4E00 + i + j * 3) * length for i, length in enumerate(lengths)]
        cells = [a + b for a, b in zip(cells, parts, strict=True)]
        rows.append({"text": "".join(parts), "source_bbox_bp": (5, 20*j, 5 + 10*sum(lengths)
                     + 16*(len(parts)-1), 20*j + 10),
                     "explicit_gaps": [(sum(lengths[:k]), 16) for k in range(1, len(parts))]})
    plan = PagePlan.compose("@@columns\n" + "\n||\n".join(cells), {})

    def build(lines):
        return page_plan_to_ir(plan, source_page={"lines": lines}, body_size_pt=10)

    grid = build(rows)
    assert grid.root_nodes[0].track_weights == [10*n for n in lengths]
    assert grid.root_nodes[0].evidence_refs == ["L1", "L2"]
    assert grid.root_nodes[0].column_gutter_pt == 16
    assert all(compile_page_ir(grid).count(t) == 1 for t in cells)
    assert "#grid(" not in compile_page_ir(build([rows[0], rows[0]]))
    assert "#grid(" not in compile_page_ir(build([rows[0], {**rows[1], "explicit_gaps": []}]))
    plan.blocks[0].text = "\n||\n".join([cells[0]] * len(cells))
    assert "#grid(" not in compile_page_ir(build(rows))


def test_ocr_raw_decoder_metadata_falls_back_to_measured_line_boxes(monkeypatch):
    result = SimpleNamespace(word_results=[(1.0, [1], None)], txts=["ab"], scores=[0.7],
                             boxes=[[(10, 10), (30, 10), (30, 20), (10, 20)]])
    monkeypatch.setattr(decoder, "_get_rapidocr_engine", lambda: lambda *a, **kw: result)
    line, = decoder._extract_ocr_boxes(np.zeros((40, 40), np.uint8))
    assert (line.text, line.x0, line.x1, line.mean_conf) == ("ab", 10, 30, 0.7)


@pytest.mark.parametrize(("n_left", "n_right", "gutter", "size"), [(5, 11, 20, 10), (12, 6, 24, 9), (7, 7, 16, 11)])
def test_native_typst_track_geometry(n_left, n_right, gutter, size):
    import io

    import pdfplumber

    left, right = "甲" * n_left, "乙" * n_right
    width = (n_left + n_right) * size + gutter
    lines = [{"text": left + right, "source_bbox_bp": (0, y, width, y + size),
              "explicit_gaps": [(n_left, gutter)]} for y in (0, size * 2)]
    plan = PagePlan.compose(f"@@columns\n{left * 2}\n||\n{right * 2}", {})
    ir = page_plan_to_ir(plan, source_page={"lines": lines}, body_size_pt=size)
    src = (f'#set page(width:{width}pt, height: auto, margin: 0pt)\n'
           f'#set text(font:"Source Han Serif",size:{size}pt,lang:"zh")\n'
           + compile_page_ir(ir))
    with pdfplumber.open(io.BytesIO(typst.compile(src.encode(), font_paths=["fonts"]))) as doc:
        page, = doc.pages
        assert "".join(c["text"] for c in page.chars) == left * 2 + right * 2
        lx = max(c["x1"] for c in page.chars if c["text"] == "甲")
        rx = min(c["x0"] for c in page.chars if c["text"] == "乙")
        assert lx == pytest.approx(n_left * size, abs=0.2)
        assert rx - lx == pytest.approx(gutter, abs=0.2)


@pytest.mark.parametrize("side", ["left", "right"])
def test_parallel_candidate_requires_a_unique_adjacent_peer(side):
    from bookrecon.ir.spatial import parallel_recovery_candidate

    x = 10 if side == "left" else 140
    figs = {"F1": Figure(path="asset.pdf", box=(x, 10, x+30, 36), caption="")}
    line = {"text": "section", "source_bbox_bp": (50, 12, 120, 32)}
    page = {"lines": [line]}
    plan = PagePlan.compose("@@figure F1\n@@heading\n#h2(align: left)[section]\n@@paragraph\nbody", figs)
    trial = parallel_recovery_candidate(plan, page, {"F1"})
    assert trial.blocks[0].role == f"side-{side}"
    body = compile_page_ir(page_plan_to_ir(trial), figures=figs)
    assert body.count("section") == body.count("asset.pdf") == body.count("body") == 1
    assert plan.blocks[0].role == "figure"
    assert parallel_recovery_candidate(plan, page, set()) is None
    assert parallel_recovery_candidate(plan, {"lines": [line, line]}, {"F1"}) is None
    plan.blocks[1].refs = ["R1"]
    assert parallel_recovery_candidate(plan, page, {"F1"}) is None


def test_fresh_composition_for_missing_majority_requires_both_signals():
    from bookrecon.harness.hierarchical_vlm import _needs_fresh_composition

    refs = ["alpha", "beta", "gamma"]
    tel = telemetry(cjk_recall=0.25, missing_lines=refs[:2])
    assert _needs_fresh_composition(tel, refs)
    assert not _needs_fresh_composition(tel.model_copy(update={"cjk_recall": 0.8}), refs)
    assert not _needs_fresh_composition(tel.model_copy(update={"missing_lines": []}), refs)
    assert not _needs_fresh_composition(telemetry(is_blank_page=True), [])
    assert _needs_fresh_composition(telemetry(compiled_via_fallback=True), [])


def test_mixed_namespaces_cannot_consume_missing_assets():
    figs = {k: Figure(path=f"{k}.pdf", box=(0, 0, 20, 20), caption="") for k in ("F1", "F2", "F3")}
    plan = PagePlan.compose("@@side-left R7 F2\nbody\n@@figure F1", figs)
    fixed, notes = recover_plan_references(plan)
    assert notes and fixed.blocks[0].refs == ["F2"] and fixed.blocks[1].refs == ["F1"]
    assert "F3.pdf" not in fixed.compile()
    recovered, ids = inject_missing_figures_into_ir(page_plan_to_ir(fixed), figs)
    assert ids == ["F3"]
    assert fixed.with_recovered_figures(recovered.root_nodes).compile().count("F3.pdf") == 1


def test_unknown_assets_never_steal_valid_later_refs():
    figs = {k: Figure(path=f"{k}.pdf", box=(0, 0, 20, 20), caption="") for k in ("F1", "F2")}
    plan = PagePlan.compose("@@side-right F9\nbody\n@@figure F1", figs)
    fixed, _ = recover_plan_references(plan)
    assert fixed.blocks[0].refs == ["F2"] and fixed.blocks[1].refs == ["F1"]


def test_outer_region_and_inner_tracks_use_the_same_evidence():
    from bookrecon.harness.text_regions import TextRegion

    reg = TextRegion(region_id="R8", bbox_bp=(20, 30, 160, 70), width_bp=140, left_offset_bp=20,
                     line_count=2, evidence_line_ids=["L1", "L2"], differs_from_body=True)
    lines = [{"text": "甲乙丙丁壬癸子丑寅卯辰巳", "source_bbox_bp": (20, y, 160, y+10),
              "explicit_gaps": [(4, 20)]} for y in (30, 50)]
    plan = PagePlan.compose("@@columns R8\n甲乙丙丁\n||\n壬癸子丑寅卯辰巳", {}, {"R8": reg})
    ir = page_plan_to_ir(plan, source_page={"lines": lines})
    compiled = compile_page_ir(ir, regions=plan.regions)
    assert ir.root_nodes[0].evidence_refs == ["R8", "L1", "L2"]
    assert compiled.count("#text-region(") == 1 and "40fr, 80fr" in compiled
    plan.regions["R8"].evidence_line_ids = ["L2", "L3"]
    other = page_plan_to_ir(plan, source_page={"lines": lines})
    assert "#two-col" in compile_page_ir(other, regions=plan.regions)
