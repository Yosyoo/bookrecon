"""Metamorphic checks for relative, editable region flow."""

from pathlib import Path

import pdfplumber
import pytest
import typst

from bookrecon.harness.page_metrology import (
    _build_page_reference_manifest,
    parse_manifest_paragraph_truth,
)
from bookrecon.ir.nodes import FlowGap, HeadingNode, PageIR, ParagraphNode
from bookrecon.solver.flow_spacing import Anchor, fit_gaps, measure_anchors
from bookrecon.typst_engine.ir_compiler import compile_page_ir


def _flow():
    return PageIR(
        root_nodes=[
            HeadingNode(id="a", text="Northern Lights"),
            ParagraphNode(id="b", text="First paragraph continues here", region_ref="R1"),
            ParagraphNode(id="c", text="Another paragraph ends below", region_ref="R2"),
        ]
    )


@pytest.mark.parametrize("scale", [0.7, 1.0, 1.9])
def test_isotonic_spacing_pools_conflicting_offsets_and_scales(scale):
    anchors = [
        Anchor(i, (f"T{i}",), y * scale, r * scale, 8 * scale, w)
        for i, (y, r, w) in enumerate([(45, 30, 1), (60, 55, 3), (125, 90, 1)])
    ]
    gaps = fit_gaps(_flow(), anchors)
    assert [g.space_pt for g in gaps] == pytest.approx([7.5 * scale, 27.5 * scale])
    assert [g.after_id for g in gaps] == [None, "b"]
    assert not fit_gaps(_flow(), anchors[::-1])
    assert not fit_gaps(_flow(), anchors[:1])


def test_ir_gaps_are_bound_to_neighbours_and_preserve_natural_reflow(tmp_path: Path):
    ir = _flow()
    gap = FlowGap(after_id="a", before_id="b", space_pt=24, source_ids=["T2"])
    with pytest.raises(ValueError):
        FlowGap(after_id="a", before_id="b", space_pt=-2, source_ids=["T2"])
    with pytest.raises(ValueError):
        compile_page_ir(ir.model_copy(update={"flow_gaps": [gap, gap]}))
    with pytest.raises(ValueError):
        compile_page_ir(
            ir.model_copy(update={"flow_gaps": [gap], "root_nodes": ir.root_nodes[::-1]})
        )
    code = "#let h2(align: left, indent: 0pt, body) = body\n#set page(width: 200pt, height: 300pt, margin: 15pt)\n"
    positions = []
    for i, gaps in enumerate([[], [gap]]):
        source = compile_page_ir(ir.model_copy(update={"flow_gaps": gaps}))
        assert "#place" not in source
        path = tmp_path / f"{i}.pdf"
        path.write_bytes(typst.compile((code + source).encode()))
        with pdfplumber.open(path) as pdf:
            assert len(pdf.pages) == 1
            words = pdf.pages[0].extract_words()
            positions.append({w["text"]: w["top"] for w in words})
    assert positions[0].keys() == positions[1].keys()
    assert positions[1]["Northern"] == positions[0]["Northern"]
    for w in ("First", "Another"):
        assert positions[1][w] - positions[0][w] >= 20


@pytest.mark.parametrize(
    "labels",
    [
        ["Northern Lights", "First paragraph", "continues here"],
        ["海岸远处灯光闪烁", "风吹过荒野和山谷", "细雨打湿路旁草木"],
    ],
)
def test_anchor_correspondence_invariant_to_language_and_abstains_on_duplicates(labels):
    ir = _flow()
    ir.root_nodes[0].text = labels[0]
    ir.root_nodes[1].text = "".join(labels[1:])
    frags = [
        {"text": s, "id": f"T{i}", "bbox_bp": [0, y, 140, y + 10], "confidence": 1}
        for i, (s, y) in enumerate(zip(labels, [30, 100, 115], strict=True))
    ]
    glyphs = [(s, y) for s, y in zip(labels, [20, 60, 75], strict=True)]
    anchors = measure_anchors(ir, frags, glyphs)
    assert [g.space_pt for g in fit_gaps(ir, anchors)] == [15, 30]
    assert not measure_anchors(ir, frags, glyphs * 2)
    assert not measure_anchors(ir, frags * 2, glyphs)


@pytest.mark.parametrize("prefix", ["普通", "例 7", "图 3", "①", "Proof ", "来源："])
def test_physical_wrap_does_not_depend_on_prefix(prefix, tmp_path):
    page = {
        "page_number": 1,
        "width_bp": 440,
        "height_bp": 650,
        "body_size_pt": 10,
        "lines": [
            {"text": text, "source_bbox_bp": [50, y, 390, y + 12], "baseline_y_bp": y + 10}
            for text, y in [("山麓的树木随风轻轻摇曳", 100), (prefix + "春日云朵飘过", 118)]
        ],
    }
    manifest, _, _ = _build_page_reference_manifest(page, None, tmp_path, 540, expected_body_x0=50)
    truth, _ = parse_manifest_paragraph_truth(manifest)
    assert len(truth) == 1


def test_heading_and_prose_share_a_frame_but_not_a_spacing_constraint():
    ir = _flow()
    ir.root_nodes[0].region_ref = "R1"
    texts = ["Northern Lights", "First paragraph", "continues here"]
    frags = [
        {"text": text, "id": f"T{i}", "bbox_bp": [0, y, 140, y + 10], "confidence": 1}
        for i, (text, y) in enumerate(zip(texts, [12, 75, 87], strict=True))
    ]
    anchors = measure_anchors(ir, frags, list(zip(texts, [17, 30, 42], strict=True)))
    gaps = fit_gaps(ir, anchors)
    assert len(gaps) == 1 and gaps[0].before_id == "b" and gaps[0].space_pt == 50


@pytest.mark.parametrize("budget", [10, 42, 97])
def test_capacity_does_not_scale_earlier_offsets(budget):
    anchors = [
        Anchor(i, (f"T{i}",), base + delta, base, 8, 1)
        for i, (base, delta) in enumerate([(15, 10), (42, 25), (70, 80)])
    ]
    gaps = fit_gaps(_flow(), anchors, budget)
    assert sum(g.space_pt for g in gaps) == min(80, budget)
    assert gaps[0].space_pt == 10
    if budget > 25:
        assert gaps[1].space_pt == 15


def test_unobserved_tier_keeps_its_own_theme_macro():
    from bookrecon.design.style_discovery import DiscoveredStyleSpec, StyleDictionary
    from bookrecon.harness.page_plan import PagePlan
    from bookrecon.ir import page_plan_to_ir

    style = StyleDictionary(
        styles=[DiscoveredStyleSpec(style_id="S02", semantic_role="heading_l2")]
    )
    ir = page_plan_to_ir(PagePlan.compose("@@heading\n#h1[Opening]", {}), style_dict=style)
    assert ir.root_nodes[0].level == 1 and ir.root_nodes[0].style_ref is None
    assert compile_page_ir(ir) == "#h1[Opening]"


@pytest.mark.parametrize(("width", "phrase"), [(210, "Clouds and water"), (166, "Cedar forest")])
def test_stream_preserves_paragraphs_at_different_widths(width, phrase, tmp_path):
    from bookrecon.harness.text_regions import TextRegion
    from bookrecon.solver.constraints import SolverParameterBounds
    from bookrecon.solver.flow_spacing import stream_trials

    ir = _flow()
    ir.root_nodes[1].text = " ".join([phrase] * 6)
    regs = {
        r: TextRegion(
            region_id=r,
            bbox_bp=(0, 20, width, 78),
            left_offset_bp=0,
            width_bp=width,
            line_count=5,
            full_line_count=4,
            char_pitch_pt=10,
        )
        for r in ("R1", "R2")
    }
    profile = next(stream_trials(ir, regs, SolverParameterBounds(), body_style_id="S01"))
    assert profile.node_ids == ["b", "c"] and profile.region_ids == ["R1", "R2"]
    ir.prose_streams = [profile]
    preamble = (
        f"#set page(width: {width}pt, height: 420pt, margin: 15pt)\n"
        "#let BODY_TRACKING = 0em\n#let h2(align: left, indent: 0pt, body) = body\n"
    )
    source = compile_page_ir(ir, regions=regs)
    assert source.index("Northern") < source.index("linebreaks") and "#place" not in source
    pdf = tmp_path / "flow.pdf"
    pdf.write_bytes(typst.compile((preamble + source).encode()))
    with pdfplumber.open(pdf) as doc:
        assert len(doc.pages) == 1
        words = [w["text"] for w in doc.pages[0].extract_words()]
        assert (
            words
            == (
                "Northern Lights " + ir.root_nodes[1].text + " Another paragraph ends below"
            ).split()
        )
    profile.node_ids.reverse()
    with pytest.raises(ValueError, match="invalid_prose_stream"):
        compile_page_ir(ir, regions=regs)
