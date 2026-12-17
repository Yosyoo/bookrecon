"""Synthetic cross-role, physical measurement and final-output regressions."""

import io

import numpy as np
import pdfplumber
import pytest
import typst

from bookrecon.design.code_size import calibrate_code_size, mono_advance_em
from bookrecon.design.style_discovery import (
    DiscoveredStyleSpec,
    StyleDictionary,
    audit_page_style_runs,
    audit_style_dictionary_in_pdf,
    extract_physical_line_style_features,
)
from bookrecon.glyphs.font_catalog import MultiScriptFontCatalog
from bookrecon.harness.page_plan import Block, PagePlan
from bookrecon.ir import CodeBlockNode, ParagraphNode, page_plan_to_ir
from bookrecon.quality import assess_report
from bookrecon.typst_engine.ir_compiler import compile_page_ir
from bookrecon.verification.page_dimensions import (
    build_page_verification_dimensions,
    lost_dominant_dark_region,
)


def test_style_identity_survives_filter_and_reorder():
    page = {
        "page_number": 7,
        "lines": [
            {"text": "删除", "is_formula": True, "source_bbox_bp": [0, 0, 25, 10]},
            {"text": "乙行", "source_bbox_bp": [0, 50, 25, 60]},
            {"text": "甲行", "id": "orig", "source_bbox_bp": [0, 30, 25, 40]},
        ],
    }
    feats, _ = extract_physical_line_style_features([page], {})
    assert [f.line_id for f in feats] == ["orig", "L2"]


def test_nested_note_cannot_restyle_body_or_collapse_secondary_prose():
    page = {
        "lines": [
            {"text": "春风拂树", "layout_label": "text"},
            {"text": "绿叶随风", "layout_label": "text"},
            {"text": "附注甲乙丙丁戊己庚辛", "layout_label": "footnote"},
            {"text": "资料一二三四五六七八", "layout_label": "footnote"},
        ]
    }
    sd = StyleDictionary(
        styles=[
            DiscoveredStyleSpec(style_id="S01", semantic_role="body"),
            DiscoveredStyleSpec(style_id="S02", semantic_role="quote"),
            DiscoveredStyleSpec(style_id="S03", semantic_role="body"),
        ],
        line_to_style={"p7:L1": "S03", "p7:L2": "S03", "p7:L3": "S02", "p7:L4": "S02"},
    )
    text = "#noindent[春风拂树#fn[附注[甲乙丙丁]戊己庚辛]绿叶随风#fn[资料一二三四五六七八]]"
    ir = page_plan_to_ir(
        PagePlan(blocks=[Block(role="paragraph", text=text)], figures={}),
        page_number=7,
        source_page=page,
        style_dict=sd,
    )
    node = ir.root_nodes[0]
    assert node.style_ref == "S03"
    assert node.evidence_refs == ["L1", "L2"]
    assert '#apply-style("S03")' in compile_page_ir(ir)
    assert node.text == text


@pytest.mark.parametrize("size", [8.0, 14.0])
def test_measured_code_size_can_be_smaller_or_larger_than_prose(size):
    family = "DejaVu Sans Mono"
    advance = mono_advance_em(family, ())
    assert advance is not None
    lines = ["x = a + delta;", "y = b + epsilon;", "z = c + gamma;"]
    scan = {
        "lines": [
            {
                "text": line.replace(" ", ""),
                "source_bbox_bp": [0, 0, len(line) * size * advance, size],
            }
            for line in lines
        ]
    }
    node = CodeBlockNode(code="\n".join("    " + line for line in lines))
    calibrate_code_size(node, scan, family, ())
    assert node.font_size_pt == size
    assert node.evidence_refs == ["L1", "L2", "L3"]
    assert mono_advance_em("Libertinus Serif", ()) is None
    assert mono_advance_em("NoSuchFamily", ()) is None
    duplicate = CodeBlockNode(code=lines[0] + "\n" + lines[0])
    calibrate_code_size(duplicate, scan, family, ())
    assert duplicate.font_size_pt is None


def test_pdf_inventory_and_target_run_require_same_glyph_face_and_size(tmp_path):
    sd = StyleDictionary(
        styles=[
            DiscoveredStyleSpec(
                style_id="S01",
                semantic_role="body",
                cjk_family="Libertinus Serif",
                latin_family="Libertinus Serif",
                font_size_pt=10,
            )
        ]
    )
    cat = MultiScriptFontCatalog()
    pdf = tmp_path / "audit.pdf"
    src = b'#text(font:"Libertinus Serif",size:8pt)[Alpha] #text(font:"DejaVu Sans Mono",size:10pt)[Beta]'
    pdf.write_bytes(typst.compile(src))
    assert not audit_style_dictionary_in_pdf(sd, pdf, catalog=cat).styles[0].effective_in_pdf
    data = typst.compile(src + b' #text(font:"Libertinus Serif",size:10pt)[Gamma]')
    with pdfplumber.open(io.BytesIO(data)) as doc:
        nodes = [
            ParagraphNode(text=t, style_ref="S01") for t in ("Alpha", "Beta", "Gamma", "Absent")
        ]
        audits = audit_page_style_runs(sd, nodes, doc.pages[0].chars, cat)
        assert [a["status"] for a in audits] == ["fail", "fail", "pass", "unknown"]
        dims = build_page_verification_dimensions(
            {"compiled": True}, style_run_audits=audits, effective_style_ids={"S01"}
        )
        assert dims.typography.status == "fail"


def test_zero_is_not_missing_and_unexplained_dark_field_requires_review():
    tel = {"page_number": 7, "compiled": True, "visual_verified": True}
    dims = build_page_verification_dimensions(
        {**tel, "figure_recall": 0, "formula_recall": 0},
        style_ids_on_page=["S01"],
        effective_style_ids=set(),
        embedded_font_audit={"role_audits": []},
    )
    assert dims.content.status == dims.graphics.status == dims.typography.status == "fail"
    dark = np.zeros((100, 100), np.uint8)
    dark[::5] = 255
    white = np.full((200, 200), 255, np.uint8)
    assert lost_dominant_dark_region(dark, white)
    assert not lost_dominant_dark_region(dark, dark)
    assert not lost_dominant_dark_region(white, white)
    dims = build_page_verification_dimensions(tel, lost_dark_region=True)
    assert dims.content.status == dims.graphics.status == "unknown"
    assert not dims.overall_passed
    report = assess_report(
        {"page_telemetry": [{**tel, "verification_dimensions": dims.model_dump()}]}
    )
    assert report["review"]["7"]


def test_physical_region_disambiguates_repeated_text():
    from bookrecon.harness.text_regions import TextRegion

    page = {"lines": [{"text": "甲乙丙丁"}, {"text": "甲乙丙丁"}]}
    sd = StyleDictionary(
        styles=[DiscoveredStyleSpec(style_id=s, semantic_role="body") for s in ("S01", "S02")],
        line_to_style={"p1:L1": "S01", "p1:L2": "S02"},
    )
    block = Block(role="paragraph", text="甲乙丙丁")
    plan = PagePlan(blocks=[block], figures={})
    assert page_plan_to_ir(plan, source_page=page, style_dict=sd).root_nodes[0].style_ref is None
    block.refs = ["R1"]
    plan.regions["R1"] = TextRegion(
        region_id="R1",
        bbox_bp=(0, 40, 40, 50),
        left_offset_bp=0,
        width_bp=40,
        line_count=1,
        evidence_line_ids=["L2"],
    )
    node = page_plan_to_ir(plan, source_page=page, style_dict=sd).root_nodes[0]
    assert node.style_ref == "S02"
    assert node.evidence_refs == ["R1", "L2"]


def test_audit_honors_the_region_actually_used_by_typst():
    from bookrecon.harness.text_regions import TextRegion

    sd = StyleDictionary(
        styles=[
            DiscoveredStyleSpec(
                style_id="S01",
                semantic_role="body",
                font_size_pt=10,
                latin_family="Libertinus Serif",
            )
        ]
    )
    region = TextRegion(
        region_id="R1",
        bbox_bp=(0, 40, 40, 50),
        left_offset_bp=0,
        width_bp=40,
        line_count=1,
        differs_from_body=True,
        font_size_pt=11,
    )
    run = ParagraphNode(text="Plain", region_ref="R1")
    chars = [{"text": ch, "size": 11, "fontname": "LibertinusSerif-Regular"} for ch in run.text]
    cat = MultiScriptFontCatalog()
    assert audit_page_style_runs(sd, [run], chars, cat)[0]["status"] == "fail"
    assert (
        audit_page_style_runs(sd, [run], chars, cat, regions={"R1": region})[0]["status"] == "pass"
    )
    region.differs_from_body = False
    assert (
        audit_page_style_runs(sd, [run], chars, cat, regions={"R1": region})[0]["status"] == "fail"
    )
