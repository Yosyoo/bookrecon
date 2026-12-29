"""Synthetic source conservation independent of merged OCR and model-proposed blocks."""
from __future__ import annotations

import pytest
import typst

from bookrecon.content.decoder import RawLineBox, source_fragments
from bookrecon.harness.hierarchical_vlm import (
    RelationalPageTelemetry,
    _prefer_candidate_with_reason,
    _verify_page_structural,
)
from bookrecon.harness.page_plan import PagePlan
from bookrecon.harness.prompts import source_fragment_prompt
from bookrecon.harness.source_coverage import (
    Fragment,
    collect_fragments,
    coverage,
    expand_references,
    issues,
)
from bookrecon.ir import page_plan_to_ir
from bookrecon.quality import assess_report
from bookrecon.typst_engine.ir_compiler import compile_page_ir
from bookrecon.verification.error_attribution import attribute_page_errors
from bookrecon.verification.page_dimensions import build_page_verification_dimensions


def fragments():
    raw = [
        RawLineBox([], 10, 20, 110, 40, "甲乙丙丁春夏秋冬", 0.99),
        RawLineBox([], 140, 20, 210, 40, "远方有海", 0.98),
        RawLineBox([], 140, 44, 210, 67, "白云流动", 1.0),
    ]
    page = {"source_fragments": source_fragments(raw, 0.5)}
    boxes = [{"role": "text", "bbox_bp": [4, 8, 56, 22]}, {"role": "caption", "bbox_bp": [69, 8, 108, 36]}]
    return collect_fragments(page, boxes)


def test_pre_merge_boxes_and_source_groups():
    fs = fragments()
    assert len(fs) == 3 and fs[1].role == "caption"
    assert fs[1].box == (70, 10, 105, 20)
    assert "T2 caption" in source_fragment_prompt(fs)
    assert "T1 " not in source_fragment_prompt(fs, ["missing:T2"])
    assert issues(coverage(fs, fs[0].text)) == ["missing:T2", "missing:T3"]
    assert issues(coverage(fs, "".join(f.text for f in fs) + fs[0].text)) == ["duplicate:T1"]
    assert not issues(coverage(fs[:1], "甲乙丙己春夏秋冬"))
    assert coverage(fs[:1], "甲乙丙己春夏秋冬")[0]["state"] == "unknown"
    assert coverage(fs[1:2], "远处有海")[0]["state"] == "unknown"
    assert collect_fragments({}, []) == []


def test_skip_ambiguous_and_watermark():
    frag = fragments()[0]
    page = {"source_fragments": [{"id": frag.id, "text": frag.text, "bbox_bp": frag.box, "confidence": 1}]}
    region = {"role": "title", "bbox_bp": frag.box}
    assert not collect_fragments(page, [region, region])
    assert not collect_fragments(page, [region, dict(region, role="figure")])
    page["lines"] = [{"source_bbox_bp": frag.box, "is_watermark_artifact": True}]
    assert not collect_fragments(page, [region])
    assert not issues(coverage([Fragment("T1", "甲乙丙丁", frag.box, "aside", 1, 0.6)], ""))


def test_duplicate_content_counts_and_incomparable_replacements():
    fs = fragments()
    fs.append(Fragment("T4", fs[1].text, fs[0].box, "title", 1, 1))
    assert issues(coverage(fs, "".join(f.text for f in fs[:-1]))) == ["missing:T2,T4"]
    assert not issues(coverage(fs, "".join(f.text for f in fs)))
    tel = RelationalPageTelemetry(page_number=1, compiled=True, page_count=1, fragment_issues=["missing:T2,T4"])
    spill = tel.model_copy(update={"fragment_issues": [], "page_count": 2})
    assert _prefer_candidate_with_reason(spill, tel) == (True, "content_restored")
    assert not _prefer_candidate_with_reason(tel, spill)[0]
    other = tel.model_copy(update={"fragment_issues": ["missing:T3"]})
    assert not _prefer_candidate_with_reason(tel, other)[0]
    assert not _prefer_candidate_with_reason(other, tel)[0]
    loss = next(e for e in attribute_page_errors(tel.model_dump()) if e.scope == "content")
    assert loss.evidence["fragment_issues"] == tel.fragment_issues
    assert build_page_verification_dimensions(tel).content.status == "fail"
    assert assess_report({"pages": 1, "page_telemetry": [tel.model_dump()]})["state"] == "review"


def test_reference_repair_retains_editability_and_pdf_range(tmp_path):
    fs = fragments()
    first = PagePlan.compose("@@paragraph\n{{T1}}", {})
    expanded = expand_references(first, fs)
    patched = expanded.patch("@@B1 paragraph\n{{T1}}\n@@B1 paragraph\n{{T2 T3}}")
    fixed = expand_references(patched, fs)
    assert fixed.blocks[1].text == fs[1].text + fs[2].text
    assert fixed.evidence()["blocks"][1]["source_ids"] == ["T2", "T3"]
    ir = page_plan_to_ir(fixed)
    assert ir.root_nodes[1].evidence_refs == ["T2", "T3"]
    code = compile_page_ir(ir)
    assert "{{T" not in code and "#place" not in code
    path = tmp_path / "verify.pdf"
    path.write_bytes(typst.compile(('#set text(font:"Source Han Serif")\n' +
                                  code.replace("\n\n", "\n#pagebreak()\n")).encode(), font_paths=["fonts"]))
    def verify(indices):
        return _verify_page_structural(path, 1, "", [], [], [], code, len(indices), 0, 0,
                                       fragments=fs, output_page_indices=indices)
    assert verify([0]).fragment_issues == ["missing:T2", "missing:T3"]
    assert not verify([0, 1]).fragment_issues
    assert fixed.patch("@@B2 paragraph\n修订").blocks[1].source_ids == []


@pytest.mark.parametrize("macro", ["noindent", "right-line", "center-line"])
def test_aligned_reference_preserves_macro_and_fragment_order(macro):
    fs = fragments()
    wrapper = "#" + macro + "["
    raw = PagePlan.compose("@@paragraph\n" + wrapper + "{{ T3 T2 }}]", {})
    plan = expand_references(raw, fs)
    assert plan.blocks[0].text == wrapper + fs[2].text + fs[1].text + "]"
    ir = page_plan_to_ir(plan)
    assert ir.root_nodes[0].evidence_refs == ["T3", "T2"]
    assert "{{T" not in compile_page_ir(ir)
    assert expand_references(plan, fs) == plan


@pytest.mark.parametrize("body", [
    "{{T2 T2}}", "{{T90}}", "{{T1", "{{T1}}\n@@paragraph\n{{T1}}",
    "#noindent[{{T1}}", "#noindent[{{T2}}]\n{{T2}}", "#text(\"{{T1}}\")",
    "前缀{{T1}}", "#center-line[{{T1 T90}}]", "{{T1}}]", "#noindent[{{ T1, T2 }}]",
])
def test_reject_invalid_or_duplicate_ids(body):
    with pytest.raises(ValueError):
        expand_references(PagePlan.compose("@@paragraph\n" + body, {}), fragments())


def test_preserve_literal_and_escape_ocr():
    fs = [Fragment("T1", "文字#pagebreak()[甲乙]", (1, 2, 3, 4), "text", 1, 1.0)]
    plan = expand_references(PagePlan.compose("@@code\n{{T1}}\n@@paragraph\n{{T1}}", {}), fs)
    assert plan.blocks[0].text == "{{T1}}"
    assert r"\#pagebreak()\[甲乙\]" in plan.blocks[1].text


def test_unknown_fragment_alone_does_not_justify_overflow():
    fs = fragments()[1:2]
    tel = RelationalPageTelemetry(page_number=1, compiled=True, page_count=1, fragment_issues=["missing:T2"],
                                  fragment_coverage=coverage(fs, ""))
    spill = tel.model_copy(update={"fragment_issues": [], "page_count": 2,
                                   "fragment_coverage": coverage(fs, "远处有海")})
    assert _prefer_candidate_with_reason(spill, tel) == (False, "overflow_regressed")
    spill.fragment_coverage = coverage(fs, fs[0].text)
    assert _prefer_candidate_with_reason(spill, tel) == (True, "content_restored")
