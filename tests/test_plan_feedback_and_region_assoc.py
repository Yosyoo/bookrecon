"""Synthetic regressions for typed retry feedback, Stage 3 region-to-block association,
cross-scale generalization, multi-page isolation, binding protection, and zero sensitive leakage.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from bookrecon.config import VLMConfig
from bookrecon.glyphs.font_catalog import InferredFontPalette
from bookrecon.harness import hierarchical_vlm as hvlm
from bookrecon.harness.page_plan import (
    PagePlan,
    classify_plan_error,
)
from bookrecon.harness.prompts import (
    format_plan_failure_feedback,
    format_region_block_feedback,
)
from bookrecon.harness.text_regions import (
    TextRegion,
    associate_regions_to_blocks,
    extract_text_regions,
)
from bookrecon.program import BookProgram, BookSpecV2, GridSpec, LeadingRule, SizeCode, StyleV2
from bookrecon.spec.template import BookTemplate


def _cjk_seq(start: int, count: int) -> str:
    return "".join(chr(0x4E00 + ((start + i) % 1500)) for i in range(count))


def _scaled_page_and_plan(scale: float, *, body_size: float) -> tuple[dict, dict[str, TextRegion], PagePlan]:
    """Build a synthetic page scaled proportionally across trim size, margins, and font size."""
    pw = round(420.0 * scale, 2)
    ph = round(600.0 * scale, 2)
    m_l = round(48.0 * scale, 2)
    b_w = round(324.0 * scale, 2)
    b_pitch = round(body_size * 1.6, 2)
    loc_sz = round(body_size * 0.85, 2)
    loc_pitch = round(loc_sz * 1.45, 2)
    loc_x0 = round(m_l + 22.0 * scale, 2)
    loc_w = round(loc_sz * 22.0, 2)

    body_l1 = _cjk_seq(10, 24)
    body_l2 = _cjk_seq(40, 24)
    loc_l1 = _cjk_seq(200, 20)
    loc_l2 = _cjk_seq(230, 22)
    loc_l3 = _cjk_seq(260, 22)
    loc_l4 = _cjk_seq(290, 8)

    lines = [
        {
            "line_id": "L1",
            "style_id": "body",
            "source_bbox_bp": [m_l + 2 * body_size, 80 * scale, m_l + b_w, 80 * scale + body_size],
            "baseline_y_bp": 80 * scale + body_size * 0.85,
            "text": body_l1,
        },
        {
            "line_id": "L2",
            "style_id": "body",
            "source_bbox_bp": [m_l, 80 * scale + b_pitch, m_l + b_w, 80 * scale + b_pitch + body_size],
            "baseline_y_bp": 80 * scale + b_pitch + body_size * 0.85,
            "text": body_l2,
        },
        {
            "line_id": "L3",
            "style_id": "small_body",
            "source_bbox_bp": [loc_x0 + 2 * loc_sz, 160 * scale, loc_x0 + loc_w, 160 * scale + loc_sz],
            "baseline_y_bp": 160 * scale + loc_sz * 0.85,
            "text": loc_l1,
        },
        {
            "line_id": "L4",
            "style_id": "small_body",
            "source_bbox_bp": [loc_x0, 160 * scale + loc_pitch, loc_x0 + loc_w, 160 * scale + loc_pitch + loc_sz],
            "baseline_y_bp": 160 * scale + loc_pitch + loc_sz * 0.85,
            "text": loc_l2,
        },
        {
            "line_id": "L5",
            "style_id": "small_body",
            "source_bbox_bp": [loc_x0, 160 * scale + 2 * loc_pitch, loc_x0 + loc_w, 160 * scale + 2 * loc_pitch + loc_sz],
            "baseline_y_bp": 160 * scale + 2 * loc_pitch + loc_sz * 0.85,
            "text": loc_l3,
        },
        {
            "line_id": "L6",
            "style_id": "small_body",
            "source_bbox_bp": [loc_x0, 160 * scale + 3 * loc_pitch, loc_x0 + loc_sz * 8, 160 * scale + 3 * loc_pitch + loc_sz],
            "baseline_y_bp": 160 * scale + 3 * loc_pitch + loc_sz * 0.85,
            "text": loc_l4,
        },
    ]
    page = {"page_number": 1, "width_bp": pw, "height_bp": ph, "body_size_pt": body_size, "lines": lines}
    regs = extract_text_regions(
        page, body_x0=m_l, body_width=b_w, body_size_pt=body_size, body_pitch_pt=b_pitch
    )
    plan = PagePlan.compose(
        f"@@paragraph\n{body_l1}{body_l2}\n"
        f"@@paragraph\n{loc_l1}{loc_l2}\n"
        f"@@paragraph\n{loc_l3}{loc_l4}",
        {},
        regs,
    )
    return page, regs, plan


@pytest.mark.parametrize(("scale", "body_size"), [(0.85, 9.0), (1.0, 10.0), (1.25, 11.5)])
def test_region_extraction_and_association_scale_invariance(scale: float, body_size: float):
    page, regs, plan = _scaled_page_and_plan(scale, body_size=body_size)
    small_rids = [rid for rid, r in regs.items() if r.style_id == "small_body"]
    assert len(small_rids) == 1
    rid = small_rids[0]
    reg = regs[rid]
    assert reg.reliable and reg.differs_from_body
    assert reg.first_line_indent_em == 2.0

    fb = associate_regions_to_blocks(plan.blocks, regs, page, page_count=1)
    hit = next(x for x in fb if x.region_id == rid)
    assert hit.status == "associated"
    assert hit.matched_block_ids == ["B2", "B3"]
    assert hit.current_bindings == {"B2": None, "B3": None}
    assert hit.unique_coverage >= 0.9
    assert hit.measured_indent_em == 2.0


def test_region_block_association_abstains_on_duplicate_short_math_and_non_contiguous():
    dup_l1 = _cjk_seq(500, 14)
    dup_l2 = _cjk_seq(520, 14)
    short_l1 = _cjk_seq(600, 4)
    short_l2 = _cjk_seq(610, 4)
    nc_l1 = _cjk_seq(700, 14)
    nc_l2 = _cjk_seq(720, 14)

    page = {
        "width_bp": 420.0,
        "height_bp": 600.0,
        "lines": [
            {"line_id": "D1", "text": dup_l1, "style_id": "quote", "source_bbox_bp": [70, 100, 260, 109]},
            {"line_id": "D2", "text": dup_l2, "style_id": "quote", "source_bbox_bp": [70, 113, 260, 122]},
            {"line_id": "S1", "text": short_l1, "style_id": "quote", "source_bbox_bp": [70, 160, 150, 169]},
            {"line_id": "S2", "text": short_l2, "style_id": "quote", "source_bbox_bp": [70, 173, 150, 182]},
            {"line_id": "M1", "text": "x + y = z", "is_formula": True, "style_id": "quote", "source_bbox_bp": [70, 210, 200, 220]},
            {"line_id": "M2", "text": "a + b = c", "is_formula": True, "style_id": "quote", "source_bbox_bp": [70, 225, 200, 235]},
            {"line_id": "N1", "text": nc_l1, "style_id": "quote", "source_bbox_bp": [70, 270, 260, 279]},
            {"line_id": "N2", "text": nc_l2, "style_id": "quote", "source_bbox_bp": [70, 283, 260, 292]},
        ],
    }

    def _mk_reg(rid: str, lids: list[str]) -> TextRegion:
        return TextRegion(
            region_id=rid,
            bbox_bp=(70.0, 100.0, 260.0, 140.0),
            left_offset_bp=20.0,
            width_bp=190.0,
            font_size_pt=9.0,
            baseline_pitch_pt=13.0,
            line_count=len(lids),
            full_line_count=len(lids),
            evidence_line_ids=lids,
            style_id="quote",
            reliable=True,
            differs_from_body=True,
        )

    regions = {
        "R1": _mk_reg("R1", ["D1", "D2"]),
        "R2": _mk_reg("R2", ["S1", "S2"]),
        "R3": _mk_reg("R3", ["M1", "M2"]),
        "R4": _mk_reg("R4", ["N1", "N2"]),
    }
    plan = PagePlan.compose(
        f"@@paragraph\n{dup_l1}{dup_l2}\n"
        f"@@paragraph\n{dup_l1}{dup_l2}\n"
        f"@@paragraph\n{nc_l1}\n"
        f"@@paragraph\n{_cjk_seq(900, 16)}\n"
        f"@@paragraph\n{nc_l2}",
        {},
        regions,
    )
    fb = {item.region_id: item for item in associate_regions_to_blocks(plan.blocks, regions, page)}
    assert fb["R1"].status == "abstained" and fb["R1"].abstain_reason == "duplicate_text"
    assert fb["R2"].status == "abstained" and fb["R2"].abstain_reason == "too_short"
    assert fb["R3"].status == "abstained" and fb["R3"].abstain_reason == "math_or_table_noise"
    assert fb["R4"].status == "abstained" and fb["R4"].abstain_reason == "non_contiguous_match"
    for item in fb.values():
        assert item.matched_block_ids == []

    rendered_hint = format_region_block_feedback(list(fb.values()))
    assert "abstained" in rendered_hint and "duplicate_text" in rendered_hint


def test_binding_protection_rebind_unbind_and_uniform_indent_across_page_types():
    r1 = TextRegion(
        region_id="R1",
        bbox_bp=(70.0, 100.0, 260.0, 160.0),
        left_offset_bp=20.0,
        width_bp=190.0,
        font_size_pt=9.0,
        baseline_pitch_pt=13.0,
        line_count=3,
        full_line_count=3,
        evidence_line_ids=["L1", "L2", "L3"],
        reliable=True,
        differs_from_body=True,
    )
    r2 = r1.model_copy(update={"region_id": "R2", "left_offset_bp": 10.0, "width_bp": 220.0})
    plan = PagePlan.compose("@@paragraph R1\nOriginal text.", {}, {"R1": r1, "R2": r2})

    # Ordinary content edit preserves R1 automatically
    kept = plan.patch("@@B1 paragraph\nEdited text.")
    assert kept.blocks[0].refs == ["R1"]
    assert "#text-region(" in kept.compile()

    # Explicit rebind switches to R2
    rebound = kept.patch("@@B1 paragraph R2\nRebound text.")
    assert rebound.blocks[0].refs == ["R2"]
    assert "width: 220.00pt" in rebound.compile()

    # Explicit unbind clears region binding
    unbound = rebound.patch("@@B1 paragraph unbind\nCleared binding.")
    assert unbound.blocks[0].refs == []
    assert "#text-region(" not in unbound.compile()

    # Invalid unbind on compose or combined with R1 is rejected
    with pytest.raises(ValueError, match="unbind"):
        PagePlan.compose("@@paragraph unbind\nBad", {}, {"R1": r1})
    with pytest.raises(ValueError, match="unbind"):
        plan.patch("@@B1 paragraph R1 unbind\nBad")

    # Indentation protection must apply uniformly across page_type values (no page-type bypass!)
    sample_cjk = _cjk_seq(100, 12)
    truth = [(sample_cjk[:10], "flush_0em")]
    for ptype in (None, "body", "frontmatter", "other"):
        cleaned, _, err = hvlm.enforce_page_hierarchy_constraints(
            sample_cjk, par_indent_truth=truth, page_type=ptype
        )
        assert err is None
        assert cleaned.startswith("#noindent[")


def test_plan_error_classification_and_zero_sensitive_leakage():
    secret = "SENSITIVE_PRIVATE_PAYLOAD_999"
    cases: list[tuple[str, str, bool]] = [
        (f"@@unknownrole\n{secret}", "format_or_role", False),
        (f"@@paragraph R99\n{secret}", "invalid_reference", False),
        (f"@@header\n{secret}\n@@header\n{secret}\n@@paragraph\nBody", "duplicate_slot_or_figure", False),
        (f"@@B1 paragraph\n{secret}", "invalid_patch_target", False),
    ]
    for raw, expected_cat, is_patch in cases:
        with pytest.raises((ValueError, ValidationError)) as exc_info:
            plan = PagePlan.compose(raw, {}, {})
            plan.compile()
        fb = classify_plan_error(
            exc_info.value,
            stage="patch" if is_patch else "compose",
            round_num=1,
            available_figures=["F1"],
            available_regions=["R1"],
        )
        assert fb.category == expected_cat
        rendered = format_plan_failure_feedback(fb)
        assert expected_cat in rendered and "R1" in rendered
        assert secret not in rendered and secret not in fb.model_dump_json()

    empty_fb = classify_plan_error(None, stage="compose", round_num=1, raw_empty=True)
    assert empty_fb.category == "empty_response"
    assert format_plan_failure_feedback(empty_fb) == ""


def test_harness_retry_feedback_isolation_recovery_and_zero_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """End-to-end 2-page synthetic harness test with mocked VLM and real Typst compilation.

    Verifies:
      - Typed retry feedback enters the next round on bad compose & bad patch (no blind retry)
      - Recovery clears stale failure feedback
      - Multi-page feedback isolation (Page 1 errors never leak to Page 2)
      - Consecutive failed patches never corrupt the selected PagePlan
      - Stage 3 receives structured local region-to-block feedback and persists it in report & plan JSON
      - Zero raw VLM reply / sensitive text leaks into prompts or trace.jsonl
    """
    p1_data, _, _ = _scaled_page_and_plan(1.0, body_size=10.0)
    p2_data, _, _ = _scaled_page_and_plan(1.0, body_size=10.0)
    p2_data["page_number"] = 2
    # Give Page 2 distinct CJK text so both pages have independent text regions
    for idx, ln in enumerate(p2_data["lines"]):
        ln["text"] = _cjk_seq(800 + idx * 30, len(ln["text"]))

    sz = SizeCode(system="point", name="body", size_pt=10.0)
    lr = LeadingRule(name="body", leading_pt=16.0)
    spec_v2 = BookSpecV2(
        scale_pt_per_px=72.0 / 300.0,
        estimated_dpi=300.0,
        grid=GridSpec(n_chars=32, m_lines=30, leading_rule=lr),
        styles={"body": StyleV2(role="body", size=sz, leading_rule=lr)},
    )
    program = BookProgram(
        source_sha256="a" * 64,
        spec=spec_v2,
        content={"pages": [p1_data, p2_data]},
    )
    template = BookTemplate(
        trim_width_bp=420.0,
        trim_height_bp=600.0,
        margin_inner_bp=48.0,
        margin_outer_bp=48.0,
        margin_top_bp=48.0,
        margin_bottom_bp=48.0,
        body_font_path="",
        latin_font_path="",
        math_font_path="",
        body_size_pt=10.0,
        body_leading_pt=16.0,
        heading_size_pt=14.0,
    )
    blank_scan = np.full((600, 420), 255, dtype=np.uint8)
    scan_grays = {1: blank_scan, 2: blank_scan.copy()}

    p1_body = p1_data["lines"][0]["text"] + p1_data["lines"][1]["text"]
    p1_loc1 = p1_data["lines"][2]["text"] + p1_data["lines"][3]["text"]
    p1_loc2 = p1_data["lines"][4]["text"] + p1_data["lines"][5]["text"]
    p2_body = p2_data["lines"][0]["text"] + p2_data["lines"][1]["text"]
    p2_loc1 = p2_data["lines"][2]["text"] + p2_data["lines"][3]["text"]
    p2_loc2 = p2_data["lines"][4]["text"] + p2_data["lines"][5]["text"]

    secret_p1 = "SENSITIVE_P1_BAD_COMPOSE_TOKEN"
    secret_p1_patch = "SENSITIVE_P1_BAD_PATCH_TOKEN"
    secret_p2_patch = "SENSITIVE_P2_BAD_PATCH_TOKEN"

    recorded_prompts: dict[tuple[int, int], str] = {}
    page_calls = {1: 0, 2: 0}

    def fake_call_mllm(prompt: str, images: list, cfg, **kwargs):
        if "Book Typographic Architect" in prompt:
            return '{"header":{"present":true}}'
        if "GLOBAL STYLE CALIBRATION" in prompt:
            return "{}"
        pnum = 1 if "PDF page 1" in prompt else 2
        page_calls[pnum] += 1
        call_n = page_calls[pnum]
        recorded_prompts[(pnum, call_n)] = prompt
        if pnum == 1:
            if call_n == 1:
                # Round 1: invalid region reference with sensitive payload
                return f"@@paragraph R99\n{secret_p1}"
            if call_n == 2:
                # Round 2: recover with valid semantic plan
                return f"@@paragraph\n{p1_body}\n@@paragraph\n{p1_loc1}\n@@paragraph\n{p1_loc2}"
            # Round 3: invalid patch target (must not alter Round 2 selected plan)
            return f"@@B99 paragraph\n{secret_p1_patch}"
        else:
            if call_n == 1:
                # Round 1: immediately valid plan
                return f"@@paragraph\n{p2_body}\n@@paragraph\n{p2_loc1}\n@@paragraph\n{p2_loc2}"
            if call_n == 2:
                # Round 2: forbidden body deletion
                return f"@@B1 delete\n{secret_p2_patch}"
            # Round 3: consecutive failed patch (unknown region ref)
            return f"@@B2 paragraph R88\n{secret_p2_patch}"

    monkeypatch.setattr(hvlm, "vlm_is_configured", lambda cfg: True)
    monkeypatch.setattr(hvlm, "call_mllm_vision", fake_call_mllm)
    monkeypatch.setattr(
        hvlm,
        "infer_book_font_palette_mllm",
        lambda *a, **k: (InferredFontPalette(), hvlm.discover_multiscript_catalog()),
    )
    monkeypatch.setattr(hvlm, "run_doclayout_bp", lambda *a, **k: [])
    monkeypatch.setattr(hvlm, "recognize_page_display_formulas_onnx", lambda *a, **k: [])
    monkeypatch.setattr(hvlm, "classify_page_lines_onnx", lambda *a, **k: {})
    monkeypatch.setattr(hvlm, "mitex_available", lambda: False)

    out_dir = tmp_path / "out"
    result = hvlm.run_hierarchical_vlm_harness(
        program=program,
        template=template,
        scan_grays=scan_grays,
        output_dir=out_dir,
        vlm_config=VLMConfig(model="mock-vlm", base_url=""),
        max_rounds=3,
        enable_table_subinspector=False,
    )

    assert result.pages == 2
    assert page_calls == {1: 3, 2: 3}

    # Page 1 Round 2 received typed feedback for Round 1 invalid_reference (and NO secret!)
    p1_r2 = recorded_prompts[(1, 2)]
    assert "PREVIOUS ATTEMPT REJECTED" in p1_r2
    assert "category=invalid_reference" in p1_r2
    assert "code=unknown_region_ref" in p1_r2
    assert secret_p1 not in p1_r2

    # Page 1 Round 3 cleared stale Round 1 failure and received Stage 3 local region-to-block feedback
    p1_r3 = recorded_prompts[(1, 3)]
    assert "PREVIOUS ATTEMPT REJECTED" not in p1_r3
    assert "LOCAL TEXT-REGION TO BLOCK EVIDENCE" in p1_r3
    assert "associated blocks=['B2', 'B3']" in p1_r3

    # Page 2 Round 2 is strictly isolated from Page 1's failure and has its own local feedback
    p2_r2 = recorded_prompts[(2, 2)]
    assert "PREVIOUS ATTEMPT REJECTED" not in p2_r2
    assert "LOCAL TEXT-REGION TO BLOCK EVIDENCE" in p2_r2
    assert "associated blocks=['B2', 'B3']" in p2_r2

    # Page 2 Round 3 received typed feedback for Round 2 invalid_patch_target (consecutive failure)
    p2_r3 = recorded_prompts[(2, 3)]
    assert "PREVIOUS ATTEMPT REJECTED" in p2_r3
    assert "category=invalid_patch_target" in p2_r3
    assert secret_p2_patch not in p2_r3

    # Failed patches never corrupted selected plans; region_feedback persisted in plan & report JSON
    plan1 = json.loads((out_dir / "plan-p0001.json").read_text(encoding="utf-8"))
    plan2 = json.loads((out_dir / "plan-p0002.json").read_text(encoding="utf-8"))
    assert len(plan1["blocks"]) == 3 and len(plan2["blocks"]) == 3
    assert any(rf["status"] == "associated" and rf["matched_block_ids"] == ["B2", "B3"] for rf in plan1["region_feedback"])
    assert any(rf["status"] == "associated" and rf["matched_block_ids"] == ["B2", "B3"] for rf in plan2["region_feedback"])
    assert all(len(tel.region_feedback) >= 1 for tel in result.page_telemetry)

    # Zero sensitive payload leakage in trace.jsonl, and auditable retry outcomes present
    trace_text = (out_dir / "trace.jsonl").read_text(encoding="utf-8")
    for sentinel in (secret_p1, secret_p1_patch, secret_p2_patch):
        assert sentinel not in trace_text
    trace_rows = [json.loads(line) for line in trace_text.splitlines() if line.strip()]
    assert any(
        r.get("stage") == "invalid_plan" and r.get("page") == 1 and r.get("category") == "invalid_reference"
        for r in trace_rows
    )
    assert any(
        r.get("stage") == "page_verified" and r.get("page") == 1 and r.get("retry_recovered") is True
        for r in trace_rows
    )
    assert any(
        r.get("stage") == "invalid_plan"
        and r.get("page") == 2
        and r.get("category") == "invalid_reference"
        and r.get("retry_after_failure") is True
        for r in trace_rows
    )


@pytest.mark.parametrize(("scale", "n_left", "n_right"), [(0.75, 8, 6), (1.0, 10, 8), (1.5, 9, 7)])
def test_explicit_gaps_pitch_and_source_char_centers_across_scales(
    scale: float, n_left: int, n_right: int
):
    from bookrecon.bench.layout import align_source_and_render_chars
    from bookrecon.harness.text_regions import sanitize_explicit_gaps

    c_sz = round(10.0 * scale, 2)
    pitch_y = round(15.0 * scale, 2)
    gap_bp = round(40.0 * scale, 2)  # < 35% of total width
    text_w = (n_left + n_right) * c_sz
    total_w = text_w + gap_bp
    x0 = round(40.0 * scale, 2)

    lines = []
    for i in range(4):
        left_s = _cjk_seq(100 + i * 25, n_left)
        right_s = _cjk_seq(300 + i * 25, n_right)
        y0 = round(80.0 * scale + i * pitch_y, 2)
        lines.append(
            {
                "line_id": f"G{i + 1}",
                "style_id": "small_body",
                "source_bbox_bp": [x0, y0, x0 + total_w, y0 + c_sz],
                "baseline_y_bp": y0 + 0.85 * c_sz,
                "text": left_s + right_s,
                "explicit_gaps": [(n_left, gap_bp), (-1, 10.0), (999, 10.0), (n_left, float("nan"))],
            }
        )
    page = {"width_bp": 420.0 * scale, "height_bp": 600.0 * scale, "body_size_pt": c_sz * 1.2, "lines": lines}
    regs = extract_text_regions(
        page, body_x0=x0, body_width=total_w + 40.0 * scale, body_size_pt=c_sz * 1.2, body_pitch_pt=pitch_y * 1.2
    )
    assert "R1" in regs
    r1 = regs["R1"]
    assert r1.font_size_source == "char_pitch"
    assert r1.char_pitch_pt == pytest.approx(c_sz, abs=0.2 * scale)
    assert r1.reliable is True

    # Invalid total gap sum (>= 92% of line width) is rejected cleanly
    assert sanitize_explicit_gaps("甲乙丙丁戊己", [(3, 98.0)], 100.0) == []

    # Sparse aligned / leader lines without recorded gaps must NEVER produce inflated reliable char_pitch
    sparse_lines = [
        {
            "line_id": f"SP{i + 1}",
            "style_id": "toc",
            "source_bbox_bp": [x0, 80.0 * scale + i * (18.0 + i * 7.0) * scale, x0 + 300.0 * scale, 80.0 * scale + i * (18.0 + i * 7.0) * scale + c_sz],
            "baseline_y_bp": 80.0 * scale + i * (18.0 + i * 7.0) * scale + 0.85 * c_sz,
            "text": _cjk_seq(600 + i * 20, 8),  # 8 chars stretched across 300pt -> pitch/h ~ 3.75
        }
        for i in range(3)
    ]
    sparse_regs = extract_text_regions(
        {"width_bp": 420.0 * scale, "height_bp": 600.0 * scale, "body_size_pt": c_sz, "lines": sparse_lines},
        body_x0=x0,
        body_width=300.0 * scale,
        body_size_pt=c_sz,
        body_pitch_pt=pitch_y,
    )
    for sr in sparse_regs.values():
        assert sr.char_pitch_pt is None
        assert sr.reliable is False

    # bench/layout.py source char center estimation respects explicit_gaps while keeping estimated label
    g_txt = _cjk_seq(400, 4) + _cjk_seq(410, 4)
    g_gap = 120.0 * scale
    g_line = {
        "style_id": "body",
        "source_bbox_bp": [x0, 100.0 * scale, x0 + 8 * c_sz + g_gap, 100.0 * scale + c_sz],
        "text": g_txt,
        "explicit_gaps": [(4, g_gap)],
    }
    ren_chars = []
    for idx, ch in enumerate(g_txt):
        cx = x0 + (g_gap if idx >= 4 else 0.0) + (idx + 0.5) * c_sz
        ren_chars.append(
            {
                "text": ch,
                "x0": cx - 0.4 * c_sz,
                "x1": cx + 0.4 * c_sz,
                "top": 100.0 * scale,
                "bottom": 100.0 * scale + c_sz,
            }
        )
    cpos = align_source_and_render_chars({"lines": [g_line]}, [], ren_chars)
    assert cpos is not None
    assert cpos.source_char_position_kind == "estimated_from_line_box"
    assert cpos.char_centers_estimated is True
    assert cpos.p50_pt is not None and cpos.p50_pt <= 0.5 * scale

    # Explicit measured char boxes take priority over line-box + explicit_gaps estimation
    g_line_measured = {
        **g_line,
        "chars": [
            {"text": c["text"], "bbox_bp": [c["x0"], c["top"], c["x1"], c["bottom"]]} for c in ren_chars
        ],
    }
    cpos_meas = align_source_and_render_chars({"lines": [g_line_measured]}, [], ren_chars)
    assert cpos_meas is not None
    assert cpos_meas.source_char_position_kind == "measured"
    assert cpos_meas.char_centers_estimated is False
    assert cpos_meas.p50_pt == pytest.approx(0.0, abs=1e-3)


def test_ordered_non_overlapping_interval_alignment_and_ocr_tolerance():
    l1 = _cjk_seq(10, 14)
    l2 = _cjk_seq(40, 14)
    l3 = _cjk_seq(70, 14)
    l1_ocr_noisy = l1[:6] + "甲" + l1[7:]  # 1-char OCR substitution
    l2_ocr_noisy = l2[:5] + "乙" + l2[6:]

    reg = TextRegion(
        region_id="R1",
        bbox_bp=(60.0, 100.0, 240.0, 160.0),
        left_offset_bp=16.0,
        width_bp=180.0,
        font_size_pt=9.0,
        baseline_pitch_pt=13.0,
        line_count=3,
        full_line_count=3,
        evidence_line_ids=["L1", "L2", "L3"],
        style_id="quote",
        reliable=True,
        differs_from_body=True,
    )
    page_normal = {
        "width_bp": 420.0,
        "height_bp": 600.0,
        "lines": [
            {"line_id": "L1", "text": l1_ocr_noisy, "style_id": "quote", "source_bbox_bp": [60, 100, 240, 109]},
            {"line_id": "L2", "text": l2_ocr_noisy, "style_id": "quote", "source_bbox_bp": [60, 113, 240, 122]},
            {"line_id": "L3", "text": l3, "style_id": "quote", "source_bbox_bp": [60, 126, 240, 135]},
        ],
    }

    # 1. Normal multi-line inside ONE block with slight OCR noise -> associated
    plan_ok = PagePlan.compose(f"@@paragraph\n{l1}{l2}{l3}", {}, {"R1": reg})
    fb_ok = associate_regions_to_blocks(plan_ok.blocks, {"R1": reg}, page_normal)
    assert fb_ok[0].status == "associated" and fb_ok[0].matched_block_ids == ["B1"]

    # 2. Reversed line order INSIDE the same block -> abstained (order_conflict)
    plan_rev = PagePlan.compose(f"@@paragraph\n{l3}{l2}{l1}", {}, {"R1": reg})
    fb_rev = associate_regions_to_blocks(plan_rev.blocks, {"R1": reg}, page_normal)
    assert fb_rev[0].status == "abstained"
    assert fb_rev[0].abstain_reason == "order_conflict"
    assert fb_rev[0].matched_block_ids == []

    # 3. Single copied line reused by multiple source lines -> abstained (duplicate_text, no fake 100% coverage!)
    page_reused = {
        "width_bp": 420.0,
        "height_bp": 600.0,
        "lines": [
            {"line_id": "L1", "text": l1, "style_id": "quote", "source_bbox_bp": [60, 100, 240, 109]},
            {"line_id": "L2", "text": l1, "style_id": "quote", "source_bbox_bp": [60, 113, 240, 122]},
            {"line_id": "L3", "text": l1, "style_id": "quote", "source_bbox_bp": [60, 126, 240, 135]},
        ],
    }
    plan_one_copy = PagePlan.compose(f"@@paragraph\n{l1}", {}, {"R1": reg})
    fb_reuse = associate_regions_to_blocks(plan_one_copy.blocks, {"R1": reg}, page_reused)
    assert fb_reuse[0].status == "abstained"
    assert fb_reuse[0].abstain_reason == "duplicate_text"
    assert fb_reuse[0].matched_block_ids == []


def test_strict_outer_code_fence_validation_and_mitex_backticks():
    from bookrecon.harness.page_plan import unwrap_plan_response

    # Pure plan with MiTeX single backticks passes untouched
    pure = "@@paragraph\nFormula #mi(`\\alpha + \\beta`) and #mitex(`x^2`)."
    assert unwrap_plan_response(pure) == pure

    # Single complete outer fence unwraps cleanly without dropping MiTeX single backticks
    wrapped = f"```typst\n{pure}\n```"
    assert unwrap_plan_response(wrapped) == pure

    # Mixed prose + fence, multiple fences, or unclosed fence MUST fail safely (never silently truncate!)
    bad_replies = [
        f"Here is the plan:\n```typst\n{pure}\n```",
        f"```typst\n{pure}\n```\n@@paragraph\nDropped tail",
        "```\n@@paragraph\nA\n```\n```\n@@paragraph\nB\n```",
        f"```typst\n{pure}",
    ]
    for bad in bad_replies:
        with pytest.raises(ValueError, match="Malformed code fence") as exc_info:
            unwrap_plan_response(bad)
        fb = classify_plan_error(exc_info.value, stage="compose", round_num=1)
        assert fb.category == "format_or_role" and fb.code == "malformed_code_fence"
