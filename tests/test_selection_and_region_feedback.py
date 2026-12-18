"""Synthetic unit tests for P0 candidate selection and P1 directional region displacement feedback."""

from __future__ import annotations

from dataclasses import dataclass, field

from bookrecon.bench.layout import (
    CharPositionMetrics,
    Extent,
    LayoutDelta,
    LayoutIR,
    LocalRegionMetrics,
    compare_layout,
)
from bookrecon.harness.hierarchical_vlm import (
    RelationalPageTelemetry,
    _prefer_candidate,
    _prefer_candidate_with_reason,
)
from bookrecon.harness.prompts import format_region_block_feedback
from bookrecon.harness.text_regions import (
    RegionBlockFeedback,
    TextRegion,
    associate_regions_to_blocks,
)


def _blank_ir(top: float = 10.0, bottom: float = 80.0, left: float = 12.0, right: float = 88.0) -> LayoutIR:
    return LayoutIR(extent=Extent(top=top, bottom=bottom, left=left, right=right), grid=None, bands=6)


def _make_six_line_mono_fixture() -> tuple[dict, list[str], list[float]]:
    """Create 6 lines x 12 distinct monospace characters with measured char boxes."""
    lines_txt = [
        "ABCDEFGHIJKL",
        "MNOPQRSTUVWX",
        "abcdefghijkl",
        "mnopqrstuvwx",
        "0123456789YZ",
        "yz9876543210",
    ]
    ys = [100.0 + i * 20.0 for i in range(6)]
    src_lines = []
    for idx, (txt, y0) in enumerate(zip(lines_txt, ys, strict=True)):
        chars = [
            {"text": ch, "bbox_bp": [60.0 + k * 10.0, y0, 70.0 + k * 10.0, y0 + 10.0]}
            for k, ch in enumerate(txt)
        ]
        src_lines.append(
            {
                "line_id": f"L{idx + 1}",
                "text": txt,
                "source_bbox_bp": [60.0, y0, 180.0, y0 + 10.0],
                "baseline_y_bp": y0 + 10.0,
                "style_id": "body",
                "chars": chars,
            }
        )
    page = {"page_number": 1, "width_bp": 420.0, "height_bp": 600.0, "lines": src_lines}
    return page, lines_txt, ys


def _build_pdf_lines_from_shifts(
    lines_txt: list[str],
    ys: list[float],
    dy_shifts: list[float],
    dx_shifts: list[float] | None = None,
    *,
    include_indices: set[int] | None = None,
) -> tuple[list[dict], list[dict]]:
    dxs = dx_shifts if dx_shifts is not None else [0.0] * len(lines_txt)
    pdf_lines: list[dict] = []
    pdf_chars: list[dict] = []
    for idx, (txt, y0, dy, dx) in enumerate(zip(lines_txt, ys, dy_shifts, dxs, strict=True)):
        if include_indices is not None and idx not in include_indices:
            continue
        chars = [
            {
                "text": ch,
                "x0": 60.0 + dx + k * 10.0,
                "x1": 70.0 + dx + k * 10.0,
                "top": y0 + dy,
                "bottom": y0 + dy + 10.0,
            }
            for k, ch in enumerate(txt)
        ]
        pdf_chars.extend(chars)
        pdf_lines.append(
            {
                "text": txt,
                "x0": 60.0 + dx,
                "x1": 180.0 + dx,
                "top": y0 + dy,
                "bottom": y0 + dy + 10.0,
                "chars": chars,
            }
        )
    return pdf_lines, pdf_chars


def _make_tel(
    layout: LayoutDelta | None,
    *,
    compiled: bool = True,
    compiled_via_fallback: bool = False,
    page_count: int = 1,
    cjk_recall: float = 1.0,
    bigram_recall: float = 1.0,
    formula_recall: float = 1.0,
    figure_recall: float = 1.0,
    qa_defects_found: int = 0,
    char_overlap_collisions: int = 0,
    missing_lines: list[str] | None = None,
    missing_formulas: list[str] | None = None,
) -> RelationalPageTelemetry:
    return RelationalPageTelemetry(
        page_number=1,
        compiled=compiled,
        compiled_via_fallback=compiled_via_fallback,
        page_count=page_count,
        cjk_recall=cjk_recall,
        bigram_recall=bigram_recall,
        formula_recall=formula_recall,
        figure_recall=figure_recall,
        qa_defects_found=qa_defects_found,
        char_overlap_collisions=char_overlap_collisions,
        missing_lines=missing_lines or [],
        missing_formulas=missing_formulas or [],
        layout=layout,
    )


def test_prefer_candidate_guards_uncompiled_fallback_content_and_blind_qa_tie() -> None:
    """Uncompiled/fallback/content-regressed candidates and blind qa_defects ties must never win."""
    ir = _blank_ir()
    base_layout = LayoutDelta(source=ir, render=ir)
    incumbent = _make_tel(base_layout, qa_defects_found=0)

    # Uncompiled never wins, even over None
    uncompiled = _make_tel(base_layout, compiled=False)
    sel_none, reason_none = _prefer_candidate_with_reason(uncompiled, None)
    assert sel_none is False and reason_none == "uncompiled_candidate"
    sel_inc, reason_inc = _prefer_candidate_with_reason(uncompiled, incumbent)
    assert sel_inc is False and reason_inc == "uncompiled_candidate"
    assert _prefer_candidate(incumbent, uncompiled) is True

    # Normal semantic plan beats diagnostic fallback; fallback never beats normal
    fallback = _make_tel(base_layout, compiled_via_fallback=True)
    sel_sem, reason_sem = _prefer_candidate_with_reason(incumbent, fallback)
    assert sel_sem is True and reason_sem == "semantic_over_fallback"
    sel_fb, reason_fb = _prefer_candidate_with_reason(fallback, incumbent)
    assert sel_fb is False and reason_fb == "fallback_rejected"

    # Content regression rejected even if geometry improves
    better_layout = LayoutDelta(source=ir, render=ir, top_pp=0.0, bottom_pp=0.0)
    worse_layout = LayoutDelta(source=ir, render=ir, top_pp=5.0, bottom_pp=5.0)
    inc_worse_geom = _make_tel(worse_layout, cjk_recall=0.99, bigram_recall=0.99)
    cand_regressed = _make_tel(better_layout, cjk_recall=0.95, bigram_recall=0.99, missing_lines=["dropped"])
    sel_reg, reason_reg = _prefer_candidate_with_reason(cand_regressed, inc_worse_geom)
    assert sel_reg is False and reason_reg == "content_regressed"

    # qa_defects_found=1 is only a patch flag; tied score with no position evidence keeps incumbent
    qa_tie = _make_tel(base_layout, qa_defects_found=1)
    sel_tie, reason_tie = _prefer_candidate_with_reason(qa_tie, incumbent)
    assert sel_tie is False and reason_tie == "tie_no_position_evidence"


def test_prefer_candidate_six_lines_p95_saturated_p50_and_signed_tie() -> None:
    """Six-line monospace fixture: P95 single-line shift, P50 saturated shift, and signed equal-magnitude tie."""
    page, lines_txt, ys = _make_six_line_mono_fixture()
    ir = _blank_ir()

    def _tel_for_shifts(dy_shifts: list[float], qa_defects: int = 0) -> RelationalPageTelemetry:
        plines, pchars = _build_pdf_lines_from_shifts(lines_txt, ys, dy_shifts)
        delta = compare_layout(ir, ir, page, plines, pchars, page_count=1)
        return _make_tel(delta, qa_defects_found=qa_defects)

    # 1) Only 1 internal line shifted down 30pt vs correct (P50=0 for both, P95=30 vs 0)
    tel_correct = _tel_for_shifts([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    tel_one_line_30 = _tel_for_shifts([0.0, 0.0, 30.0, 0.0, 0.0, 0.0], qa_defects=1)
    assert tel_correct.layout is not None and tel_correct.layout.char_pos is not None
    assert tel_one_line_30.layout is not None and tel_one_line_30.layout.char_pos is not None
    assert tel_correct.layout.char_pos.p50_pt == 0.0
    assert tel_one_line_30.layout.char_pos.p50_pt == 0.0
    assert (tel_one_line_30.layout.char_pos.p95_pt or 0.0) >= 29.0

    sel_a, reason_a = _prefer_candidate_with_reason(tel_correct, tel_one_line_30)
    sel_b, reason_b = _prefer_candidate_with_reason(tel_one_line_30, tel_correct)
    assert sel_a is True and reason_a == "position_p95_improved"
    assert sel_b is False and reason_b == "position_p95_regressed"

    # 2) 4 internal lines shifted 45pt vs 20pt (both saturate LayoutDelta.penalty at 1.5)
    tel_four_20 = _tel_for_shifts([0.0, 20.0, 20.0, 20.0, 20.0, 0.0])
    tel_four_45 = _tel_for_shifts([0.0, 45.0, 45.0, 45.0, 45.0, 0.0], qa_defects=1)
    assert tel_four_20.layout is not None and tel_four_45.layout is not None
    assert tel_four_20.layout.penalty == tel_four_45.layout.penalty == 1.5

    sel_20, reason_20 = _prefer_candidate_with_reason(tel_four_20, tel_four_45)
    sel_45, reason_45 = _prefer_candidate_with_reason(tel_four_45, tel_four_20)
    assert sel_20 is True and reason_20 == "position_p50_improved"
    assert sel_45 is False and reason_45 == "position_p50_regressed"

    # 3) Equal magnitude opposite signs (+20pt vs -20pt) keeps incumbent in both directions
    tel_four_neg20 = _tel_for_shifts([0.0, -20.0, -20.0, -20.0, -20.0, 0.0], qa_defects=1)
    sel_pos_to_neg, r1 = _prefer_candidate_with_reason(tel_four_neg20, tel_four_20)
    sel_neg_to_pos, r2 = _prefer_candidate_with_reason(tel_four_20, tel_four_neg20)
    assert sel_pos_to_neg is False and r1 == "position_tied_or_within_noise"
    assert sel_neg_to_pos is False and r2 == "position_tied_or_within_noise"


def test_prefer_candidate_rejects_match_loss_overflow_source_mismatch_and_estimation_noise() -> None:
    """Cannot profit by losing matches, mismatched sets, overflow, source mismatch, or estimation noise."""
    page, lines_txt, ys = _make_six_line_mono_fixture()
    ir = _blank_ir()

    # Incumbent matches all 6 lines with 4 internal lines shifted 20pt
    pl_full, pc_full = _build_pdf_lines_from_shifts(lines_txt, ys, [0.0, 20.0, 20.0, 20.0, 20.0, 0.0])
    inc_full = _make_tel(compare_layout(ir, ir, page, pl_full, pc_full, page_count=1))

    # Candidate drops the 4 shifted lines -> remaining 2 lines have p50=0, cov=0.333 (<0.4 -> char_pos penalty=0!)
    pl_drop, pc_drop = _build_pdf_lines_from_shifts(
        lines_txt, ys, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], include_indices={0, 5}
    )
    cand_drop = _make_tel(compare_layout(ir, ir, page, pl_drop, pc_drop, page_count=1))
    assert cand_drop.layout is not None and cand_drop.layout.penalty < inc_full.layout.penalty  # type: ignore[union-attr]
    sel_drop, reason_drop = _prefer_candidate_with_reason(cand_drop, inc_full)
    assert sel_drop is False and reason_drop in (
        "position_not_comparable_low_coverage",
        "position_not_comparable_match_loss",
    )

    # Disjoint matched sets with identical matched_chars=48 cannot be compared
    cp_a = CharPositionMetrics(
        source_chars=72,
        matched_chars=48,
        match_coverage=round(48 / 72, 4),
        p50_pt=20.0,
        p95_pt=20.0,
        source_char_position_kind="measured",
        char_centers_estimated=False,
        matched_source_spans=[(0, 48)],
    )
    cp_b = CharPositionMetrics(
        source_chars=72,
        matched_chars=48,
        match_coverage=round(48 / 72, 4),
        p50_pt=0.0,
        p95_pt=0.0,
        source_char_position_kind="measured",
        char_centers_estimated=False,
        matched_source_spans=[(24, 72)],
    )
    sel_set, reason_set = _prefer_candidate_with_reason(
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_b)),
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_a)),
    )
    assert sel_set is False and reason_set == "position_not_comparable_matched_set"

    # Overflow makes position non-comparable
    cp_good = cp_b.model_copy(update={"matched_source_spans": [(0, 72)], "matched_chars": 72, "match_coverage": 1.0})
    cp_bad = cp_a.model_copy(update={"matched_source_spans": [(0, 72)], "matched_chars": 72, "match_coverage": 1.0})
    sel_ov, reason_ov = _prefer_candidate_with_reason(
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_good, overflow_comparable_only=True)),
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_bad)),
    )
    assert sel_ov is False and reason_ov == "position_not_comparable_overflow"

    # Source kind mismatch (measured vs estimated_from_line_box)
    cp_est = cp_good.model_copy(
        update={"source_char_position_kind": "estimated_from_line_box", "char_centers_estimated": True}
    )
    sel_src, reason_src = _prefer_candidate_with_reason(
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_est)),
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_bad)),
    )
    assert sel_src is False and reason_src == "position_not_comparable_source_kind"

    # Estimation noise: small 1.8pt jitter on estimated_from_line_box does NOT flip tie,
    # and does NOT override a real structural improvement (fewer collisions).
    cp_est_lo = cp_est.model_copy(update={"p50_pt": 5.0, "p95_pt": 7.0})
    cp_est_hi = cp_est.model_copy(update={"p50_pt": 6.8, "p95_pt": 8.5})
    sel_noise, reason_noise = _prefer_candidate_with_reason(
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_est_lo)),
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_est_hi)),
    )
    assert sel_noise is False and reason_noise == "position_tied_or_within_noise"

    tel_struct_better = _make_tel(
        LayoutDelta(source=ir, render=ir, char_pos=cp_est_hi),
        char_overlap_collisions=0,
    )
    tel_struct_worse = _make_tel(
        LayoutDelta(source=ir, render=ir, char_pos=cp_est_lo),
        char_overlap_collisions=2,
    )
    sel_struct, reason_struct = _prefer_candidate_with_reason(tel_struct_better, tel_struct_worse)
    assert sel_struct is True and reason_struct == "structural_score_improved"


def _make_region_page(
    region_lines: list[str],
    *,
    x0: float = 92.0,
    y_start: float = 140.0,
    pitch: float = 16.0,
    width: float = 240.0,
) -> tuple[dict, dict[str, TextRegion]]:
    src_lines = []
    ev_ids = []
    for i, txt in enumerate(region_lines):
        y0 = y_start + i * pitch
        lid = f"RL{i + 1}"
        ev_ids.append(lid)
        src_lines.append(
            {
                "line_id": lid,
                "text": txt,
                "source_bbox_bp": [x0, y0, x0 + width, y0 + 10.0],
                "baseline_y_bp": y0 + 10.0,
                "style_id": "quote",
            }
        )
    page = {"page_number": 1, "width_bp": 420.0, "height_bp": 600.0, "lines": src_lines}
    reg = TextRegion(
        region_id="R1",
        bbox_bp=(x0, y_start, x0 + width, y_start + (len(region_lines) - 1) * pitch + 10.0),
        left_offset_bp=round(x0 - 56.0, 2),
        width_bp=width,
        font_size_pt=9.5,
        font_size_source="char_pitch",
        baseline_pitch_pt=pitch,
        first_line_indent_em=0.0,
        line_count=len(region_lines),
        full_line_count=len(region_lines),
        evidence_line_ids=ev_ids,
        style_id="quote",
        reliable=True,
        differs_from_body=True,
        sample_text=region_lines[0][:24],
    )
    return page, {"R1": reg}


def _make_pdf_lines_for_region(
    region_lines: list[str],
    *,
    x0: float = 92.0,
    y_start: float = 140.0,
    pitch: float = 16.0,
    width: float = 240.0,
    dx: float = 0.0,
    dy_list: list[float] | None = None,
) -> list[dict]:
    dys = dy_list if dy_list is not None else [0.0] * len(region_lines)
    out = []
    for i, (txt, dy) in enumerate(zip(region_lines, dys, strict=True)):
        y0 = y_start + i * pitch + dy
        out.append({"text": txt, "x0": x0 + dx, "x1": x0 + width + dx, "top": y0, "bottom": y0 + 10.0})
    return out


def test_region_directional_displacement_positive_and_negative_rigid_shifts() -> None:
    """Measure signed dx/dy (render - source; +right/+down, -left/-up) and distinguish rigid shift from spacing."""
    r_lines = [
        "甲乙丙丁戊己庚辛壬癸第一行引文测试",
        "子丑寅卯辰巳午未申酉第二行引文测试",
        "乾坤震巽坎离艮兑天地第三行引文测试",
        "春夏秋冬东南西北四季第四行引文测试",
    ]
    page, regions = _make_region_page(r_lines)
    ir = _blank_ir()

    # Positive shift: right +12pt, down +10pt
    pdf_pos = _make_pdf_lines_for_region(r_lines, dx=12.0, dy_list=[10.0, 10.0, 10.0, 10.0])
    d_pos = compare_layout(ir, ir, page, pdf_pos, regions=regions)
    assert len(d_pos.local_regions) == 1
    lr_pos = d_pos.local_regions[0]
    assert lr_pos.displacement_reliable is True
    assert lr_pos.dx_pt == 12.0
    assert lr_pos.dy_pt == 10.0
    assert lr_pos.within_region_dy_drift_pt == 0.0
    assert lr_pos.displacement_kind == "rigid_shift"
    assert lr_pos.line_match_coverage == 1.0

    # Negative shift: left -9pt, up -11pt
    pdf_neg = _make_pdf_lines_for_region(r_lines, dx=-9.0, dy_list=[-11.0, -11.0, -11.0, -11.0])
    d_neg = compare_layout(ir, ir, page, pdf_neg, regions=regions)
    lr_neg = d_neg.local_regions[0]
    assert lr_neg.displacement_reliable is True
    assert lr_neg.dx_pt == -9.0
    assert lr_neg.dy_pt == -11.0
    assert lr_neg.within_region_dy_drift_pt == 0.0
    assert lr_neg.displacement_kind == "rigid_shift"


def test_region_within_region_vertical_spacing_drift_vs_mixed() -> None:
    """Distinguish internal vertical spacing drift (expanding/compressing) from rigid and mixed shifts."""
    r_lines = [
        "甲乙丙丁戊己庚辛壬癸第一行引文测试",
        "子丑寅卯辰巳午未申酉第二行引文测试",
        "乾坤震巽坎离艮兑天地第三行引文测试",
        "春夏秋冬东南西北四季第四行引文测试",
    ]
    page, regions = _make_region_page(r_lines)
    ir = _blank_ir()

    # Pure expanding vertical spacing drift: top anchored at 0, +3pt/line -> +9pt total drift
    pdf_exp = _make_pdf_lines_for_region(r_lines, dx=0.0, dy_list=[0.0, 3.0, 6.0, 9.0])
    lr_exp = compare_layout(ir, ir, page, pdf_exp, regions=regions).local_regions[0]
    assert lr_exp.displacement_reliable is True
    assert lr_exp.dy_top_pt == 0.0
    assert lr_exp.dy_bottom_pt == 9.0
    assert lr_exp.within_region_dy_drift_pt == 9.0
    assert (lr_exp.within_region_dy_slope or 0.0) > 0.1
    assert lr_exp.displacement_kind == "spacing_drift"

    # Pure compressing vertical spacing drift: top anchored at 0, -2.5pt/line -> -7.5pt total drift
    pdf_cmp = _make_pdf_lines_for_region(r_lines, dx=0.0, dy_list=[0.0, -2.5, -5.0, -7.5])
    lr_cmp = compare_layout(ir, ir, page, pdf_cmp, regions=regions).local_regions[0]
    assert lr_cmp.displacement_reliable is True
    assert lr_cmp.within_region_dy_drift_pt == -7.5
    assert (lr_cmp.within_region_dy_slope or 0.0) < -0.1
    assert lr_cmp.displacement_kind == "spacing_drift"

    # Mixed: shifted down +10pt at top AND expanding +9pt within region
    pdf_mix = _make_pdf_lines_for_region(r_lines, dx=0.0, dy_list=[10.0, 13.0, 16.0, 19.0])
    lr_mix = compare_layout(ir, ir, page, pdf_mix, regions=regions).local_regions[0]
    assert lr_mix.displacement_reliable is True
    assert lr_mix.dy_top_pt == 10.0
    assert lr_mix.within_region_dy_drift_pt == 9.0
    assert lr_mix.displacement_kind == "mixed_shift_and_spacing"


def test_region_displacement_weak_evidence_ambiguity_and_overflow() -> None:
    """Weak coverage, duplicate ambiguity, order conflict, and overflow must mark displacement unreliable."""
    r_lines = [
        "甲乙丙丁戊己庚辛壬癸第一行引文测试",
        "子丑寅卯辰巳午未申酉第二行引文测试",
        "乾坤震巽坎离艮兑天地第三行引文测试",
        "春夏秋冬东南西北四季第四行引文测试",
    ]
    page, regions = _make_region_page(r_lines)
    ir = _blank_ir()

    # Weak evidence: only 1 of 4 lines present in PDF
    pdf_weak = _make_pdf_lines_for_region(r_lines[:1], dx=14.0, dy_list=[12.0])
    lr_weak = compare_layout(ir, ir, page, pdf_weak, regions=regions).local_regions[0]
    assert lr_weak.matched_lines == 1
    assert lr_weak.line_match_coverage == 0.25
    assert lr_weak.displacement_reliable is False
    assert lr_weak.displacement_kind == "unreliable"

    # Duplicate/ambiguous lines in PDF
    pdf_dup = _make_pdf_lines_for_region(r_lines, dx=10.0, dy_list=[10.0, 10.0, 10.0, 10.0]) * 2
    lr_dup = compare_layout(ir, ir, page, pdf_dup, regions=regions).local_regions[0]
    assert lr_dup.displacement_reliable is False
    assert lr_dup.displacement_kind == "unreliable"

    # Overflow (page_count=2)
    pdf_ok = _make_pdf_lines_for_region(r_lines, dx=10.0, dy_list=[10.0, 10.0, 10.0, 10.0])
    lr_ov = compare_layout(ir, ir, page, pdf_ok, page_count=2, regions=regions).local_regions[0]
    assert lr_ov.displacement_reliable is False
    assert lr_ov.displacement_kind == "unreliable"


@dataclass
class _DummyBlock:
    role: str
    text: str
    refs: list[str] = field(default_factory=list)


def test_region_block_feedback_and_stage3_soft_prompt_formatting() -> None:
    """Associate directional region metrics to B<n> blocks and emit safe Stage 3 soft hints only when reliable."""
    r_lines = [
        "甲乙丙丁戊己庚辛壬癸第一行引文测试",
        "子丑寅卯辰巳午未申酉第二行引文测试",
        "乾坤震巽坎离艮兑天地第三行引文测试",
        "春夏秋冬东南西北四季第四行引文测试",
    ]
    page, regions = _make_region_page(r_lines)
    ir = _blank_ir()

    blocks = [
        _DummyBlock(role="paragraph", text="前置正文段落与局部区域内容完全不同。"),
        _DummyBlock(role="paragraph", text="\n".join(r_lines), refs=[]),
    ]

    # 1) Reliable rigid shift associated to B2 -> soft hint explains whole-region shift direction
    pdf_shift = _make_pdf_lines_for_region(r_lines, dx=12.0, dy_list=[-8.0, -8.0, -8.0, -8.0])
    delta_shift = compare_layout(ir, ir, page, pdf_shift, regions=regions)
    fb_shift = associate_regions_to_blocks(
        blocks, regions, page, local_metrics=delta_shift.local_regions, page_count=1
    )
    assert len(fb_shift) == 1
    item = fb_shift[0]
    assert item.status == "associated"
    assert item.matched_block_ids == ["B2"]
    assert item.dx_pt == 12.0 and item.dy_pt == -8.0
    assert item.displacement_reliable is True
    assert item.displacement_kind == "rigid_shift"
    prompt_shift = format_region_block_feedback(fb_shift)
    assert "[R1] associated blocks=['B2']" in prompt_shift
    assert "dx=+12.0pt" in prompt_shift and "dy=-8.0pt" in prompt_shift
    assert "whole-region shift (right/up" in prompt_shift

    # 2) Reliable spacing drift associated to B2 -> soft hint distinguishes vertical spacing drift
    pdf_drift = _make_pdf_lines_for_region(r_lines, dx=0.0, dy_list=[0.0, 3.0, 6.0, 9.0])
    delta_drift = compare_layout(ir, ir, page, pdf_drift, regions=regions)
    fb_drift = associate_regions_to_blocks(
        blocks, regions, page, local_metrics=delta_drift.local_regions, page_count=1
    )
    prompt_drift = format_region_block_feedback(fb_drift)
    assert "kind=spacing_drift" in prompt_drift
    assert "within-region vertical spacing drift (expanding)" in prompt_drift

    # 3) Overflow suppresses directional soft hint even if local_metrics had dx/dy
    fb_ov = associate_regions_to_blocks(
        blocks,
        regions,
        page,
        local_metrics=delta_shift.local_regions,
        page_count=2,
        overflow_comparable_only=True,
    )
    assert fb_ov[0].overflow_evidence is True
    assert fb_ov[0].displacement_reliable is False
    assert fb_ov[0].displacement_kind == "unreliable"
    prompt_ov = format_region_block_feedback(fb_ov)
    assert "overflow=true" in prompt_ov
    assert "soft_hint=" not in prompt_ov

    # 4) Weak evidence / abstained entry emits no misleading directional instruction
    abstained = RegionBlockFeedback(
        region_id="R1",
        status="abstained",
        abstain_reason="weak_evidence",
        measured_left_offset_bp=36.0,
        measured_width_bp=240.0,
        dx_pt=12.0,
        dy_pt=-8.0,
        displacement_reliable=False,
        displacement_kind="unreliable",
    )
    prompt_abs = format_region_block_feedback([abstained])
    assert "abstained (reason=weak_evidence" in prompt_abs
    assert "soft_hint=" not in prompt_abs

    # 5) Legacy construction without new fields remains backward-compatible
    legacy_lr = LocalRegionMetrics(region_id="R1", eligible_breaks=3, preserved_breaks=3)
    assert legacy_lr.displacement_reliable is False and legacy_lr.displacement_kind == "unreliable"
    legacy_fb = RegionBlockFeedback(
        region_id="R1",
        status="associated",
        matched_block_ids=["B2"],
        measured_left_offset_bp=0.0,
        measured_width_bp=200.0,
    )
    assert legacy_fb.dx_pt is None and legacy_fb.displacement_reliable is False


def test_prefer_candidate_exact_matched_set_and_content_protection_on_overflow_reduction() -> None:
    """Require exact matched source-char set for P50/P95 comparison and block formula/figure loss on overflow reduction."""
    ir = _blank_ir()

    # 1) 80 source chars: losing even 1 matched char (79 vs 80) cannot profit from lower P50/P95
    cp_80 = CharPositionMetrics(
        source_chars=80,
        matched_chars=80,
        match_coverage=1.0,
        p50_pt=20.0,
        p95_pt=25.0,
        source_char_position_kind="measured",
        char_centers_estimated=False,
        matched_source_spans=[(0, 80)],
    )
    cp_79 = CharPositionMetrics(
        source_chars=80,
        matched_chars=79,
        match_coverage=round(79 / 80, 4),
        p50_pt=0.0,
        p95_pt=0.0,
        source_char_position_kind="measured",
        char_centers_estimated=False,
        matched_source_spans=[(0, 79)],
    )
    sel_drop1, reason_drop1 = _prefer_candidate_with_reason(
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_79)),
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_80)),
    )
    assert sel_drop1 is False and reason_drop1 == "position_not_comparable_match_loss"

    # 2) 80 source chars: same matched count (79) but swapped 1 char ([(1, 80)] vs [(0, 79)]) cannot compare
    cp_79_inc = cp_79.model_copy(update={"p50_pt": 20.0, "p95_pt": 25.0, "matched_source_spans": [(0, 79)]})
    cp_79_swap = cp_79.model_copy(update={"p50_pt": 0.0, "p95_pt": 0.0, "matched_source_spans": [(1, 80)]})
    sel_swap, reason_swap = _prefer_candidate_with_reason(
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_79_swap)),
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_79_inc)),
    )
    assert sel_swap is False and reason_swap == "position_not_comparable_matched_set"

    # 3) Equivalent merged spans ([(0, 40), (40, 79)] == [(0, 79)]) ARE comparable
    cp_79_split = cp_79.model_copy(update={"matched_source_spans": [(0, 40), (40, 79)]})
    sel_same, reason_same = _prefer_candidate_with_reason(
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_79_split)),
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_79_inc)),
    )
    assert sel_same is True and reason_same == "position_p50_improved"

    # 4) Invalid spans or count-vs-span mismatch must be rejected
    cp_79_bad_cnt = cp_79.model_copy(update={"matched_source_spans": [(0, 78)]})
    sel_cnt, reason_cnt = _prefer_candidate_with_reason(
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_79_bad_cnt)),
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_79_inc)),
    )
    assert sel_cnt is False and reason_cnt == "position_not_comparable_matched_set"

    cp_80_oob = cp_80.model_copy(update={"p50_pt": 0.0, "p95_pt": 0.0, "matched_source_spans": [(0, 81)]})
    sel_oob, reason_oob = _prefer_candidate_with_reason(
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_80_oob)),
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_80)),
    )
    assert sel_oob is False and reason_oob == "position_not_comparable_matched_set"

    # 5) Legacy data without spans: allowed ONLY when both sides are 100% full match
    cp_legacy_full_inc = cp_80.model_copy(update={"matched_source_spans": []})
    cp_legacy_full_cand = cp_80.model_copy(update={"p50_pt": 0.0, "p95_pt": 0.0, "matched_source_spans": []})
    sel_leg_ok, reason_leg_ok = _prefer_candidate_with_reason(
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_legacy_full_cand)),
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_legacy_full_inc)),
    )
    assert sel_leg_ok is True and reason_leg_ok == "position_p50_improved"

    cp_legacy_part_inc = cp_79_inc.model_copy(update={"matched_source_spans": []})
    cp_legacy_part_cand = cp_79.model_copy(update={"matched_source_spans": []})
    sel_leg_no, reason_leg_no = _prefer_candidate_with_reason(
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_legacy_part_cand)),
        _make_tel(LayoutDelta(source=ir, render=ir, char_pos=cp_legacy_part_inc)),
    )
    assert sel_leg_no is False and reason_leg_no == "position_not_comparable_matched_set"

    # 6) Reducing page_count (2 -> 1) must still be rejected if missing_formulas grows or figure_recall drops
    base_layout = LayoutDelta(source=ir, render=ir)
    inc_ov = _make_tel(base_layout, page_count=2, missing_formulas=[], figure_recall=1.0)
    cand_drop_formula = _make_tel(base_layout, page_count=1, missing_formulas=["a^2 + b^2 = c^2"], figure_recall=1.0)
    sel_mf, reason_mf = _prefer_candidate_with_reason(cand_drop_formula, inc_ov)
    assert sel_mf is False and reason_mf == "content_regressed"

    cand_drop_fig = _make_tel(base_layout, page_count=1, missing_formulas=[], figure_recall=0.5)
    sel_fr, reason_fr = _prefer_candidate_with_reason(cand_drop_fig, inc_ov)
    assert sel_fr is False and reason_fr == "content_regressed"


def test_region_displacement_requires_reliable_region_and_rejects_cross_region_duplicates() -> None:
    """Unreliable regions and cross-region duplicate source texts must abandon directional evidence."""
    r_lines = [
        "甲乙丙丁戊己庚辛壬癸第一行引文测试",
        "子丑寅卯辰巳午未申酉第二行引文测试",
        "乾坤震巽坎离艮兑天地第三行引文测试",
        "春夏秋冬东南西北四季第四行引文测试",
    ]
    ir = _blank_ir()

    # 1) reg.reliable=False must mark displacement unreliable even on clean 100% matched shift
    page_unrel, regions_unrel = _make_region_page(r_lines)
    regions_unrel["R1"] = regions_unrel["R1"].model_copy(update={"reliable": False})
    pdf_shift = _make_pdf_lines_for_region(r_lines, dx=10.0, dy_list=[8.0, 8.0, 8.0, 8.0])
    lr_unrel = compare_layout(ir, ir, page_unrel, pdf_shift, regions=regions_unrel).local_regions[0]
    assert lr_unrel.displacement_reliable is False
    assert lr_unrel.displacement_kind == "unreliable"

    # 2) Two source regions R1 and R2 with identical line text, rendered PDF has only 1 copy -> both unreliable
    src_lines = []
    r1_ids: list[str] = []
    r2_ids: list[str] = []
    for i, txt in enumerate(r_lines):
        y1 = 120.0 + i * 16.0
        lid1 = f"R1L{i + 1}"
        r1_ids.append(lid1)
        src_lines.append(
            {
                "line_id": lid1,
                "text": txt,
                "source_bbox_bp": [92.0, y1, 332.0, y1 + 10.0],
                "baseline_y_bp": y1 + 10.0,
                "style_id": "quote",
            }
        )
    for i, txt in enumerate(r_lines):
        y2 = 280.0 + i * 16.0
        lid2 = f"R2L{i + 1}"
        r2_ids.append(lid2)
        src_lines.append(
            {
                "line_id": lid2,
                "text": txt,
                "source_bbox_bp": [92.0, y2, 332.0, y2 + 10.0],
                "baseline_y_bp": y2 + 10.0,
                "style_id": "quote",
            }
        )
    dup_page = {"page_number": 1, "width_bp": 420.0, "height_bp": 600.0, "lines": src_lines}
    reg_base = regions_unrel["R1"].model_copy(update={"reliable": True})
    dup_regions = {
        "R1": reg_base.model_copy(
            update={"region_id": "R1", "bbox_bp": (92.0, 120.0, 332.0, 178.0), "evidence_line_ids": r1_ids}
        ),
        "R2": reg_base.model_copy(
            update={"region_id": "R2", "bbox_bp": (92.0, 280.0, 332.0, 338.0), "evidence_line_ids": r2_ids}
        ),
    }
    pdf_single = _make_pdf_lines_for_region(r_lines, y_start=120.0, dx=0.0, dy_list=[0.0, 0.0, 0.0, 0.0])
    dup_delta = compare_layout(ir, ir, dup_page, pdf_single, regions=dup_regions)
    assert len(dup_delta.local_regions) == 2
    for lr in dup_delta.local_regions:
        assert lr.displacement_reliable is False
        assert lr.displacement_kind == "unreliable"

    # 3) Near-duplicate OCR across R1/R2 competing for the same rendered PDF lines -> both unreliable
    r_lines_noisy = [f"{txt[:-1]}验" for txt in r_lines]
    src_lines_fuzzy = list(src_lines[:4])
    for i, txt in enumerate(r_lines_noisy):
        y2 = 280.0 + i * 16.0
        src_lines_fuzzy.append(
            {
                "line_id": f"R2L{i + 1}",
                "text": txt,
                "source_bbox_bp": [92.0, y2, 332.0, y2 + 10.0],
                "baseline_y_bp": y2 + 10.0,
                "style_id": "quote",
            }
        )
    fuzzy_page = {"page_number": 1, "width_bp": 420.0, "height_bp": 600.0, "lines": src_lines_fuzzy}
    fuzzy_delta = compare_layout(ir, ir, fuzzy_page, pdf_single, regions=dup_regions)
    assert len(fuzzy_delta.local_regions) == 2
    for lr in fuzzy_delta.local_regions:
        assert lr.displacement_reliable is False
        assert lr.displacement_kind == "unreliable"
