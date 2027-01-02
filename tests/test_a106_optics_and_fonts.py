"""Synthetic unit tests for A10.6 multi-paragraph optics, A10.7 debiased font search, and joint formula clearance."""

import numpy as np
import pytest

from bookrecon.solver.imprint import Impression
from bookrecon.solver.paragraph_optics import ParagraphOptics, diagnose_stream_optics
from scripts.audits.a10.inverse import Style, protect_with_halo
from scripts.audits.a10.joint import search
from scripts.audits.a10.optical_fit import multi_frame_corrections
from scripts.audits.a10.ownership import clearance


def _draw_lines(lines_x0_x1, *, pitch_px=32, line_h=20, width_px=520, top=16):
    h = top + len(lines_x0_x1) * pitch_px + 20
    img = np.full((h, width_px), 255, dtype=np.uint8)
    for i, (a, b) in enumerate(lines_x0_x1):
        y = top + i * pitch_px
        img[y : y + line_h, a:b] = 0
    return img


def test_block_optics_multi_paragraph_and_continuation():
    # Para 0: flush-left continuation (4 lines, short tail)
    # Para 1: indented +48px = 24pt at scale=2 (4 lines, short tail)
    # Para 2: indented +48px = 24pt at scale=2 (4 lines, short tail)
    lines = [
        (20, 420),
        (20, 420),
        (20, 420),
        (20, 210),
        (68, 420),
        (20, 420),
        (20, 420),
        (20, 260),
        (68, 420),
        (20, 420),
        (20, 420),
        (20, 180),
    ]
    img = _draw_lines(lines, pitch_px=32, line_h=20, width_px=460)
    blk = ParagraphOptics.measure_block(img, 2.0, 16.0)
    shifted = ParagraphOptics.measure_block(np.roll(img, (6, 8), axis=(0, 1)), 2.0, 16.0)
    assert blk.paragraph_count == 3
    assert len(blk.paragraphs) == 3
    assert blk.flush_count == 1
    assert len(blk.indented_offsets) == 2
    assert blk.indented_offsets == pytest.approx((24.0, 24.0), abs=0.5)
    assert blk.first_paragraph_indent == pytest.approx(0.0, abs=0.5)
    assert blk.body_width == pytest.approx(200.0, abs=0.5)
    assert blk.pitch == pytest.approx(16.0, abs=0.2)
    assert not blk.wrap_shifted
    assert blk.body_width == pytest.approx(shifted.body_width, abs=1e-6)
    assert blk.indented_offsets == pytest.approx(shifted.indented_offsets, abs=1e-6)
    assert blk.pitch == pytest.approx(shifted.pitch, abs=1e-6)


def test_block_optics_distinguishes_wrap_shift_from_paragraph_indent():
    # Top 3 lines shifted right by 60px (30pt) due to a left-side inset/wrap,
    # followed by 4 full-width lines. Must NOT be misclassified as paragraph indent.
    lines = [
        (80, 420),
        (80, 420),
        (80, 420),
        (20, 420),
        (20, 420),
        (20, 420),
        (20, 220),
    ]
    img = _draw_lines(lines, pitch_px=32, line_h=20, width_px=460)
    blk = ParagraphOptics.measure_block(img, 2.0, 16.0)
    assert blk.wrap_shifted is True
    issues = diagnose_stream_optics(
        [blk],
        [blk],
        stream_first=1,
        stream_style="plain",
        stream_starts=[1],
        first_row_id=1,
        declared_paragraphs=1,
        em_pt=12.0,
    )
    assert not any(i["issue"] == "plain_blocks_indent" for i in issues)


def test_diagnose_stream_optics_catches_plain_blocks_indent_and_over_indented_opening():
    scan_lines = [
        (20, 420),
        (20, 420),
        (20, 420),
        (20, 200),
        (68, 420),
        (20, 420),
        (20, 420),
        (20, 220),
    ]
    plain_trial_lines = [
        (20, 420),
        (20, 420),
        (20, 420),
        (20, 200),
        (20, 420),
        (20, 420),
        (20, 420),
        (20, 220),
    ]
    over_indented_lines = [
        (68, 420),
        (20, 420),
        (20, 420),
        (20, 200),
        (68, 420),
        (20, 420),
        (20, 420),
        (20, 220),
    ]
    scan_blk = ParagraphOptics.measure_block(_draw_lines(scan_lines, width_px=460), 2.0, 16.0)
    plain_blk = ParagraphOptics.measure_block(
        _draw_lines(plain_trial_lines, width_px=460), 2.0, 16.0
    )
    over_blk = ParagraphOptics.measure_block(
        _draw_lines(over_indented_lines, width_px=460), 2.0, 16.0
    )

    plain_issues = diagnose_stream_optics(
        [scan_blk],
        [plain_blk],
        stream_first=2,
        stream_style="plain",
        stream_starts=[2, 6],
        first_row_id=2,
        declared_paragraphs=2,
        em_pt=12.0,
    )
    assert any(i["issue"] == "plain_blocks_indent" for i in plain_issues)

    over_issues = diagnose_stream_optics(
        [scan_blk],
        [over_blk],
        stream_first=2,
        stream_style="indented",
        stream_starts=[2, 6],
        first_row_id=2,
        declared_paragraphs=2,
        em_pt=12.0,
    )
    assert any(i["issue"] == "opening_over_indented" for i in over_issues)


def test_multi_frame_corrections_pools_across_frames_and_respects_plain_vs_indented():
    scan_img = _draw_lines(
        [(68, 400), (20, 400), (20, 400), (20, 210)], pitch_px=34, line_h=20, width_px=460
    )
    trial_img = _draw_lines(
        [(60, 412), (20, 412), (20, 412), (20, 198)], pitch_px=32, line_h=20, width_px=460
    )
    s_blk = ParagraphOptics.measure_block(scan_img, 2.0, 16.5)
    t_blk = ParagraphOptics.measure_block(trial_img, 2.0, 16.5)
    base = Style(12.0, 16.0, 0.0, width=0.0, indent=2.0)

    # Plain stream must NOT change indent, and width-unresponsive frame must NOT change width.
    plain_props = list(
        multi_frame_corrections(
            [
                {
                    "scan": s_blk,
                    "trial": t_blk,
                    "responds_to_width": False,
                    "indented_style": False,
                    "tail_symbols": [10],
                }
            ],
            base,
        )
    )
    assert plain_props
    assert all(p.width == 0.0 for p in plain_props)
    assert any(p.pitch > base.pitch for p in plain_props)

    # Indented + width-responsive stream proposes narrower width, taller pitch, and larger indent.
    ind_props = list(
        multi_frame_corrections(
            [
                {
                    "scan": s_blk,
                    "trial": t_blk,
                    "responds_to_width": True,
                    "indented_style": True,
                    "tail_symbols": [10],
                }
            ],
            base,
        )
    )
    assert any(p.width < 0 and p.pitch > base.pitch and p.indent > base.indent for p in ind_props)


def test_imprint_debiased_loss_penalizes_overheavy_stroke_density():
    # Thin-stroke synthetic scan vs matching thin render vs artificially thickened render.
    scan = np.full((120, 220), 250, dtype=np.uint8)
    for y in (20, 45, 70, 95):
        for x in range(20, 190, 14):
            scan[y : y + 12, x : x + 2] = 20
            scan[y : y + 2, x : x + 8] = 20
    heavy = np.full_like(scan, 250)
    for y in (20, 45, 70, 95):
        for x in range(20, 190, 14):
            heavy[y : y + 12, x : x + 6] = 20
            heavy[y : y + 6, x : x + 10] = 20

    obs = Impression.observe(scan, [(10, 10, 210, 115)], 14.0)
    m_thin = obs.compare(scan)
    m_heavy = obs.compare(heavy)
    assert m_heavy["density_ratio"] > 1.5
    assert m_thin["debiased_loss"] < m_heavy["debiased_loss"]
    assert m_thin["edge_sim"] > m_heavy["edge_sim"]


def test_protect_with_halo_allows_blank_paper_overhang_and_blocks_neighbor_ink():
    before = np.full((90, 90, 3), 255, dtype=np.uint8)
    control_other = before.copy()
    # Non-active heading ink at row 14 (just 1px above box y=10pt -> 15px).
    control_other[14, 25:30] = 30
    before[14, 25:30] = 30

    box = [10, 10, 40, 40]  # at 1.5x -> [15..61, 15..61]
    # 1px ascender overhang onto pure white paper at row 14, col 40 (away from heading ink).
    after_blank_halo = before.copy()
    after_blank_halo[14, 40] = 80
    assert protect_with_halo(before, after_blank_halo, [box], control_other, halo_px=2) == 0

    # Same 1px change landing on non-active heading ink -> MUST be rejected!
    after_hit_ink = before.copy()
    after_hit_ink[14, 27] = 180
    assert protect_with_halo(before, after_hit_ink, [box], control_other, halo_px=2) == 1

    # Change 5px outside active box even on blank paper -> MUST be rejected!
    after_far = before.copy()
    after_far[8, 40] = 80
    assert protect_with_halo(before, after_far, [box], control_other, halo_px=2) == 1


def test_joint_search_family_diverse_protects_competing_families():
    origin = Style(12.0, 18.0, 0.0, family="FamB", weight=400)
    seeds = [
        Style(12.0, 18.0, 0.0, family="FamA", weight=500),
        Style(12.0, 18.0, 0.0, family="FamA", weight=700),
    ]

    def evaluate(s):
        # FamA starts lower at width=0 (0.40) but cannot improve below 0.38.
        # FamB starts worse at width=0 (0.55) but reaches 0.15 near width=-10.
        if s.family == "FamA":
            val = 0.40 - 0.002 * min(abs(s.width), 10.0)
        else:
            val = 0.15 + 0.004 * (s.width + 10.0) ** 2
        return [val], [round(s.width)], True

    # Without family diversity, both slots of diverse()[:2] go to FamA 500 & 700, starving FamB!
    legacy_best, _ = search(origin, seeds, evaluate, budget=60, family_diverse=False)
    diverse_best, stats = search(origin, seeds, evaluate, budget=60, family_diverse=True)
    assert legacy_best.family == "FamA"
    assert diverse_best.family == "FamB"
    assert diverse_best.width < -5.0
    assert stats["probes"] <= 60


def test_clearance_allows_only_explicitly_named_involved_neighbors():
    ink = np.zeros((12, 18), dtype=bool)
    # R1 = [0..4, 0..6] -> px [0..7, 0..10]
    # R2 = [4..8, 0..6] -> px [6..13, 0..10]
    # R3 = [8..10, 0..6] -> px [12..16, 0..10]
    # R4 = [10..12, 0..6] -> px [15..19, 0..10]
    rects = [
        ("R1", [0, 0, 4, 6]),
        ("R2", [4, 0, 8, 6]),
        ("R3", [8, 0, 10, 6]),
        ("R4", [10, 0, 12, 6]),
    ]
    ink[2:5, 8:11] = True  # 9px inside R2
    ink[2:4, 13:15] = True  # 4px inside R3

    default_mask, neighbors = clearance(ink, rects, {1})
    assert not default_mask.any()
    assert neighbors == {"R2": 9, "R3": 4}

    # Explicitly authorizing R2 clears ONLY R2's 9px while keeping R3 strictly excluded.
    mask_r2, _ = clearance(ink, rects, {1}, cleared_neighbors={2})
    assert int(mask_r2.sum()) == 9
    assert not mask_r2[2:4, 13:15].any()

    # Uninvolved neighbor R4 must be rejected.
    with pytest.raises(ValueError, match="no old formula overhang"):
        clearance(ink, rects, {1}, cleared_neighbors={4})

    # Owned formula region must be rejected.
    with pytest.raises(ValueError, match="owned"):
        clearance(ink, rects, {1}, cleared_neighbors={1})


def test_protect_with_halo_respects_tinted_background_panels():
    from types import SimpleNamespace

    panel_rgb = (215, 230, 250)  # #d7e6fa
    before = np.full((90, 90, 3), 255, dtype=np.uint8)
    before[10:80, 10:80] = panel_rgb
    control_other = before.copy()
    # Non-active rule inside panel at row 14 cols 20..30.
    control_other[14, 20:30] = (60, 60, 60)
    before[14, 20:30] = (60, 60, 60)

    surfaces = [("panels1", SimpleNamespace(box=[6.0, 6.0, 54.0, 54.0], fill="#d7e6fa"))]
    box = [10, 10, 40, 40]

    # 1px ascender overhang onto tinted panel surface (away from rule) -> allowed (0 violations).
    after_panel_halo = before.copy()
    after_panel_halo[14, 40] = (80, 90, 110)
    assert protect_with_halo(before, after_panel_halo, [box], control_other, 2, surfaces) == 0

    # Same 1px overhang hitting non-active rule inside panel -> strictly blocked!
    after_hit_rule = before.copy()
    after_hit_rule[14, 25] = (120, 120, 120)
    assert protect_with_halo(before, after_hit_rule, [box], control_other, 2, surfaces) == 1


def test_measure_line_band_height_handles_wrapped_headers():
    from scripts.audits.a10.roles import measure_line_band_height

    one_line = np.full((60, 240), 255, dtype=np.uint8)
    one_line[15:30, 20:200] = 20  # 15px = 10pt at scale=1.5
    h1, n1 = measure_line_band_height(one_line, scale=1.5)
    assert n1 == 1 and h1 == pytest.approx(10.0, abs=0.2)

    two_lines = np.full((90, 240), 255, dtype=np.uint8)
    two_lines[10:28, 20:210] = 20  # 18px = 12pt
    two_lines[40:58, 20:140] = 20  # 18px = 12pt
    h2, n2 = measure_line_band_height(two_lines, scale=1.5)
    assert n2 == 2 and h2 == pytest.approx(12.0, abs=0.2)


def test_resolve_neighbor_slots_maps_coalesced_region_ids():
    from types import SimpleNamespace

    from scripts.audits.a10.ownership import _resolve_neighbor_slots

    graph = SimpleNamespace(
        composition=SimpleNamespace(
            streams=[
                SimpleNamespace(order=[3, 4]),
                SimpleNamespace(order=[6]),
                SimpleNamespace(order=[11, 12, 13]),
            ]
        )
    )
    resolved = _resolve_neighbor_slots(graph, {}, {"R3", "R6", "R11"}, {4, 12})
    assert resolved == {3, 11}


def test_true_layout_collisions_excludes_legal_cjk_punctuation_kerning_only():
    from scripts.audits.a10.inverse import _true_layout_collisions

    # Legal GB/T 15834 same-baseline full-width comma followed by Hanzi at dx = 0.55 em.
    legal_punct = [
        {"text": "，", "x0": 100.0, "x1": 112.0, "top": 50.0, "bottom": 62.0},
        {"text": "人", "x0": 106.6, "x1": 118.6, "top": 50.0, "bottom": 62.0},
    ]
    assert _true_layout_collisions(legal_punct) == 0

    # Legal opening guillemet preceded by Hanzi or narrow ASCII '(' (ink sits in right half of 《).
    legal_open = [
        {"text": "华", "x0": 100.0, "x1": 112.0, "top": 50.0, "bottom": 62.0},
        {"text": "《", "x0": 106.6, "x1": 118.6, "top": 50.0, "bottom": 62.0},
    ]
    assert _true_layout_collisions(legal_open) == 0
    legal_ascii_open = [
        {"text": "(", "x0": 95.6, "x1": 100.3, "top": 50.0, "bottom": 62.0},
        {"text": "《", "x0": 96.3, "x1": 109.2, "top": 50.0, "bottom": 62.0},
    ]
    assert _true_layout_collisions(legal_ascii_open) == 0

    # True collision between two Hanzi chars on the same line MUST still be caught!
    real_horiz = [
        {"text": "人", "x0": 100.0, "x1": 112.0, "top": 50.0, "bottom": 62.0},
        {"text": "民", "x0": 106.0, "x1": 118.0, "top": 50.0, "bottom": 62.0},
    ]
    assert _true_layout_collisions(real_horiz) == 1

    # True vertical line-to-line overlap involving punctuation MUST still be caught!
    real_vert = [
        {"text": "，", "x0": 100.0, "x1": 112.0, "top": 50.0, "bottom": 62.0},
        {"text": "人", "x0": 102.0, "x1": 114.0, "top": 54.0, "bottom": 66.0},
    ]
    assert _true_layout_collisions(real_vert) == 1


def test_clearance_error_reports_valid_overhanging_neighbor_ids():
    ink = np.zeros((12, 18), dtype=bool)
    rects = [
        ("R1", [0, 0, 4, 6]),
        ("R7", [4, 0, 8, 6]),
        ("R9", [8, 0, 10, 6]),
        ("R4", [10, 0, 12, 6]),
    ]
    ink[2:5, 8:11] = True  # inside R7
    ink[2:4, 13:15] = True  # inside R9
    with pytest.raises(ValueError, match=r"\[7, 9\]"):
        clearance(ink, rects, {1}, cleared_neighbors={4})


def test_priority_families_receive_sweeps_even_with_worse_initial_loss():
    origin = Style(12.0, 18.0, 0.0, family="FamPriority", weight=400)
    seeds = [
        Style(12.0, 18.0, 0.0, family="FamNoise1", weight=400),
        Style(12.0, 18.0, 0.0, family="FamNoise2", weight=400),
        Style(12.0, 18.0, 0.0, family="FamNoise3", weight=400),
        Style(12.0, 18.0, 0.0, family="FamNoise4", weight=400),
    ]

    def evaluate(s):
        if s.family == "FamPriority":
            # Worse at width=0 (0.60), far better once width reaches -10 (0.12).
            val = 0.12 + 0.0048 * (s.width + 10.0) ** 2
        else:
            val = 0.42 - 0.001 * min(abs(s.width), 5.0)
        return [val], [round(s.width)], True

    best, stats = search(
        origin,
        seeds,
        evaluate,
        budget=80,
        family_diverse=True,
        priority_families=("FamPriority",),
    )
    assert best.family == "FamPriority"
    assert best.width < -5.0
    assert stats["probes"] <= 80


def test_banner_label_prepends_clean_header_strip():
    from scripts.audits.a10.ballot import _banner_label

    crop = np.full((80, 200, 3), 255, dtype=np.uint8)
    labeled = _banner_label(crop, "CANDIDATE 2")
    assert labeled.shape == (120, 200, 3)
    # Original crop preserved verbatim below the 40px header strip.
    assert np.array_equal(labeled[40:], crop)
    # Header strip contains dark rendered text and divider line.
    assert labeled[:40].min() < 60


def test_multi_frame_corrections_filters_ragged_frames_and_proposes_line_count_advance():
    from bookrecon.solver.paragraph_optics import BlockOptics

    # Justified prose block with 28 scan lines vs 26 trial lines at matched width.
    scan_prose = BlockOptics(
        paragraphs=(),
        paragraph_count=3,
        body_width=450.0,
        pitch=22.6,
        indented_offsets=(28.0,),
        flush_count=0,
        first_paragraph_indent=28.0,
        total_bands=28,
        ink_height=13.5,
        ink_area=10000.0,
        wrap_shifted=False,
        justified_ratio=0.92,
    )
    trial_prose = BlockOptics(
        paragraphs=(),
        paragraph_count=3,
        body_width=450.0,
        pitch=22.6,
        indented_offsets=(28.0,),
        flush_count=0,
        first_paragraph_indent=28.0,
        total_bands=26,
        ink_height=13.5,
        ink_area=10000.0,
        wrap_shifted=False,
        justified_ratio=0.92,
    )
    # Ragged short poem frame that must NOT distort prose width/pitch.
    scan_poem = BlockOptics(
        paragraphs=(),
        paragraph_count=4,
        body_width=290.0,
        pitch=25.2,
        indented_offsets=(),
        flush_count=4,
        first_paragraph_indent=0.0,
        total_bands=12,
        ink_height=15.5,
        ink_area=5000.0,
        wrap_shifted=False,
        justified_ratio=0.55,
    )
    trial_poem = BlockOptics(
        paragraphs=(),
        paragraph_count=4,
        body_width=430.0,
        pitch=22.6,
        indented_offsets=(),
        flush_count=4,
        first_paragraph_indent=0.0,
        total_bands=12,
        ink_height=13.5,
        ink_area=5000.0,
        wrap_shifted=False,
        justified_ratio=0.55,
    )
    base = Style(pt=14.0, pitch=22.6, tracking=-0.3, width=-24.0, weight=600, family="Serif", indent=2.0)
    obs = [
        {
            "scan": scan_prose,
            "trial": trial_prose,
            "responds_to_width": True,
            "width_fill_ratio": 0.94,
            "indented_style": True,
        },
        {
            "scan": scan_poem,
            "trial": trial_poem,
            "responds_to_width": True,
            "width_fill_ratio": 0.66,
            "indented_style": False,
        },
    ]
    proposals = list(multi_frame_corrections(obs, base))
    # Width must stay near -24.0 (NOT dragged by -140pt from poem!), and at least one
    # proposal increases tracking or pt to recover the 28-line vertical span.
    assert all(abs(p.width - base.width) < 1.0 for p in proposals)
    assert any(p.tracking > base.tracking + 0.3 or p.pt > base.pt + 0.3 for p in proposals)
