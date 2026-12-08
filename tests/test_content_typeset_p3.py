"""Tests for P3 (S5 grid-constrained decoding & layout consistency + S6 clreq PDF compilation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bookrecon.content.decoder import (
    RawLineBox,
    WordSlot,
    assemble_physical_lines,
    decode_page_array,
)
from bookrecon.content.lattice import RenderCompareScorer
from bookrecon.forward import apply_degradation
from bookrecon.glyphs.retrieve import (
    discover_cjk_fonts,
    render_candidate_glyph_4x,
)
from bookrecon.program import (
    BookProgram,
    BookSpecV2,
    DegradationParams,
    FontRef,
    GridSpec,
    LeadingRule,
    SizeCode,
    StyleV2,
)
from bookrecon.typeset import (
    compile_and_render_book_program,
    measure_line_layout,
)


def test_clreq_layout_consistency_detects_missing_char_and_kinsoku():
    size_bp = 10.5
    # 20 CJK chars -> 20 * 10.5 = 210 bp exact
    good = "在传统活字与照相排字工艺演进的过程中，书"
    an_ok = measure_line_layout(good, size_bp, profile_name="ctex", target_width_bp=20 * size_bp)
    assert an_ok.layout_consistent is True
    assert abs(an_ok.required_inter_char_em) < 0.05

    # Dropping 2 characters breaks justification consistency!
    short = good[:-2]
    an_bad = measure_line_layout(short, size_bp, profile_name="ctex", target_width_bp=20 * size_bp)
    assert an_bad.layout_consistent is False
    assert an_bad.width_residual_em > 1.5

    # Kinsoku check detects forbidden line-start punctuation
    bad_start = "。读者翻阅一部制作精良的中文典籍"
    an_k = measure_line_layout(bad_start, size_bp, profile_name="ctex")
    assert any("line_start_forbidden" in v for v in an_k.kinsoku_violations)


def test_physical_line_assembly_merges_split_heading_and_header():
    # Two horizontal segments on the same baseline separated by a \quad gap
    left = RawLineBox(
        words=[
            WordSlot("第", 0.99, 100, 200, 140, 240),
            WordSlot("1", 0.99, 140, 200, 162, 240),
            WordSlot("节", 0.99, 162, 200, 202, 240),
        ],
        x0=100,
        y0=200,
        x1=202,
        y1=240,
        text="第1节",
        mean_conf=0.99,
    )
    right = RawLineBox(
        words=[
            WordSlot("理", 0.99, 260, 201, 300, 241),
            WordSlot("论", 0.99, 300, 201, 340, 241),
            WordSlot("探", 0.99, 340, 201, 380, 241),
            WordSlot("讨", 0.99, 380, 201, 420, 241),
        ],
        x0=260,
        y0=201,
        x1=420,
        y1=241,
        text="理论探讨",
        mean_conf=0.99,
    )
    assembled = assemble_physical_lines([right, left], body_pitch_px=40.0)
    assert len(assembled) == 1
    words, gaps = assembled[0]
    assert "".join(w.char for w in words) == "第1节理论探讨"
    assert len(gaps) == 1
    assert gaps[0][0] == 3  # gap after "第1节"


def test_render_compare_fixes_confused_char_and_halfwidth_punct():
    """Verify S5 forward-domain render-and-compare corrects both visual CJK confusion & ':' -> '：'."""
    fonts = discover_cjk_fonts()
    font = next((f for f in fonts if "FZShuSong" in f.family), fonts[0])
    pitch_px = 42.0
    deg = DegradationParams(sigma_px=0.80, delta_px=0.10, ink_level=25.0, paper_level=245.0, noise_sigma=2.0)

    # Synthesize a crisp scanned line containing "文献摘录：目标未明"
    true_text = "文献摘录：目标未明"
    h, w = 220, 700
    canvas = np.full((h * 2, w * 2), 255, dtype=np.uint8)
    slots_true: list[tuple[str, float, float, float, float]] = []
    x_cur = 80.0
    y_center = 110.0
    for ch in true_text:
        g = render_candidate_glyph_4x(font, ch, round(pitch_px * 2), round(pitch_px * 3))
        assert g is not None
        gs = g.shape[0]
        cx_hi = round((x_cur + 0.5 * pitch_px) * 2)
        cy_hi = round(y_center * 2)
        y0 = cy_hi - gs // 2
        x0 = cx_hi - gs // 2
        patch = np.clip(np.rint((1.0 - g) * 255.0), 0, 255).astype(np.uint8)
        canvas[y0 : y0 + gs, x0 : x0 + gs] = np.minimum(canvas[y0 : y0 + gs, x0 : x0 + gs], patch)
        slots_true.append((ch, x_cur, y_center - 0.5 * pitch_px, x_cur + pitch_px, y_center + 0.5 * pitch_px))
        x_cur += pitch_px

    scan = apply_degradation(canvas, deg, rng=np.random.default_rng(7), supersample=2)

    # Inject 3 OCR errors: '：' -> ':' (high conf 0.98!), '目' -> '日' (conf 0.78), '未' -> '末' (conf 0.78)
    corrupted = [
        ("：", ":", 0.98),
        ("目", "日", 0.78),
        ("未", "末", 0.78),
    ]
    corr_map = {t: (c, cf) for t, c, cf in corrupted}
    words = []
    for ch, x0, y0, x1, y1 in slots_true:
        if ch in corr_map:
            bad_ch, bad_conf = corr_map[ch]
            words.append(WordSlot(bad_ch, bad_conf, x0, y0, x1, y1))
        else:
            words.append(WordSlot(ch, 0.995, x0, y0, x1, y1))

    raw_line = RawLineBox(
        words=words,
        x0=words[0].x0,
        y0=words[0].y0,
        x1=words[-1].x1,
        y1=words[-1].y1,
        text="".join(sl.char for sl in words),
        mean_conf=0.92,
    )
    spec = BookSpecV2(
        scale_pt_per_px=10.5 / pitch_px,
        estimated_dpi=72.0 * pitch_px / 10.5,
        grid=GridSpec(
            n_chars=33,
            leading_rule=LeadingRule(name="15.75pt", leading_pt=15.75),
        ),
        styles={"body": StyleV2(role="body", size=SizeCode(name="五号", size_pt=10.5))},
    )
    scorer = RenderCompareScorer(font=font, pitch_px=pitch_px, degradation=deg)
    dp = decode_page_array(
        scan, page_number=1, spec=spec, scorer=scorer, raw_boxes_override=[raw_line], deskew=False
    )
    assert len(dp.lines) == 1
    assert dp.lines[0].text == true_text, f"Expected {true_text!r}, got {dp.lines[0].text!r}"
    assert len(dp.lines[0].edits) == 3


def test_compile_book_program_produces_zero_raster_searchable_pdf(tmp_path: Path):
    fonts = discover_cjk_fonts()
    font = next((f for f in fonts if "FZShuSong" in f.family), fonts[0])
    spec = BookSpecV2(
        scale_pt_per_px=0.24,
        estimated_dpi=300.0,
        grid=GridSpec(n_chars=33, leading_rule=LeadingRule(name="15.75pt", leading_pt=15.75)),
        punctuation_profile="ctex",
        styles={"body": StyleV2(role="body", size=SizeCode(name="五号", size_pt=10.5))},
    )
    sample_lines = [
        {
            "line_index": 0,
            "style_id": "body",
            "text": "在传统活字与照相排字工艺演进的过程中，书籍版式始终遵循",
            "x_bp": 56.0,
            "baseline_y_bp": 80.0,
            "width_bp": 294.0,
            "justified": True,
            "target_width_bp": 294.0,
            "explicit_gaps": [],
        },
        {
            "line_index": 1,
            "style_id": "body",
            "text": "一套高度凝练的几何与美学规范。",
            "x_bp": 56.0,
            "baseline_y_bp": 95.75,
            "width_bp": 157.5,
            "justified": False,
            "target_width_bp": None,
            "explicit_gaps": [],
        },
    ]
    program = BookProgram(
        source_sha256="0" * 64,
        spec=spec,
        fonts=[FontRef(font_id=font.font_id, kind="library", path=font.path, sha256=font.sha256)],
        content={"pages": [{"page_number": 1, "width_bp": 453.5, "height_bp": 623.6, "lines": sample_lines}]},
    )
    _res, ver = compile_and_render_book_program(program, font, tmp_path / "out", dpi=144)
    assert ver.page_count == 1
    assert ver.total_image_xobjects == 0
    assert ver.text_area_raster_ratio == 0.0
    assert ver.total_chars_extracted >= 40
    assert "传统活字" in ver.page_texts[0]
    assert "几何与美学规范" in ver.page_texts[0]


def test_snap_style_block_baselines_uniform_without_drift_crash():
    from bookrecon.content.decoder import (
        DecodedLine,
        DecodedPage,
        DecodedRule,
        _snap_style_block_baselines,
    )

    spec = BookSpecV2(
        scale_pt_per_px=0.24,
        estimated_dpi=300.0,
        grid=GridSpec(n_chars=30, leading_rule=LeadingRule(name="17pt", leading_pt=17.0)),
        styles={
            "body": StyleV2(role="body", size=SizeCode(name="五号", size_pt=10.5)),
            "footnote": StyleV2(role="footnote", size=SizeCode(name="小五", size_pt=9.0)),
        },
    )
    # 24 body lines with +1.15% scale difference (raw dy=16.80 vs spec 17.00): open-loop used to crash at line 17!
    lines = [
        DecodedLine(
            line_index=i,
            style_id="body",
            ocr_raw_text="正文测试行",
            text="正文测试行",
            x_bp=50.0,
            baseline_y_bp=round(80.0 + i * 16.80, 3),
            width_bp=300.0,
            source_bbox_bp=(50.0, 70.0 + i * 16.8, 350.0, 82.0 + i * 16.8),
        )
        for i in range(24)
    ]
    # 8 footnote lines below a rule with realistic OCR baseline jitter (9.1 .. 10.2 pt)
    fn_ys = [500.0, 509.1, 518.9, 529.1, 538.9, 548.8, 558.1, 568.0]
    for k, y in enumerate(fn_ys):
        lines.append(
            DecodedLine(
                line_index=24 + k,
                style_id="footnote",
                ocr_raw_text="①脚注测试行",
                text="①脚注测试行",
                x_bp=50.0,
                baseline_y_bp=y,
                width_bp=280.0,
                source_bbox_bp=(50.0, y - 8.0, 330.0, y + 1.5),
            )
        )
    dp = DecodedPage(
        page_number=50,
        width_bp=420.0,
        height_bp=600.0,
        skew_deg=0.0,
        lines=lines,
        rules=[DecodedRule(x0_bp=50.0, y_bp=488.0, x1_bp=160.0, stroke_width_bp=0.5)],
    )
    snapped, excs = _snap_style_block_baselines([dp], spec)
    p50 = snapped[50]
    body_dys = [round(p50[i + 1] - p50[i], 3) for i in range(23)]
    fn_dys = [round(p50[24 + i + 1] - p50[24 + i], 3) for i in range(7)]
    assert excs == [], f"Unexpected vertical grid resets: {excs}"
    assert all(abs(d - 17.0) <= 0.01 for d in body_dys), f"Uneven body leading: {body_dys}"
    assert max(fn_dys) - min(fn_dys) <= 0.01, f"Uneven footnote leading: {fn_dys}"


def test_compile_book_program_renders_inline_and_display_latex_zero_raster(tmp_path: Path):
    fonts = discover_cjk_fonts()
    font = next((f for f in fonts if "FZShuSong" in f.family), fonts[0])
    spec = BookSpecV2(
        scale_pt_per_px=0.24,
        estimated_dpi=300.0,
        grid=GridSpec(n_chars=34, leading_rule=LeadingRule(name="16pt", leading_pt=16.0)),
        punctuation_profile="ctex",
        styles={"body": StyleV2(role="body", size=SizeCode(name="五号", size_pt=10.5))},
    )
    sample_lines = [
        {
            "line_index": 0,
            "style_id": "body",
            "text": r"例3 设$f:\left[-\frac{\pi}{2},\frac{\pi}{2}\right]\rightarrow[-1,1]$，对每个$x\in\left[-\frac{\pi}{2},\frac{\pi}{2}\right]$，$f(x)=\sin x$。",
            "x_bp": 56.0,
            "baseline_y_bp": 90.0,
            "width_bp": 340.0,
            "justified": True,
            "target_width_bp": 340.0,
            "explicit_gaps": [],
        },
        {
            "line_index": 1,
            "style_id": "body",
            "text": r"$$g:\boldsymbol{R}_{f}\to\boldsymbol{X},$$",
            "x_bp": 180.0,
            "baseline_y_bp": 122.0,
            "width_bp": 70.0,
            "justified": False,
            "target_width_bp": None,
            "explicit_gaps": [],
        },
    ]
    program = BookProgram(
        source_sha256="0" * 64,
        spec=spec,
        fonts=[FontRef(font_id=font.font_id, kind="library", path=font.path, sha256=font.sha256)],
        content={"pages": [{"page_number": 1, "width_bp": 453.5, "height_bp": 623.6, "lines": sample_lines}]},
    )
    out = tmp_path / "latex-out"
    _res, ver = compile_and_render_book_program(program, font, out, dpi=144)
    assert ver.page_count == 1
    assert ver.total_image_xobjects == 0
    assert ver.text_area_raster_ratio == 0.0
    formula_pdfs = list((out / "formula-assets").glob("*/formula.pdf"))
    assert len(formula_pdfs) >= 3, f"Expected compiled vector formula PDFs, found {formula_pdfs}"
    assert "对每个" in ver.page_texts[0]
