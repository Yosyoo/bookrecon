"""Tests for P4: S7 joint geometry estimation (M5) & S9 5-class residual attribution loop (M6)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from bookrecon.forward import (
    apply_degradation,
    estimate_joint_geometry,
    evaluate_geometry_against_truth,
    random_geometry_field,
    warp_ideal_image,
)
from bookrecon.glyphs.retrieve import discover_cjk_fonts, render_candidate_glyph_4x
from bookrecon.loop import (
    analyze_page_residuals,
    attribute_residuals,
    predict_scan_page,
    refine_page_closed_loop,
)
from bookrecon.program import DegradationParams, GeometryField, SimilarityTransform


def _render_synthetic_book_page(
    lines: list[str],
    *,
    w_bp: float = 400.0,
    h_bp: float = 560.0,
    dpi: float = 300.0,
    size_bp: float = 10.5,
    leading_bp: float = 16.0,
) -> tuple[np.ndarray, list[tuple[float, float, float, float]], float]:
    """Render a crisp multi-line Chinese page with exact line boxes in scan-scale pixels."""
    fonts = discover_cjk_fonts()
    font = next((f for f in fonts if "FZShuSong" in f.family), fonts[0])
    scale = dpi / 72.0
    w_px = round(w_bp * scale)
    h_px = round(h_bp * scale)
    pitch_px = size_bp * scale
    lead_px = leading_bp * scale
    img = np.full((h_px, w_px), 255, dtype=np.uint8)

    line_boxes: list[tuple[float, float, float, float]] = []
    left_px = 55.0 * scale
    top_px = 65.0 * scale
    g_sz = round(pitch_px)
    c_sz = round(pitch_px * 1.4)

    for row, text in enumerate(lines):
        yc = top_px + row * lead_px
        x_start = left_px
        for col, ch in enumerate(text):
            g = render_candidate_glyph_4x(font, ch, g_sz, c_sz)
            if g is None:
                continue
            cx = round(left_px + (col + 0.5) * pitch_px)
            cy = round(yc)
            y0 = cy - c_sz // 2
            x0 = cx - c_sz // 2
            if y0 < 0 or x0 < 0 or y0 + c_sz >= h_px or x0 + c_sz >= w_px:
                continue
            patch = np.clip(np.rint((1.0 - g) * 255.0), 0, 255).astype(np.uint8)
            img[y0 : y0 + c_sz, x0 : x0 + c_sz] = np.minimum(
                img[y0 : y0 + c_sz, x0 : x0 + c_sz], patch
            )
        x_end = left_px + len(text) * pitch_px
        line_boxes.append((x_start, yc - 0.52 * pitch_px, x_end, yc + 0.52 * pitch_px))

    return img, line_boxes, pitch_px


_SAMPLE_LINES = [
    "在传统活字与照相排字工艺演进的过程中书籍版式",
    "始终遵循一套高度凝练的几何与美学规范每一页版",
    "心大小天头地脚留白每行字数与行间距离均在装帧",
    "设计阶段由出版编辑与排版技师共同确定并在全书",
    "数百页中保持高度一致的视觉节奏读者翻阅一部制",
    "作精良的中文典籍时目光在字里行间平稳移动几乎",
    "不会察觉标点挤压避头尾规则与齐行调整的精细计",
    "算然而正是这些隐藏在字面背后的确定性排版规则",
    "赋予了整部著作清晰的结构层次与端庄的阅读韵律",
    "当纸质书籍经过光学扫描转化为光栅图像后原本精",
    "确的矢量轮廓与坐标网格便被采样模糊墨迹扩散和",
    "纸张微弯所掩盖若仅逐页独立识别字符位置难免偏",
    "差难以重现原书统一的出版面貌因此从全书尺度的",
    "重复观测中反演出全局版式规格能够显著压缩搜索",
]


def test_s7_joint_geometry_meets_p4_position_gate():
    """Verify S7 recovers rotation + scale + 5x7 B-spline warp to PosP95 < 0.15 mm."""
    # Full 26-line page covering the whole text area
    full_lines = (_SAMPLE_LINES * 2)[:26]
    ideal, _boxes, _pitch = _render_synthetic_book_page(full_lines)
    h_px, w_px = ideal.shape
    w_bp, h_bp = 400.0, 560.0
    rng = np.random.default_rng(2026)

    truth_field = random_geometry_field(
        page_width_bp=w_bp,
        page_height_bp=h_bp,
        scan_dpi=300.0,
        rng=rng,
        max_angle_deg=0.9,
        max_scale_jitter=0.012,
        max_shift_px=6.0,
        max_curl_px=4.5,
    )
    deg = DegradationParams(sigma_px=0.80, delta_px=0.12, ink_level=26.0, paper_level=244.0, noise_sigma=3.0)
    warped = warp_ideal_image(ideal, truth_field, border_value=255)
    scan = apply_degradation(warped, deg, rng=rng, supersample=1)

    # Start from uncalibrated nominal identity similarity (no rotation, no B-spline!)
    init_field = GeometryField(
        page_width_bp=w_bp,
        page_height_bp=h_bp,
        scan_width_px=w_px,
        scan_height_px=h_px,
        similarity=SimilarityTransform(scale_px_per_pt=300.0 / 72.0),
    )

    jg = estimate_joint_geometry(ideal, scan, init_field, rounds=3)
    assert jg.n_correspondences >= 20
    assert jg.final_rms_px < jg.initial_rms_px * 0.25

    ev = evaluate_geometry_against_truth(jg.field, truth_field)
    assert ev["passed_p4_pos_gate"] is True, f"PosP95 failed gate: {ev}"
    assert ev["pos_p95_mm"] < 0.15


def test_s9_five_class_injected_error_attribution_and_closed_loop(tmp_path: Path):
    """Verify >= 85% attribution accuracy across all 5 error classes + MDL-gated closed loop."""
    ideal, boxes, pitch_px = _render_synthetic_book_page(_SAMPLE_LINES)
    h_px, w_px = ideal.shape
    w_bp, h_bp = 400.0, 560.0
    id_field = GeometryField(
        page_width_bp=w_bp,
        page_height_bp=h_bp,
        scan_width_px=w_px,
        scan_height_px=h_px,
        similarity=SimilarityTransform(scale_px_per_pt=300.0 / 72.0),
    )
    true_deg = DegradationParams(sigma_px=0.80, delta_px=0.10, ink_level=26.0, paper_level=244.0, noise_sigma=2.0)
    rng = np.random.default_rng(77)

    # Map ideal line boxes to scan coords (identity here)
    def scan_from_ideal(img_ideal: np.ndarray, field: GeometryField, deg: DegradationParams) -> np.ndarray:
        return apply_degradation(warp_ideal_image(img_ideal, field, border_value=255), deg, rng=rng)

    cases: list[tuple[str, np.ndarray, np.ndarray]] = []

    # 1. Geometry error (page shifted by +3.5 px, rotated +0.5 deg)
    f_geo = GeometryField(
        page_width_bp=w_bp,
        page_height_bp=h_bp,
        scan_width_px=w_px,
        scan_height_px=h_px,
        similarity=SimilarityTransform(scale_px_per_pt=300.0 / 72.0, angle_deg=0.45, tx_px=3.5, ty_px=-2.5),
    )
    cases.append(("geometry", scan_from_ideal(ideal, f_geo, true_deg), predict_scan_page(ideal, id_field, true_deg)))

    # 2. Degradation / font-weight error (scan has heavy ink spread delta=+0.70 while pred uses -0.15)
    deg_heavy = true_deg.model_copy(update={"delta_px": 0.70})
    deg_light = true_deg.model_copy(update={"delta_px": -0.15})
    cases.append(("degradation_weight", scan_from_ideal(ideal, id_field, deg_heavy), predict_scan_page(ideal, id_field, deg_light)))

    # 3. Missing region error (unexplained dark figure/ornament drawn in bottom empty margin)
    ideal_with_fig = ideal.copy()
    cv2.rectangle(ideal_with_fig, (300, h_px - 360), (750, h_px - 220), 0, thickness=6)
    cv2.line(ideal_with_fig, (300, h_px - 220), (750, h_px - 360), 0, thickness=5)
    cases.append(("missing_region", scan_from_ideal(ideal_with_fig, id_field, true_deg), predict_scan_page(ideal, id_field, true_deg)))

    # 4. Spec exception error (single line #5 vertically shifted by +5 px in scan)
    ideal_line_shift = ideal.copy()
    lx0, ly0, lx1, ly1 = [round(v) for v in boxes[5]]
    strip = ideal_line_shift[ly0:ly1, lx0:lx1].copy()
    ideal_line_shift[ly0:ly1, lx0:lx1] = 255
    ideal_line_shift[ly0 + 5 : ly1 + 5, lx0:lx1] = strip
    cases.append(("spec_exception", scan_from_ideal(ideal_line_shift, id_field, true_deg), predict_scan_page(ideal, id_field, true_deg)))

    # 5. Content error (2 characters substituted in line #3: "设计阶段" -> "设国段段")
    lines_sub = list(_SAMPLE_LINES)
    lines_sub[3] = lines_sub[3][:2] + "国墨" + lines_sub[3][4:]
    ideal_sub, _, _ = _render_synthetic_book_page(lines_sub)
    cases.append(("content", scan_from_ideal(ideal, id_field, true_deg), predict_scan_page(ideal_sub, id_field, true_deg)))

    correct = 0
    for expected_cat, obs_img, pred_img in cases:
        rep = analyze_page_residuals(obs_img, pred_img, boxes, pitch_px)
        dec = attribute_residuals(rep)
        if dec.category == expected_cat:
            correct += 1
    acc = correct / len(cases)
    assert acc >= 0.85, f"5-class attribution accuracy {acc:.2%} < 85% ({correct}/{len(cases)})"

    # Closed-loop MDL refinement test: simultaneous geometry + ink-spread error!
    obs_both = scan_from_ideal(ideal, f_geo, deg_heavy)
    loop_res = refine_page_closed_loop(
        ideal_gray=ideal,
        scan_gray=obs_both,
        init_field=id_field,
        init_degradation=deg_light,
        line_boxes_px=boxes,
        pitch_px=pitch_px,
        output_dir=tmp_path / "loop",
        page_number=1,
        max_rounds=3,
    )
    assert loop_res.mdl_reduction > 15.0
    assert loop_res.final_mdl < loop_res.initial_mdl
    assert (tmp_path / "loop/loop.jsonl").is_file()
    assert (tmp_path / "loop/review.html").is_file()
    assert any(it.attribution.category == "geometry" and it.accepted for it in loop_res.iterations)
