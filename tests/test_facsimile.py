"""Unit and end-to-end tests for BookRecon v9 Tier-B Physical 4-Layer Facsimile Engine."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from bookrecon.facsimile.engine import run_facsimile_reconstruction
from bookrecon.facsimile.layers import (
    _binarize_ink,
    _estimate_paper_background,
    extract_parametric_rules_and_markers,
    extract_shaded_rects,
    is_genuine_grid_table,
)
from bookrecon.facsimile.line_fitter import (
    _estimate_line_size_pt,
    raw_text_to_typst_markup,
)
from bookrecon.program import BookProgram, BookSpecV2, GridSpec, LeadingRule, SizeCode, StyleV2
from bookrecon.spec.template import BookTemplate
from bookrecon.typst_engine.compiler import compile_book_typst
from bookrecon.typst_engine.palette import build_typst_palette


def test_extract_shaded_rects_and_parametric_rules_and_markers() -> None:
    """Layer 0/1 must recover shaded fills, H/V rules, and QED squares without text-interior strikethroughs."""
    pw_bp, ph_bp = 420.0, 595.0
    scale = 2.0  # 144 DPI
    sw, sh = round(pw_bp * scale), round(ph_bp * scale)
    img = np.full((sh, sw), 255, dtype=np.uint8)

    # 1. Layer 0 shaded card at x=[50..370], y=[80..150] (luma=234)
    cv2.rectangle(
        img,
        (round(50 * scale), round(80 * scale)),
        (round(370 * scale), round(150 * scale)),
        234,
        thickness=-1,
    )
    # 2. Layer 1 horizontal top rule y=45, x=[45..375], stroke ~1pt
    cv2.rectangle(
        img,
        (round(45 * scale), round(44.5 * scale)),
        (round(375 * scale), round(45.5 * scale)),
        20,
        thickness=-1,
    )
    # 3. Layer 1 thick left vertical accent bar x=52, y=[200..260], width ~3pt
    cv2.rectangle(
        img,
        (round(50.5 * scale), round(200 * scale)),
        (round(53.5 * scale), round(260 * scale)),
        15,
        thickness=-1,
    )
    # 4. Layer 1 isolated solid QED marker `■` at x=[360..365.5], y=[310..315.5]
    cv2.rectangle(
        img,
        (round(360 * scale), round(310 * scale)),
        (round(365.5 * scale), round(315.5 * scale)),
        10,
        thickness=-1,
    )
    # 5. Simulated bold text bar inside a text bbox at x=[60..140], y=[350..362] -> MUST NOT become a rule!
    text_bbox = (58.0, 348.0, 145.0, 364.0)
    cv2.rectangle(
        img,
        (round(62 * scale), round(355 * scale)),
        (round(138 * scale), round(357 * scale)),
        15,
        thickness=-1,
    )

    bg = _estimate_paper_background(img)
    shaded = extract_shaded_rects(img, bg, pw_bp, ph_bp, figure_bboxes_bp=[])
    assert len(shaded) == 1
    assert abs(shaded[0].x_bp - 50.0) < 3.0
    assert abs(shaded[0].y_bp - 80.0) < 3.0
    assert abs(shaded[0].width_bp - 320.0) < 5.0
    assert abs(shaded[0].height_bp - 70.0) < 5.0

    rules, markers = extract_parametric_rules_and_markers(
        img,
        bg,
        pw_bp,
        ph_bp,
        exclude_bboxes_bp=[],
        math_bboxes_bp=[],
        text_bboxes_bp=[text_bbox],
    )
    h_rules = [r for r in rules if r.orientation == "h"]
    v_rules = [r for r in rules if r.orientation == "v"]
    assert any(abs(r.y0_bp - 45.0) < 2.0 and (r.x1_bp - r.x0_bp) > 300.0 for r in h_rules)
    assert any(abs(r.x0_bp - 52.0) < 2.0 and (r.y1_bp - r.y0_bp) > 50.0 for r in v_rules)
    # Ensure no false strikethrough rule inside the text line y=[348..364]
    assert not any(350.0 <= r.y0_bp <= 362.0 for r in h_rules)

    assert len(markers) == 1
    assert abs(markers[0].x_bp - 360.0) < 2.5
    assert abs(markers[0].y_bp - 310.0) < 2.5


def test_raw_text_to_typst_markup_sanitization() -> None:
    """Ensure `$$`, `\\uwave{...}`, Unicode Greek+digit `ε0`, and bold vector sets convert cleanly."""
    # 1. Double dollar collapse -> zero literal `$` leak
    m1 = raw_text_to_typst_markup("公式为 $$a^2 + b^2 = c^2$$ 成立。")
    assert "$$" not in m1
    assert "\\$" not in m1
    assert "$" in m1

    # 2. Pixel-detected `\uwave{...}` -> pure-vector Typst `#uwave[...]`
    m2 = raw_text_to_typst_markup(r"公式（3-1）称为\uwave{分部积分公式}，很重要。")
    assert "#uwave[分部积分公式]" in m2
    assert "\\uwave" not in m2

    # 3. Unicode Greek + digit (`ε0` -> `ε_0`) avoids Typst unknown-variable error
    m3 = raw_text_to_typst_markup("$ε0 = 8.85$", bold_vector_style="bold_upright")
    assert "ε_0" in m3
    assert "ε0" not in m3

    # 4. Bold upright vector set style (`\mathbb{R}^n` -> `bold(upright(R))^n`)
    m4 = raw_text_to_typst_markup(r"设 $x \in \mathbb{R}^n$", bold_vector_style="bold_upright")
    assert "bold(upright(R))" in m4


def test_estimate_line_size_pt_merged_bbox_immunity() -> None:
    """Merged multi-line or tall-math bboxes must never blow up body/footnote font sizes."""
    body_pt = 10.5
    # Merged tall body bbox (30bp) stays strictly capped at body_pt
    assert _estimate_line_size_pt("body", 30.0, body_pt, False, text="设函数在闭区间上连续") == body_pt
    # Footnote zone line stays <= 0.85 * body_pt even if bbox is tall
    fn_sz = _estimate_line_size_pt("body", 20.0, body_pt, False, text="① 参见第三章定理", in_footnote_zone=True)
    assert fn_sz <= round(body_pt * 0.85, 2)
    # Long prose line mislabeled as heading stays at body_pt
    long_prose = "这是一段很长的正文句子被版面检测器误标为了标题层级绝对不能放大字号"
    assert _estimate_line_size_pt("heading", 18.0, body_pt, False, text=long_prose) == body_pt
    # Genuine short heading scales cleanly
    short_h = _estimate_line_size_pt("heading", 13.5, body_pt, False, text="4.2 凸集与支撑超平面")
    assert short_h > body_pt


def test_is_genuine_grid_table_distinguishes_formula_card() -> None:
    """Physics discriminator must separate a 2-col math callout card from a genuine 3-line booktabs table."""
    pw_bp, ph_bp = 420.0, 595.0
    scale = 2.0
    sw, sh = round(pw_bp * scale), round(ph_bp * scale)
    img = np.full((sh, sw), 255, dtype=np.uint8)
    # Draw 3 horizontal rules inside bbox [40, 100, 380, 220]
    for y in (102, 125, 218):
        cv2.rectangle(
            img,
            (round(42 * scale), round(y * scale)),
            (round(378 * scale), round((y + 1) * scale)),
            10,
            thickness=-1,
        )
    ink = _binarize_ink(img, _estimate_paper_background(img))

    formula_card = {
        "bbox_bp": [40.0, 100.0, 380.0, 220.0],
        "table_rows": [
            [{"text": "速查卡 7-1"}, {"text": "公式"}],
            [{"text": r"$\nabla \cdot E = \frac{\rho}{\varepsilon_0}$"}, {"text": r"$\nabla \times B = \mu_0 J$"}],
            [{"text": r"$c = \frac{1}{\sqrt{\mu_0 \varepsilon_0}}$"}, {"text": r"$E = mc^2$"}],
        ],
    }
    assert is_genuine_grid_table(formula_card, ink, pw_bp, ph_bp) is False

    booktabs_tbl = {
        "bbox_bp": [40.0, 100.0, 380.0, 220.0],
        "table_rows": [
            [{"text": "方法"}, {"text": "召回率"}, {"text": "溢页"}],
            [{"text": "基线"}, {"text": "0.892"}, {"text": "3"}],
            [{"text": "本文"}, {"text": "0.996"}, {"text": "0"}],
        ],
    }
    assert is_genuine_grid_table(booktabs_tbl, ink, pw_bp, ph_bp) is True


def test_run_facsimile_reconstruction_offline_end_to_end(tmp_path: Path) -> None:
    """Offline Tier-B reconstruction on a clean synthetic page yields 0-overflow, 0-raster, high row_corr PDF."""
    from bookrecon.glyphs.retrieve import (
        _find_default_latin_font,
        _find_default_math_font,
        discover_cjk_fonts,
    )

    pw_bp, ph_bp = 420.0, 595.0
    cands = discover_cjk_fonts()
    latin_path, latin_idx = _find_default_latin_font()
    math_path, math_idx = _find_default_math_font()
    songti_path = cands[0].path if cands else latin_path
    template = BookTemplate(
        trim_width_bp=pw_bp,
        trim_height_bp=ph_bp,
        margin_inner_bp=48.0,
        margin_outer_bp=48.0,
        margin_top_bp=48.0,
        margin_bottom_bp=48.0,
        body_font_path=songti_path,
        latin_font_path=latin_path,
        latin_font_face_index=latin_idx,
        math_font_path=math_path,
        math_font_face_index=math_idx,
        body_size_pt=10.5,
        body_leading_pt=16.0,
        heading_size_pt=13.0,
    )
    palette = build_typst_palette(template)

    # Render a clean synthetic target page via Typst so we have an exact realistic grayscale scan
    synth_src = f"""\
#set page(width: {pw_bp}pt, height: {ph_bp}pt, margin: 0pt)
#set text(font: ("{palette.songti_family}", "{palette.latin_family}"), size: 10.5pt)
#place(top + left, dx: 48pt, dy: 42pt, line(length: 324pt, stroke: 0.6pt + black))
#place(top + left, dx: 48pt, dy: 64pt, rect(width: 324pt, height: 42pt, fill: luma(236), stroke: 0.5pt + luma(120)))
#place(top + left, dx: 60pt, dy: 76pt)[定理 1.1 设集合 $C$ 为欧氏空间中的闭凸集。]
#place(top + left, dx: 48pt, dy: 132pt)[在现代出版物版式反演中，物理四层重构可实现零栅格对齐。]
#place(top + left, dx: 366pt, dy: 134pt, rect(width: 5pt, height: 5pt, fill: black))
"""
    synth_res = compile_book_typst(synth_src, palette, tmp_path / "synth_target", ppi=144.0)
    scan_gray = cv2.imread(synth_res.page_images[0], cv2.IMREAD_GRAYSCALE)
    assert scan_gray is not None

    program = BookProgram(
        source_sha256="test-facsimile-synth",
        spec=BookSpecV2(
            scale_pt_per_px=0.5,
            estimated_dpi=144.0,
            grid=GridSpec(
                n_chars=30,
                m_lines=32,
                leading_rule=LeadingRule(name="16pt", leading_pt=16.0),
            ),
            styles={
                "body": StyleV2(
                    role="body",
                    size=SizeCode(name="5hao", size_pt=10.5),
                    tracking_em=0.0,
                )
            },
        ),
        content={
            "pages": [
                {
                    "page_number": 1,
                    "width_bp": pw_bp,
                    "height_bp": ph_bp,
                    "lines": [
                        {
                            "source_bbox_bp": [58.0, 74.0, 290.0, 88.0],
                            "baseline_y_bp": 86.0,
                            "x_bp": 58.0,
                            "text": "定理 1.1 设集合 $C$ 为欧氏空间中的闭凸集。",
                            "style_id": "body",
                        },
                        {
                            "source_bbox_bp": [46.0, 130.0, 355.0, 144.0],
                            "baseline_y_bp": 142.0,
                            "x_bp": 46.0,
                            "text": "在现代出版物版式反演中，物理四层重构可实现零栅格对齐。",
                            "style_id": "body",
                        },
                    ],
                    "nontext_blocks": [],
                }
            ]
        },
    )

    out_dir = tmp_path / "facsimile_out"
    result = run_facsimile_reconstruction(
        program,
        template,
        {1: scan_gray},
        out_dir,
        vlm_config=None,
        ppi=144.0,
    )

    assert result.backend == "native"
    assert result.pages == 1
    assert result.overflow_pages == 0
    assert result.total_image_xobjects == 0
    assert result.mean_row_corr > 0.85
    assert result.mean_col_corr > 0.85
    assert Path(result.native_display_list_path).exists()
    assert Path(result.book_pdf_path).exists()
    assert Path(result.report_path).exists()
    assert Path(result.font_palette_path).exists()
    assert Path(result.trace_path).exists()
    assert len(result.compare_images) == 1
    assert Path(result.compare_images[0]).exists()
    assert len(result.diff_images) == 1
    assert Path(result.diff_images[0]).exists()

    # Verify 100% searchable Unicode text in emitted Native PDF via pdfplumber
    import pdfplumber

    with pdfplumber.open(result.book_pdf_path) as pdf:
        extracted = "\n".join((pg.extract_text() or "") for pg in pdf.pages)
    assert "定理" in extracted
    assert "物理四层重构" in extracted


def test_v10_native_pdf_device_gray_tr2_and_unclipped_math_xobject(tmp_path: Path) -> None:
    """Verify v10 Native PDF primitives: DeviceGray Image XObject, 2 Tr stroke, and unclipped math Form XObject."""
    from PIL import Image
    from pypdf import PdfReader

    from bookrecon.facsimile.native_renderer import MathXObjectCompiler
    from bookrecon.fonts import file_sha256
    from bookrecon.glyphs.retrieve import _find_default_latin_font
    from bookrecon.models import FontSpec
    from bookrecon.native_pdf import emit_native_pdf
    from bookrecon.native_text import shape_text

    # 1. MathXObjectCompiler MUST produce full unclipped height (>24pt) for 3-row matrices & fractions!
    mc = MathXObjectCompiler("TeX Gyre Termes Math", [], tmp_path / "math_xobjs")
    k_mat = mc.register(r"( mat(delim: #none, 2, 0, 0; 0, 1, -1; 0, 1, 1) )", 10.5)
    k_frac = mc.register(r"frac(a + b, c + d)", 10.5)
    mc.compile_batch("unit_math")
    assert k_mat in mc.compiled and mc.compiled[k_mat].height_bp > 24.0
    assert k_frac in mc.compiled and mc.compiled[k_frac].height_bp > 15.0

    # 2. Native PDF with DeviceGray image + 2 Tr stroked glyphs + math_localasset Form XObject!
    gray_p = tmp_path / "gray_fig.png"
    Image.fromarray(np.full((40, 60), 180, dtype=np.uint8), mode="L").save(gray_p)
    lat_path, lat_idx = _find_default_latin_font()
    fspec = FontSpec(id="lat", path=lat_path, sha256=file_sha256(lat_path), face_index=lat_idx)
    shaped = shape_text("AB", fspec, 12.0)
    gx = 40.0
    g_items = []
    for sg in shaped.glyphs:
        g_items.append({"glyph_id": sg.glyph_id, "unicode": sg.unicode, "x": gx, "y": 80.0})
        gx += sg.x_advance

    mx = mc.compiled[k_mat]
    out_pdf = emit_native_pdf(
        [
            {
                "id": "p1",
                "width": 300.0,
                "height": 300.0,
                "items": [
                    {"type": "image", "path": str(gray_p), "bbox": [40.0, 120.0, 100.0, 160.0], "layer": 1.0},
                    {
                        "type": "glyphs",
                        "font_id": "lat",
                        "size": 12.0,
                        "color": "000000",
                        "stroke_width": 0.14,
                        "glyphs": g_items,
                        "layer": 2.0,
                    },
                    {
                        "type": "math_localasset",
                        "path": mx.pdf_path,
                        "page_index": mx.page_index,
                        "bbox": [120.0, 60.0, 120.0 + mx.width_bp, 60.0 + mx.height_bp],
                        "layer": 2.0,
                    },
                ],
            }
        ],
        {"lat": fspec},
        tmp_path / "native_v10.pdf",
    )
    rdr = PdfReader(out_pdf)
    assert len(rdr.pages) == 1
    stream_txt = rdr.pages[0].get_contents().get_data().decode("ascii", errors="ignore")
    assert "2 Tr" in stream_txt
    assert "0 Tr" in stream_txt
    assert len(list(rdr.pages[0].images)) == 1
    # Verify embedded image uses compact /DeviceGray
    xobjs = rdr.pages[0]["/Resources"]["/XObject"]
    cs_names = [str(xobjs[k].get_object().get("/ColorSpace", "")) for k in xobjs]
    assert "/DeviceGray" in cs_names


def _synthesize_scalar_figure_assets(asset_dir: Path) -> None:
    """Generate 3 realistic non-vectorizable scalar figures (color heatmap, 3D shaded sphere, halftone)."""
    from PIL import Image

    asset_dir.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[-1.0:1.0:240j, -1.5:1.5:360j]
    r1 = np.sqrt((xx + 0.45) ** 2 + yy**2)
    r2 = np.sqrt((xx - 0.45) ** 2 + yy**2)
    wave = 0.5 + 0.5 * np.cos(18.0 * r1) * np.cos(18.0 * r2) * np.exp(-0.55 * (xx**2 + yy**2))
    heat_u8 = np.clip(wave * 255.0, 0, 255).astype(np.uint8)
    heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    Image.fromarray(heat_rgb, mode="RGB").save(asset_dir / "fig_color_heatmap.png", dpi=(300, 300))

    sy, sx = np.mgrid[-1.25:1.25:260j, -1.25:1.25:260j]
    rad2 = sx**2 + sy**2
    inside = rad2 <= 0.78**2
    nz = np.sqrt(np.maximum(0.0, 0.78**2 - rad2)) / 0.78
    nx, ny = sx / 0.78, sy / 0.78
    diff_l = np.clip(nx * (-0.45) + ny * (-0.48) + nz * 0.75, 0.0, 1.0)
    spec = np.clip(diff_l, 0.0, 1.0) ** 14
    sphere_g = np.full((260, 260), 255.0, dtype=np.float32)
    sh_d2 = ((sx - 0.14) / 0.76) ** 2 + ((sy - 0.76) / 0.18) ** 2
    sphere_g *= 1.0 - 0.32 * np.exp(-2.2 * sh_d2)
    sphere_val = np.clip(45.0 + 175.0 * diff_l + 60.0 * spec, 18.0, 252.0)
    sphere_g[inside] = sphere_val[inside]
    Image.fromarray(sphere_g.astype(np.uint8), mode="L").save(
        asset_dir / "fig_shaded_sphere.png", dpi=(300, 300)
    )

    hy, hx = np.mgrid[0:220, 0:340]
    scene = 215.0 - 0.35 * hy
    scene[175:, :] = 95.0 + 0.3 * (hy[175:, :] - 175.0)
    scene[95:175, 45:295] = 155.0
    dome = ((hx - 170.0) / 72.0) ** 2 + ((hy - 95.0) / 56.0) ** 2 <= 1.0
    scene[dome & (hy <= 95)] = 115.0 + 45.0 * np.clip(
        (170.0 - hx[dome & (hy <= 95)]) / 72.0, -0.6, 0.8
    )
    for col_x in range(65, 285, 28):
        scene[105:172, col_x : col_x + 9] = 75.0
    bayer4 = (
        np.array(
            [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32
        )
        + 0.5
    ) / 16.0 * 255.0
    tiled = np.tile(bayer4, (220 // 4 + 1, 340 // 4 + 1))[:220, :340]
    halftone = np.where(scene > tiled, 255, 18).astype(np.uint8)
    Image.fromarray(halftone, mode="L").save(asset_dir / "fig_halftone_print.png", dpi=(300, 300))


def test_scalar_figure_vectorizability_gate_4_types(tmp_path: Path) -> None:
    """4-signal physics gate must cleanly separate RGB color, 3D continuous-tone, halftone, and vector line art."""
    from PIL import Image

    from bookrecon.nontext.detect import _classify_graphic_kind

    _synthesize_scalar_figure_assets(tmp_path)

    def _embed_on_aged_page(patch: np.ndarray, is_rgb: bool) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, tuple[float, float, float, float]]:
        ph, pw = 500, 600
        h, w = patch.shape[:2]
        y0, x0 = 60, 80
        if is_rgb:
            page_rgb = np.full((ph, pw, 3), (248, 244, 232), dtype=np.uint8)
            page_rgb[y0 : y0 + h, x0 : x0 + w] = patch
            page_g = cv2.cvtColor(page_rgb, cv2.COLOR_RGB2GRAY)
        else:
            page_rgb = None
            page_g = np.full((ph, pw), 244, dtype=np.uint8)
            page_g[y0 : y0 + h, x0 : x0 + w] = patch
        otsu_t, _ = cv2.threshold(page_g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        bw = (page_g <= min(otsu_t, 215)).astype(np.uint8) * 255
        return page_g, page_rgb, bw, (float(x0), float(y0), float(x0 + w), float(y0 + h))

    # 1. Color optical heatmap -> photo + has_color=True
    heat_rgb = np.asarray(Image.open(tmp_path / "fig_color_heatmap.png").convert("RGB"))
    g1, rgb1, bw1, bb1 = _embed_on_aged_page(heat_rgb, is_rgb=True)
    k1, _f1, _m1, c1, _ht1, _dd1 = _classify_graphic_kind(g1, bw1, bb1, work_rgb=rgb1)
    assert k1 == "photo"
    assert c1 is True

    # 2. Continuous-tone shaded 3D sphere -> photo + midtone
    sph_g = np.asarray(Image.open(tmp_path / "fig_shaded_sphere.png").convert("L"))
    g2, _, bw2, bb2 = _embed_on_aged_page(sph_g, is_rgb=False)
    k2, _f2, m2, c2, _ht2, _dd2 = _classify_graphic_kind(g2, bw2, bb2)
    assert k2 == "photo"
    assert c2 is False
    assert m2 >= 0.22

    # 3. Ordered Bayer halftone vintage print -> photo + is_halftone=True
    ht_g = np.asarray(Image.open(tmp_path / "fig_halftone_print.png").convert("L"))
    g3, _, bw3, bb3 = _embed_on_aged_page(ht_g, is_rgb=False)
    k3, _f3, _m3, _c3, is_ht3, dd3 = _classify_graphic_kind(g3, bw3, bb3)
    assert k3 == "photo"
    assert is_ht3 is True
    assert dd3 >= 1.8

    # 4. Clean bimodal geometric line-art diagram -> vector_diagram
    line_patch = np.full((220, 280), 255, dtype=np.uint8)
    cv2.line(line_patch, (25, 195), (255, 195), 10, 2)
    cv2.line(line_patch, (35, 20), (35, 205), 10, 2)
    cv2.line(line_patch, (35, 195), (210, 45), 10, 2)
    g4, _, bw4, bb4 = _embed_on_aged_page(line_patch, is_rgb=False)
    k4, _f4, _m4, c4, is_ht4, _dd4 = _classify_graphic_kind(g4, bw4, bb4)
    assert k4 == "vector_diagram"
    assert c4 is False
    assert is_ht4 is False


def test_reconstruct_photo_publishing_spec_color_and_borderless(tmp_path: Path) -> None:
    """Publishing-spec raster restoration must enforce >=300 DPI, preserve RGB, and purify borderless paper."""
    from PIL import Image

    from bookrecon.nontext.detect import NonTextRegion
    from bookrecon.nontext.reconstruct import reconstruct_photo

    _synthesize_scalar_figure_assets(tmp_path)

    # 1. Color heatmap from a 180-DPI scan (scale=72/180=0.4) -> upscaled cleanly to ~300 DPI RGB PNG
    heat_rgb = np.asarray(Image.open(tmp_path / "fig_color_heatmap.png").convert("RGB"))
    page_rgb = np.full((420, 520, 3), (246, 242, 230), dtype=np.uint8)
    page_rgb[40:280, 50:410] = heat_rgb
    page_g = cv2.cvtColor(page_rgb, cv2.COLOR_RGB2GRAY)
    reg_c = NonTextRegion(
        region_index=0,
        kind="photo",
        bbox_px=(46.0, 36.0, 414.0, 284.0),
        has_color=True,
        is_halftone=False,
    )
    out_c = tmp_path / "photo_color.png"
    rec_c = reconstruct_photo(page_g, reg_c, 72.0 / 180.0, out_c, work_rgb=page_rgb)
    assert rec_c.color_mode == "rgb"
    assert rec_c.effective_dpi >= 295.0
    im_c = Image.open(out_c)
    assert im_c.mode == "RGB"
    assert im_c.info.get("dpi", (0, 0))[0] >= 295

    # 2. Borderless shaded 3D sphere on aged gray paper (luma=236) -> purified to pure #FFFFFF corners (zero gray patch!)
    sph_g = np.asarray(Image.open(tmp_path / "fig_shaded_sphere.png").convert("L"))
    aged_sph = np.clip(sph_g.astype(np.float32) * (236.0 / 255.0), 0, 255).astype(np.uint8)
    page_g2 = np.full((420, 420), 236, dtype=np.uint8)
    page_g2[60:320, 60:320] = aged_sph
    reg_b = NonTextRegion(
        region_index=1,
        kind="photo",
        bbox_px=(56.0, 56.0, 324.0, 324.0),
        has_color=False,
        is_halftone=False,
    )
    out_b = tmp_path / "photo_borderless.png"
    rec_b = reconstruct_photo(page_g2, reg_b, 72.0 / 200.0, out_b)
    assert rec_b.frame_style == "borderless_cutout"
    assert rec_b.effective_dpi >= 295.0
    arr_b = np.asarray(Image.open(out_b).convert("L"))
    # Verify outer corners are pure white (>= 252), guaranteeing zero gray sticker patch!
    assert min(int(arr_b[0, 0]), int(arr_b[0, -1]), int(arr_b[-1, 0]), int(arr_b[-1, -1])) >= 252


def test_math_conv_lbrace_rbrace_and_bare_norm_sanitization() -> None:
    """Ensure \\lbrace/\\rbrace never leak as op(\"lbrace\") and bare \\|u\\| / \\epsilon_{0} convert cleanly."""
    from bookrecon.typst_engine.math_conv import latex_math_to_typst

    t_res = latex_math_to_typst(r"v + U = \lbrace v + u : u \in U \rbrace")
    t_str = t_res[0] if isinstance(t_res, tuple) else str(t_res)
    assert "lbrace" not in t_str
    assert "rbrace" not in t_str
    assert "{" in t_str and "}" in t_str

    m_norm = raw_text_to_typst_markup(r"9 设 $u, v \in V$，\|u\| ≤ 1 且 \|v\| ≤ 1。")
    assert r"\|" not in m_norm
    assert "$|| u ||$" in m_norm
    assert "$|| v ||$" in m_norm

    m_eps = raw_text_to_typst_markup(r"真空介电常数 \epsilon_{0} 与磁导率 \mu_{0}")
    assert r"\epsilon" not in m_eps
    assert "epsilon" in m_eps
    assert "mu" in m_eps


def test_rule_free_ink_and_vertical_rule_barrier() -> None:
    """Layer 1 rules must be stripped from text_ink so header/box rules never bridge horizontal gaps."""
    from bookrecon.facsimile.layers import VectorRule
    from bookrecon.facsimile.line_fitter import _build_rule_free_ink

    pw_bp, ph_bp = 400.0, 600.0
    scale = 2.0
    ink = np.zeros((round(ph_bp * scale), round(pw_bp * scale)), dtype=np.uint8)
    # Draw a full-width horizontal rule at y=40pt
    ink[round(39.5 * scale) : round(41.0 * scale), round(30 * scale) : round(370 * scale)] = 1
    rules = [VectorRule(orientation="h", x0_bp=30.0, y0_bp=40.0, x1_bp=370.0, y1_bp=40.0, stroke_bp=0.8)]
    clean = _build_rule_free_ink(ink, rules, pw_bp, ph_bp)
    assert int(clean.sum()) == 0


def test_typst_family_name_resolution_embeds_real_source_han(tmp_path: Path) -> None:
    """Typst 0.15 strips trailing ' CN' as Condensed; catalog.typst_name() MUST embed real Source Han faces."""
    import pdfplumber
    import typst

    from bookrecon.glyphs.font_catalog import discover_multiscript_catalog, typst_family_name

    assert typst_family_name("Source Han Serif CN") == "Source Han Serif"
    assert typst_family_name("Source Han Sans CN") == "Source Han Sans"
    assert typst_family_name("FandolFang") == "FandolFang R"
    assert typst_family_name("LXGW WenKai") == "霞鶩文楷"

    cat = discover_multiscript_catalog()
    if cat.has_family("Source Han Serif CN") and cat.has_family("Source Han Sans CN"):
        tp = tmp_path / "font_check.typ"
        op = tmp_path / "font_check.pdf"
        tp.write_text(
            f'#set text(font: "{cat.typst_name("Source Han Serif CN")}", size: 12pt)\n'
            f'宋体正文 #text(font: "{cat.typst_name("Source Han Sans CN")}", weight: "bold")[粗黑体标题]\n',
            encoding="utf-8",
        )
        typst.compile(
            str(tp),
            output=str(op),
            font_paths=cat.dirs_for_families(["Source Han Serif CN", "Source Han Sans CN"]),
            ignore_system_fonts=True,
        )
        with pdfplumber.open(op) as pdf:
            embedded = sorted({c.get("fontname", "") for pg in pdf.pages for c in pg.chars})
        assert any("SourceHanSerifCN" in f for f in embedded), f"Expected SourceHanSerifCN in {embedded}"
        assert any("SourceHanSansCN-Bold" in f for f in embedded), f"Expected SourceHanSansCN-Bold in {embedded}"


def test_v11_analysis_by_synthesis_table_shading_and_residual_guards(tmp_path: Path) -> None:
    """Verify v11 Analysis-by-Synthesis font matching, per-cell table shading, and vertical/figure barriers."""
    from bookrecon.facsimile.layers import FigureLayer, PageVectorLayers, VectorRule
    from bookrecon.facsimile.line_fitter import FacsimileLine
    from bookrecon.facsimile.native_renderer import (
        MathXObjectCompiler,
        _build_native_uwave_path,
        _emit_native_table_items,
        build_native_font_bank,
    )
    from bookrecon.facsimile.residual_healer import (
        _expand_span_across_adjacent_red,
        _line_horizontal_partition,
        detect_closed_boxes,
    )
    from bookrecon.glyphs.font_catalog import InferredFontPalette, discover_multiscript_catalog

    # 1. Per-cell table background shading extraction restores gray header fills natively!
    pw_bp, ph_bp = 420.0, 595.0
    scale = 2.0
    scan_g = np.full((round(ph_bp * scale), round(pw_bp * scale)), 248, dtype=np.uint8)
    # Paint row 0 header [40..380, 100..124] with realistic gray fill luma=224
    scan_g[round(100 * scale) : round(124 * scale), round(40 * scale) : round(380 * scale)] = 224
    cat = discover_multiscript_catalog()
    pal = InferredFontPalette()
    bank = build_native_font_bank(pal, cat)
    mc = MathXObjectCompiler("TeX Gyre Termes Math", [], tmp_path / "m_tbl")
    nt_tbl = {
        "bbox_bp": [40.0, 100.0, 380.0, 172.0],
        "table_style": "full_grid",
        "table_rows": [
            [{"text": "物理量"}, {"text": "符号"}, {"text": "标准数值"}],
            [{"text": "真空光速"}, {"text": "c"}, {"text": "2.9979"}],
            [{"text": "普朗克常数"}, {"text": "h"}, {"text": "6.6261"}],
        ],
    }
    ink_d = np.zeros_like(scan_g, dtype=np.float32)
    t_items = _emit_native_table_items(
        nt_tbl, bank, mc, ink_d, pw_bp, ph_bp, layer_base=2.0, scan_gray=scan_g, paper_luma=248.0
    )
    shaded_fills = [it for it in t_items if it.get("type") == "path" and it.get("fill") is not None]
    assert len(shaded_fills) == 3, f"Expected 3 shaded header cells, got {len(shaded_fills)}"

    # 2. Closed-box detection + horizontal partition + figure stop in `_expand_span_across_adjacent_red`!
    layers = PageVectorLayers(
        rules=[
            VectorRule(orientation="h", x0_bp=30.0, y0_bp=150.0, x1_bp=185.0, y1_bp=150.0, stroke_bp=0.8),
            VectorRule(orientation="h", x0_bp=30.0, y0_bp=240.0, x1_bp=185.0, y1_bp=240.0, stroke_bp=3.5),
            VectorRule(orientation="v", x0_bp=30.0, y0_bp=150.0, x1_bp=30.0, y1_bp=240.0, stroke_bp=0.8),
            VectorRule(orientation="v", x0_bp=185.0, y0_bp=150.0, x1_bp=185.0, y1_bp=240.0, stroke_bp=3.5),
        ],
        figures=[
            FigureLayer(x_bp=260.0, y_bp=300.0, width_bp=120.0, height_bp=90.0, asset_rel_path="assets/fig.pdf"),
        ],
    )
    boxes = detect_closed_boxes(layers, pw_bp, ph_bp)
    assert len(boxes) == 1
    ln_in_box = FacsimileLine(
        line_id="L1", kind="text", x0_bp=40.0, y0_bp=165.0, x1_bp=175.0, y1_bp=175.0, raw_text="旁注", typst_markup="旁注"
    )
    lo_x, hi_x = _line_horizontal_partition(ln_in_box, layers, pw_bp)
    assert lo_x >= 32.0 and hi_x <= 183.0

    # Expansion must NEVER cross into a figure bbox at x=260..380!
    ln_near_fig = FacsimileLine(
        line_id="L2", kind="text", x0_bp=80.0, y0_bp=320.0, x1_bp=210.0, y1_bp=332.0, raw_text="U={(x,2x)}", typst_markup="U={(x,2x)}"
    )
    red_fake = np.zeros((round(ph_bp * scale), round(pw_bp * scale)), dtype=np.uint8)
    red_fake[round(318 * scale) : round(334 * scale), round(220 * scale) : round(340 * scale)] = 1
    ex0, _ey0, ex1, _ey1 = _expand_span_across_adjacent_red(ln_near_fig, red_fake, layers, [ln_near_fig], pw_bp, ph_bp)
    assert ex1 <= 258.5, f"Line expanded into figure bbox! ex1={ex1}"
    assert ex0 >= 12.0

    # 3. Crisp quadratic Bezier wavy underline control amplitude (>= 2.0pt -> peak >= 1.0pt)
    uw = _build_native_uwave_path(100.0, 160.0, 80.0)
    q_ys = [cmd[2] for cmd in uw["commands"] if cmd[0] == "Q"]
    assert max(abs(y - 80.0) for y in q_ys) >= 2.0


def test_v12_period_topology_and_lattice_no_hardcoded_hollow_dot() -> None:
    """Verify v12 2D period topology (`。` vs `．`), decimal safety, and removal of hardcoded `.` -> `。`."""
    from bookrecon.content.lattice import HALF_TO_FULL_PUNCT, slot_candidates
    from bookrecon.facsimile.stylesheet import (
        _component_has_interior_hole,
        normalize_text_period_style,
    )

    # 1. content/lattice.py MUST NOT hardcode "." -> "。"!
    assert "." not in HALF_TO_FULL_PUNCT
    cands = slot_candidates(".", 0.9, is_cjk_context=True, book_period_char="．")
    assert "．" in cands and "." in cands
    cands_default = slot_candidates(".", 0.9, is_cjk_context=True)
    assert "．" in cands_default and "。" in cands_default and "." in cands_default

    # 2. Pure 2D connected-component hole topology distinguishes hollow `。` from solid `．`
    hollow = np.zeros((16, 16), dtype=np.uint8)
    cv2.circle(hollow, (8, 8), 5, 1, thickness=2)
    solid = np.zeros((16, 16), dtype=np.uint8)
    cv2.circle(solid, (8, 8), 3, 1, thickness=-1)
    assert _component_has_interior_hole(hollow) is True
    assert _component_has_interior_hole(solid) is False

    # 3. normalize_text_period_style preserves decimals and pulls trailing `。` out of `$...$`
    s = normalize_text_period_style("设 x = 3.14，则 $U_1 + U_2。$ 结束。", "．")
    assert "3.14" in s
    assert "$U_1 + U_2$．" in s
    assert "结束．" in s
    assert "。" not in s


def test_v12_discrete_stylesheet_single_row_crop_and_strict_eval(tmp_path: Path) -> None:
    """Verify L4 discrete stylesheet locking, single-row VL cropping, deduplication, and strict collision audit."""
    import json

    from bookrecon.bench.strict_eval import _audit_native_stylesheet, _count_char_overlap_collisions
    from bookrecon.facsimile.layers import PageVectorLayers
    from bookrecon.facsimile.line_fitter import FacsimileLine
    from bookrecon.facsimile.residual_healer import (
        _crop_single_row_isolated,
        deduplicate_overlapping_lines,
    )
    from bookrecon.facsimile.stylesheet import (
        BookStyleSheet,
        BookStyleSpec,
        bind_lines_to_stylesheet,
        snap_discrete_size_pt,
    )
    from bookrecon.glyphs.font_catalog import discover_multiscript_catalog

    # 1. Discrete size ladder snapping
    assert snap_discrete_size_pt(10.42) == 10.5
    assert snap_discrete_size_pt(9.1) == 9.0

    # 2. Style-sheet binding locks ALL body lines to ONE exact discrete size!
    ss = BookStyleSheet(
        body_size_pt=10.5,
        body_leading_pt=16.0,
        period_style="fullwidth_dot",
        period_char="．",
        styles={
            "body": BookStyleSpec(style_id="body", size_pt=10.5, font_role="body"),
            "heading_1": BookStyleSpec(style_id="heading_1", size_pt=14.0, font_role="heading", bold=True),
            "heading_2": BookStyleSpec(style_id="heading_2", size_pt=12.0, font_role="heading", bold=True),
            "theorem_head": BookStyleSpec(style_id="theorem_head", size_pt=10.5, font_role="heading", bold=True),
            "sidebar": BookStyleSpec(style_id="sidebar", size_pt=9.0, font_role="body"),
            "footnote": BookStyleSpec(style_id="footnote", size_pt=8.5, font_role="body"),
            "header": BookStyleSpec(style_id="header", size_pt=9.0, font_role="body"),
            "caption": BookStyleSpec(style_id="caption", size_pt=9.5, font_role="body"),
            "mono": BookStyleSpec(style_id="mono", size_pt=9.0, font_role="mono"),
        },
    )
    lines = [
        FacsimileLine(
            line_id="L1",
            kind="text",
            x0_bp=40.0,
            y0_bp=120.0,
            x1_bp=380.0,
            y1_bp=131.0,
            raw_text="正文第一行。",
            typst_markup="正文第一行。",
            size_pt=8.3,
        ),
        FacsimileLine(
            line_id="L2",
            kind="text",
            x0_bp=40.0,
            y0_bp=138.0,
            x1_bp=380.0,
            y1_bp=150.0,
            raw_text="正文第二行。",
            typst_markup="正文第二行。",
            size_pt=11.2,
        ),
        FacsimileLine(
            line_id="L3",
            kind="text",
            x0_bp=40.0,
            y0_bp=120.5,
            x1_bp=380.0,
            y1_bp=131.5,
            raw_text="正文第一行",
            typst_markup="正文第一行",
            size_pt=9.5,
        ),
    ]
    removed = deduplicate_overlapping_lines(lines)
    assert removed == 1
    assert len(lines) == 2
    bind_lines_to_stylesheet(lines, ss, PageVectorLayers(), pw_bp=420.0, ph_bp=595.0)
    assert all(ln.style_id == "body" and ln.size_pt == 10.5 for ln in lines)
    assert all("。" not in ln.typst_markup and "．" in ln.typst_markup for ln in lines)

    # 3. Single-row isolated cropper masks stray top/bottom adjacent rows white!
    scan = np.full((240, 400), 255, dtype=np.uint8)
    scan[30:50, 40:360] = 20   # stray row above
    scan[95:115, 40:360] = 20  # target row (y_bp ~ 95..115 at scale=1)
    scan[160:180, 40:360] = 20  # stray row below
    crop = _crop_single_row_isolated(scan, 35.0, 90.0, 365.0, 120.0, pw_bp=400.0, ph_bp=240.0, single_row_only=True)
    assert crop is not None
    # Top and bottom edges of the crop must be white (stray rows masked out!)
    assert int(crop[0:8, :].min()) == 255
    assert int(crop[-8:, :].min()) == 255

    # 4. Strict collision detector catches 45% vertical overlap between two rows
    overlapping_chars = [
        {"text": "在", "x0": 37.0, "x1": 46.0, "top": 155.0, "bottom": 164.0},
        {"text": "类", "x0": 38.0, "x1": 47.0, "top": 160.0, "bottom": 169.0},
    ]
    assert _count_char_overlap_collisions(overlapping_chars) == 1

    # 5. Native stylesheet audit validates style_token_coverage == 1.0 & distinct_body_sizes == 1
    dl = {
        "backend": "native_l4_v12",
        "stylesheet": ss.model_dump(),
        "pages": [
            {
                "id": "p0001",
                "width": 420.0,
                "height": 595.0,
                "items": [
                    {
                        "type": "glyphs",
                        "style_id": "body",
                        "font_id": "body_cjk",
                        "size": 10.5,
                        "glyphs": [
                            {"unicode": "正", "x": 40.0, "y": 120.0},
                            {"unicode": "文", "x": 50.5, "y": 120.0},
                            {"unicode": "测", "x": 61.0, "y": 120.0},
                            {"unicode": "试", "x": 71.5, "y": 120.0},
                        ],
                    }
                ],
            }
        ],
    }
    dl_p = tmp_path / "book.native.json"
    dl_p.write_text(json.dumps(dl, ensure_ascii=False), encoding="utf-8")
    aud = _audit_native_stylesheet(dl_p, None)
    assert aud["has_stylesheet"] is True
    assert aud["style_token_coverage"] == 1.0
    assert aud["distinct_body_sizes"] == 1
    assert aud["body_size_cv"] == 0.0
    assert aud["per_page_max_cjk_gap_em"][1] <= 1.05

    # 6. Catalog includes Latin Modern when TeX Live lm fonts are installed, and static finder avoids Keyboard faces
    cat = discover_multiscript_catalog()
    if Path("/usr/local/texlive/2026/texmf-dist/fonts/opentype/public/lm").is_dir():
        assert cat.has_family("Latin Modern Roman")
        assert cat.has_family("Latin Modern Math")
    if Path("/usr/local/texlive/2026/texmf-dist/fonts/opentype/public/libertinus-fonts").is_dir():
        from bookrecon.facsimile.native_renderer import _find_static_otf_in_dirs

        hit = _find_static_otf_in_dirs(
            ["/usr/local/texlive/2026/texmf-dist/fonts/opentype/public/libertinus-fonts"],
            "Libertinus Serif",
        )
        assert hit is not None
        assert "keyboard" not in hit[0].lower() and "libertinusserif" in hit[0].lower()




