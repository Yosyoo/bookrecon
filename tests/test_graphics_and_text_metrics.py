"""Synthetic image, font, math and punctuation checks shared by the production pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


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


def test_math_conv_lbrace_rbrace() -> None:
    """LaTeX braces must compile as delimiters."""
    from bookrecon.typst_engine.math_conv import latex_math_to_typst

    t_res = latex_math_to_typst(r"v + U = \lbrace v + u : u \in U \rbrace")
    t_str = t_res[0] if isinstance(t_res, tuple) else str(t_res)
    assert "lbrace" not in t_str
    assert "rbrace" not in t_str
    assert "{" in t_str and "}" in t_str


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


def test_period_topology_and_lattice_no_hardcoded_hollow_dot() -> None:
    """Verify 2D period topology (`。` vs `．`), decimal safety, and removal of hardcoded `.` -> `。`."""
    from bookrecon.content.lattice import HALF_TO_FULL_PUNCT, slot_candidates
    from bookrecon.punctuation import (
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


def test_collision_detector_finds_overlapping_rows() -> None:
    from bookrecon.bench.strict_eval import _count_char_overlap_collisions

    overlapping_chars = [
        {"text": "在", "x0": 37.0, "x1": 46.0, "top": 155.0, "bottom": 164.0},
        {"text": "类", "x0": 38.0, "x1": 47.0, "top": 160.0, "bottom": 169.0},
    ]
    assert _count_char_overlap_collisions(overlapping_chars) == 1

def test_catalog_includes_installed_latin_modern() -> None:
    from bookrecon.glyphs.font_catalog import discover_multiscript_catalog

    cat = discover_multiscript_catalog()
    if Path("/usr/local/texlive/2026/texmf-dist/fonts/opentype/public/lm").is_dir():
        assert cat.has_family("Latin Modern Roman")
        assert cat.has_family("Latin Modern Math")


def test_font_prior_uses_audited_lossless_swatch_and_filters_roles(tmp_path, monkeypatch):
    import base64
    import io
    import json

    from bookrecon import vlm_client
    from bookrecon.config import VLMConfig
    from bookrecon.spec.hierarchy import query_mllm_hierarchy_priors

    cfg = VLMConfig(base_url="https://example.test", model="synthetic", max_image_edge=50)
    monkeypatch.setenv(cfg.api_key_env, "synthetic")
    swatch = tmp_path / "swatch.png"
    pixels = np.arange(128 * 256, dtype=np.uint8).reshape(128, 256)
    assert cv2.imwrite(str(swatch), pixels)

    def request(req, **kwargs):
        data = json.loads(req.data)
        encoded = data["messages"][0]["content"][1]["image_url"]["url"]
        prefix, b64 = encoded.split(",")
        assert prefix == "data:image/png;base64"
        recovered = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_GRAYSCALE)
        assert np.array_equal(recovered, pixels)
        answer = {"heading": "heiti", "note": ["invalid"], "other": "songti"}
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(answer)}}]}).encode())

    monkeypatch.setattr(vlm_client, "urlopen", request)
    with vlm_client.record_model_calls() as calls:
        assert query_mllm_hierarchy_priors(swatch, [], cfg) is None
        assert query_mllm_hierarchy_priors(swatch, ["heading", "note"], cfg) == {"heading": "heiti"}
    assert len(calls) == 1 and calls[0]["images"] == 1
    assert calls[0]["status"]["outcome"] == "received"
