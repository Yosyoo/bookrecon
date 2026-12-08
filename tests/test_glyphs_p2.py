"""Tests for P2 (S4 / M2): glyph atlas, forward-domain font retrieval, and TTF reconstruction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from bookrecon.forward import apply_degradation
from bookrecon.glyphs.atlas import (
    AtlasCharEntry,
    GlyphAtlas,
    RawCharInstance,
    build_glyph_prototype,
)
from bookrecon.glyphs.reconstruct import (
    evaluate_clean_glyph_iou,
    reconstruct_font_from_atlas,
)
from bookrecon.glyphs.retrieve import (
    CandidateFont,
    discover_cjk_fonts,
    render_candidate_glyph_4x,
    retrieve_font_from_atlas,
)
from bookrecon.program import DegradationParams


def _make_synthetic_atlas(
    true_font: CandidateFont,
    chars: list[str],
    tmp_path: Path,
    *,
    pitch_px: float = 42.0,
    sigma_px: float = 0.85,
    delta_px: float = 0.20,
    n_instances: int = 8,
) -> GlyphAtlas:
    """Create a realistic synthetic multi-instance GlyphAtlas from `true_font` with blur + spread + shift."""
    rng = np.random.default_rng(123)
    upscale = 4
    canvas_1x = 61
    canvas_4x = canvas_1x * upscale
    size_4x = round(pitch_px * upscale)
    deg = DegradationParams(
        sigma_px=sigma_px,
        delta_px=delta_px,
        ink_level=24.0,
        paper_level=246.0,
        noise_sigma=3.5,
    )

    blur_dir = tmp_path / "blur_4x"
    sr_dir = tmp_path / "sr_4x"
    blur_dir.mkdir(parents=True, exist_ok=True)
    sr_dir.mkdir(parents=True, exist_ok=True)
    entries: dict[str, AtlasCharEntry] = {}

    for ch in chars:
        clean_4x = render_candidate_glyph_4x(true_font, ch, size_4x, canvas_4x)
        assert clean_4x is not None
        clean_gray_4x = np.clip(np.rint((1.0 - clean_4x) * 255.0), 0, 255).astype(np.uint8)
        raw_instances: list[RawCharInstance] = []
        for k in range(n_instances):
            # Random subpixel shift at 4x before degradation
            sx = float(rng.uniform(-1.5, 1.5))
            sy = float(rng.uniform(-1.5, 1.5))
            import cv2

            mat = np.array([[1.0, 0.0, sx * upscale], [0.0, 1.0, sy * upscale]], dtype=np.float32)
            shifted_4x = cv2.warpAffine(
                clean_gray_4x, mat, (canvas_4x, canvas_4x), borderValue=255
            )
            scan_1x = apply_degradation(shifted_4x, deg, rng=rng, supersample=upscale)
            dens_1x = np.clip((deg.paper_level - scan_1x.astype(np.float32)) / 222.0, 0.0, 1.0)
            raw_instances.append(
                RawCharInstance(
                    char=ch,
                    conf=0.99,
                    page_number=k + 1,
                    bbox_px=(0.0, 0.0, pitch_px, pitch_px),
                    crop_density=dens_1x,
                )
            )

        blur_hi, sr_hi, outs, mean_res = build_glyph_prototype(
            raw_instances, body_pitch_px=pitch_px, sigma_px=sigma_px, upscale=upscale
        )
        code = f"u{ord(ch):04x}"
        bp = blur_dir / f"{code}.png"
        sp = sr_dir / f"{code}.png"
        Image.fromarray(np.clip(np.rint((1.0 - blur_hi) * 255.0), 0, 255).astype(np.uint8)).save(bp)
        Image.fromarray(np.clip(np.rint((1.0 - sr_hi) * 255.0), 0, 255).astype(np.uint8)).save(sp)
        entries[ch] = AtlasCharEntry(
            char=ch,
            n_total=n_instances,
            n_inliers=n_instances - len(outs),
            n_outliers=len(outs),
            mean_residual=round(mean_res, 5),
            blur_4x_path=str(bp),
            sr_4x_path=str(sp),
            ink_fraction=round(float(np.mean(sr_hi > 0.5)), 5),
        )

    return GlyphAtlas(
        source_path="synthetic.pdf",
        body_pitch_px=pitch_px,
        canvas_1x_px=canvas_1x,
        upscale=upscale,
        sigma_px=sigma_px,
        pages_processed=n_instances,
        total_instances=len(chars) * n_instances,
        entries=entries,
    )


def test_font_retrieval_and_out_of_library_reconstruction(tmp_path: Path):
    fonts = discover_cjk_fonts()
    assert len(fonts) >= 3, f"Expected >= 3 CJK fonts, found {len(fonts)}"

    # Pick FangZheng ShuSong if available, else first serif font
    true_font = next((f for f in fonts if "FZShuSong" in f.family), fonts[0])
    test_chars = list("的在是不了有和人这中大为上个国我以要他时")
    atlas = _make_synthetic_atlas(true_font, test_chars, tmp_path, sigma_px=0.85, delta_px=0.20)

    # 1. In-library retrieval must identify the exact true font AND recover delta_px ~ 0.20
    ret = retrieve_font_from_atlas(atlas, candidates=fonts, max_eval_chars=20)
    assert ret.best.font.font_id == true_font.font_id, (
        f"Expected {true_font.font_id}, got {ret.best.font.font_id}"
    )
    assert abs(ret.estimated_delta_px - 0.20) < 0.16, (
        f"delta_px mismatch: est={ret.estimated_delta_px}, truth=0.20"
    )

    # 2. Out-of-library leave-one-out: withhold true font family, reconstruct TTF, verify +0.05 IoU
    others = [f for f in fonts if f.family != true_font.family]
    ret_loo = retrieve_font_from_atlas(atlas, candidates=others, max_eval_chars=20)
    best_other = ret_loo.best.font

    rec = reconstruct_font_from_atlas(
        atlas,
        tmp_path / "reconstructed.ttf",
        delta_px=ret_loo.estimated_delta_px,
    )
    assert rec.glyphs_reconstructed == len(test_chars)
    assert rec.harfbuzz_verified is True
    assert rec.pil_verified is True

    rec_cand = CandidateFont(
        font_id="reconstructed",
        family=rec.font_name,
        subfamily="Regular",
        postscript_name=f"{rec.font_name}-Regular",
        path=rec.font_path,
        face_index=0,
        sha256=rec.font_sha256,
    )
    iou_rec = evaluate_clean_glyph_iou(rec_cand, true_font, test_chars)
    iou_other = evaluate_clean_glyph_iou(best_other, true_font, test_chars)
    assert iou_rec["mean_iou"] >= iou_other["mean_iou"] + 0.05, (
        f"Reconstructed IoU ({iou_rec['mean_iou']}) did not beat best library fallback "
        f"({best_other.font_id}: {iou_other['mean_iou']}) by >= 0.05"
    )
