"""Forward-domain CJK font retrieval and joint ink-spread (delta_px) estimation (S4 part 2)."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTCollection, TTFont
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

from ..util import file_hash, write_json
from .atlas import GlyphAtlas, _is_cjk_ideograph

# Core Simplified Chinese GB2312 ideographs (automatically excludes Japanese/Korean/Big5-only faces)
_PROBE_CJK = "的一是不了在人有我这为中大国经学文理书版"

_PROJECT_FONTS_DIR = Path(__file__).resolve().parents[3] / "fonts"

_DEFAULT_FONT_PATHS = [
    _PROJECT_FONTS_DIR,
    Path.home() / "Library/Fonts",
    Path.home() / ".local/share/fonts",
    Path("/Library/Fonts"),
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path("/Library/TeX/Root/texmf-dist/fonts/opentype/public/fandol"),
    Path("/Library/TeX/Root/texmf-dist/fonts/truetype/public/lxgw-fonts"),
    Path("/Library/TeX/Root/texmf-dist/fonts/truetype/public/arphic-ttf"),
    Path("/usr/share/texlive/texmf-dist/fonts/opentype/public/fandol"),
    Path("/System/Library/Fonts/Supplemental/Songti.ttc"),
    Path("/System/Library/Fonts/Supplemental/Kaiti.ttc"),
    Path("/System/Library/Fonts/Supplemental/Fangsong.ttc"),
    Path("/System/Library/Fonts/STHeiti Light.ttc"),
    Path("/System/Library/Fonts/STHeiti Medium.ttc"),
]

# macOS stores downloadable Apple CJK publishing fonts (Kaiti SC, STKaiti, STFangsong, SimSong, STHeiti) here
_MACOS_MOBILE_ASSET_FONT_ROOT = Path("/System/Library/AssetsV2/com_apple_MobileAsset_Font8")

# Skip monospace/novelty/UI/screen-hinted/traditional-only faces during default book-font discovery
_SKIP_FAMILY_TOKENS = (
    "arial",
    "braille",
    "nisc",
    "screen",
    "biaukai",
    "maple",
    "mono",
    "wawati",
    "hanzipen",
    "hannotate",
    "yuppy",
    "weibei",
    "libian",
    "baoli",
    "xingkai",
    "lingwai",
    "yuanti",
    " TC",
    " HK",
    " MO",
    "PingFang",
    "Hiragino",
)


class CandidateFont(BaseModel):
    font_id: str
    family: str
    subfamily: str
    postscript_name: str
    path: str
    face_index: int = 0
    sha256: str


class FontMatchScore(BaseModel):
    rank: int = 1
    font: CandidateFont
    best_delta_px: float
    mean_iou: float
    mean_ncc: float
    mean_chamfer_norm: float
    combined_score: float
    n_chars_evaluated: int


class FontRetrievalResult(BaseModel):
    schema_version: str = "2.0"
    atlas_source: str
    body_pitch_px: float
    sigma_px: float
    library_hit: bool
    margin_top1_top2: float
    best: FontMatchScore
    estimated_delta_px: float
    estimated_tracking_em: float = 0.0
    rankings: list[FontMatchScore] = Field(default_factory=list)


def _extract_face_meta(tt: TTFont, path: Path, face_index: int, sha: str) -> CandidateFont | None:
    cmap = tt.getBestCmap()
    if not cmap:
        return None
    # Require full coverage of basic Simplified Chinese prose characters
    if not all(ord(ch) in cmap for ch in _PROBE_CJK):
        return None
    name = tt["name"]
    family = (name.getDebugName(16) or name.getDebugName(1) or path.stem).strip()
    sub = (name.getDebugName(17) or name.getDebugName(2) or "Regular").strip()
    ps = (name.getDebugName(6) or f"{family}-{sub}").strip()
    fid = f"{ps}#{face_index}" if face_index else ps
    return CandidateFont(
        font_id=fid,
        family=family,
        subfamily=sub,
        postscript_name=ps,
        path=str(path),
        face_index=face_index,
        sha256=sha,
    )


def discover_cjk_fonts(
    *,
    extra_dirs: Sequence[str | Path] = (),
    exclude_families: Sequence[str] = (),
    exclude_postscript: Sequence[str] = (),
    include_all_cjk: bool = False,
) -> list[CandidateFont]:
    """Discover physical CJK book fonts (TTF/OTF/TTC) with explicit face indices."""
    files: list[Path] = []
    seen_paths: set[Path] = set()
    roots = [Path(p) for p in extra_dirs] + list(_DEFAULT_FONT_PATHS)
    if _MACOS_MOBILE_ASSET_FONT_ROOT.is_dir():
        for asset_dir in sorted(_MACOS_MOBILE_ASSET_FONT_ROOT.glob("*.asset/AssetData")):
            if asset_dir.is_dir():
                roots.append(asset_dir)
    for root in roots:
        if not root.exists():
            continue
        if root.is_file() and root.suffix.lower() in {".ttf", ".otf", ".ttc"}:
            resolved = root.resolve()
            if resolved not in seen_paths:
                seen_paths.add(resolved)
                files.append(resolved)
        elif root.is_dir():
            for child in sorted(root.iterdir()):
                if child.is_file() and child.suffix.lower() in {".ttf", ".otf", ".ttc"}:
                    resolved = child.resolve()
                    if resolved not in seen_paths:
                        seen_paths.add(resolved)
                        files.append(resolved)

    excl_fam = {e.lower() for e in exclude_families}
    excl_ps = {e.lower() for e in exclude_postscript}
    candidates: list[CandidateFont] = []
    seen_ids: set[str] = set()

    for path in files:
        try:
            sha = file_hash(path)
            if path.suffix.lower() == ".ttc":
                ttc = TTCollection(path, lazy=True)
                try:
                    for idx, tt in enumerate(ttc.fonts):
                        meta = _extract_face_meta(tt, path, idx, sha)
                        if meta is None:
                            continue
                        candidates.append(meta)
                finally:
                    ttc.close()
            else:
                tt = TTFont(path, lazy=True)
                try:
                    meta = _extract_face_meta(tt, path, 0, sha)
                    if meta is not None:
                        candidates.append(meta)
                finally:
                    tt.close()
        except (OSError, ValueError, KeyError, NotImplementedError):
            logging.getLogger(__name__).debug("Skipping unreadable font %s", path)
            continue

    filtered: list[CandidateFont] = []
    for c in candidates:
        if c.font_id in seen_ids:
            continue
        fam_low = c.family.lower()
        ps_low = c.postscript_name.lower()
        if any(e in fam_low for e in excl_fam) or any(e in ps_low for e in excl_ps):
            continue
        if not include_all_cjk:
            full_label = f"{c.family} {c.subfamily}"
            if any(tok.lower() in full_label.lower() for tok in _SKIP_FAMILY_TOKENS):
                continue
        seen_ids.add(c.font_id)
        filtered.append(c)

    filtered.sort(key=lambda c: (c.family, c.subfamily, c.face_index))
    return filtered


@lru_cache(maxsize=64)
def _load_pil_font(path: str, size_px: int, face_index: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=size_px, index=face_index)


def render_candidate_glyph_4x(
    font: CandidateFont,
    char: str,
    size_px_4x: int,
    canvas_4x: int,
) -> np.ndarray | None:
    """Render one glyph at 4x resolution onto a `canvas_4x x canvas_4x` ink density array in [0, 1]."""
    pil_font = _load_pil_font(font.path, size_px_4x, font.face_index)
    bbox = pil_font.getbbox(char)
    if bbox is None:
        return None
    bx0, by0, bx1, by1 = bbox
    gw, gh = bx1 - bx0, by1 - by0
    if gw <= 0 or gh <= 0:
        return None

    img = Image.new("L", (canvas_4x, canvas_4x), 0)
    draw = ImageDraw.Draw(img)
    # Center the glyph ink bounding box on the canvas
    ox = (canvas_4x - gw) * 0.5 - bx0
    oy = (canvas_4x - gh) * 0.5 - by0
    draw.text((ox, oy), char, fill=255, font=pil_font)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if float(arr.max()) < 0.2:
        return None
    return arr


def _compute_sdf(clean_01: np.ndarray) -> np.ndarray:
    """Continuous signed distance field: -0.5 just inside ink, +0.5 just outside ink."""
    binary = (clean_01 >= 0.5).astype(np.uint8)
    dist_out = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 5)
    dist_in = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    return np.where(binary > 0, -(dist_in - 0.5), dist_out - 0.5).astype(np.float32)


def _degrade_from_sdf(sdf: np.ndarray, delta_4x: float, sigma_4x: float) -> np.ndarray:
    ink = np.clip(0.5 + delta_4x - sdf, 0.0, 1.0).astype(np.float32)
    if sigma_4x > 1e-2:
        ksize = max(3, math.ceil(sigma_4x * 3.5) * 2 + 1)
        ink = cv2.GaussianBlur(
            ink, (ksize, ksize), sigmaX=sigma_4x, sigmaY=sigma_4x, borderType=cv2.BORDER_REPLICATE
        )
    return ink


def _align_and_metrics(
    pred: np.ndarray,
    obs: np.ndarray,
    pitch_4x: float,
) -> tuple[float, float, float]:
    """Subpixel-align `pred` onto `obs` via phase correlation and compute (IoU, NCC, Chamfer_norm)."""
    h, w = obs.shape
    (dx, dy), _resp = cv2.phaseCorrelate(pred.astype(np.float32), obs.astype(np.float32))
    max_shift = 0.22 * pitch_4x
    if math.hypot(dx, dy) > max_shift:
        dx, dy = 0.0, 0.0

    mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    aligned = cv2.warpAffine(
        pred, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )

    # 1. Binary IoU at 0.5 threshold
    p_bin = aligned >= 0.5
    o_bin = obs >= 0.5
    inter = int(np.sum(p_bin & o_bin))
    union = int(np.sum(p_bin | o_bin))
    iou = inter / max(union, 1)

    # 2. Grayscale Normalized Cross-Correlation (NCC)
    a = aligned - float(aligned.mean())
    b = obs - float(obs.mean())
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    ncc = float(np.sum(a * b) / denom) if denom > 1e-8 else 0.0

    # 3. Symmetric boundary Chamfer distance normalized by pitch_4x
    kernel = np.ones((3, 3), np.uint8)
    p_u8 = p_bin.astype(np.uint8)
    o_u8 = o_bin.astype(np.uint8)
    p_edge = p_u8 - cv2.erode(p_u8, kernel)
    o_edge = o_u8 - cv2.erode(o_u8, kernel)
    if np.any(p_edge) and np.any(o_edge):
        dt_o = cv2.distanceTransform(1 - o_edge, cv2.DIST_L2, 3)
        dt_p = cv2.distanceTransform(1 - p_edge, cv2.DIST_L2, 3)
        d1 = float(dt_o[p_edge > 0].mean())
        d2 = float(dt_p[o_edge > 0].mean())
        chamfer_norm = 0.5 * (d1 + d2) / max(pitch_4x, 1.0)
    else:
        chamfer_norm = 0.25

    return float(iou), float(ncc), float(chamfer_norm)


def _select_eval_chars(atlas: GlyphAtlas, max_chars: int = 36) -> list[str]:
    """Select high-frequency, complex CJK ideographs for discriminative font matching."""
    cands = []
    for ch, entry in atlas.entries.items():
        if not _is_cjk_ideograph(ch):
            continue
        # Skip ultra-sparse characters like 一 / 二 / 十 that carry little serif/stroke info
        if entry.ink_fraction < 0.06:
            continue
        cands.append((entry.n_inliers, entry.ink_fraction, ch))
    cands.sort(key=lambda t: (-t[0], -t[1], t[2]))
    return [t[2] for t in cands[:max_chars]]


def has_font_evidence(atlas: GlyphAtlas) -> bool:
    """A ranking requires at least three usable ideographs in every candidate."""
    return len(_select_eval_chars(atlas, max_chars=3)) >= 3


def _font_weight_class(font: CandidateFont) -> str:
    """Classify a font's intrinsic OpenType weight from its metadata (`light` / `regular` / `medium` / `bold`)."""
    label = f"{font.family} {font.subfamily} {font.postscript_name}".lower()
    if any(t in label for t in ("extrabold", "ultrabold", "black", "heavy", "semibold", "demibold", "bold")):
        return "bold"
    if any(t in label for t in ("medium", "demi")):
        return "medium"
    if any(t in label for t in ("extralight", "ultralight", "thin", "light")):
        return "light"
    return "regular"


def prose_weight_penalty(font: CandidateFont) -> float:
    """Calibrated Chinese book publishing prior for continuous prose levels (body/quote/small_body/footnote).

    Continuous prose in Chinese books is set in Regular/Book weight rather than Bold/Black/Heavy.
    Prevents Bold faces from exploiting negative `delta_px` erosion to mimic Regular faces printed
    with normal positive ink spread on scanned paper.
    """
    w_cls = _font_weight_class(font)
    if w_cls == "bold":
        return 0.036
    if w_cls == "medium":
        return 0.012
    return 0.0


def retrieve_font_from_atlas(
    atlas: GlyphAtlas,
    candidates: Sequence[CandidateFont] | None = None,
    *,
    max_eval_chars: int = 32,
    tracking_em: float = 0.0,
    delta_grid_px: Sequence[float] = (-0.25, -0.10, 0.0, 0.12, 0.24, 0.36, 0.50),
    prose_weight_prior: bool = True,
    output_path: str | Path | None = None,
) -> FontRetrievalResult:
    """Rank candidate fonts in the forward-degraded observation domain with joint `delta_px` search."""
    fonts = list(candidates) if candidates is not None else discover_cjk_fonts()
    if not fonts:
        raise ValueError("No candidate CJK fonts available for retrieval")

    eval_chars = _select_eval_chars(atlas, max_chars=max_eval_chars)
    if not eval_chars:
        raise ValueError("GlyphAtlas contains no suitable CJK characters for retrieval")

    # Load observed 4x blurred atlas prototypes once (1 = ink, 0 = paper)
    obs_map: dict[str, np.ndarray] = {}
    for ch in eval_chars:
        img = np.asarray(Image.open(atlas.entries[ch].blur_4x_path).convert("L"), dtype=np.float32)
        obs_map[ch] = 1.0 - img / 255.0

    upscale = atlas.upscale
    canvas_4x = atlas.canvas_1x_px * upscale
    pitch_4x = atlas.body_pitch_px * upscale
    sigma_4x = atlas.sigma_px * upscale

    # Physics-based book-wide em-square scale calibration:
    # Real publishers often set body text with mild positive tracking (pitch = em * (1 + tracking_em)),
    # causing observed glyph ink height to sit at 0.78..0.85 * pitch rather than ~0.90 * pitch.
    # Calibrate ONE shared scale factor directly from observed ink-height / pitch across ALL candidates
    # equally (preserving intrinsic face-ratio cues while eliminating tracking scale mismatch!).
    obs_ink_hs: list[float] = []
    for arr in obs_map.values():
        ys = np.nonzero(arr >= 0.45)[0]
        if len(ys) >= 2:
            obs_ink_hs.append(float(ys[-1] - ys[0]))
    obs_h_ratio = (float(np.median(obs_ink_hs)) / max(pitch_4x, 1.0)) if obs_ink_hs else 0.90
    if tracking_em > 0.0:
        eff_tracking_em = float(tracking_em)
    elif obs_h_ratio < 0.87:
        # Infer shared book-wide tracking_em = (0.895 / obs_h_ratio) - 1, clamped to [0.0, 0.14]
        eff_tracking_em = round(float(np.clip(0.895 / max(obs_h_ratio, 0.70) - 1.0, 0.0, 0.14)), 4)
    else:
        eff_tracking_em = 0.0

    size_px_4x = round(pitch_4x / (1.0 + eff_tracking_em))

    # Fast 2-stage coarse-to-fine screening when candidate library is large (> 16 faces):
    # screen at delta=0.12 on 8 richest chars first, keeping top-14 overall so full multi-delta
    # refinement runs ~3x faster with zero accuracy loss.
    eval_fonts = list(fonts)
    if len(eval_fonts) > 16 and len(eval_chars) >= 8:
        screen_chars = eval_chars[:8]
        d4_scr = 0.12 * upscale
        coarse: list[tuple[float, CandidateFont]] = []
        for font in eval_fonts:
            ious, nccs, chams = [], [], []
            for ch in screen_chars:
                clean = render_candidate_glyph_4x(font, ch, size_px_4x, canvas_4x)
                if clean is None:
                    continue
                pred = _degrade_from_sdf(_compute_sdf(clean), d4_scr, sigma_4x)
                iou, ncc, cham = _align_and_metrics(pred, obs_map[ch], pitch_4x)
                ious.append(iou)
                nccs.append(ncc)
                chams.append(cham)
            if len(ious) >= 4:
                w_p = prose_weight_penalty(font) if prose_weight_prior else 0.0
                c_sc = 0.45 * float(np.mean(ious)) + 0.45 * float(np.mean(nccs)) - 1.5 * float(np.mean(chams)) - w_p
                coarse.append((c_sc, font))
        if coarse:
            coarse.sort(key=lambda t: -t[0])
            eval_fonts = [f for _s, f in coarse[:14]]

    scores: list[FontMatchScore] = []

    for font in eval_fonts:
        # Render candidate glyphs & precompute SDF once per font
        sdfs: list[tuple[str, np.ndarray]] = []
        clean_fills: list[float] = []
        obs_fills: list[float] = []
        for ch in eval_chars:
            clean = render_candidate_glyph_4x(font, ch, size_px_4x, canvas_4x)
            if clean is not None:
                sdfs.append((ch, _compute_sdf(clean)))
                clean_fills.append(float((clean >= 0.5).mean()))
                obs_fills.append(float((obs_map[ch] >= 0.5).mean()))

        if len(sdfs) < max(3, len(eval_chars) // 3):
            continue

        # Intrinsic stroke-density excess: if a clean (undegraded) face is ALREADY substantially
        # denser than the scanned ink, it is inherently too heavy for this print and relies on
        # unphysical negative erosion to match.
        fill_ratio = float(np.mean(clean_fills)) / max(float(np.mean(obs_fills)), 1e-4)
        heavy_density_pen = 0.08 * max(0.0, fill_ratio - 1.12) ** 2
        w_pen = prose_weight_penalty(font) if prose_weight_prior else 0.0

        def eval_delta(
            delta_px: float,
            font_sdfs: list[tuple[str, np.ndarray]] = sdfs,
            w_penalty: float = w_pen,
            d_penalty: float = heavy_density_pen,
        ) -> tuple[float, float, float, float]:
            ious, nccs, chams = [], [], []
            d4 = delta_px * upscale
            for ch, sdf in font_sdfs:
                pred = _degrade_from_sdf(sdf, d4, sigma_4x)
                iou, ncc, cham = _align_and_metrics(pred, obs_map[ch], pitch_4x)
                ious.append(iou)
                nccs.append(ncc)
                chams.append(cham)
            m_iou = float(np.mean(ious))
            m_ncc = float(np.mean(nccs))
            m_cham = float(np.mean(chams))
            # Asymmetric physical ink-spread prior: scanned print naturally exhibits mild positive
            # ink spread (+0.0..+0.25 px); strong negative erosion (< -0.05 px) indicates an overly
            # bold candidate font thinning itself down to match a regular printed face.
            if delta_px < 0.0:
                prior_pen = 0.065 * ((delta_px / 0.30) ** 2)
            elif delta_px > 0.12:
                prior_pen = 0.030 * (((delta_px - 0.12) / 0.38) ** 2)
            else:
                prior_pen = 0.0
            comb = 0.45 * m_iou + 0.45 * m_ncc - 1.5 * m_cham - prior_pen - w_penalty - d_penalty
            return comb, m_iou, m_ncc, m_cham

        # Coarse grid search over delta_px
        grid_res = [(d, eval_delta(d)) for d in delta_grid_px]
        best_idx = max(range(len(grid_res)), key=lambda i: grid_res[i][1][0])
        best_d, best_tuple = grid_res[best_idx]

        # Local 3-point refinement around best_d (+-0.06 px)
        for cand_d in (best_d - 0.06, best_d + 0.06):
            tup = eval_delta(cand_d)
            if tup[0] > best_tuple[0]:
                best_d, best_tuple = cand_d, tup

        comb, m_iou, m_ncc, m_cham = best_tuple
        scores.append(
            FontMatchScore(
                rank=1,
                font=font,
                best_delta_px=round(best_d, 4),
                mean_iou=round(m_iou, 5),
                mean_ncc=round(m_ncc, 5),
                mean_chamfer_norm=round(m_cham, 5),
                combined_score=round(comb, 5),
                n_chars_evaluated=len(sdfs),
            )
        )

    if not scores:
        raise RuntimeError("No candidate font could render the atlas characters")

    scores.sort(key=lambda s: -s.combined_score)
    ranked = [s.model_copy(update={"rank": idx}) for idx, s in enumerate(scores, start=1)]
    best = ranked[0]
    second = ranked[1] if len(ranked) > 1 else None
    margin = round(best.combined_score - second.combined_score, 5) if second else 1.0
    library_hit = (best.combined_score >= 0.72) and (margin >= 0.012)

    result = FontRetrievalResult(
        atlas_source=atlas.source_path,
        body_pitch_px=atlas.body_pitch_px,
        sigma_px=atlas.sigma_px,
        library_hit=library_hit,
        margin_top1_top2=margin,
        best=best,
        estimated_delta_px=best.best_delta_px,
        estimated_tracking_em=eff_tracking_em,
        rankings=ranked,
    )
    if output_path is not None:
        write_json(output_path, result.model_dump())
    return result


def _find_default_latin_font() -> tuple[str, int]:
    """Locate a reliable static (non-variable) serif Latin/math font on host."""
    from fontTools.ttLib import TTFont

    candidates = [
        ("/System/Library/Fonts/Supplemental/STIXGeneral.otf", 0),
        (
            "/Library/TeX/Root/texmf-dist/fonts/opentype/public/stix2-otf/STIXTwoMath-Regular.otf",
            0,
        ),
        ("/System/Library/Fonts/Supplemental/Times New Roman.ttf", 0),
        (
            "/Library/TeX/Root/texmf-dist/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf",
            0,
        ),
        ("/System/Library/Fonts/Times.ttc", 0),
    ]
    for path, idx in candidates:
        p = Path(path)
        if not p.is_file():
            continue
        try:
            tt = TTFont(str(p), fontNumber=idx if p.suffix == ".ttc" else -1, lazy=True)
            is_var = "fvar" in tt
            tt.close()
            if not is_var:
                return path, idx
        except (OSError, ValueError):
            continue
    raise FileNotFoundError("No static Latin serif font found on host")


def _find_default_heiti_font() -> tuple[str, int] | None:
    """Locate a static Chinese Heiti/Sans font for headings and headers when available."""
    from fontTools.ttLib import TTFont

    candidates = [
        (str(Path.home() / "Library/Fonts/FangZhengHeiTi-GBK-1.ttf"), 0),
        (str(Path.home() / "Library/Fonts/SourceHanSansCN-Medium.otf"), 0),
        (str(Path.home() / "Library/Fonts/SourceHanSansCN-Regular.otf"), 0),
        ("/System/Library/Fonts/STHeiti Medium.ttc", 1),
    ]
    for path, idx in candidates:
        p = Path(path)
        if not p.is_file():
            continue
        try:
            tt = TTFont(str(p), fontNumber=idx if p.suffix == ".ttc" else -1, lazy=True)
            is_var = "fvar" in tt
            tt.close()
            if not is_var:
                return path, idx
        except (OSError, ValueError):
            continue
    return None


def _find_default_math_font() -> tuple[str, int]:
    """Locate a static OpenType Math font (non-variable, with MATH table)."""
    from fontTools.ttLib import TTFont

    candidates = [
        (
            "/Library/TeX/Root/texmf-dist/fonts/opentype/public/stix2-otf/STIXTwoMath-Regular.otf",
            0,
        ),
        ("/Library/TeX/Root/texmf-dist/fonts/opentype/public/lm-math/latinmodern-math.otf", 0),
        (
            "/Library/TeX/Root/texmf-dist/fonts/opentype/public/tex-gyre-math/texgyretermes-math.otf",
            0,
        ),
        ("/Library/TeX/Root/texmf-dist/fonts/opentype/public/xits/XITSMath-Regular.otf", 0),
    ]
    for path, idx in candidates:
        p = Path(path)
        if not p.is_file():
            continue
        try:
            tt = TTFont(str(p), fontNumber=idx if p.suffix == ".ttc" else -1, lazy=True)
            ok = ("fvar" not in tt) and ("MATH" in tt)
            tt.close()
            if ok:
                return path, idx
        except (OSError, ValueError):
            continue
    return _find_default_latin_font()

