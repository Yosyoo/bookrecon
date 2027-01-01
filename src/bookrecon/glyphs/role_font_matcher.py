"""Real-Typst multi-candidate role-level font & weight matcher + embedded PDF verifier (V17.5).

Separates coarse font category (`songti` / `heiti` / `kaiti` / `fangsong`) from concrete
`(family, weight, size, tracking)` inversion by compiling candidate Typst specimens with the
exact OCR text of stratified scan crops and measuring physical glyph & line metrics:
  - Ink bounding width ratio (advance width + mixed Latin/CJK/punctuation width)
  - Ink bounding height & aspect ratio
  - Stroke ink density (distinguishes Light / Regular / Medium / Bold / Heavy cleanly)
  - Horizontal & vertical ink projection correlations
  - Multi-sample normalized template correlation

Also provides blinded VLM tie-breaking (abstract labels `Candidate 1 / 2 / 3`, zero font-name
leakage) when top physical candidates are close, and real embedded-PDF font verification so
silent Typst font fallback is always detected and reported.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from statistics import median
from typing import Any

import cv2
import numpy as np
import pdfplumber
from pydantic import BaseModel, Field

from ..config import VLMConfig
from ..typst_engine.compiler import compile_book_typst
from ..typst_engine.literals import encode_typst_string_literal
from ..typst_engine.palette import BookTypstPalette
from .font_catalog import MultiScriptFontCatalog, discover_multiscript_catalog, typst_family_name


class RoleFontSample(BaseModel):
    """One clean scan text-line sample used for real-Typst multi-candidate font evaluation."""

    model_config = {"arbitrary_types_allowed": True}

    page_number: int = 1
    line_id: str = ""
    text: str
    crop_gray: Any  # np.ndarray (H, W) uint8
    width_bp: float
    height_bp: float


class FontCandidateScore(BaseModel):
    """Physical + visual evaluation metrics for one `(family, weight)` candidate."""

    family: str
    typst_family: str
    weight: str = "regular"
    width_ratio_err: float = 1.0
    height_ratio_err: float = 1.0
    density_err: float = 1.0
    proj_corr: float = 0.0
    glyph_ncc: float = 0.0
    char_patch_ncc: float = 0.0
    combined_score: float = 0.0
    train_score: float = 0.0
    held_out_score: float | None = None
    per_sample_scores: list[float] = Field(default_factory=list)
    samples_evaluated: int = 0
    embedded_fontnames: list[str] = Field(default_factory=list)
    embedded_verified: bool = True
    compiled: bool = True


class RoleTypographySpec(BaseModel):
    """Resolved role-level typography backed by multi-candidate real-Typst physical evaluation."""

    role: str
    cjk_family: str
    typst_family: str
    latin_family: str = "TeX Gyre Termes"
    digit_family: str | None = None
    mono_family: str | None = None
    font_weight: str = "regular"
    font_size_pt: float = 10.5
    tracking_em: float = 0.0
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    score_margin: float = 0.0
    approximate_font: bool = True
    residual_width_err: float = 0.0
    sample_count: int = 0
    vlm_arbitrated: bool = False
    baseline_family: str = ""
    baseline_weight: str = "regular"
    baseline_score: float = 0.0
    candidate_score: float = 0.0
    train_gain: float = 0.0
    held_out_gain: float | None = None
    split_strategy: str = "no_split"
    should_replace_incumbent: bool = False
    selection_reason: str = ""
    evidence_refs: list[str] = Field(default_factory=list)
    candidates: list[FontCandidateScore] = Field(default_factory=list)


class RoleFontAudit(BaseModel):
    """Detailed per-role audit proving requested -> resolved -> actually embedded PDF fonts."""

    role: str
    requested_family: str = ""
    resolved_family: str = ""
    embedded_family: str = ""
    requested_weight: str = "regular"
    embedded_weight: str = "unknown"
    fallback_glyph_ratio: float = 0.0
    candidate_score: float | None = None
    baseline_score: float | None = None
    selection_reason: str = ""
    approximate: bool = False


class EmbeddedFontAudit(BaseModel):
    """Actual fonts embedded inside the compiled `book.pdf` per page and book-wide."""

    embedded_faces: list[str] = Field(default_factory=list)
    faces_by_page: dict[int, list[dict[str, Any]]] = Field(default_factory=dict)
    requested_families: dict[str, str] = Field(default_factory=dict)
    resolved_families: dict[str, str] = Field(default_factory=dict)
    missing_or_fallback_roles: list[str] = Field(default_factory=list)
    role_audits: list[RoleFontAudit] = Field(default_factory=list)
    missing_glyph_count: int = 0
    unexpected_fallback_faces: list[str] = Field(default_factory=list)
    bold_face_embedded: bool = False
    regular_face_embedded: bool = False


def _binarize_line_crop(gray: np.ndarray) -> np.ndarray:
    """Cleanly binarize a single text-line crop (ink=1, paper=0), ignoring faint gray watermark haze."""
    if gray is None or gray.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    arr = np.asarray(gray, dtype=np.uint8)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    p_dark = float(np.percentile(arr, 1))
    p_paper = float(np.percentile(arr, 95))
    if p_paper - p_dark < 18.0:
        return np.zeros_like(arr, dtype=np.uint8)
    t_otsu, _ = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    dark_cap = max(122.0, min(175.0, p_dark + 0.50 * (p_paper - p_dark)))
    eff_t = min(float(t_otsu), dark_cap)
    return (arr <= eff_t).astype(np.uint8)


def _crop_tight_ink(bw: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    ys, xs = np.nonzero(bw)
    if ys.size < 8:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return bw[y0:y1, x0:x1], (x0, y0, x1, y1)


def _norm_corr_1d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 4 or b.size < 4:
        return 0.0
    if a.size != b.size:
        b = np.interp(np.linspace(0, 1, a.size), np.linspace(0, 1, b.size), b)
    a = a - a.mean()
    b = b - b.mean()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(max(-1.0, min(1.0, float(np.dot(a, b)) / (na * nb))))


def _score_char_patch_ncc(s_img: np.ndarray, r_img: np.ndarray) -> float:
    """Multi-scale individual-character patch NCC preserving serif & stroke-contrast detail."""
    sh, sw = s_img.shape[:2]
    rh, rw = r_img.shape[:2]
    if sh < 8 or rh < 8 or sw < 16 or rw < 16:
        return 0.0
    # Slice up to 8 evenly spaced ~square character patches along the line
    est_chars = max(2, min(8, round(sw / max(float(sh) * 1.15, 1.0))))
    scores: list[float] = []
    for k in range(est_chars):
        f0 = k / float(est_chars)
        f1 = (k + 1) / float(est_chars)
        sx0, sx1 = int(f0 * sw), max(int(f0 * sw) + 4, int(f1 * sw))
        rx0, rx1 = int(f0 * rw), max(int(f0 * rw) + 4, int(f1 * rw))
        sp = s_img[:, sx0:sx1]
        rp = r_img[:, rx0:rx1]
        if float(sp.mean()) < 0.04 or float(rp.mean()) < 0.04:
            continue
        sp_rs = cv2.GaussianBlur(cv2.resize(sp.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA), (3, 3), 0.6)
        rp_rs = cv2.GaussianBlur(cv2.resize(rp.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA), (3, 3), 0.6)
        scores.append(max(0.0, _norm_corr_1d(sp_rs.ravel(), rp_rs.ravel())))
    return float(median(scores)) if scores else 0.0


def _score_rendered_vs_scan_crop(
    src_bw: np.ndarray,
    src_w_bp: float,
    src_h_bp: float,
    ren_bw: np.ndarray,
    ren_dpi: float,
) -> tuple[float, float, float, float, float, float] | None:
    """Compare one rendered Typst line image against a scan line crop.

    Returns `(width_err, height_err, density_err, proj_corr, glyph_ncc, char_patch_ncc)`.
    """
    src_tight = _crop_tight_ink(src_bw)
    ren_tight = _crop_tight_ink(ren_bw)
    if src_tight is None or ren_tight is None:
        return None
    s_img, (sx0, sy0, sx1, sy1) = src_tight
    r_img, (rx0, ry0, rx1, ry1) = ren_tight
    sh_full, sw_full = src_bw.shape[:2]
    if sw_full <= 0 or sh_full <= 0:
        return None

    # Physical ink dimensions in bp/pt
    s_ink_w_bp = (sx1 - sx0) / max(sw_full, 1.0) * src_w_bp
    s_ink_h_bp = (sy1 - sy0) / max(sh_full, 1.0) * src_h_bp
    pt_per_px = 72.0 / max(ren_dpi, 36.0)
    r_ink_w_bp = (rx1 - rx0) * pt_per_px
    r_ink_h_bp = (ry1 - ry0) * pt_per_px

    w_err = abs(r_ink_w_bp - s_ink_w_bp) / max(s_ink_w_bp, 1.0)
    h_err = abs(r_ink_h_bp - s_ink_h_bp) / max(s_ink_h_bp, 1.0)

    # Ink density inside tight bounding box (clean weight & stroke-thickness discriminator!)
    s_dens = float(s_img.mean())
    r_dens = float(r_img.mean())
    d_err = abs(r_dens - s_dens)

    # Horizontal & vertical projection profile correlation
    h_corr = _norm_corr_1d(s_img.mean(axis=0), r_img.mean(axis=0))
    v_corr = _norm_corr_1d(s_img.mean(axis=1), r_img.mean(axis=1))
    proj_corr = 0.55 * max(0.0, h_corr) + 0.45 * max(0.0, v_corr)

    # Normalized 2D template NCC on matched aspect grid + individual high-res character patch NCC
    tw = max(32, min(256, int(s_img.shape[1])))
    th = max(16, min(48, int(s_img.shape[0])))
    s_rs = cv2.GaussianBlur(cv2.resize(s_img.astype(np.float32), (tw, th), interpolation=cv2.INTER_AREA), (3, 3), 0)
    r_rs = cv2.GaussianBlur(cv2.resize(r_img.astype(np.float32), (tw, th), interpolation=cv2.INTER_AREA), (3, 3), 0)
    glyph_ncc = max(0.0, _norm_corr_1d(s_rs.ravel(), r_rs.ravel()))
    char_patch_ncc = _score_char_patch_ncc(s_img, r_img)

    return w_err, h_err, d_err, proj_corr, glyph_ncc, char_patch_ncc


def _build_candidate_typst_doc(
    samples: list[RoleFontSample],
    *,
    cjk_typst_family: str,
    latin_typst_family: str,
    weight: str,
    font_size_pt: float,
    tracking_em: float = 0.0,
) -> str:
    """Compile one multi-page specimen (1 line per page) with exact Typst script fallback rules."""
    font_expr = (
        f'((name: {encode_typst_string_literal(latin_typst_family)}, covers: "latin-in-cjk"), '
        f"{encode_typst_string_literal(cjk_typst_family)})"
    )
    page_w = max(240.0, max(s.width_bp for s in samples) * 1.45 + 48.0)
    page_h = max(48.0, font_size_pt * 3.2 + 24.0)
    lines = [
        f"#set page(width: {page_w:.1f}pt, height: {page_h:.1f}pt, margin: 12pt)",
        (
            f"#set text(font: {font_expr}, size: {font_size_pt:.2f}pt, weight: {encode_typst_string_literal(weight)}, "
            f'tracking: {tracking_em:+.4f}em, lang: "zh", region: "cn", cjk-latin-spacing: auto)'
        ),
        "#set par(first-line-indent: 0pt, justify: false)",
    ]
    for i, s in enumerate(samples):
        if i > 0:
            lines.append("#pagebreak()")
        # Render raw literal string safely via Typst text expression
        lines.append(f"#{encode_typst_string_literal(s.text)}")
    return "\n".join(lines) + "\n"


def _candidate_score_from_metrics(
    w_err: float,
    h_err: float,
    d_err: float,
    proj_corr: float,
    glyph_ncc: float,
    char_patch_ncc: float = 0.0,
) -> float:
    """Bounded [0, 1] composite physical font match score combining line & character-patch metrics."""
    w_sim = math.exp(-5.0 * min(1.0, max(0.0, w_err)))
    h_sim = math.exp(-3.5 * min(1.0, max(0.0, h_err)))
    d_sim = math.exp(-4.5 * min(1.0, max(0.0, d_err)))
    return round(
        0.28 * w_sim + 0.14 * h_sim + 0.22 * d_sim + 0.12 * proj_corr + 0.10 * glyph_ncc + 0.14 * char_patch_ncc,
        4,
    )


def _family_matches_embedded(family: str, typst_fam: str, embedded_faces: list[str]) -> bool:
    """Return True if `family` or `typst_fam` actually embedded in the PDF (not silently fallen back)."""
    if not embedded_faces:
        return False
    faces_norm = [f.split("+", 1)[-1].lower().replace(" ", "").replace("-", "") for f in embedded_faces]
    tokens = {
        t
        for t in (
            family.lower().replace(" ", "").replace("-", ""),
            typst_fam.lower().replace(" ", "").replace("-", ""),
        )
        if t
    }
    # Common PostScript abbreviations for CJK font families (e.g. FZShuSong -> FZSSK, FZKai -> FZKTK, FZFangSong -> FZFSK, FZHei -> FZHTK)
    ps_aliases = {
        "fzshusong": "fzss",
        "fzkai": "fzkt",
        "fzfangsong": "fzfs",
        "fzhei": "fzht",
        "arplsungtil": "bousung",
        "arplkaitim": "gbzenkai",
        "songtisc": "stsongti",
        "heitisc": "stheiti",
        "kaitisc": "stkaiti",
        "sourcehanserif": "sourcehanserif",
        "sourcehansans": "sourcehansans",
        "霞鶩文楷": "lxgwwenkai",
        "霞鹜文楷": "lxgwwenkai",
    }
    expanded = set(tokens)
    for tok in list(tokens):
        for k, alias in ps_aliases.items():
            if k in tok:
                expanded.add(alias)
    for tok in expanded:
        # The first eight letters of Source Han Serif and Sans are identical.
        prefix = tok if tok.startswith("sourcehan") else tok[:8]
        if prefix and any(prefix in fn for fn in faces_norm):
            return True
    return False


def match_role_font_with_real_typst(
    role: str,
    samples: list[RoleFontSample],
    candidates: list[tuple[str, str]],
    *,
    font_size_pt: float,
    latin_family: str = "TeX Gyre Termes",
    tracking_em: float = 0.0,
    catalog: MultiScriptFontCatalog | None = None,
    ppi: float = 144.0,
    vlm_config: VLMConfig | None = None,
    enable_vlm_tiebreak: bool = False,
    baseline_candidate: tuple[str, str] | None = None,
) -> RoleTypographySpec:
    """Evaluate multiple `(family, weight)` font candidates through REAL Typst compilation & physical scoring.

    V17.6 upgrades:
      - Multi-scale scoring (individual high-res character patch NCC + full-line metrics).
      - Embedded-font verification (penalizes candidates that silently fell back in Typst).
      - Paired comparison against `baseline_candidate` with train / held-out sample validation so
        verified better approximate fonts can replace a weaker baseline without chasing noise.
    """
    cat = catalog or discover_multiscript_catalog()
    clean_samples = [s for s in samples if s.text.strip() and s.crop_gray is not None and s.width_bp > 8.0]
    lat_typst = cat.typst_name(latin_family) if cat.has_family(latin_family) else latin_family

    # Deduplicate candidates while preserving order (without biasing score by order!)
    dedup: list[tuple[str, str]] = []
    seen_c: set[tuple[str, str]] = set()
    all_raw = ([baseline_candidate] if baseline_candidate is not None else []) + list(candidates)
    for fam, wt in all_raw:
        key = (fam.strip(), wt.strip().lower() or "regular")
        if key[0] and key not in seen_c:
            seen_c.add(key)
            dedup.append(key)

    if not dedup:
        dedup = [("FandolSong", "regular")]
    base_key = (
        (baseline_candidate[0].strip(), baseline_candidate[1].strip().lower() or "regular")
        if baseline_candidate is not None
        else dedup[0]
    )

    if not clean_samples:
        fam0, wt0 = base_key
        return RoleTypographySpec(
            role=role,
            cjk_family=fam0,
            typst_family=cat.typst_name(fam0),
            latin_family=latin_family,
            font_weight=wt0,
            font_size_pt=round(font_size_pt, 2),
            tracking_em=round(tracking_em, 4),
            confidence=0.35,
            approximate_font=True,
            sample_count=0,
            baseline_family=fam0,
            baseline_weight=wt0,
            selection_reason="no_clean_samples_kept_baseline",
        )

    # Pre-binarize scan crops once
    src_bws = [_binarize_line_crop(s.crop_gray) for s in clean_samples]
    font_dirs = cat.dirs_for_families([f for f, _ in dedup] + [latin_family])
    palette = BookTypstPalette(font_dirs=font_dirs)

    # Page-grouped train / held-out split to prevent same-page leakage whenever >= 2 pages exist!
    n_samp = len(clean_samples)
    distinct_pages = sorted({s.page_number for s in clean_samples})
    if len(distinct_pages) >= 2 and n_samp >= 3:
        n_ho_pages = max(1, len(distinct_pages) // 3)
        ho_pages = set(distinct_pages[-n_ho_pages:])
        train_indices = [i for i, s in enumerate(clean_samples) if s.page_number not in ho_pages]
        held_indices = [i for i, s in enumerate(clean_samples) if s.page_number in ho_pages]
        split_strategy = "page_grouped"
    elif n_samp >= 3:
        n_held = max(1, n_samp // 3)
        train_indices = list(range(n_samp - n_held))
        held_indices = list(range(n_samp - n_held, n_samp))
        split_strategy = "line_split"
    else:
        train_indices = list(range(n_samp))
        held_indices = []
        split_strategy = "no_split"

    scored: list[FontCandidateScore] = []
    rendered_first_crops: dict[tuple[str, str], np.ndarray] = {}

    with tempfile.TemporaryDirectory(prefix="bookrecon_fontmatch_") as td:
        td_p = Path(td)
        for idx, (fam, wt) in enumerate(dedup):
            tfam = cat.typst_name(fam) if cat.has_family(fam) else typst_family_name(fam)
            doc_src = _build_candidate_typst_doc(
                clean_samples,
                cjk_typst_family=tfam,
                latin_typst_family=lat_typst,
                weight=wt,
                font_size_pt=font_size_pt,
                tracking_em=tracking_em,
            )
            c_dir = td_p / f"cand_{idx:02d}"
            try:
                cres = compile_book_typst(doc_src, palette, c_dir, ppi=ppi)
            except Exception:  # noqa: BLE001
                scored.append(FontCandidateScore(family=fam, typst_family=tfam, weight=wt, compiled=False))
                continue

            embedded: list[str] = []
            try:
                with pdfplumber.open(cres.pdf_path) as pdf:
                    embedded = sorted({str(c.get("fontname") or "") for pg in pdf.pages for c in pg.chars if c.get("fontname")})
            except Exception:  # noqa: BLE001
                embedded = []
            emb_ok = _family_matches_embedded(fam, tfam, embedded)

            w_errs: list[float] = []
            h_errs: list[float] = []
            d_errs: list[float] = []
            p_corrs: list[float] = []
            g_nccs: list[float] = []
            cp_nccs: list[float] = []
            per_s_scores: list[float] = []

            for s_i, (samp, s_bw) in enumerate(zip(clean_samples, src_bws, strict=True)):
                if s_i >= len(cres.page_images):
                    break
                r_gray = cv2.imread(cres.page_images[s_i], cv2.IMREAD_GRAYSCALE)
                if r_gray is None:
                    continue
                if s_i == 0:
                    rendered_first_crops[(fam, wt)] = r_gray
                r_bw = _binarize_line_crop(r_gray)
                res_m = _score_rendered_vs_scan_crop(s_bw, samp.width_bp, samp.height_bp, r_bw, ppi)
                if res_m is not None:
                    we, he, de, pc, gn, cpn = res_m
                    w_errs.append(we)
                    h_errs.append(he)
                    d_errs.append(de)
                    p_corrs.append(pc)
                    g_nccs.append(gn)
                    cp_nccs.append(cpn)
                    per_s_scores.append(_candidate_score_from_metrics(we, he, de, pc, gn, cpn))

            if not w_errs:
                scored.append(
                    FontCandidateScore(
                        family=fam,
                        typst_family=tfam,
                        weight=wt,
                        embedded_fontnames=embedded,
                        embedded_verified=emb_ok,
                        compiled=True,
                        samples_evaluated=0,
                    )
                )
                continue

            mw = float(median(w_errs))
            mh = float(median(h_errs))
            md = float(median(d_errs))
            mp = float(median(p_corrs))
            mg = float(median(g_nccs))
            mcp = float(median(cp_nccs))
            comb = _candidate_score_from_metrics(mw, mh, md, mp, mg, mcp)
            if not emb_ok:
                comb = round(max(0.0, comb - 0.15), 4)
            tr_vals = [per_s_scores[i] for i in train_indices if i < len(per_s_scores)]
            ho_vals = [per_s_scores[i] for i in held_indices if i < len(per_s_scores)]
            tr_sc = round(float(median(tr_vals)), 4) if tr_vals else comb
            ho_sc = round(float(median(ho_vals)), 4) if ho_vals else None
            scored.append(
                FontCandidateScore(
                    family=fam,
                    typst_family=tfam,
                    weight=wt,
                    width_ratio_err=round(mw, 4),
                    height_ratio_err=round(mh, 4),
                    density_err=round(md, 4),
                    proj_corr=round(mp, 4),
                    glyph_ncc=round(mg, 4),
                    char_patch_ncc=round(mcp, 4),
                    combined_score=comb,
                    train_score=tr_sc,
                    held_out_score=ho_sc,
                    per_sample_scores=[round(v, 4) for v in per_s_scores],
                    samples_evaluated=len(w_errs),
                    embedded_fontnames=embedded,
                    embedded_verified=emb_ok,
                    compiled=True,
                )
            )

    valid = [s for s in scored if s.compiled and s.samples_evaluated > 0]
    if not valid:
        fam0, wt0 = base_key
        return RoleTypographySpec(
            role=role,
            cjk_family=fam0,
            typst_family=cat.typst_name(fam0),
            latin_family=latin_family,
            font_weight=wt0,
            font_size_pt=round(font_size_pt, 2),
            tracking_em=round(tracking_em, 4),
            confidence=0.35,
            approximate_font=True,
            sample_count=len(clean_samples),
            baseline_family=fam0,
            baseline_weight=wt0,
            selection_reason="no_valid_compiled_candidates",
            candidates=scored,
        )

    valid.sort(key=lambda c: (-c.combined_score, c.width_ratio_err, c.density_err))
    base_entry = next((c for c in valid if (c.family, c.weight) == base_key), valid[0])
    winner = valid[0]
    runner_up = valid[1] if len(valid) > 1 else None
    margin = round(winner.combined_score - (runner_up.combined_score if runner_up else 0.0), 4)

    # Optional blinded VLM tie-break when top physical candidates are visually close (zero font names shown!)
    vlm_used = False
    if (
        enable_vlm_tiebreak
        and vlm_config is not None
        and runner_up is not None
        and margin < 0.035
        and len(valid) >= 2
    ):
        top3 = valid[:3]
        picked_idx = _blinded_vlm_font_tiebreak(
            clean_samples[0].crop_gray,
            [rendered_first_crops.get((c.family, c.weight)) for c in top3],
            role=role,
            vlm_config=vlm_config,
        )
        if picked_idx is not None and 0 <= picked_idx < len(top3):
            winner = top3[picked_idx]
            vlm_used = True

    is_approx = bool(
        winner.combined_score < 0.72
        or winner.width_ratio_err > 0.085
        or (runner_up is not None and margin < 0.015 and not vlm_used)
    )
    conf = round(
        max(0.25, min(0.98, winner.combined_score * (0.85 if is_approx else 1.0) + min(0.10, margin * 2.0))),
        3,
    )

    overall_gain = round(winner.combined_score - base_entry.combined_score, 4)
    tr_gain = round(winner.train_score - base_entry.train_score, 4)
    ho_gain = (
        round(winner.held_out_score - base_entry.held_out_score, 4)
        if (winner.held_out_score is not None and base_entry.held_out_score is not None)
        else None
    )

    # Paired acceptance rule: replace incumbent when verified better on train + held-out samples
    diff_from_base = (winner.family != base_entry.family) or (winner.weight != base_entry.weight)
    should_replace = False
    if not diff_from_base:
        sel_reason = "incumbent_already_best"
    elif not winner.embedded_verified:
        sel_reason = "rejected_candidate_silent_typst_fallback"
    elif not is_approx and overall_gain >= 0.012 and (ho_gain is None or ho_gain >= -0.005):
        should_replace = True
        sel_reason = f"exact_or_high_conf_gain({overall_gain:+.4f},ho={ho_gain})"
    elif is_approx and overall_gain >= 0.018 and (ho_gain is not None and ho_gain >= 0.008):
        should_replace = True
        sel_reason = f"verified_better_approximate_on_heldout({overall_gain:+.4f},ho={ho_gain:+.4f})"
    elif is_approx and vlm_used and overall_gain >= 0.008 and (ho_gain is not None and ho_gain >= 0.005):
        should_replace = True
        sel_reason = f"vlm_arbitrated_better_approximate({overall_gain:+.4f},ho={ho_gain:+.4f})"
    else:
        sel_reason = f"insufficient_paired_gain_kept_incumbent(gain={overall_gain:+.4f},ho={ho_gain})"

    return RoleTypographySpec(
        role=role,
        cjk_family=winner.family,
        typst_family=winner.typst_family,
        latin_family=latin_family,
        font_weight=winner.weight,
        font_size_pt=round(font_size_pt, 2),
        tracking_em=round(tracking_em, 4),
        confidence=conf,
        score_margin=margin,
        approximate_font=is_approx,
        residual_width_err=winner.width_ratio_err,
        sample_count=len(clean_samples),
        vlm_arbitrated=vlm_used,
        baseline_family=base_entry.family,
        baseline_weight=base_entry.weight,
        baseline_score=base_entry.combined_score,
        candidate_score=winner.combined_score,
        train_gain=tr_gain,
        held_out_gain=ho_gain,
        split_strategy=split_strategy,
        should_replace_incumbent=should_replace,
        selection_reason=sel_reason,
        evidence_refs=[f"p{s.page_number}:{s.line_id}" for s in clean_samples if s.line_id],
        candidates=valid,
    )


def _blinded_vlm_font_tiebreak(
    src_crop: np.ndarray,
    cand_crops: list[np.ndarray | None],
    *,
    role: str,
    vlm_config: VLMConfig,
) -> int | None:
    """Blinded VLM comparison using abstract `Candidate 1..N` labels (zero font names exposed)."""
    from ..harness.prompts import build_blinded_font_tiebreak_prompt
    from ..vlm_client import call_mllm_vision, vlm_is_configured

    if not vlm_is_configured(vlm_config):
        return None
    valid_imgs = [(i, img) for i, img in enumerate(cand_crops) if img is not None and img.size > 0]
    if len(valid_imgs) < 2:
        return None

    # Build clean stacked comparison board (Original Scan on top, Candidate 1..N below)
    target_w = 560

    def _norm_strip(gray: np.ndarray, label: str) -> np.ndarray:
        g = np.asarray(gray, dtype=np.uint8)
        if g.ndim == 3:
            g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
        h, w = g.shape[:2]
        scale = min(1.5, (target_w - 130) / max(w, 1.0))
        nh = max(24, min(90, int(h * scale)))
        nw = max(40, min(target_w - 130, int(w * scale)))
        rs = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((nh + 16, target_w, 3), 255, dtype=np.uint8)
        cv2.putText(canvas, label, (8, nh // 2 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (30, 30, 30), 1, cv2.LINE_AA)
        canvas[8 : 8 + nh, 120 : 120 + nw] = cv2.cvtColor(rs, cv2.COLOR_GRAY2BGR)
        cv2.line(canvas, (0, nh + 15), (target_w, nh + 15), (210, 210, 210), 1)
        return canvas

    strips = [_norm_strip(src_crop, "SCAN")]
    for k, (_, img) in enumerate(valid_imgs, 1):
        strips.append(_norm_strip(img, f"Cand {k}"))
    board = np.vstack(strips)
    prompt = build_blinded_font_tiebreak_prompt(role=role, num_candidates=len(valid_imgs))
    try:
        reply = call_mllm_vision(prompt, [board], vlm_config, max_tokens=120, temperature=0.0)
        import re

        m = re.search(r"\b([1-9])\b", reply or "")
        if m:
            choice = int(m.group(1)) - 1
            if 0 <= choice < len(valid_imgs):
                return valid_imgs[choice][0]
    except Exception:  # noqa: BLE001
        return None
    return None


def preflight_resolve_typst_fonts(
    requested_families: dict[str, str],
    *,
    palette: BookTypstPalette,
    catalog: MultiScriptFontCatalog | None = None,
) -> tuple[dict[str, str], list[str], dict[str, dict[str, Any]]]:
    """Compile a 1-shot Typst probe verifying every requested role resolves & embeds with ZERO silent fallback.

    Returns `(resolved_families, extra_font_dirs, preflight_details)`.
    Fixes real silent fallback bugs like `Source Han Sans` (missing `CN` suffix / dir) or
    `TeX Gyre Cursor` (missing mono face falling back to mixed system fonts).
    """
    cat = catalog or discover_multiscript_catalog()
    role_probes = {
        "body": ("中文正文排版测试", "cjk_songti"),
        "heading": ("章节标题字重测试", "cjk_heiti"),
        "secondary": ("楷体引文内容测试", "cjk_kaiti"),
        "latin_serif": ("Typography Serif 1234", "latin_serif"),
        "latin_sans": ("Heading Sans 5678", "latin_sans"),
        "mono": ("int x = 42; return;", "latin_mono"),
    }
    resolved = dict(requested_families)
    extra_dirs: list[str] = list(palette.font_dirs)
    details: dict[str, dict[str, Any]] = {}

    def _probe_once(fam_map: dict[str, str], dirs: list[str]) -> dict[str, list[str]]:
        probe_palette = BookTypstPalette(font_dirs=list(dict.fromkeys(dirs)))
        roles = [r for r in fam_map if r in role_probes and fam_map[r].strip()]
        if not roles:
            return {}
        lines = ["#set page(width: 240pt, height: 48pt, margin: 6pt)"]
        for idx, role in enumerate(roles):
            if idx > 0:
                lines.append("#pagebreak()")
            tfam = cat.typst_name(fam_map[role]) if cat.has_family(fam_map[role]) else typst_family_name(fam_map[role])
            sample_txt = role_probes[role][0]
            lines.append(
                f'#set text(font: {encode_typst_string_literal(tfam)}, size: 11pt)\n#{encode_typst_string_literal(sample_txt)}'
            )
        src = "\n".join(lines) + "\n"
        out_faces: dict[str, list[str]] = {}
        try:
            with tempfile.TemporaryDirectory(prefix="bookrecon_fontpreflight_") as td:
                cres = compile_book_typst(src, probe_palette, Path(td), ppi=72.0)
                with pdfplumber.open(cres.pdf_path) as pdf:
                    for idx, role in enumerate(roles):
                        if idx < len(pdf.pages):
                            out_faces[role] = sorted(
                                {
                                    str(c.get("fontname") or "").split("+", 1)[-1]
                                    for c in pdf.pages[idx].chars
                                    if c.get("fontname")
                                }
                            )
        except Exception:  # noqa: BLE001
            return {}
        return out_faces

    # Ensure catalog dirs for all requested families are included before first probe
    for fam in requested_families.values():
        if fam:
            for d in cat.dirs_for_families([fam]):
                if d not in extra_dirs:
                    extra_dirs.append(d)

    faces_pass1 = _probe_once(resolved, extra_dirs)
    changed_any = False
    for role, req_fam in requested_families.items():
        if role not in role_probes or not req_fam.strip():
            continue
        tfam = cat.typst_name(req_fam) if cat.has_family(req_fam) else typst_family_name(req_fam)
        emb = faces_pass1.get(role, [])
        if _family_matches_embedded(req_fam, tfam, emb):
            resolved[role] = tfam
            details[role] = {
                "requested": req_fam,
                "resolved": tfam,
                "embedded": emb,
                "status": "verified",
            }
            continue
        # Silent fallback detected! Search catalog for exact/substring match in category, else first working entry
        cat_name = role_probes[role][1]
        cand_entries = cat.by_category(cat_name)  # type: ignore[arg-type]
        picked_fam = tfam
        picked_emb = emb
        req_low = req_fam.lower().replace(" ", "")
        ordered = sorted(
            cand_entries,
            key=lambda e: (
                0 if (req_low in e.family.lower().replace(" ", "") or e.family.lower().replace(" ", "") in req_low) else 1,
                0 if len(e.weights) >= 2 else 1,
            ),
        )
        for ent in ordered[:6]:
            c_tfam = ent.typst_family or typst_family_name(ent.family)
            c_dirs = list(dict.fromkeys(extra_dirs + list(ent.font_dirs)))
            c_res = _probe_once({role: c_tfam}, c_dirs)
            c_emb = c_res.get(role, [])
            if _family_matches_embedded(ent.family, c_tfam, c_emb):
                picked_fam = c_tfam
                picked_emb = c_emb
                extra_dirs = c_dirs
                changed_any = True
                break
        resolved[role] = picked_fam
        details[role] = {
            "requested": req_fam,
            "resolved": picked_fam,
            "embedded": picked_emb,
            "status": "resolved_from_fallback" if changed_any and picked_fam != tfam else "fallback_unresolved",
        }

    return resolved, list(dict.fromkeys(extra_dirs)), details


def _infer_weight_from_face(face_name: str) -> str:
    fl = face_name.lower()
    if any(k in fl for k in ("black", "heavy", "extrab")):
        return "black"
    if any(k in fl for k in ("bold", "semibold", "demibold")):
        return "bold"
    if "medium" in fl:
        return "medium"
    if any(k in fl for k in ("light", "thin")):
        return "light"
    return "regular"


def verify_pdf_embedded_fonts(
    pdf_path: str | Path,
    *,
    requested_families: dict[str, str] | None = None,
    resolved_families: dict[str, str] | None = None,
    requested_weights: dict[str, str] | None = None,
    role_matches: dict[str, dict[str, Any]] | None = None,
) -> EmbeddedFontAudit:
    """Verify actual embedded fonts, weights, and fallback ratios inside a compiled PDF via `pdfplumber`."""
    p = Path(pdf_path)
    req = dict(requested_families or {})
    res_fams = dict(resolved_families or req)
    if not p.is_file():
        return EmbeddedFontAudit(requested_families=req, resolved_families=res_fams)

    all_faces: set[str] = set()
    face_char_counts: dict[str, int] = {}
    missing_glyph_count = 0
    by_page: dict[int, list[dict[str, Any]]] = {}
    with pdfplumber.open(str(p)) as pdf:
        for p_idx, pg in enumerate(pdf.pages, 1):
            counts: dict[tuple[str, float], int] = {}
            for ch in pg.chars:
                txt_c = str(ch.get("text") or "")
                if txt_c in {"\ufffd", "\x00"}:
                    missing_glyph_count += 1
                fn = str(ch.get("fontname") or "")
                sz = round(float(ch.get("size", 0.0) or 0.0), 1)
                if not fn:
                    continue
                # Strip PDF subset prefix like `KPEHDH+FandolSong-Regular` -> `FandolSong-Regular`
                clean_fn = fn.split("+", 1)[1] if "+" in fn else fn
                all_faces.add(clean_fn)
                face_char_counts[clean_fn] = face_char_counts.get(clean_fn, 0) + 1
                counts[(clean_fn, sz)] = counts.get((clean_fn, sz), 0) + 1
            by_page[p_idx] = [
                {"font": fn, "size_pt": sz, "chars": cnt}
                for (fn, sz), cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0][0]))
            ]

    sorted_faces = sorted(all_faces)
    faces_low = [f.lower().replace(" ", "") for f in sorted_faces]
    missing: list[str] = []
    role_audits: list[RoleFontAudit] = []
    rm_map = role_matches or {}
    req_wts = requested_weights or {}

    for role, fam in req.items():
        if not fam.strip():
            continue
        rfam = res_fams.get(role, fam)
        matched_faces = [f for f in sorted_faces if _family_matches_embedded(fam, rfam, [f])]
        matched_chars = sum(face_char_counts.get(f, 0) for f in matched_faces)
        if not matched_faces:
            missing.append(f"{role}:{fam}")
        top_emb = max(matched_faces, key=lambda f: face_char_counts.get(f, 0)) if matched_faces else ""
        emb_wt = _infer_weight_from_face(top_emb) if top_emb else "missing"
        rm = rm_map.get(role) if isinstance(rm_map.get(role), dict) else {}
        role_audits.append(
            RoleFontAudit(
                role=role,
                requested_family=fam,
                resolved_family=rfam,
                embedded_family=top_emb,
                requested_weight=str(req_wts.get(role) or rm.get("font_weight") or "regular"),
                embedded_weight=emb_wt,
                fallback_glyph_ratio=0.0 if matched_chars > 0 else 1.0,
                candidate_score=rm.get("candidate_score"),
                baseline_score=rm.get("baseline_score"),
                selection_reason=str(rm.get("selection_reason") or ("embedded_verified" if matched_faces else "not_embedded_or_unused")),
                approximate=bool(rm.get("approximate_font", False)),
            )
        )

    # Identify any unexpected embedded faces that do not match ANY requested or resolved role
    unexpected_faces: list[str] = []
    for face in sorted_faces:
        if not any(
            _family_matches_embedded(fam, res_fams.get(r, fam), [face])
            for r, fam in req.items()
            if fam.strip()
        ):
            unexpected_faces.append(face)

    bold_ok = any(any(w in fl for w in ("bold", "heavy", "semibold", "demibold", "black")) for fl in faces_low)
    reg_ok = any(any(w in fl for w in ("regular", "medium", "book", "normal")) or ("bold" not in fl) for fl in faces_low)

    return EmbeddedFontAudit(
        embedded_faces=sorted_faces,
        faces_by_page=by_page,
        requested_families=req,
        resolved_families=res_fams,
        missing_or_fallback_roles=missing,
        role_audits=role_audits,
        missing_glyph_count=missing_glyph_count,
        unexpected_fallback_faces=unexpected_faces,
        bold_face_embedded=bold_ok,
        regular_face_embedded=reg_ok,
    )
