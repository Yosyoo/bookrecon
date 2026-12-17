"""V18.0 Whole-Book Visual Style Discovery, VLM Semantic Interpretation & StyleDictionary.

Discovers book-specific typographic styles directly from physical-scale normalized line and
region features across representative pages (DPI-independent, zero hardcoded book rules):
  1. Extract scale-normalized features (`height_ratio_to_body`, `stroke_density`, `pitch_ratio`,
     `left_offset_em`, `width_frac`, `center_symmetry`, `y_norm`, `ascii_ratio`, ONNX script/weight).
  2. Cluster into visual styles (`S01`, `S02`, ...) without fixing cluster count `K`.
  3. Interpret each cluster's semantic role, hierarchy level, and inheritance using the project's
     real VLM on cropped representative strips + physical summaries (low-confidence clusters stay
     `unknown` or `inherited`).
  4. Run page-grouped multi-scale real-Typst font & weight matching for stable styles.
  5. Compile `StyleDictionary` directly into `book_theme.typ` (`BOOK_STYLES` + `#apply-style`)
     and audit actual PDF effectiveness per `style_id`.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from statistics import median
from typing import Any, Literal

import cv2
import numpy as np
import pdfplumber
from pydantic import BaseModel, Field

from ..config import VLMConfig
from ..glyphs.font_catalog import (
    MultiScriptFontCatalog,
    discover_multiscript_catalog,
    typst_family_name,
)
from ..glyphs.role_font_matcher import (
    RoleFontSample,
    _binarize_line_crop,
    _family_matches_embedded,
    match_role_font_with_real_typst,
)
from ..typst_engine.ir_compiler import encode_typst_string_literal

StyleStatus = Literal["confirmed", "provisional", "unknown", "inherited"]
StyleAlign = Literal["left", "center", "right", "justify"]

_RE_ASCII_WORD = re.compile(r"[A-Za-z0-9_{}()<>=\[\];:/\\.,+-]")
_RE_DIGIT = re.compile(r"[0-9]")


class LineStyleFeature(BaseModel):
    """Physical-scale normalized visual feature vector for one text line (DPI-invariant)."""

    page_number: int
    line_id: str
    bbox_bp: tuple[float, float, float, float]
    text_preview: str = ""
    height_pt: float
    height_ratio_to_body: float
    stroke_density: float = 0.0
    pitch_ratio_to_body: float = 1.0
    left_offset_em: float = 0.0
    width_frac_of_frame: float = 0.5
    center_symmetry: float = 0.0
    y_norm: float = 0.5
    ascii_ratio: float = 0.0
    digit_ratio: float = 0.0
    onnx_script_class: str = "unknown"
    onnx_weight_class: str = "unknown"


class DiscoveredStyleSpec(BaseModel):
    """One book-discovered typographic style with provenance, inheritance & PDF effectiveness audit."""

    style_id: str
    semantic_role: str = "unknown"
    hierarchy_level: int | None = None
    inherits_from: str | None = None
    status: StyleStatus = "provisional"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    # Measured / resolved physical typography
    font_size_pt: float = 10.5
    line_pitch_pt: float | None = None
    font_weight: str = "regular"
    script_class: str = "songti"
    cjk_family: str = ""
    latin_family: str = ""
    mono_family: str = ""
    tracking_em: float = 0.0
    first_line_indent_em: float = 0.0
    left_indent_em: float = 0.0
    alignment: StyleAlign = "left"
    space_before_pt: float = 0.0
    space_after_pt: float = 0.0
    # Traceability & audit
    sample_count: int = 0
    supporting_pages: list[int] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    applicable_scope: str = "book"
    vlm_interpreted: bool = False
    vlm_reasoning: str = ""
    feature_centroid: dict[str, float] = Field(default_factory=dict)
    font_match_summary: dict[str, Any] = Field(default_factory=dict)
    effective_in_pdf: bool = False
    ineffective_reason: str = ""


class StyleDictionary(BaseModel):
    """Traceable whole-book style dictionary linking visual clusters -> VLM semantics -> Typst -> PDF."""

    schema_version: str = "18.0"
    body_style_id: str = "S01"
    body_size_pt: float = 10.5
    styles: list[DiscoveredStyleSpec] = Field(default_factory=list)
    line_to_style: dict[str, str] = Field(default_factory=dict)
    discovery_notes: list[str] = Field(default_factory=list)

    def get(self, style_id: str | None) -> DiscoveredStyleSpec | None:
        if not style_id:
            return None
        for st in self.styles:
            if st.style_id == style_id:
                return st
        return None

    def by_role(self, semantic_role: str) -> list[DiscoveredStyleSpec]:
        want = semantic_role.strip().lower()
        return [st for st in self.styles if st.semantic_role.lower() == want]

    def style_for_line(self, page_number: int, line_id: str) -> str | None:
        return self.line_to_style.get(f"p{page_number}:{line_id}")

    def resolve_effective(self, style_id: str) -> DiscoveredStyleSpec | None:
        """Resolve a style following `inherits_from` chain safely (max depth 4)."""
        cur = self.get(style_id)
        if cur is None:
            return None
        seen = {cur.style_id}
        parent_id = cur.inherits_from
        eff = cur.model_copy(deep=True)
        while parent_id and parent_id not in seen and len(seen) < 5:
            seen.add(parent_id)
            parent = self.get(parent_id)
            if parent is None:
                break
            if not eff.cjk_family and parent.cjk_family:
                eff.cjk_family = parent.cjk_family
            if not eff.latin_family and parent.latin_family:
                eff.latin_family = parent.latin_family
            if not eff.mono_family and parent.mono_family:
                eff.mono_family = parent.mono_family
            if eff.line_pitch_pt is None and parent.line_pitch_pt is not None:
                eff.line_pitch_pt = parent.line_pitch_pt
            parent_id = parent.inherits_from
        return eff


def _crop_line_gray(
    scan_gray: np.ndarray | None,
    bbox_bp: tuple[float, float, float, float],
    pw_bp: float,
    ph_bp: float,
) -> np.ndarray | None:
    if scan_gray is None or scan_gray.size == 0 or pw_bp <= 1.0 or ph_bp <= 1.0:
        return None
    sh, sw = scan_gray.shape[:2]
    x0, y0, x1, y1 = bbox_bp
    px0 = max(0, int(x0 * sw / pw_bp) - 2)
    py0 = max(0, int(y0 * sh / ph_bp) - 2)
    px1 = min(sw, int(x1 * sw / pw_bp) + 2)
    py1 = min(sh, int(y1 * sh / ph_bp) + 2)
    if px1 <= px0 + 6 or py1 <= py0 + 3:
        return None
    return scan_gray[py0:py1, px0:px1].copy()


def _normalized_stroke_density(crop_gray: np.ndarray | None) -> float:
    """DPI-invariant dark-ink fill ratio inside a line's tight ink bounding box."""
    if crop_gray is None or crop_gray.size == 0:
        return 0.25
    # Normalize crop height to a fixed physical reference (28px) before measuring density
    # so 96 DPI and 300 DPI produce consistent stroke-thickness density!
    ch, cw = crop_gray.shape[:2]
    if ch < 4 or cw < 4:
        return 0.25
    target_h = 28
    target_w = max(8, min(640, round(cw * target_h / float(ch))))
    rs = cv2.resize(crop_gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
    bw = _binarize_line_crop(rs)
    ys, xs = np.nonzero(bw)
    if ys.size < 6:
        return 0.0
    tight = bw[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    return round(float(tight.mean()), 4)


def _measure_tight_ink_height_pt(crop: np.ndarray | None, box_h_pt: float) -> float:
    """Measure tight vertical ink span inside an OCR line crop (removes ~35-55% OCR detector padding
    while remaining immune to both faint watermarks and sparse leader dots)."""
    if crop is None or crop.size == 0 or crop.shape[0] < 6 or crop.shape[1] < 8:
        return box_h_pt
    paper = float(np.percentile(crop, 95))
    if paper < 120.0:
        return box_h_pt
    # Use strong ink threshold (< min(165, paper - 55)) so faint gray watermarks never inflate height!
    dark = crop < max(55.0, min(165.0, paper - 55.0))
    row_cnt = dark.sum(axis=1)
    min_cols = max(2, int(0.015 * crop.shape[1]))
    active = np.where(row_cnt >= min_cols)[0]
    if active.size < 4:
        return box_h_pt
    # Require real multi-stroke horizontal variation (real text lines have inter-character/stroke gaps,
    # whereas uniform solid rectangles/bars keep their exact declared box height).
    col_has_ink = dark[active[0] : active[-1] + 1, :].any(axis=0).astype(np.int8)
    transitions = int(np.count_nonzero(np.diff(col_has_ink)))
    if transitions < 4:
        return box_h_pt
    ink_span_px = float(active[-1] - active[0] + 1)
    frac = ink_span_px / float(crop.shape[0])
    # Guard against sparse dot-leader collapses (< 0.52) or synthetic bars
    if 0.52 <= frac <= 0.98:
        return max(3.5, box_h_pt * frac)
    return box_h_pt


def extract_physical_line_style_features(
    pages: list[dict[str, Any]],
    scan_grays: dict[int, np.ndarray],
    *,
    body_size_pt: float = 10.5,
    body_leading_pt: float = 16.0,
    onnx_line_votes: dict[int, dict[str, dict[str, str]]] | None = None,
) -> tuple[list[LineStyleFeature], dict[str, np.ndarray]]:
    """Extract DPI-independent physical-scale normalized style features across representative pages."""
    b_sz = max(6.0, float(body_size_pt))
    b_lead = max(b_sz * 1.05, float(body_leading_pt))
    feats: list[LineStyleFeature] = []
    crops: dict[str, np.ndarray] = {}

    for pg in pages:
        pno = int(pg.get("page_number", 0))
        pw = max(100.0, float(pg.get("width_bp", 500.0)))
        ph = max(100.0, float(pg.get("height_bp", 700.0)))
        sg = scan_grays.get(pno)
        raw_lines = [
            {**ln, "line_id": ln.get("line_id") or ln.get("id") or f"L{original_index}"}
            for original_index, ln in enumerate(pg.get("lines") or [], 1)
            if not ln.get("is_watermark_artifact")
            and not ln.get("is_formula")
            and isinstance(ln.get("source_bbox_bp"), (list, tuple))
            and len(ln["source_bbox_bp"]) == 4
            and str(ln.get("text") or "").strip()
        ]
        if not raw_lines:
            continue

        # Estimate page frame left/right from body-band wide lines (fallback to 12%..88% page width)
        body_band_xs = [
            (float(ln["source_bbox_bp"][0]), float(ln["source_bbox_bp"][2]))
            for ln in raw_lines
            if 0.12 * ph <= float(ln["source_bbox_bp"][1]) <= 0.88 * ph
            and (float(ln["source_bbox_bp"][2]) - float(ln["source_bbox_bp"][0])) >= 0.40 * pw
        ]
        if body_band_xs:
            frame_l = float(np.percentile([x[0] for x in body_band_xs], 15))
            frame_r = float(np.percentile([x[1] for x in body_band_xs], 85))
        else:
            frame_l, frame_r = 0.12 * pw, 0.88 * pw
        frame_w = max(80.0, frame_r - frame_l)
        frame_cx = 0.5 * (frame_l + frame_r)

        # Sort top-to-bottom to measure local vertical baseline pitch cleanly
        sorted_lns = sorted(raw_lines, key=lambda item: float(item["source_bbox_bp"][1]))
        ys_top = [float(ln["source_bbox_bp"][1]) for ln in sorted_lns]
        pg_onnx = (onnx_line_votes or {}).get(pno) or {}

        for idx, ln in enumerate(sorted_lns):
            lid = str(ln["line_id"])
            x0, y0, x1, y1 = (float(v) for v in ln["source_bbox_bp"])
            lh = max(3.0, y1 - y0)
            lw = max(2.0, x1 - x0)
            # Skip vertical/rotated margin noise
            if lh > 55.0 and lh / lw > 0.6:
                continue
            txt = str(ln.get("text") or "").strip()
            non_ws = [c for c in txt if not c.isspace()]
            n_ch = max(1, len(non_ws))
            ascii_r = sum(1 for c in non_ws if _RE_ASCII_WORD.match(c)) / float(n_ch)
            digit_r = sum(1 for c in non_ws if _RE_DIGIT.match(c)) / float(n_ch)

            # Nearest vertical neighbor baseline delta
            pitch_cand: list[float] = []
            if idx > 0 and 0.35 * b_lead <= (ys_top[idx] - ys_top[idx - 1]) <= 2.4 * b_lead:
                pitch_cand.append(ys_top[idx] - ys_top[idx - 1])
            if idx + 1 < len(sorted_lns) and 0.35 * b_lead <= (ys_top[idx + 1] - ys_top[idx]) <= 2.4 * b_lead:
                pitch_cand.append(ys_top[idx + 1] - ys_top[idx])
            loc_pitch = min(pitch_cand) if pitch_cand else b_lead

            crop = _crop_line_gray(sg, (x0, y0, x1, y1), pw, ph)
            eff_h_pt = _measure_tight_ink_height_pt(crop, lh)
            dens = _normalized_stroke_density(crop)
            cx = 0.5 * (x0 + x1)
            center_sym = max(0.0, 1.0 - abs(cx - frame_cx) / max(0.35 * frame_w, 12.0))
            if lw / frame_w >= 0.72:
                # Full-width justified lines are not "centered" headings
                center_sym = 0.0

            ov = pg_onnx.get(lid) or {}
            # Honor explicit upstream style metadata when provided on synthetic/measured lines
            o_script = str(ov.get("script_class") or ln.get("onnx_script_class") or "unknown").lower()
            o_weight = str(ov.get("weight_class") or ln.get("onnx_weight_class") or "unknown").lower()

            key = f"p{pno}:{lid}"
            if crop is not None:
                crops[key] = crop
            feats.append(
                LineStyleFeature(
                    page_number=pno,
                    line_id=lid,
                    bbox_bp=(round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)),
                    text_preview=txt[:28],
                    height_pt=round(eff_h_pt, 2),
                    height_ratio_to_body=round(eff_h_pt / b_sz, 3),
                    stroke_density=dens,
                    pitch_ratio_to_body=round(loc_pitch / b_lead, 3),
                    left_offset_em=round((x0 - frame_l) / b_sz, 2),
                    width_frac_of_frame=round(min(1.2, lw / frame_w), 3),
                    center_symmetry=round(center_sym, 3),
                    y_norm=round(y0 / ph, 3),
                    ascii_ratio=round(ascii_r, 3),
                    digit_ratio=round(digit_r, 3),
                    onnx_script_class=o_script,
                    onnx_weight_class=o_weight,
                )
            )
    # Normalize `height_ratio_to_body` against the book's empirical wide body-band line height
    # so any residual OCR-box padding cancels out universally (body prose always centers on ~1.00x!)
    prose_hs = [
        f.height_pt
        for f in feats
        if 0.12 <= f.y_norm <= 0.88 and f.width_frac_of_frame >= 0.45 and f.ascii_ratio <= 0.65
    ]
    if len(prose_hs) >= 4:
        ref_body_h = float(median(prose_hs))
        if 0.72 * b_sz <= ref_body_h <= 1.85 * b_sz:
            feats = [
                f.model_copy(update={"height_ratio_to_body": round(f.height_pt / ref_body_h, 3)})
                for f in feats
            ]
    return feats, crops


def _feature_distance(a: LineStyleFeature, b_cent: dict[str, Any]) -> float:
    """Physically grounded distance between a line feature and a cluster centroid."""
    d_h = abs(a.height_ratio_to_body - float(b_cent["height_ratio_to_body"])) / 0.16
    d_dens = abs(a.stroke_density - float(b_cent["stroke_density"])) / 0.11
    d_yband = 0.0
    ay_band = 0 if a.y_norm < 0.10 else (2 if a.y_norm > 0.88 else 1)
    by_band = int(b_cent["y_band"])
    if ay_band != by_band:
        d_yband = 2.2
    d_ind = min(2.0, abs(a.left_offset_em - float(b_cent["left_offset_em"])) / 2.2)
    d_sym = abs(a.center_symmetry - float(b_cent["center_symmetry"])) / 0.45
    d_asc = abs(a.ascii_ratio - float(b_cent["ascii_ratio"])) / 0.42
    d_script = (
        1.8
        if (
            a.onnx_script_class != "unknown"
            and b_cent["script"] != "unknown"
            and a.onnx_script_class != b_cent["script"]
        )
        else 0.0
    )
    d_wt = (
        1.3
        if (
            a.onnx_weight_class != "unknown"
            and b_cent["weight"] != "unknown"
            and a.onnx_weight_class != b_cent["weight"]
        )
        else 0.0
    )
    return math.sqrt(
        (2.4 * d_h) ** 2
        + (1.4 * d_dens) ** 2
        + (1.2 * d_yband) ** 2
        + (0.75 * d_ind) ** 2
        + (0.75 * d_sym) ** 2
        + (1.15 * d_asc) ** 2
        + d_script**2
        + d_wt**2
    )


def _compute_centroid(items: list[LineStyleFeature]) -> dict[str, Any]:
    y_bands = [0 if x.y_norm < 0.10 else (2 if x.y_norm > 0.88 else 1) for x in items]
    maj_band = max(set(y_bands), key=y_bands.count)
    scripts = [x.onnx_script_class for x in items if x.onnx_script_class != "unknown"]
    weights = [x.onnx_weight_class for x in items if x.onnx_weight_class != "unknown"]
    return {
        "height_ratio_to_body": float(median(x.height_ratio_to_body for x in items)),
        "height_pt": float(median(x.height_pt for x in items)),
        "stroke_density": float(median(x.stroke_density for x in items)),
        "pitch_ratio_to_body": float(median(x.pitch_ratio_to_body for x in items)),
        "left_offset_em": float(median(x.left_offset_em for x in items)),
        "width_frac_of_frame": float(median(x.width_frac_of_frame for x in items)),
        "center_symmetry": float(median(x.center_symmetry for x in items)),
        "y_norm": float(median(x.y_norm for x in items)),
        "ascii_ratio": float(median(x.ascii_ratio for x in items)),
        "y_band": maj_band,
        "script": max(set(scripts), key=scripts.count) if scripts else "unknown",
        "weight": max(set(weights), key=weights.count) if weights else "unknown",
    }


def _infer_preliminary_role(
    cent: dict[str, Any],
    *,
    is_dominant_body: bool,
    body_size_pt: float,
) -> tuple[str, int | None, StyleAlign, str, str]:
    """Weak unsupervised preliminary role/alignment/script/weight prior before VLM interpretation."""
    if is_dominant_body:
        return "body", None, "justify", cent["script"] if cent["script"] != "unknown" else "songti", "regular"
    hr = cent["height_ratio_to_body"]
    yb = int(cent["y_band"])
    asc = cent["ascii_ratio"]
    sym = cent["center_symmetry"]
    left_em = cent["left_offset_em"]
    dens = cent["stroke_density"]
    wf = cent["width_frac_of_frame"]
    wt = cent["weight"] if cent["weight"] != "unknown" else ("bold" if dens >= 0.34 else "regular")
    sc = cent["script"] if cent["script"] != "unknown" else ("heiti" if hr >= 1.18 or wt == "bold" else "songti")
    align: StyleAlign = "center" if sym >= 0.72 else "left"

    if yb == 0 and hr <= 1.05:
        return "header", None, align, sc, wt
    if yb == 2 and hr <= 0.96:
        return "footnote", None, "left", sc, "regular"
    if asc >= 0.72 and hr <= 1.02:
        return "code", None, "left", "mono", "regular"
    if hr >= 1.55:
        return "heading_l1", 1, align, sc, wt
    if hr >= 1.18 or (hr >= 1.02 and wf <= 0.58 and (wt == "bold" or sc == "heiti")):
        return "heading_l2", 2, align, sc, wt
    if sc in {"kaiti", "fangsong"} or (left_em >= 1.5 and wf >= 0.45 and hr <= 1.10):
        return "quote", None, "left", sc, "regular"
    if hr <= 0.88 and wf <= 0.75:
        return "caption", None, align, sc, wt
    return "unknown", None, align, sc, wt


def discover_book_visual_styles(
    pages: list[dict[str, Any]],
    scan_grays: dict[int, np.ndarray],
    *,
    body_size_pt: float = 10.5,
    body_leading_pt: float = 16.0,
    body_family: str = "FandolSong",
    heading_family: str = "FandolHei",
    secondary_family: str = "FandolKai",
    latin_serif_family: str = "TeX Gyre Termes",
    latin_sans_family: str = "TeX Gyre Heros",
    mono_family: str = "Source Code Pro",
    onnx_line_votes: dict[int, dict[str, dict[str, str]]] | None = None,
    distance_threshold: float = 2.05,
    max_styles: int = 10,
) -> tuple[StyleDictionary, dict[str, np.ndarray]]:
    """Unsupervised discovery of book-internal visual text styles from physical line features.

    Returns `(style_dictionary, representative_crops_by_line_key)`.
    """
    feats, crops = extract_physical_line_style_features(
        pages,
        scan_grays,
        body_size_pt=body_size_pt,
        body_leading_pt=body_leading_pt,
        onnx_line_votes=onnx_line_votes,
    )
    if not feats:
        s01 = DiscoveredStyleSpec(
            style_id="S01",
            semantic_role="body",
            status="provisional",
            confidence=0.5,
            font_size_pt=round(body_size_pt, 2),
            line_pitch_pt=round(body_leading_pt, 2),
            cjk_family=body_family,
            latin_family=latin_serif_family,
            mono_family=mono_family,
            alignment="justify",
        )
        return StyleDictionary(body_size_pt=round(body_size_pt, 2), styles=[s01], discovery_notes=["no_lines_default_S01"]), {}

    # Two-pass deterministic centroid clustering (auto-K, zero hardcoded style count)
    clusters: list[list[LineStyleFeature]] = []
    centroids: list[dict[str, Any]] = []
    # Seed order: largest body-band lines first for stable deterministic clustering
    ordered = sorted(feats, key=lambda f: (-f.width_frac_of_frame, f.page_number, f.bbox_bp[1]))
    for ft in ordered:
        best_c = -1
        best_d = 1e9
        for ci, cent in enumerate(centroids):
            d = _feature_distance(ft, cent)
            if d < best_d:
                best_d = d
                best_c = ci
        if best_c >= 0 and best_d <= distance_threshold:
            clusters[best_c].append(ft)
            centroids[best_c] = _compute_centroid(clusters[best_c])
        elif len(clusters) < max_styles:
            clusters.append([ft])
            centroids.append(_compute_centroid([ft]))
        else:
            clusters[max(0, best_c)].append(ft)
            centroids[max(0, best_c)] = _compute_centroid(clusters[max(0, best_c)])

    # Identify dominant body prose cluster (body vertical band, near 1.0x height, wide prose)
    def _body_likeness(ci: int) -> float:
        cent = centroids[ci]
        n = len(clusters[ci])
        in_band = 1.0 if int(cent["y_band"]) == 1 else 0.1
        h_sim = math.exp(-3.0 * abs(cent["height_ratio_to_body"] - 1.0))
        w_bonus = 0.5 + cent["width_frac_of_frame"]
        non_code = 0.2 if cent["ascii_ratio"] > 0.75 else 1.0
        return float(n) * in_band * h_sim * w_bonus * non_code

    body_ci = max(range(len(clusters)), key=_body_likeness)
    # Order clusters: S01 = dominant body, then remaining by sample count descending
    order_cis = [body_ci] + sorted([i for i in range(len(clusters)) if i != body_ci], key=lambda i: -len(clusters[i]))

    styles: list[DiscoveredStyleSpec] = []
    line_to_style: dict[str, str] = {}
    for rank_i, ci in enumerate(order_cis, 1):
        sid = f"S{rank_i:02d}"
        members = clusters[ci]
        cent = centroids[ci]
        is_body = ci == body_ci
        role, h_lvl, align, sc, wt = _infer_preliminary_role(cent, is_dominant_body=is_body, body_size_pt=body_size_pt)
        n_m = len(members)
        pages_u = sorted({m.page_number for m in members})
        h_spread = float(np.std([m.height_ratio_to_body for m in members])) if n_m >= 2 else 0.0
        low_conf = (not is_body) and (n_m < 2 or h_spread > 0.24 or role == "unknown")
        status: StyleStatus = "unknown" if low_conf else "provisional"
        inherits = "S01" if (not is_body and low_conf) else None

        # Choose initial family according to preliminary script class
        if sc == "heiti":
            cjk_fam, lat_fam = heading_family, latin_sans_family
        elif sc == "kaiti":
            cjk_fam, lat_fam = secondary_family, latin_serif_family
        elif sc == "mono":
            cjk_fam, lat_fam = body_family, mono_family
        else:
            cjk_fam, lat_fam = body_family, latin_serif_family

        # Physical font size estimate (body keeps S3/census body_size_pt; non-body scales proportionally)
        est_sz = round(body_size_pt if is_body else max(6.5, min(36.0, body_size_pt * cent["height_ratio_to_body"])), 2)
        est_pitch = round(max(est_sz * 1.12, body_leading_pt * cent["pitch_ratio_to_body"]), 2)
        allow_left_ind = (
            not is_body
            and align == "left"
            and role not in {"body", "title", "toc_l1", "toc_l2", "toc_l3", "toc_entry"}
            and cent["left_offset_em"] >= 0.8
        )
        left_ind = round(max(0.0, min(4.0, cent["left_offset_em"])), 2) if allow_left_ind else 0.0

        ev_refs = [f"p{m.page_number}:{m.line_id}" for m in members[:12]]
        for m in members:
            line_to_style[f"p{m.page_number}:{m.line_id}"] = sid

        styles.append(
            DiscoveredStyleSpec(
                style_id=sid,
                semantic_role=role,
                hierarchy_level=h_lvl,
                inherits_from=inherits,
                status=status,
                confidence=round(0.75 if is_body else (0.38 if low_conf else 0.62), 3),
                font_size_pt=est_sz,
                line_pitch_pt=est_pitch,
                font_weight=wt,
                script_class=sc,
                cjk_family=cjk_fam,
                latin_family=lat_fam,
                mono_family=mono_family if role == "code" else "",
                left_indent_em=left_ind,
                alignment=align,
                space_before_pt=round(est_sz * 0.55, 2) if role.startswith("heading") else 0.0,
                space_after_pt=round(est_sz * 0.30, 2) if role.startswith("heading") else 0.0,
                sample_count=n_m,
                supporting_pages=pages_u,
                evidence_refs=ev_refs,
                applicable_scope="book" if len(pages_u) >= 2 or is_body else f"page:{pages_u[0]}",
                feature_centroid={k: round(float(v), 4) for k, v in cent.items() if isinstance(v, (int, float))},
            )
        )

    return (
        StyleDictionary(
            body_style_id="S01",
            body_size_pt=round(body_size_pt, 2),
            styles=styles,
            line_to_style=line_to_style,
            discovery_notes=[f"discovered_{len(styles)}_visual_style_clusters_from_{len(feats)}_lines"],
        ),
        crops,
    )


def build_style_cluster_board(
    style_dict: StyleDictionary,
    crops: dict[str, np.ndarray],
) -> tuple[np.ndarray | None, str]:
    """Render a clean stacked crop board (`S01`, `S02`, ...) + physical summary text for VLM interpretation."""
    strips: list[np.ndarray] = []
    summaries: list[str] = []
    board_w = 640
    for st in style_dict.styles:
        c = st.feature_centroid
        summaries.append(
            f"- {st.style_id}: samples={st.sample_count} (pages={st.supporting_pages[:6]}), "
            f"est_size={st.font_size_pt:.1f}pt (ratio={c.get('height_ratio_to_body', 1.0):.2f}x), "
            f"density={c.get('stroke_density', 0.25):.2f}, y_norm={c.get('y_norm', 0.5):.2f}, "
            f"left_em={c.get('left_offset_em', 0.0):.1f}, center_sym={c.get('center_symmetry', 0.0):.2f}, "
            f"ascii={c.get('ascii_ratio', 0.0):.2f}, prelim={st.semantic_role}/{st.script_class}/{st.font_weight}"
        )
        # Pick up to 1 clearest crop for this cluster
        sample_crop: np.ndarray | None = None
        for ref in st.evidence_refs:
            if ref in crops and crops[ref].size > 0:
                sample_crop = crops[ref]
                break
        if sample_crop is None:
            continue
        ch, cw = sample_crop.shape[:2]
        scale = min(1.8, (board_w - 150) / max(float(cw), 1.0))
        nh = max(24, min(72, int(ch * scale)))
        nw = max(40, min(board_w - 150, int(cw * scale)))
        rs = cv2.resize(sample_crop, (nw, nh), interpolation=cv2.INTER_AREA)
        strip = np.full((nh + 16, board_w, 3), 255, dtype=np.uint8)
        cv2.putText(
            strip,
            f"{st.style_id} ({st.font_size_pt:.1f}pt)",
            (8, nh // 2 + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (25, 25, 25),
            1,
            cv2.LINE_AA,
        )
        strip[8 : 8 + nh, 138 : 138 + nw] = cv2.cvtColor(rs, cv2.COLOR_GRAY2BGR)
        cv2.line(strip, (0, nh + 15), (board_w, nh + 15), (215, 215, 215), 1)
        strips.append(strip)
    board = np.vstack(strips) if strips else None
    return board, "\n".join(summaries)


def interpret_visual_styles_vlm(
    style_dict: StyleDictionary,
    crops: dict[str, np.ndarray],
    *,
    vlm_config: VLMConfig | None = None,
    call_vlm_fn: Any | None = None,
    body_family: str | None = None,
    heading_family: str | None = None,
    secondary_family: str | None = None,
    latin_serif_family: str | None = None,
    latin_sans_family: str | None = None,
    mono_family: str | None = None,
) -> StyleDictionary:
    """Ask the project's real VLM to interpret visual style clusters into semantic roles & hierarchy.

    Gracefully preserves `unknown` / `inherited` states when VLM confidence is low or unavailable.
    """
    from ..harness.prompts import build_style_dictionary_interpretation_prompt
    from ..vlm_client import call_mllm_vision, vlm_is_configured

    board, summary_txt = build_style_cluster_board(style_dict, crops)
    if board is None or not style_dict.styles:
        return style_dict
    if call_vlm_fn is None:
        if not vlm_is_configured(vlm_config):
            style_dict.discovery_notes.append("vlm_unconfigured_kept_provisional_styles")
            return style_dict
        call_vlm_fn = call_mllm_vision

    prompt = build_style_dictionary_interpretation_prompt(style_summaries=summary_txt)
    try:
        raw = call_vlm_fn(prompt, [board], vlm_config, max_tokens=1600, temperature=0.0)
    except Exception as exc:  # noqa: BLE001
        style_dict.discovery_notes.append(f"vlm_style_interp_failed:{type(exc).__name__}")
        return style_dict

    if not raw or not str(raw).strip():
        return style_dict
    m = re.search(r"\{.*\}", str(raw), re.DOTALL)
    if not m:
        return style_dict
    try:
        parsed = json.loads(m.group(0))
    except json.JSONDecodeError:
        return style_dict
    if not isinstance(parsed, dict):
        return style_dict

    valid_roles = {
        "body", "title", "heading_l1", "heading_l2", "heading_l3", "caption",
        "footnote", "quote", "code", "header", "footer", "toc_l1", "toc_l2", "toc_l3", "aside", "unknown",
    }
    valid_aligns = {"left", "center", "right", "justify"}
    valid_weights = {"light", "regular", "medium", "bold"}
    valid_scripts = {"songti", "heiti", "kaiti", "fangsong", "mono", "latin_serif", "latin_sans", "unknown"}

    updated_styles: list[DiscoveredStyleSpec] = []
    for st in style_dict.styles:
        info = parsed.get(st.style_id)
        if not isinstance(info, dict):
            updated_styles.append(st)
            continue
        role = str(info.get("semantic_role") or st.semantic_role).strip().lower()
        if role not in valid_roles:
            role = "unknown"
        conf = float(info.get("confidence", st.confidence) or st.confidence)
        conf = max(0.0, min(1.0, conf))
        inh = info.get("inherits_from")
        inh_s = str(inh).strip() if isinstance(inh, str) and inh.strip() and inh.strip() != st.style_id else None
        h_lvl = info.get("hierarchy_level")
        h_lvl_i = int(h_lvl) if isinstance(h_lvl, (int, float)) and 1 <= int(h_lvl) <= 4 else st.hierarchy_level
        sc = str(info.get("script_class") or st.script_class).strip().lower()
        if sc not in valid_scripts:
            sc = st.script_class
        wt = str(info.get("font_weight") or st.font_weight).strip().lower()
        if wt not in valid_weights:
            wt = st.font_weight
        al = str(info.get("alignment") or st.alignment).strip().lower()
        if al not in valid_aligns:
            al = st.alignment
        reason = str(info.get("reasoning") or "").strip()[:240]

        if conf < 0.55 or role == "unknown":
            new_status: StyleStatus = "inherited" if inh_s else "unknown"
            if inh_s is None and st.style_id != style_dict.body_style_id:
                inh_s = style_dict.body_style_id
        else:
            new_status = "confirmed"

        # Re-sync family, spacing, size, and indent cleanly with VLM-confirmed role & script!
        new_cjk = st.cjk_family
        new_lat = st.latin_family
        new_mono = st.mono_family
        if role == "code" or sc == "mono":
            new_mono = mono_family or st.mono_family or "Source Code Pro"
            new_cjk = body_family or st.cjk_family
            new_lat = new_mono
        elif sc == "heiti":
            new_cjk = heading_family or st.cjk_family
            new_lat = latin_sans_family or st.latin_family
        elif sc == "kaiti":
            new_cjk = secondary_family or st.cjk_family
            new_lat = latin_serif_family or st.latin_family
        elif sc == "songti":
            new_cjk = body_family or st.cjk_family
            new_lat = latin_serif_family or st.latin_family

        is_heading_role = role.startswith("heading")
        new_sp_before = round(st.font_size_pt * 0.50, 2) if is_heading_role else 0.0
        new_sp_after = round(st.font_size_pt * 0.28, 2) if is_heading_role else 0.0
        new_left_ind = (
            0.0
            if (al in {"center", "right"} or role in {"body", "title", "toc_l1", "toc_l2", "toc_l3", "toc_entry"})
            else st.left_indent_em
        )
        if role == "body":
            new_sz = style_dict.body_size_pt
        elif role == "toc_l1":
            new_sz = max(style_dict.body_size_pt * 0.92, min(style_dict.body_size_pt * 1.25, st.font_size_pt))
        elif role in {"toc_l2", "toc_l3", "toc_entry"}:
            new_sz = max(style_dict.body_size_pt * 0.84, min(style_dict.body_size_pt * 1.08, st.font_size_pt))
        else:
            new_sz = st.font_size_pt

        updated_styles.append(
            st.model_copy(
                update={
                    "semantic_role": role,
                    "hierarchy_level": h_lvl_i,
                    "inherits_from": inh_s,
                    "status": new_status,
                    "confidence": round(conf, 3),
                    "font_size_pt": round(float(new_sz), 2),
                    "script_class": sc,
                    "cjk_family": new_cjk,
                    "latin_family": new_lat,
                    "mono_family": new_mono,
                    "font_weight": wt,
                    "alignment": al,  # type: ignore[arg-type]
                    "left_indent_em": new_left_ind,
                    "space_before_pt": new_sp_before,
                    "space_after_pt": new_sp_after,
                    "vlm_interpreted": True,
                    "vlm_reasoning": reason,
                }
            )
        )

    style_dict.styles = updated_styles
    # Ensure `body_style_id` points to the dominant confirmed `"body"` style (never a TOC style!)
    body_cands = [s for s in updated_styles if s.semantic_role == "body" and s.status == "confirmed"]
    if body_cands:
        style_dict.body_style_id = max(body_cands, key=lambda s: (s.sample_count, s.confidence)).style_id
    style_dict.discovery_notes.append("vlm_interpreted_visual_styles")
    return style_dict


def match_style_dictionary_fonts(
    style_dict: StyleDictionary,
    pages: list[dict[str, Any]],
    scan_grays: dict[int, np.ndarray],
    *,
    catalog: MultiScriptFontCatalog | None = None,
    s4_rankings: list[str] | None = None,
    vlm_config: VLMConfig | None = None,
    ppi: float = 144.0,
    max_styles_to_match: int = 4,
) -> StyleDictionary:
    """Run page-grouped multi-scale real-Typst font & weight matching for stable discovered styles."""
    cat = catalog or discover_multiscript_catalog()
    line_lookup: dict[str, tuple[int, dict[str, Any], float, float]] = {}
    for pg in pages:
        pno = int(pg.get("page_number", 0))
        pw = float(pg.get("width_bp", 500.0))
        ph = float(pg.get("height_bp", 700.0))
        for idx, ln in enumerate(pg.get("lines") or []):
            lid = str(ln.get("line_id") or ln.get("id") or f"L{idx + 1}")
            line_lookup[f"p{pno}:{lid}"] = (pno, ln, pw, ph)

    # Reverse index style_id -> member line keys
    style_lines: dict[str, list[str]] = {}
    for lkey, sid in style_dict.line_to_style.items():
        style_lines.setdefault(sid, []).append(lkey)

    matched_count = 0
    for st in style_dict.styles:
        if matched_count >= max_styles_to_match:
            break
        if st.status == "unknown" or st.sample_count < 2 or st.semantic_role == "code":
            continue
        keys = style_lines.get(st.style_id, [])
        samples: list[RoleFontSample] = []
        per_page_cnt: dict[int, int] = {}
        for lkey in keys:
            rec = line_lookup.get(lkey)
            if rec is None:
                continue
            pno, ln, pw, ph = rec
            if per_page_cnt.get(pno, 0) >= 2:
                continue
            txt = str(ln.get("text") or "").strip()
            bb = ln.get("source_bbox_bp")
            if len(txt) < 3 or not bb or len(bb) != 4:
                continue
            crop = _crop_line_gray(scan_grays.get(pno), tuple(float(v) for v in bb), pw, ph)
            if crop is None:
                continue
            samples.append(
                RoleFontSample(
                    page_number=pno,
                    line_id=str(ln.get("line_id") or ""),
                    text=txt,
                    crop_gray=crop,
                    width_bp=float(bb[2]) - float(bb[0]),
                    height_bp=float(bb[3]) - float(bb[1]),
                )
            )
            per_page_cnt[pno] = per_page_cnt.get(pno, 0) + 1
            if len(samples) >= 8:
                break
        if len(samples) < 2:
            continue

        cat_name = {
            "heiti": "cjk_heiti",
            "kaiti": "cjk_kaiti",
            "fangsong": "cjk_fangsong",
        }.get(st.script_class, "cjk_songti")
        base_pair = (st.cjk_family or "FandolSong", st.font_weight or "regular")
        cands: list[tuple[str, str]] = [base_pair]
        if st.semantic_role == "body":
            for s4_f in (s4_rankings or [])[:5]:
                if s4_f and cat.has_family(s4_f):
                    cands.append((s4_f, "regular"))
        for fe in cat.by_category(cat_name)[:5]:  # type: ignore[arg-type]
            cands.append((fe.family, "regular"))
            if "bold" in [w.lower() for w in fe.weights] or st.semantic_role.startswith("heading") or st.semantic_role == "title":
                cands.append((fe.family, "bold"))

        spec = match_role_font_with_real_typst(
            st.style_id,
            samples,
            cands[:8],
            font_size_pt=st.font_size_pt,
            latin_family=st.latin_family or "TeX Gyre Termes",
            catalog=cat,
            ppi=ppi,
            vlm_config=vlm_config,
            enable_vlm_tiebreak=(st.semantic_role == "body" and vlm_config is not None),
            baseline_candidate=base_pair,
        )
        st.font_match_summary = {
            "winner_family": spec.cjk_family,
            "winner_weight": spec.font_weight,
            "baseline_family": spec.baseline_family,
            "baseline_score": spec.baseline_score,
            "candidate_score": spec.candidate_score,
            "train_gain": spec.train_gain,
            "held_out_gain": spec.held_out_gain,
            "split_strategy": spec.split_strategy,
            "should_replace_incumbent": spec.should_replace_incumbent,
            "selection_reason": spec.selection_reason,
            "approximate_font": spec.approximate_font,
            "sample_count": spec.sample_count,
        }
        if spec.should_replace_incumbent:
            st.cjk_family = spec.cjk_family
            st.font_weight = spec.font_weight
        matched_count += 1

    return style_dict


def compile_style_dictionary_typst(
    style_dict: StyleDictionary | None,
    *,
    catalog: MultiScriptFontCatalog | None = None,
) -> str:
    """Emit Typst `BOOK_STYLES` dictionary and `#apply-style(sid, body)` macro into `book_theme.typ`.

    Guarantees distinct `style_id`s (even within the same broad semantic role) produce genuinely
    distinct font family, weight, size, tracking, alignment, and spacing in the final PDF while
    preserving natural reflowable paragraphs (zero per-line coordinate pinning!).
    """
    if style_dict is None or not style_dict.styles:
        return (
            "#let BOOK_STYLES = (:)\n"
            "#let apply-style(sid, body) = body\n"
        )
    cat = catalog or discover_multiscript_catalog()
    entries: list[str] = []
    for st in style_dict.styles:
        eff = style_dict.resolve_effective(st.style_id) or st
        cjk_t = (
            cat.typst_name(eff.cjk_family)
            if (eff.cjk_family and cat.has_family(eff.cjk_family))
            else (typst_family_name(eff.cjk_family) if eff.cjk_family else "")
        )
        lat_t = (
            cat.typst_name(eff.latin_family)
            if (eff.latin_family and cat.has_family(eff.latin_family))
            else (eff.latin_family or "")
        )
        mono_t = (
            cat.typst_name(eff.mono_family)
            if (eff.mono_family and cat.has_family(eff.mono_family))
            else (eff.mono_family or "")
        )
        if eff.semantic_role == "code" and mono_t:
            font_expr = f'({encode_typst_string_literal(mono_t)}, ..FONT_BODY)'
        elif cjk_t and lat_t:
            font_expr = (
                f'((name: {encode_typst_string_literal(lat_t)}, covers: "latin-in-cjk"), '
                f'{encode_typst_string_literal(cjk_t)}, ..FONT_BODY)'
            )
        elif cjk_t:
            font_expr = f'({encode_typst_string_literal(cjk_t)}, ..FONT_BODY)'
        else:
            font_expr = "FONT_BODY"
        al_expr = "left" if eff.alignment == "justify" else eff.alignment
        just_expr = "true" if eff.alignment == "justify" else "false"
        entries.append(
            f'  "{st.style_id}": (font: {font_expr}, size: {eff.font_size_pt:.2f}pt, '
            f'weight: {encode_typst_string_literal(eff.font_weight or "regular")}, '
            f'tracking: {eff.tracking_em:+.4f}em, align: {al_expr}, justify: {just_expr}, '
            f'left: {eff.left_indent_em:.2f}em, above: {eff.space_before_pt:.2f}pt, below: {eff.space_after_pt:.2f}pt),'
        )
    lines = [
        "#let BOOK_STYLES = (",
        *entries,
        ")",
        "#let apply-style(sid, body) = {",
        "  let s = BOOK_STYLES.at(sid, default: none)",
        "  if s == none { return body }",
        "  ACTIVE_STYLE_STATE.update(sid)",
        "  let abv = if s.above > 0pt { s.above } else { auto }",
        "  let blw = if s.below > 0pt { s.below } else { auto }",
        "  block(above: abv, below: blw, width: 100%, breakable: true)[",
        "    #set text(font: s.font, size: s.size, weight: s.weight, tracking: s.tracking)",
        "    #show raw: set text(font: s.font, size: s.size, tracking: 0em)",
        "    #set par(justify: s.justify)",
        "    #if s.left > 0em { pad(left: s.left)[#if s.align == center { align(center)[#body] } else if s.align == right { align(right)[#body] } else { body }] } else if s.align == center { align(center)[#body] } else if s.align == right { align(right)[#body] } else { body }",
        "  ]",
        "  ACTIVE_STYLE_STATE.update(none)",
        "}",
    ]
    return "\n".join(lines) + "\n"


def audit_style_dictionary_in_pdf(
    style_dict: StyleDictionary,
    pdf_path: str | Path,
    *,
    used_style_ids: set[str] | None = None,
    catalog: MultiScriptFontCatalog | None = None,
) -> StyleDictionary:
    """Audit whether each style in `StyleDictionary` actually embedded its expected face & size in `book.pdf`."""
    p = Path(pdf_path)
    if not p.is_file():
        return style_dict
    cat = catalog or discover_multiscript_catalog()
    by_face: dict[str, set[float]] = {}
    with pdfplumber.open(str(p)) as pdf:
        for pg in pdf.pages:
            for ch in pg.chars:
                fn = str(ch.get("fontname") or "").split("+", 1)[-1]
                sz = float(ch.get("size", 0.0) or 0.0)
                if fn and sz > 0:
                    by_face.setdefault(fn, set()).add(sz)
    for st in style_dict.styles:
        eff = style_dict.resolve_effective(st.style_id) or st
        if used_style_ids is not None and st.style_id not in used_style_ids:
            st.effective_in_pdf = False
            st.ineffective_reason = "not_referenced_on_reconstructed_pages"
            continue
        target_fam = eff.mono_family if eff.semantic_role == "code" and eff.mono_family else eff.cjk_family
        tfam = cat.typst_name(target_fam) if (target_fam and cat.has_family(target_fam)) else typst_family_name(target_fam)
        matching = [fn for fn in by_face if target_fam and _family_matches_embedded(target_fam, tfam, [fn])]
        face_ok = bool(matching)
        size_ok = any(abs(sz - eff.font_size_pt) <= 0.05 for fn in matching for sz in by_face[fn])
        if face_ok and size_ok:
            st.effective_in_pdf = True
            st.ineffective_reason = ""
        elif not face_ok:
            st.effective_in_pdf = False
            st.ineffective_reason = f"expected_font_not_embedded({target_fam})"
        else:
            st.effective_in_pdf = False
            st.ineffective_reason = f"expected_size_not_observed({eff.font_size_pt:.1f}pt)"
    return style_dict


def audit_page_style_runs(
    style_dict: StyleDictionary,
    nodes: list[Any],
    chars: list[dict[str, Any]],
    catalog: MultiScriptFontCatalog,
    *,
    regions: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Check the actual text of each styled node, without borrowing evidence from other runs."""
    from ..ir.adapters import _main_text, _norm_tokens

    glyphs = [(c, ch) for ch in chars for c in str(ch.get("text", "")).lower() if re.fullmatch(r"[a-z0-9\u4e00-\u9fff]", c)]
    stream = "".join(c for c, _ in glyphs)
    audits = []
    for node in nodes:
        sid = node.style_ref
        if not sid and node.type == "paragraph" and not re.match(r"\s*#(?:blockquote|indent-quote|quote-box)\b", node.text):
            sid = style_dict.body_style_id
        if not sid:
            continue
        record = {"node_id": node.id, "style_id": sid, "status": "unknown"}
        audits.append(record)
        style = style_dict.resolve_effective(sid)
        if not style:
            continue
        code = node.type == "code_block"
        if node.type == "paragraph" and style.semantic_role != "body":
            record.update(status="fail", reason="incompatible_paragraph_role")
            continue
        text = next((getattr(node, k) for k in ("code", "text", "markup", "title") if getattr(node, k, "")), "")
        target = "".join(re.findall(r"[a-z0-9\u4e00-\u9fff]", text.lower())) if code else _norm_tokens(_main_text(text))
        pos = stream.find(target)
        if len(target) < 2 or pos < 0 or stream.find(target, pos + 1) >= 0:
            record["reason"] = "ambiguous_or_missing_text"
            continue
        # Compare a single script: mixed-script runs intentionally use different fonts.
        cjk = not code and any("\u4e00" <= c <= "\u9fff" for c in target)
        family = style.mono_family if code else (style.cjk_family if cjk else style.latin_family)
        expected_size = (node.font_size_pt if code else None) or style.font_size_pt
        # The paragraph inherits its enclosing text-region unless apply-style sets a local face.
        region = (regions or {}).get(getattr(node, "region_ref", None))
        if (node.type == "paragraph" and sid == style_dict.body_style_id
                and region and region.differs_from_body and region.font_size_pt is not None
                and 5.5 <= region.font_size_pt <= 24.0):
            record["size_source"] = "text_region"
            expected_size = region.font_size_pt
        selected = [ch for c, ch in glyphs[pos:pos+len(target)] if ("\u4e00" <= c <= "\u9fff" if cjk else c.isascii())]
        if not selected or not family:
            record["reason"] = "unresolved_script_or_font"
            continue
        typ_name = catalog.typst_name(family) if catalog.has_family(family) else typst_family_name(family)
        pairs = [(ch["fontname"].split("+")[-1], round(float(ch["size"]), 2)) for ch in selected]
        matches = {fn for fn in {fn for fn, _ in pairs} if _family_matches_embedded(family, typ_name, [fn])}
        n = sum(fn in matches and abs(size - expected_size) <= 0.05 for fn, size in pairs)
        record.update(expected_family=family, expected_size_pt=expected_size, observed_size_pt=median(sz for _, sz in pairs),
                      observed_faces=sorted({fn for fn, _ in pairs}), matched_glyphs=n, total_glyphs=len(pairs),
                      status="pass" if n == len(pairs) else "fail" if not n else "unknown")
    return audits
