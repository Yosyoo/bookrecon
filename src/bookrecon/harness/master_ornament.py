"""Book-Wide Master Ornament / Running-Header Logo Extraction & Cross-Page Header Consensus.

Solves two universal publishing-inversion gaps without any book-specific rules:
  1. **Master Header Logo Discovery & Pure-Vector SVG Reconstruction**:
     Across sampled pages of a book (grouped by printed ODD vs EVEN parity), detects recurring
     `PP-DocLayoutV3` `header_image` emblems (filtering out single-page stamps/seals via cross-page
     recurrence >= 55% and visual NCC >= 0.65), median-fuses them to suppress scanner noise, samples
     their actual print grayness, and traces a crisp 2-layer pure-vector `evenodd` SVG asset
     (`0` raster image XObjects) bound once into `book_theme.typ`.
  2. **Isolated Running-Header OCR & Cross-Page Consensus**:
     When a `header_image` sits beside a `header` text box, isolates ONLY the text box (excluding the
     logo x-span) before OCR so decorative logo glyphs never contaminate header text, then applies
     per-parity edit-distance clustering so pages sharing a running title converge cleanly to the
     modal canonical title (while preserving distinct chapter titles across chapters).
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field


class HeaderLogoSpec(BaseModel):
    """Locked master vector/alpha header logo specification for one parity side (ODD or EVEN)."""

    asset_rel: str
    width_pt: float
    height_pt: float
    side: Literal["left", "right"] = "left"
    gap_pt: float = 2.5
    baseline_pct: float = 22.0


class HeaderMasterAssets(BaseModel):
    """Cross-page discovered master header logos and clean per-page consensus running headers."""

    odd_logo: HeaderLogoSpec | None = None
    even_logo: HeaderLogoSpec | None = None
    per_page_clean_header: dict[int, str] = Field(default_factory=dict)
    odd_consensus_title: str | None = None
    even_consensus_title: str | None = None
    logo_inlier_counts: dict[str, int] = Field(default_factory=dict)


def _edit_distance(a: str, b: str) -> int:
    """Standard Levenshtein edit distance on short header strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Normalized cross-correlation on grayscale ink (inverted so ink is positive)."""
    fa = 255.0 - a.astype(np.float32)
    fb = 255.0 - b.astype(np.float32)
    fa -= float(fa.mean())
    fb -= float(fb.mean())
    denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    if denom < 1e-6:
        return 0.0
    return float(np.sum(fa * fb) / denom)


def _mask_to_svg_path(mask: np.ndarray, upscale: int, eps: float = 0.85) -> str:
    """Convert binary mask into compact `fill-rule=\"evenodd\"` SVG path preserving inner holes."""
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    segs: list[str] = []
    min_area = float(upscale * upscale) * 0.45
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        x0, y0 = approx[0]
        pts = " ".join(f"L{x / upscale:.2f},{y / upscale:.2f}" for x, y in approx[1:])
        segs.append(f"M{x0 / upscale:.2f},{y0 / upscale:.2f} {pts} Z")
    return " ".join(segs)


def trace_gray_logo_to_svg(fused_gray: np.ndarray, svg_out: Path) -> tuple[float, float]:
    """Trace a median-fused grayscale logo into a crisp 2-layer transparent pure-vector SVG.

    Samples actual print ink darkness from the fused image so mid-gray logos stay faithful to
    the original book's print density instead of turning artificially jet black.
    Returns `(viewbox_w_px, viewbox_h_px)`.
    """
    h, w = fused_gray.shape[:2]
    ys, xs = np.where(fused_gray < 215)
    if ys.size >= 8 and xs.size >= 8:
        crop = fused_gray[
            max(0, int(ys.min()) - 1) : min(h, int(ys.max()) + 2),
            max(0, int(xs.min()) - 1) : min(w, int(xs.max()) + 2),
        ]
    else:
        crop = fused_gray

    # Sample actual dark ink grayness on the original unstretched crop
    ink_vals = crop[crop < 195]
    dark_luma = int(np.clip(np.percentile(ink_vals, 30), 18, 125)) if ink_vals.size >= 16 else 36
    mid_luma = min(205, dark_luma + 64)
    dark_hex = f"#{dark_luma:02X}{dark_luma:02X}{dark_luma:02X}"
    mid_hex = f"#{mid_luma:02X}{mid_luma:02X}{mid_luma:02X}"

    up_s = 3
    up = cv2.resize(crop, (max(3, crop.shape[1] * up_s), max(3, crop.shape[0] * up_s)), interpolation=cv2.INTER_LANCZOS4)
    p_hi = float(np.percentile(up, 94))
    p_lo = float(np.percentile(up, 4))
    norm = np.clip((up.astype(np.float32) - p_lo) / max(p_hi - p_lo, 40.0) * 255.0, 0, 255).astype(np.uint8)

    d_mid = _mask_to_svg_path((norm < 215).astype(np.uint8) * 255, up_s, eps=0.90)
    d_dark = _mask_to_svg_path((norm < 125).astype(np.uint8) * 255, up_s, eps=0.80)

    vw = float(crop.shape[1])
    vh = float(crop.shape[0])
    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {vw:.2f} {vh:.2f}" width="{vw:.2f}" height="{vh:.2f}">',
    ]
    if d_mid:
        svg_lines.append(f'  <path fill="{mid_hex}" fill-rule="evenodd" d="{d_mid}"/>')
    if d_dark:
        svg_lines.append(f'  <path fill="{dark_hex}" fill-rule="evenodd" d="{d_dark}"/>')
    svg_lines.append("</svg>\n")
    svg_out.parent.mkdir(parents=True, exist_ok=True)
    svg_out.write_text("\n".join(svg_lines), encoding="utf-8")
    return vw, vh


def _ocr_isolated_header_box(
    scan_gray: np.ndarray,
    pw_bp: float,
    ph_bp: float,
    ht_box: list[float],
    hi_box: list[float] | None,
) -> str:
    """Crop strictly the `header` text box (excluding any adjacent `header_image`) and run RapidOCR."""
    from ..glyphs.atlas import _get_rapidocr_engine

    sh, sw = scan_gray.shape[:2]
    sx, sy = sw / max(pw_bp, 1.0), sh / max(ph_bp, 1.0)
    bx0, by0, bx1, by1 = (float(v) for v in ht_box)

    # Enforce strict horizontal separation from adjacent `header_image` so decorative glyphs never bleed in
    x0_bp = max(0.0, bx0 - 2.0)
    x1_bp = min(pw_bp, bx1 + 4.0)
    if hi_box is not None and len(hi_box) == 4:
        hx0, _hy0, hx1, _hy1 = (float(v) for v in hi_box)
        if hx1 <= bx0 + 4.0:
            x0_bp = max(x0_bp, hx1 + 0.5)
        elif hx0 >= bx1 - 4.0:
            x1_bp = min(x1_bp, hx0 - 0.5)

    px0 = max(0, int(x0_bp * sx))
    py0 = max(0, int(max(0.0, by0 - 4.0) * sy))
    px1 = min(sw, int(x1_bp * sx))
    py1 = min(sh, int(min(ph_bp, by1 + 4.0) * sy))
    if (px1 - px0) < 16 or (py1 - py0) < 8:
        return ""
    crop = scan_gray[py0:py1, px0:px1]
    padded = cv2.copyMakeBorder(crop, 16, 16, 20, 20, cv2.BORDER_CONSTANT, value=255)
    try:
        ocr = _get_rapidocr_engine()
        res = ocr(cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR))
        if res and res.txts:
            return " ".join(str(t).strip() for t in res.txts if str(t).strip()).strip()
    except Exception:  # noqa: BLE001
        return ""
    return ""


def _consensus_cluster_headers(raw_by_page: dict[int, str]) -> tuple[dict[int, str], str | None]:
    """Cluster same-parity running headers by edit distance to eliminate single-page OCR typos."""
    clean_items = [(p, t.strip()) for p, t in sorted(raw_by_page.items()) if len(t.strip()) >= 2]
    if not clean_items:
        return {}, None

    clusters: list[list[tuple[int, str]]] = []
    for pnum, txt in clean_items:
        placed = False
        for cl in clusters:
            rep = cl[0][1]
            max_len = max(len(rep), len(txt))
            if max_len <= 4:
                max_d = 0
            elif max_len == 5:
                max_d = 1
            else:
                max_d = max(2, int(0.18 * max_len))
            shared = sum(min(rep.count(c), txt.count(c)) for c in set(rep))
            if _edit_distance(rep, txt) <= max_d and (
                max_d == 0 or shared >= max(2, math.ceil(0.5 * max_len))
            ):
                cl.append((pnum, txt))
                placed = True
                break
        if not placed:
            clusters.append([(pnum, txt)])

    out: dict[int, str] = {}
    dominant_title: str | None = None
    best_cluster_size = 0
    for cl in clusters:
        # Require actual cross-page consensus (>= 2 pages) before locking a running header;
        # a single-page top line (e.g. a top-of-page paragraph_title) must never be locked!
        if len(cl) < 2:
            continue
        counts = Counter(t for _, t in cl)
        # Prefer modal string; when strings differ only by internal spacing, preserve spaced form
        med_len = float(np.median([len(t) for _, t in cl]))
        canonical = min(
            counts.items(),
            key=lambda kv: (-kv[1], 0 if " " in kv[0] else 1, abs(len(kv[0]) - med_len), len(kv[0])),
        )[0]
        for pnum, _ in cl:
            out[pnum] = canonical
        if len(cl) > best_cluster_size:
            best_cluster_size = len(cl)
            dominant_title = canonical

    # Only expose a side-wide consensus title when a single cluster covers >= 60% of pages (at least 2 pages)
    if best_cluster_size < max(2, math.ceil(0.60 * len(clean_items))):
        dominant_title = None
    return out, dominant_title


def extract_book_header_master_assets(
    program: Any,
    scan_grays: dict[int, np.ndarray],
    layout_boxes_by_page: dict[int, list[dict[str, Any]]],
    printed_parities: dict[int, bool],
    asset_dir: Path,
    *,
    default_pw_bp: float = 420.0,
    default_ph_bp: float = 595.0,
) -> HeaderMasterAssets:
    """Discover recurring odd/even master header logos (pure-vector SVG) & cross-page consensus header text."""
    asset_dir.mkdir(parents=True, exist_ok=True)
    pages_by_num = {int(pg["page_number"]): pg for pg in program.content.get("pages", [])}

    # Gather per-parity header_image + header text observations across all available pages
    side_pages: dict[bool, list[int]] = {False: [], True: []}
    hi_obs: dict[bool, list[dict[str, Any]]] = {False: [], True: []}
    raw_hdr_txt: dict[bool, dict[int, str]] = {False: {}, True: {}}

    all_pnums = sorted(set(scan_grays.keys()) & set(layout_boxes_by_page.keys()))
    for pnum in all_pnums:
        scan_g = scan_grays[pnum]
        lboxes = layout_boxes_by_page.get(pnum) or []
        pg = pages_by_num.get(pnum, {})
        pw = float(pg.get("width_bp", default_pw_bp) or default_pw_bp)
        ph = float(pg.get("height_bp", default_ph_bp) or default_ph_bp)
        is_odd = bool(printed_parities.get(pnum, (pnum % 2) == 1))

        hi = next((b for b in lboxes if b.get("label") == "header_image" and b.get("bbox_bp")), None)
        ht = next((b for b in lboxes if b.get("label") == "header" and b.get("bbox_bp")), None)
        if hi is not None or ht is not None:
            side_pages[is_odd].append(pnum)

        if hi is not None:
            bx0, by0, bx1, by1 = (float(v) for v in hi["bbox_bp"])
            bw_bp, bh_bp = bx1 - bx0, by1 - by0
            if 6.0 <= bw_bp <= 0.35 * pw and 5.0 <= bh_bp <= 0.08 * ph:
                sh, sw = scan_g.shape[:2]
                sx, sy = sw / pw, sh / ph
                px0, py0 = max(0, int(bx0 * sx)), max(0, int(by0 * sy))
                px1, py1 = min(sw, int(bx1 * sx)), min(sh, int(by1 * sy))
                if (px1 - px0) >= 12 and (py1 - py0) >= 10:
                    hi_obs[is_odd].append(
                        {
                            "pnum": pnum,
                            "crop": scan_g[py0:py1, px0:px1],
                            "bbox_bp": [bx0, by0, bx1, by1],
                            "ht_bbox_bp": [float(v) for v in ht["bbox_bp"]] if ht is not None else None,
                            "sx": sx,
                            "sy": sy,
                        }
                    )

        # Extract uncontaminated header text for consensus clustering:
        # Whenever `header_image` is present alongside `header`, ALWAYS re-OCR the isolated `header` box!
        hdr_text = ""
        if ht is not None and hi is not None:
            hdr_text = _ocr_isolated_header_box(scan_g, pw, ph, ht["bbox_bp"], hi["bbox_bp"])
        if not hdr_text and pg:
            # Fall back to clean OCR header line from program (strictly inside `header` vertical band & outside stamps)
            ht_y0 = float(ht["bbox_bp"][1]) - 3.0 if ht is not None else 0.0
            ht_y1 = float(ht["bbox_bp"][3]) + 3.0 if ht is not None else 0.095 * ph
            cand_lines: list[tuple[float, str]] = []
            title_boxes = [
                b["bbox_bp"]
                for b in lboxes
                if b.get("bbox_bp")
                and len(b["bbox_bp"]) == 4
                and str(b.get("role") or b.get("label") or "") in ("title", "doc_title", "paragraph_title")
            ]
            for ln in pg.get("lines", []) or []:
                sb = ln.get("source_bbox_bp")
                t = str(ln.get("text", "")).strip()
                if not t or not sb or len(sb) != 4:
                    continue
                if str(ln.get("style_id") or "") in ("heading", "h1", "h2", "h3") or str(
                    ln.get("layout_label") or ""
                ) in ("title", "doc_title", "paragraph_title"):
                    continue
                lx0, ly0, lx1, ly1 = (float(v) for v in sb)
                l_mid_y = 0.5 * (ly0 + ly1)
                if l_mid_y < ht_y0 or l_mid_y > ht_y1:
                    continue
                if any(
                    max(0.0, min(lx1, float(tb[2])) - max(lx0, float(tb[0])))
                    * max(0.0, min(ly1, float(tb[3])) - max(ly0, float(tb[1])))
                    >= 0.4 * max(1.0, (lx1 - lx0) * (ly1 - ly0))
                    for tb in title_boxes
                ):
                    continue
                if hi is not None and lx0 < float(hi["bbox_bp"][2]) - 2.0 and lx1 > float(hi["bbox_bp"][0]) + 2.0:
                    continue
                cand_lines.append((lx0, t))
            if cand_lines:
                cand_lines.sort(key=lambda item: item[0])
                hdr_text = " ".join(t for _, t in cand_lines).strip()
        if not hdr_text and ht is not None:
            hdr_text = _ocr_isolated_header_box(scan_g, pw, ph, ht["bbox_bp"], None)
        if hdr_text:
            raw_hdr_txt[is_odd][pnum] = hdr_text

    result = HeaderMasterAssets()

    # 1. Discover & vectorize recurring master logos independently on EVEN and ODD sides
    for is_odd, tag in ((False, "even"), (True, "odd")):
        obs = hi_obs[is_odd]
        n_side = len(side_pages[is_odd])
        if len(obs) < 2 or len(obs) / max(n_side, 1) < 0.55:
            continue

        med_bw = float(np.median([o["bbox_bp"][2] - o["bbox_bp"][0] for o in obs]))
        med_bh = float(np.median([o["bbox_bp"][3] - o["bbox_bp"][1] for o in obs]))
        consistent = [
            o
            for o in obs
            if 0.70 * med_bw <= (o["bbox_bp"][2] - o["bbox_bp"][0]) <= 1.35 * med_bw
            and 0.70 * med_bh <= (o["bbox_bp"][3] - o["bbox_bp"][1]) <= 1.35 * med_bh
        ]
        if len(consistent) < 2:
            continue

        mw = max(12, round(float(np.median([o["crop"].shape[1] for o in consistent]))))
        mh = max(10, round(float(np.median([o["crop"].shape[0] for o in consistent]))))
        resized = [cv2.resize(o["crop"], (mw, mh), interpolation=cv2.INTER_AREA) for o in consistent]
        proto_med = np.median(np.stack(resized, axis=0), axis=0).astype(np.uint8)
        inliers = [
            (o, img)
            for o, img in zip(consistent, resized)
            if _ncc(img, proto_med) >= 0.65
        ]
        if len(inliers) < 2:
            continue

        fused = np.median(np.stack([img for _, img in inliers], axis=0), axis=0).astype(np.uint8)
        asset_name = f"master_header_logo_{tag}.svg"
        svg_path = asset_dir / asset_name
        vw_px, vh_px = trace_gray_logo_to_svg(fused, svg_path)

        med_sx = float(np.median([o["sx"] for o, _ in inliers]))
        med_sy = float(np.median([o["sy"] for o, _ in inliers]))
        w_pt = round(max(8.0, vw_px / max(med_sx, 0.5)), 2)
        h_pt = round(max(6.0, vh_px / max(med_sy, 0.5)), 2)

        # Determine relative side (`left` vs `right`), gap, and vertical baseline alignment vs header text
        left_votes = 0
        right_votes = 0
        gaps: list[float] = []
        base_pcts: list[float] = []
        for o, _ in inliers:
            hb = o["ht_bbox_bp"]
            if hb is None:
                continue
            bx0, by0, bx1, by1 = o["bbox_bp"]
            tx0, _ty0, tx1, ty1 = hb
            if bx1 <= tx0 + 4.0:
                left_votes += 1
                gaps.append(max(1.5, min(8.0, tx0 - bx1)))
            elif bx0 >= tx1 - 4.0:
                right_votes += 1
                gaps.append(max(1.5, min(8.0, bx0 - tx1)))
            # How far below text baseline the logo bottom extends (as % of logo height)
            logo_h = max(1.0, by1 - by0)
            below_frac = (by1 - ty1) / logo_h
            base_pcts.append(float(np.clip(below_frac * 100.0 + 10.0, 0.0, 40.0)))

        logo_side: Literal["left", "right"] = "right" if right_votes > left_votes else "left"
        gap_pt = round(float(np.median(gaps)), 2) if gaps else 2.5
        baseline_pct = round(float(np.median(base_pcts)), 1) if base_pcts else 20.0

        logo_spec = HeaderLogoSpec(
            asset_rel=f"assets/{asset_name}",
            width_pt=w_pt,
            height_pt=h_pt,
            side=logo_side,
            gap_pt=gap_pt,
            baseline_pct=baseline_pct,
        )
        if is_odd:
            result.odd_logo = logo_spec
        else:
            result.even_logo = logo_spec
        result.logo_inlier_counts[tag] = len(inliers)

    # 2. Cross-page running-header text consensus per parity side
    for is_odd in (False, True):
        per_pg, dom = _consensus_cluster_headers(raw_hdr_txt[is_odd])
        result.per_page_clean_header.update(per_pg)
        if is_odd:
            result.odd_consensus_title = dom
        else:
            result.even_consensus_title = dom

    return result
