"""Shared page-level metrology, visual contact-sheet builders, and reference manifests for VLM layout."""

from __future__ import annotations

import json
import re
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..glyphs.font_catalog import InferredFontPalette, MultiScriptFontCatalog
from ..program import BookProgram
from ..spec.template import BookTemplate
from ..typst_engine.compiler import _emit_table_typst
from ..typst_engine.palette import BookTypstPalette, RichFrame, TableGridData

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_NUM_TAG = re.compile(r"(?:\(\d+[-–]\d+\)|\b\d+\.\d+\b|\(\d+\))")
_RE_FENCE = re.compile(r"^```(?:typst|typ)?\s*|\s*```$", flags=re.DOTALL | re.IGNORECASE)


def _append_trace(trace_file: Path, record: dict[str, Any]) -> None:
    record.setdefault("ts", round(time.time(), 3))
    with trace_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _strip_code_fence(raw: str) -> str:
    s = raw.strip()
    m = re.search(r"```(?:typst|typ)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return _RE_FENCE.sub("", s).strip()


def _extract_balanced_slot(src: str, slot_name: str) -> tuple[str | None, str]:
    """Extract `#<slot_name>[...]` with balanced brackets and return `(slot_content, remaining_src)`."""
    pat = re.compile(rf"#{re.escape(slot_name)}\s*\[")
    m = pat.search(src)
    if not m:
        return None, src
    start = m.start()
    idx = m.end()
    depth = 1
    in_str = False
    esc = False
    while idx < len(src) and depth > 0:
        ch = src[idx]
        if esc:
            esc = False
        elif ch == "\\" and in_str:
            esc = True
        elif ch == '"':
            in_str = not in_str
        elif not in_str:
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
        idx += 1
    if depth != 0:
        return None, src
    content = src[m.end() : idx - 1].strip()
    remaining = (src[:start] + src[idx:]).strip()
    return content, remaining


def _split_page_slots(body_src: str) -> tuple[str | None, str | None, str]:
    """Extract optional `#header-slot[...]` and `#footer-slot[...]` from a composed page body."""
    hdr, rem = _extract_balanced_slot(body_src, "header-slot")
    ftr, rem = _extract_balanced_slot(rem, "footer-slot")
    return hdr, ftr, rem


def _detect_printed_parity(prog_page: dict[str, Any], pdf_pnum: int, ph: float) -> bool:
    """Detect true printed odd/even parity from folio/header digits (accounts for frontmatter offset!)."""
    for ln in prog_page.get("lines", []) or []:
        sb = ln.get("source_bbox_bp")
        txt = str(ln.get("text", "")).strip()
        if not txt or not sb or len(sb) != 4:
            continue
        y0, y1 = float(sb[1]), float(sb[3])
        role = str(ln.get("style_id", ""))
        if role == "folio" or y0 > 0.89 * ph:
            m = re.search(r"(?<!\d)(\d{1,4})(?!\d)", txt)
            if m and len(txt) <= 18:
                return (int(m.group(1)) % 2) == 1
        elif role == "header" or y1 < 0.085 * ph:
            m_lead = re.match(r"^(\d{1,4})\s+\S", txt)
            m_trail = re.search(r"\S\s+(\d{1,4})$", txt)
            m = m_lead or m_trail
            if m:
                return (int(m.group(1)) % 2) == 1
    return (pdf_pnum % 2) == 1


def _measure_page_horizontal_margins(
    prog_page: dict[str, Any],
    program: BookProgram,
    template: BookTemplate,
    pw: float,
    pnum: int,
) -> tuple[float, float]:
    """Measure full-page `(margin_left_bp, margin_right_bp)` safely across 1-column and 2-column pages."""
    max_hm = max(56.0, 0.18 * pw)
    margins = program.spec.margins_odd_pt if (pnum % 2 == 1) else program.spec.margins_even_pt
    if margins is None:
        margins = program.spec.margins_odd_pt or program.spec.margins_even_pt
    m_l = float(margins[0]) if margins else float(template.margin_inner_bp)
    m_r = max(18.0, pw - float(margins[1])) if margins else float(template.margin_outer_bp)

    xs0: list[float] = []
    xs1: list[float] = []
    for ln in prog_page.get("lines", []) or []:
        sb = ln.get("source_bbox_bp")
        if sb and len(sb) == 4 and (float(sb[2]) - float(sb[0])) >= 20.0:
            xs0.append(float(sb[0]))
            xs1.append(float(sb[2]))
    for nt in prog_page.get("nontext_blocks", []) or []:
        bb = nt.get("bbox_bp")
        if bb and len(bb) == 4:
            xs0.append(float(bb[0]))
            xs1.append(float(bb[2]))

    if xs0 and xs1:
        obs_l = max(18.0, min(xs0) - 2.0)
        obs_r = max(18.0, pw - max(xs1) - 2.0)
        if m_l > max_hm and obs_l <= max_hm:
            m_l = obs_l
        if m_r > max_hm and obs_r <= max_hm:
            m_r = obs_r
        if obs_r < m_r - 12.0 and obs_r >= 18.0:
            m_r = obs_r
        if obs_l < m_l - 12.0 and obs_l >= 18.0:
            m_l = obs_l

    return round(min(max(18.0, m_l), max_hm), 2), round(min(max(18.0, m_r), max_hm), 2)


def _measure_page_vertical_bands(
    prog_page: dict[str, Any],
    template: BookTemplate,
    ph: float,
) -> tuple[float, float, float, float]:
    """Measure per-page `(margin_top_bp, margin_bottom_bp, header_ascent_bp, footer_descent_bp)`."""
    max_margin = max(64.0, 0.16 * ph)
    m_top = min(max(22.0, float(template.margin_top_bp)), max_margin)
    m_bot = min(max(22.0, float(template.margin_bottom_bp)), max_margin)
    hdr_ascent = 10.0
    ftr_descent = 10.0

    body_tops: list[float] = []
    body_bots: list[float] = []
    hdr_bots: list[float] = []
    ftr_tops: list[float] = []

    for ln in prog_page.get("lines", []) or []:
        sb = ln.get("source_bbox_bp")
        if not sb or len(sb) != 4:
            continue
        y0, y1 = float(sb[1]), float(sb[3])
        role = str(ln.get("style_id", "body"))
        if role == "header" or y1 < 0.085 * ph:
            hdr_bots.append(y1)
        elif role == "folio" or y0 > 0.90 * ph:
            ftr_tops.append(y0)
        else:
            body_tops.append(y0)
            body_bots.append(y1)

    for nt in prog_page.get("nontext_blocks", []) or []:
        bb = nt.get("bbox_bp")
        if bb and len(bb) == 4:
            body_tops.append(float(bb[1]))
            body_bots.append(float(bb[3]))

    if body_tops:
        obs_top = min(body_tops)
        if 22.0 <= obs_top <= max_margin:
            m_top = max(22.0, obs_top - 2.0)
    if body_bots:
        obs_bot = ph - max(body_bots)
        if 22.0 <= obs_bot <= max_margin:
            m_bot = max(22.0, min(m_bot, obs_bot - 2.0))
        elif obs_bot > max_margin:
            m_bot = min(m_bot, 52.0)

    if hdr_bots:
        m_top = max(m_top, max(hdr_bots) + 6.0)
        m_top = min(m_top, max_margin)
        gap = m_top - max(hdr_bots)
        hdr_ascent = max(4.0, min(gap, m_top - 12.0))
    if ftr_tops:
        ftr_space = ph - min(ftr_tops)
        m_bot = max(m_bot, min(max_margin, ftr_space + 12.0))
        gap = min(ftr_tops) - (ph - m_bot)
        ftr_descent = max(4.0, min(gap, m_bot - 12.0))

    return (
        round(min(max(22.0, m_top), max_margin), 2),
        round(min(max(22.0, m_bot), max_margin), 2),
        round(max(4.0, hdr_ascent), 2),
        round(max(4.0, ftr_descent), 2),
    )


def _build_contact_sheet(scan_grays: dict[int, np.ndarray], max_pages: int = 4) -> np.ndarray | None:
    if not scan_grays:
        return None
    pnums = sorted(scan_grays.keys())
    picks = (
        pnums
        if len(pnums) <= max_pages
        else [pnums[i] for i in np.linspace(0, len(pnums) - 1, max_pages, dtype=int)]
    )
    tiles: list[np.ndarray] = []
    th = 840
    for pn in picks:
        g = scan_grays[pn]
        tw = max(160, round(g.shape[1] * th / max(g.shape[0], 1)))
        bgr = cv2.cvtColor(cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        tag = f"PDF p.{pn} ({'ODD' if pn % 2 == 1 else 'EVEN'})"
        cv2.rectangle(bgr, (0, 0), (195, 26), (245, 245, 245), -1)
        cv2.putText(bgr, tag, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (20, 20, 190), 2, cv2.LINE_AA)
        tiles.append(bgr)
    mw = max(t.shape[1] for t in tiles)
    padded = [
        t
        if t.shape[1] == mw
        else np.hstack([t, np.full((th, mw - t.shape[1], 3), 255, dtype=np.uint8)])
        for t in tiles
    ]
    if len(padded) <= 2:
        return np.hstack(padded)
    while len(padded) < 4:
        padded.append(np.full((th, mw, 3), 255, dtype=np.uint8))
    sep_v = np.full((th, 8, 3), 210, dtype=np.uint8)
    r1 = np.hstack([padded[0], sep_v, padded[1]])
    r2 = np.hstack([padded[2], sep_v, padded[3]])
    return np.vstack([r1, np.full((8, r1.shape[1], 3), 210, dtype=np.uint8), r2])


def _build_header_footer_zoom_sheet(
    scan_grays: dict[int, np.ndarray], max_pages: int = 4
) -> np.ndarray | None:
    """Build a crisp high-res zoomed strip sheet of the TOP 13% and BOTTOM 13% of sample pages."""
    if not scan_grays:
        return None
    pnums = sorted(scan_grays.keys())
    odds = [p for p in pnums if p % 2 == 1][:2]
    evens = [p for p in pnums if p % 2 == 0][:2]
    picks = sorted(set(odds + evens))[:max_pages] or pnums[:max_pages]
    rows: list[np.ndarray] = []
    target_w = 1040
    for pn in picks:
        g = scan_grays[pn]
        sh, sw = g.shape[:2]
        band_h = max(40, round(0.13 * sh))
        top_crop = g[:band_h, :]
        bot_crop = g[sh - band_h :, :]
        sc = target_w / max(sw, 1)
        nh = max(36, round(band_h * sc))
        top_b = cv2.cvtColor(
            cv2.resize(top_crop, (target_w, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR
        )
        bot_b = cv2.cvtColor(
            cv2.resize(bot_crop, (target_w, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR
        )
        parity = "ODD" if pn % 2 == 1 else "EVEN"
        hdr1 = np.full((22, target_w, 3), 235, dtype=np.uint8)
        cv2.putText(
            hdr1,
            f"TOP 13% (HEADER) - PDF p.{pn} ({parity})",
            (10, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (20, 20, 180),
            1,
            cv2.LINE_AA,
        )
        hdr2 = np.full((22, target_w, 3), 235, dtype=np.uint8)
        cv2.putText(
            hdr2,
            f"BOTTOM 13% (FOOTER / FOLIO) - PDF p.{pn} ({parity})",
            (10, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 20, 20),
            1,
            cv2.LINE_AA,
        )
        rows.extend([hdr1, top_b, hdr2, bot_b, np.full((6, target_w, 3), 180, dtype=np.uint8)])
    return np.vstack(rows) if rows else None


def _build_page_reference_manifest(
    prog_page: dict[str, Any],
    palette: BookTypstPalette,
    asset_staging_dir: Path,
    body_h_bp: float,
) -> tuple[str, str, list[str]]:
    """Build concise, high-recall content + prebuilt vector figure & `#table` asset manifest."""
    asset_staging_dir.mkdir(parents=True, exist_ok=True)
    parts: list[str] = [
        f"=== PAGE PHYSICAL BUDGET: usable body height ~ {body_h_bp:.0f}pt (MUST fit on 1 page!) ==="
    ]
    ref_texts: list[str] = []
    ref_lines: list[str] = []

    nt_blocks = prog_page.get("nontext_blocks", []) or []
    if nt_blocks:
        parts.append("=== PREBUILT VECTOR ASSETS (REUSE VERBATIM — ZERO RASTER!) ===")
        for idx, nt in enumerate(nt_blocks):
            bx0, by0, bx1, by1 = (float(v) for v in nt["bbox_bp"])
            bw, bh = round(max(8.0, bx1 - bx0), 1), round(max(8.0, by1 - by0), 1)
            if nt.get("kind") == "table" and nt.get("table_rows"):
                cap = str(nt.get("caption", "")).strip()
                note = str(nt.get("note", "")).strip()
                t_fr = RichFrame(
                    frame_id=f"tbl-{idx}",
                    kind="table",
                    x_bp=bx0,
                    y_bp=by0,
                    width_bp=bw,
                    height_bp=bh,
                    size_pt=8.5,
                    table_data=TableGridData(
                        table_style=nt.get("table_style") or "full_grid",
                        rows=nt["table_rows"],
                        col_widths_frac=nt.get("col_widths_frac"),
                        row_heights_frac=nt.get("row_heights_frac"),
                        col_alignments=nt.get("col_alignments"),
                        caption=cap,
                        note=note,
                    ),
                )
                tbl_typ = _emit_table_typst(t_fr, palette)
                m_inner = re.search(r"(#set text.*\n\s*#table\(.*?\)\n)", tbl_typ, flags=re.DOTALL)
                clean_tbl = m_inner.group(1).strip() if m_inner else tbl_typ
                parts.append(
                    f"[TABLE #{idx + 1}] pos=({bx0:.0f}..{bx1:.0f}, y={by0:.0f}..{by1:.0f})pt, w={bw}pt, h={bh}pt"
                    + (f", caption={cap!r}" if cap else "")
                    + (f", note={note!r}" if note else "")
                    + f"\nPrebuilt exact Typst `#table` snippet (reuse directly!):\n```typst\n{clean_tbl}\n```"
                )
                if cap:
                    ref_texts.append(cap)
                    ref_lines.append(cap)
                if note:
                    ref_texts.append(note)
                    ref_lines.append(note)
                for row in nt["table_rows"]:
                    for cell in row:
                        ct = str(cell.get("text", "")).strip()
                        if ct:
                            ref_texts.append(ct)
            else:
                ap = str(nt.get("asset_path", "")).strip()
                staged_rel = ap
                if ap and Path(ap).is_file():
                    dst = asset_staging_dir / Path(ap).name
                    if dst.resolve() != Path(ap).resolve():
                        shutil.copy2(ap, dst)
                    staged_rel = f"assets/{Path(ap).name}"
                cap = str(nt.get("caption", "")).strip()
                parts.append(
                    f'[VECTOR FIGURE #{idx + 1}] pos=({bx0:.0f}..{bx1:.0f}, y={by0:.0f}..{by1:.0f})pt, '
                    f'size={bw}pt x {bh}pt -> `#image("{staged_rel}", width: {bw}pt, height: {bh}pt)`'
                    + (f", caption={cap!r}" if cap else "")
                )
                if cap:
                    ref_texts.append(cap)
                    ref_lines.append(cap)

    raw_lines = sorted(
        prog_page.get("lines", []) or [],
        key=lambda ln: (round(float(ln.get("baseline_y_bp", 0.0)), 1), float(ln.get("x_bp", 0.0))),
    )
    parts.append(
        "\n=== HIGH-RECALL OCR / PADDLE-VL REFERENCE TRANSCRIPT (verify against scan image & fix OCR typos!) ==="
    )
    for ln in raw_lines:
        txt = str(ln.get("text", "")).strip()
        if not txt:
            continue
        ref_texts.append(txt)
        ref_lines.append(txt)
        sb = ln.get("source_bbox_bp")
        x0 = float(sb[0]) if sb else float(ln.get("x_bp", 0.0))
        y0 = float(sb[1]) if sb else float(ln.get("baseline_y_bp", 0.0))
        x1 = float(sb[2]) if sb else (x0 + float(ln.get("width_bp", 0.0)))
        role = str(ln.get("style_id", "body"))
        tag = "[FORMULA]" if ln.get("is_formula") else f"[{role}]"
        parts.append(f"  (x={x0:.0f}..{x1:.0f}, y={y0:.0f}) {tag} {txt}")

    ref_cjk = "".join(_RE_CJK.findall("".join(ref_texts)))
    return "\n".join(parts), ref_cjk, ref_lines


def _cjk_bigrams(s: str) -> Counter[str]:
    chars = _RE_CJK.findall(s)
    if len(chars) < 2:
        return Counter(chars)
    return Counter(chars[i] + chars[i + 1] for i in range(len(chars) - 1))


def _merge_inferred_fonts_into_palette(
    base_palette: BookTypstPalette,
    inferred: InferredFontPalette,
    catalog: MultiScriptFontCatalog,
) -> BookTypstPalette:
    """Update BookTypstPalette with MLLM-arbitrated multi-script fonts and all required font directories."""
    used_fams = [
        inferred.body_cjk_family,
        inferred.heading_cjk_family,
        inferred.secondary_cjk_family,
        inferred.fangsong_family,
        inferred.latin_serif_family,
        inferred.latin_sans_family,
        inferred.latin_mono_family,
        inferred.math_family,
        base_palette.songti_family,
        base_palette.heiti_family,
        base_palette.kaiti_family,
        base_palette.fangsong_family,
    ]
    dirs = list(base_palette.font_dirs)
    seen = set(dirs)
    for d in catalog.dirs_for_families(used_fams) + catalog.font_dirs:
        if d not in seen:
            seen.add(d)
            dirs.append(d)

    songti = catalog.typst_name(
        inferred.body_cjk_family
        if catalog.has_family(inferred.body_cjk_family)
        else base_palette.songti_family
    )
    heiti = catalog.typst_name(
        inferred.heading_cjk_family
        if catalog.has_family(inferred.heading_cjk_family)
        else base_palette.heiti_family
    )
    kaiti = catalog.typst_name(
        inferred.secondary_cjk_family
        if catalog.has_family(inferred.secondary_cjk_family)
        else base_palette.kaiti_family
    )
    fangsong = catalog.typst_name(
        inferred.fangsong_family
        if catalog.has_family(inferred.fangsong_family)
        else base_palette.fangsong_family
    )

    return base_palette.model_copy(
        update={
            "songti_family": songti,
            "heiti_family": heiti,
            "kaiti_family": kaiti,
            "fangsong_family": fangsong,
            "latin_family": inferred.latin_serif_family,
            "latin_sans_family": inferred.latin_sans_family,
            "latin_mono_family": inferred.latin_mono_family,
            "math_family": inferred.math_family,
            "header_family": songti,
            "footnote_family": songti,
            "body_weight": inferred.body_cjk_weight,
            "heading_weight": inferred.heading_cjk_weight,
            "math_bold_vector_style": inferred.math_bold_vector_style,
            "font_dirs": dirs,
        }
    )
