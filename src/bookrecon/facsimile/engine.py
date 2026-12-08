"""BookRecon v10 Tier-B Physical 4-Layer Native PDF Per-Glyph Facsimile Engine (`engine.py`).

Targets Lightbox-Overlay 1:1 Pure-Vector Facsimile across ANY unseen book/publisher:
  - Stage 0: 71-family Multi-Script Font Catalog + MLLM Visual Font Arbitrator (`font_catalog.py`)
  - Stage 1: Universal Layer 0 (shaded fills) + Layer 1 (parametric rules/shadows/squares/figures)
             + Layer 2/3 (gap-split exact-baseline lines & formula inventory)
  - Stage 2: Batched 250-DPI MLLM Line & Formula Proofreader (fixes OCR/math typos, spaces,
             inline bold lead-ins, Kaiti/Heiti/Fangsong/Mono per-line font roles with zero reflow!)
  - Stage 3 (v10 Native PDF Default Backend):
             Direct OpenType `.ttf`/`.otf`/`.ttc` embedding + HarfBuzz shaping + TRUE per-character
             `(x_i, y_i)` 2D FreeType-stamp Viterbi DP subpixel alignment + PDF `2 Tr` optical
             stroke-weight calibration + 100% Native PDF tables/rules/figures/wavy underlines,
             relegating Typst strictly to ONE batched standalone Math Form XObject call per page!
             (Legacy `backend="typst"` retained for A/B benchmarking.)
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from ..config import VLMConfig
from ..glyphs.font_catalog import InferredFontPalette, infer_book_font_palette_mllm
from ..harness.open_composer import _merge_inferred_fonts_into_palette
from ..harness.verifiers import build_red_blue_diff
from ..native_pdf import emit_native_pdf
from ..program import BookProgram
from ..tex.feedback import evaluate_page_pair
from ..tex.mllm_composer import call_mllm_vision, vlm_is_configured
from ..tex.template import BookTemplate
from ..typst_engine.emitter import TypstCompileResult, compile_book_typst
from ..typst_engine.ir import BookTypstPalette, build_typst_palette
from .layers import extract_page_vector_layers
from .line_fitter import (
    FacsimileLine,
    build_facsimile_preamble,
    build_initial_facsimile_lines,
    emit_facsimile_page_typst,
    register_lines_subpixel,
)
from .native_renderer import (
    MathXObjectCompiler,
    _build_native_uwave_path,
    build_native_facsimile_page,
    build_native_font_bank,
    count_pdf_image_xobjects,
    emit_and_render_native_pdf,
)
from .residual_healer import (
    _compute_residual_masks,
    _evaluate_line_pixel_fit,
    deduplicate_overlapping_lines,
    detect_closed_boxes,
    detect_residual_wavy_underlines,
    heal_fragmented_math_clusters,
    heal_high_residual_lines,
    promote_math_lines_via_local_vl,
    verify_healed_lines_per_line,
)
from .stylesheet import (
    BookStyleSheet,
    bind_lines_to_stylesheet,
    build_book_stylesheet,
)

_VALID_ROLES = frozenset({"body", "heading", "secondary", "fangsong", "mono", "latin_sans"})

_PROOFREAD_RULES = """\
Typst 0.15 Inline Markup Rules (for each line's `typst` string):
- Math: `$...$` for inline math, `$ ... $` (spaces inside `$`) for display equations. NEVER use LaTeX `\\(...\\)` or `\\frac`.
  * Fractions: `frac(a, b)`; roots: `sqrt(x)`, `root(n, x)`; dots: `dots.c`, `dots`; circled plus: `plus.o`; differential d: `dif x`.
  * Multi-letter subscripts/Chinese in math MUST be quoted: `$I_"obs"$`, `$underbrace(999 dots.c 9, n "个" 9)$`.
  * Conjugates/bars: `bar(lambda)`; angle brackets: `chevron.l u, v chevron.r`; norms: `|| u ||`; cal: `cal(L)`, `cal(D)`.
  * Matrices: `mat(delim: "(", 2, 0, 0; 0, 1, -1; 0, 1, 1)`; piecewise: `cases(x^2 "," & x >= 0, -x "," & x < 0)`.
- Inline emphasis INSIDE a line (e.g. bold lead-in `例1`, `解`, `证明`, `【要点提示】`, `摘要`):
  * Use `#text(font: FONT_HEADING, weight: "bold")[证明]` (or `*...*`).
  * Wavy underline (ONLY if a wavy line is clearly drawn beneath words in the scan): `#uwave[分部积分公式]`.
  * Superscript (e.g. footnote numbers or author indices): `#super[1]` or `#super[①]`.
- Escape literal `#`, `*`, `_`, `<`, `>`, `@`, `[`, `]` in plain text outside math (e.g. `\\<`, `\\[ 12 \\]`, `13\\. `).
- NEVER emit `#set`, `#pagebreak`, `#read`, `#import`, or newlines inside a single line's `typst` value!
"""


class FacsimilePageTelemetry(BaseModel):
    page_number: int
    lines_count: int = 0
    rules_count: int = 0
    shaded_rects_count: int = 0
    solid_markers_count: int = 0
    figures_count: int = 0
    vector_figures_count: int = 0
    raster_figures_count: int = 0
    raster_figure_specs: list[dict[str, Any]] = Field(default_factory=list)
    tables_count: int = 0
    initial_row_corr: float = 0.0
    final_row_corr: float = 0.0
    final_col_corr: float = 0.0
    initial_ink_iou: float = 0.0
    final_ink_iou: float = 0.0
    mean_line_ncc: float = 0.0
    vfill_ratio: float = 1.0
    lines_proofread: int = 0
    lines_micro_repaired: int = 0


class FacsimileResult(BaseModel):
    backend: str = "native"
    book_typ_path: str = ""
    native_display_list_path: str = ""
    stylesheet_path: str = ""
    book_pdf_path: str
    font_palette_path: str
    trace_path: str
    report_path: str
    pages: int
    overflow_pages: int
    total_image_xobjects: int
    optical_body_stroke_pt: float = 0.0
    mean_row_corr: float
    mean_col_corr: float
    mean_ink_iou: float
    mean_line_ncc: float
    inferred_fonts: InferredFontPalette | None = None
    stylesheet: BookStyleSheet | None = None
    page_telemetry: list[FacsimilePageTelemetry] = Field(default_factory=list)
    compare_images: list[str] = Field(default_factory=list)
    diff_images: list[str] = Field(default_factory=list)


def _append_trace(trace_file: Path, record: dict[str, Any]) -> None:
    record.setdefault("ts", round(time.time(), 3))
    with trace_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _clean_line_typst(s: str) -> str:
    """Clean and guard a single MLLM-proofread line's Typst inline markup."""
    s = s.strip()
    if not s:
        return ""
    # Block dangerous or page-breaking directives
    if re.search(r"#\s*(?:read|include|import|set|pagebreak|sys|plugin)\b", s):
        return ""
    s = s.replace("\n", " ").strip()
    # Auto-convert accidental LaTeX math delimiters & collapse double `$$` -> `$`
    s = re.sub(r"\\\((.+?)\\\)", r"$\1$", s)
    s = re.sub(r"\\\[(.+?)\\\]", r"$ \1 $", s)
    s = re.sub(r"\${2,}", "$", s)
    # Fix accidental nested font arrays
    s = re.sub(
        r"font\s*:\s*\(\s*(FONT_(?:BODY|HEADING|SECONDARY|FANGSONG|MONO|LATIN_SANS))\s*,[^)]*\)",
        r"font: \1",
        s,
    )
    # Require even number of unescaped `$` signs
    unesc_dollars = len(re.findall(r"(?<!\\)\$", s))
    if unesc_dollars % 2 != 0:
        return ""
    return s


def _build_line_proof_sheet(
    scan_gray: np.ndarray,
    pw_bp: float,
    ph_bp: float,
    batch: list[FacsimileLine],
    ren_gray: np.ndarray | None = None,
) -> np.ndarray:
    """Build a crystal-clear 250-300 DPI numbered strip sheet for a batch of lines (scan only OR scan|render|diff)."""
    sh, sw = scan_gray.shape[:2]
    sx = sw / max(pw_bp, 1.0)
    sy = sh / max(ph_bp, 1.0)

    ren_rs: np.ndarray | None = None
    if ren_gray is not None:
        ren_rs = cv2.resize(ren_gray, (sw, sh), interpolation=cv2.INTER_AREA)

    col_w = 880 if ren_rs is None else 440
    label_w = 56
    rows: list[np.ndarray] = []

    hdr_w = label_w + (col_w if ren_rs is None else (3 * col_w + 12))
    hdr = np.full((26, hdr_w, 3), 234, dtype=np.uint8)
    title = (
        "HIGH-RES SCAN LINE CROPS (TRANSCRIBE EXACTLY + IDENTIFY FONT ROLE & BOLD!)"
        if ren_rs is None
        else "300-DPI MICRO-DIFF: LEFT=SCAN | MIDDLE=RENDER | RIGHT=DIFF (RED=MISSING, BLUE=EXTRA)"
    )
    cv2.putText(hdr, title, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (25, 25, 175), 1, cv2.LINE_AA)
    rows.append(hdr)

    for ln in batch:
        pad = 3.0
        x0 = max(0, round((ln.x0_bp - pad) * sx))
        y0 = max(0, round((ln.y0_bp - pad) * sy))
        x1 = min(sw, round((ln.x1_bp + pad) * sx))
        y1 = min(sh, round((ln.y1_bp + pad) * sy))
        if x1 - x0 < 8 or y1 - y0 < 6:
            continue
        sc_crop = scan_gray[y0:y1, x0:x1]
        ch, cw = sc_crop.shape[:2]
        max_h = 84.0 if ln.kind == "display_math" else 56.0
        sc = min(2.0, col_w / max(cw, 1), max_h / max(ch, 1))
        nw, nh = max(24, round(cw * sc)), max(22, round(ch * sc))
        row_h = max(nh + 8, 30)

        sc_b = cv2.cvtColor(cv2.resize(sc_crop, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        row = np.full((row_h, hdr_w, 3), 255, dtype=np.uint8)
        cv2.putText(row, ln.line_id, (6, min(row_h - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 20, 20), 1, cv2.LINE_AA)
        row[4 : 4 + nh, label_w : label_w + nw] = sc_b

        if ren_rs is not None:
            rn_crop = ren_rs[y0:y1, x0:x1]
            df_crop = build_red_blue_diff(sc_crop, rn_crop)
            rn_b = cv2.cvtColor(cv2.resize(rn_crop, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
            df_b = cv2.resize(df_crop, (nw, nh), interpolation=cv2.INTER_AREA)
            c2 = label_w + col_w + 6
            c3 = label_w + 2 * col_w + 12
            row[4 : 4 + nh, c2 : c2 + nw] = rn_b
            row[4 : 4 + nh, c3 : c3 + nw] = df_b
            cv2.line(row, (label_w + col_w + 2, 0), (label_w + col_w + 2, row_h), (200, 200, 200), 1)
            cv2.line(row, (c3 - 4, 0), (c3 - 4, row_h), (200, 200, 200), 1)

        cv2.line(row, (0, row_h - 1), (hdr_w, row_h - 1), (225, 225, 225), 1)
        rows.append(row)

    return np.vstack(rows)


def _proofread_lines_batch_mllm(
    scan_gray: np.ndarray,
    pw_bp: float,
    ph_bp: float,
    lines: list[FacsimileLine],
    inferred_fonts: InferredFontPalette,
    vlm_config: VLMConfig,
    *,
    ren_gray: np.ndarray | None = None,
    batch_size: int = 16,
) -> int:
    """Batch-proofread numbered 250-300 DPI line crops via MLLM (fault-isolated per line!)."""
    if not lines or not vlm_is_configured(vlm_config):
        return 0

    bold_vec_hint = (
        "Use solid bold upright math letters (`bold(upright(R))`, `bold(upright(F))`, `bold(upright(C))`) — NOT `RR`/`CC`."
        if inferred_fonts.math_bold_vector_style == "bold_upright"
        else "Use double-struck blackboard math letters (`RR`, `CC`, `NN`) where visible in the scan."
    )
    updated_count = 0

    for start in range(0, len(lines), batch_size):
        batch = lines[start : start + batch_size]
        sheet = _build_line_proof_sheet(scan_gray, pw_bp, ph_bp, batch, ren_gray=ren_gray)

        draft_list = "\n".join(
            f"  {ln.line_id} (kind={ln.kind}, role={ln.font_role}, bold={ln.bold}, size={ln.size_pt:.1f}pt): {ln.typst_markup or ln.raw_text}"
            for ln in batch
        )
        mode_intro = (
            "You are a 1:1 Book Typesetting Proofreader inspecting HIGH-RES SCAN LINE CROPS.\n"
            "For EVERY line ID below, compare the scan image pixel-by-pixel against the OCR/VL draft and return the EXACT Typst 0.15 inline markup, font_role, and bold flag!\n"
            if ren_gray is None
            else "You are a 300-DPI Visual Diff Micro-Repair Proofreader inspecting [LEFT=SCAN | MIDDLE=RENDER | RIGHT=RED/BLUE DIFF].\n"
            "RED ink = missing/thinner/wrong glyph in render; BLUE ink = extra/wrong glyph in render. "
            "Fix the exact text, math diacritics (e.g. `bar(lambda)`, subscripts, superscripts), inline bold lead-ins, font_role (`body` vs `heading`/Heiti vs `secondary`/Kaiti vs `fangsong` vs `mono`), or `bold` flag!\n"
        )
        prompt = (
            mode_intro
            + f"\nBook's locked font roles: `body`={inferred_fonts.body_cjk_family}, `heading`={inferred_fonts.heading_cjk_family}, "
            f"`secondary`={inferred_fonts.secondary_cjk_family} (Kaiti/quote/callout/analysis), `fangsong`={inferred_fonts.fangsong_family}, "
            f"`mono`={inferred_fonts.latin_mono_family} (code/algorithm), `latin_sans`={inferred_fonts.latin_sans_family}. {bold_vec_hint}\n\n"
            f"{_PROOFREAD_RULES}\n\n"
            f"Current Line Drafts:\n{draft_list}\n\n"
            "CRITICAL: Keep EVERY line's exact start & end words from its scan crop (do NOT move words between lines!). "
            "Fix missing spaces in English/numbers (e.g. `Chapter 4 · Convex Optimization`, `1.39 子空间`), fix OCR typos, wrap ALL math variables/formulas in `$...$`, "
            "and accurately mark bold/Heiti theorem lines (`font_role: \"heading\", bold: true`) vs Kaiti callout/analysis/quote lines (`font_role: \"secondary\", bold: false`).\n\n"
            "Return ONLY a JSON object mapping each line_id to its verified entry:\n"
            "{\n"
            '  "L01": {"typst": "...", "font_role": "body|heading|secondary|fangsong|mono|latin_sans", "bold": false, "kind": "text|display_math"}\n'
            "}"
        )

        raw = call_mllm_vision(prompt, [sheet], vlm_config, max_tokens=3600, temperature=0.0)
        if not raw:
            continue
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not m:
            continue
        raw_json = m.group(0)
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError:
            # Recover valid JSON when Typst backslashes like `\.`, `\<`, `\[` weren't double-escaped!
            fixed_json = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", raw_json)
            try:
                data = json.loads(fixed_json)
            except json.JSONDecodeError:
                continue

        by_id = {ln.line_id: ln for ln in batch}
        for lid, entry in data.items():
            if lid not in by_id or not isinstance(entry, dict):
                continue
            ln = by_id[lid]
            kd = str(entry.get("kind", "")).strip().lower()
            if kd in ("text", "display_math"):
                ln.kind = kd  # type: ignore[assignment]
            new_typ = _clean_line_typst(str(entry.get("typst", "")))
            if new_typ:
                if ln.kind == "display_math":
                    inner = re.sub(r"^\$+|\$+$", "", new_typ).strip()
                    new_typ = f"$ {inner} $" if inner else new_typ
                ln.typst_markup = new_typ
            fr = str(entry.get("font_role", "")).strip().lower()
            if fr in _VALID_ROLES:
                ln.font_role = fr  # type: ignore[assignment]
            if "bold" in entry:
                ln.bold = bool(entry["bold"])
            updated_count += 1

    return updated_count


def _safe_compile_facsimile_page(
    preamble: str,
    prog_page: dict[str, Any],
    layers: Any,
    lines: list[FacsimileLine],
    backup_markups: dict[str, str],
    palette: BookTypstPalette,
    work_dir: Path,
    ppi: float,
) -> tuple[TypstCompileResult, str]:
    """Compile one Tier-B facsimile page with fault-isolated per-line fallback (NEVER fails a page!)."""
    page_typ = emit_facsimile_page_typst(prog_page, layers, lines, palette)
    try:
        res = compile_book_typst(preamble + "\n" + page_typ, palette, work_dir, ppi=ppi)
        return res, page_typ
    except Exception:  # noqa: BLE001
        from .line_fitter import _escape_typst_plain

        # Fault-isolate: test each line individually and revert ONLY offending line(s) to safe backup / plain text!
        for ln in lines:
            probe_typ = emit_facsimile_page_typst(prog_page, layers, [ln], palette)
            try:
                compile_book_typst(preamble + "\n" + probe_typ, palette, work_dir / "_probe", ppi=72.0)
            except Exception:  # noqa: BLE001
                bak = backup_markups.get(ln.line_id, "")
                if bak and bak != ln.typst_markup:
                    ln.typst_markup = bak
                    probe2 = emit_facsimile_page_typst(prog_page, layers, [ln], palette)
                    try:
                        compile_book_typst(preamble + "\n" + probe2, palette, work_dir / "_probe", ppi=72.0)
                        continue
                    except Exception:  # noqa: BLE001, S110
                        pass
                ln.kind = "text"
                ln.typst_markup = _escape_typst_plain(ln.raw_text)
        page_typ = emit_facsimile_page_typst(prog_page, layers, lines, palette)
        res = compile_book_typst(preamble + "\n" + page_typ, palette, work_dir, ppi=ppi)
        return res, page_typ


def _set_body_glyph_stroke(page_dict: dict[str, Any], body_font_ids: set[str], stroke_pt: float) -> dict[str, Any]:
    """Return a shallow-copied display-list page with updated `stroke_width` on non-bold body glyph buckets."""
    new_items: list[dict[str, Any]] = []
    for it in page_dict.get("items", []):
        if it.get("type") == "glyphs" and it.get("font_id") in body_font_ids and float(it.get("stroke_width", 0.0)) < 0.17:
            c = dict(it)
            c["stroke_width"] = round(stroke_pt, 3)
            new_items.append(c)
        else:
            new_items.append(it)
    return {**page_dict, "items": new_items}


def _save_compare_and_diff(
    out: Path,
    pnum: int,
    scan_g: np.ndarray,
    ren_gray: np.ndarray,
    ren_png_path: str,
) -> tuple[str, str]:
    """Save `[Scan | Render]` RGB-preserving comparison PNG and 3-panel Red/Blue Diff PNG."""
    ren_bgr = cv2.imread(ren_png_path, cv2.IMREAD_COLOR)
    if ren_bgr is None:
        ren_bgr = cv2.cvtColor(ren_gray, cv2.COLOR_GRAY2BGR)
    sc_bgr = cv2.cvtColor(scan_g, cv2.COLOR_GRAY2BGR)
    h_t = ren_bgr.shape[0]
    w_s = round(sc_bgr.shape[1] * h_t / max(sc_bgr.shape[0], 1))
    sc_rs = cv2.resize(sc_bgr, (w_s, h_t), interpolation=cv2.INTER_AREA)
    comp_p = out / f"compare-p{pnum:04d}.png"
    cv2.imwrite(str(comp_p), np.hstack([sc_rs, np.full((h_t, 12, 3), 225, dtype=np.uint8), ren_bgr]))

    diff_bgr = build_red_blue_diff(scan_g, ren_gray)
    diff_rs = cv2.resize(diff_bgr, (ren_bgr.shape[1], h_t), interpolation=cv2.INTER_AREA)
    diff_p = out / f"diff-p{pnum:04d}.png"
    cv2.imwrite(
        str(diff_p),
        np.hstack([sc_rs, np.full((h_t, 8, 3), 210, dtype=np.uint8), ren_bgr, np.full((h_t, 8, 3), 210, dtype=np.uint8), diff_rs]),
    )
    return str(comp_p), str(diff_p)


def run_facsimile_reconstruction(
    program: BookProgram,
    template: BookTemplate,
    scan_grays: dict[int, np.ndarray],
    output_dir: str | Path,
    *,
    vlm_config: VLMConfig | None = None,
    ppi: float = 144.0,
    backend: Literal["native", "typst"] = "native",
) -> FacsimileResult:
    """Execute the BookRecon v10 Tier-B Physical 4-Layer Facsimile Engine end-to-end.

    Default `backend="native"` uses direct Native PDF OpenType glyph emission + HarfBuzz shaping
    + per-character 2D FreeType-stamp Viterbi DP subpixel alignment + PDF `2 Tr` optical weight
    calibration, relegating Typst strictly to ONE batched standalone Math Form XObject call per page.
    """
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    asset_dir = out / "assets"
    asset_dir.mkdir(exist_ok=True)
    trace_file = out / "trace.jsonl"
    if trace_file.exists():
        trace_file.unlink()

    # Stage 0: Expanded 71-Family Multi-Script Font Catalog + MLLM Visual Font Arbitrator
    base_palette = build_typst_palette(template)
    s4_hint: dict[str, Any] = {
        "family": base_palette.songti_family,
        "tracking_em": float(program.spec.styles["body"].tracking_em) if "body" in program.spec.styles else 0.0,
    }
    inferred_fonts, catalog = infer_book_font_palette_mllm(
        program,
        scan_grays,
        out,
        vlm_config=vlm_config,
        s4_hint=s4_hint,
    )
    palette = _merge_inferred_fonts_into_palette(base_palette, inferred_fonts, catalog)
    font_palette_path = out / "font_palette.json"
    font_palette_path.write_text(inferred_fonts.model_dump_json(indent=2), encoding="utf-8")
    _append_trace(
        trace_file,
        {
            "stage": "font_palette_inferred",
            "backend": backend,
            "source": inferred_fonts.source,
            "body": inferred_fonts.body_cjk_family,
            "heading": inferred_fonts.heading_cjk_family,
            "secondary": inferred_fonts.secondary_cjk_family,
            "math": inferred_fonts.math_family,
            "bold_vec": inferred_fonts.math_bold_vector_style,
        },
    )

    # Stage 0B (v12 L4): Build Book-Level Discrete Style Sheet (locked discrete SizeCodes + period style + fonts!)
    stylesheet = build_book_stylesheet(program, template, inferred_fonts, scan_grays)
    stylesheet_path = out / "book.stylesheet.json"
    stylesheet_path.write_text(stylesheet.model_dump_json(indent=2), encoding="utf-8")
    _append_trace(
        trace_file,
        {
            "stage": "l4_stylesheet_locked",
            "body_size_pt": stylesheet.body_size_pt,
            "period_style": stylesheet.period_style,
            "period_char": stylesheet.period_char,
            "period_votes": stylesheet.period_votes,
            "latin_serif": stylesheet.latin_serif_family,
            "math_family": stylesheet.math_family,
            "styles": {k: {"size_pt": v.size_pt, "role": v.font_role, "bold": v.bold} for k, v in stylesheet.styles.items()},
        },
    )

    page_tels: list[FacsimilePageTelemetry] = []
    compare_images: list[str] = []
    diff_images: list[str] = []

    if backend == "native":
        bank = build_native_font_bank(
            inferred_fonts,
            catalog,
            template_body_path=template.body_font_path,
            template_body_face_index=template.body_font_face_index,
            template_latin_path=template.latin_font_path,
        )
        math_compiler = MathXObjectCompiler(
            catalog.typst_name(inferred_fonts.math_family),
            palette.font_dirs,
            out / "_math_xobjs",
        )
        native_pages: list[dict[str, Any]] = []
        calibrated_strokes: list[float] = []

        for prog_page in program.content.get("pages", []):
            pnum = int(prog_page["page_number"])
            scan_g = scan_grays.get(pnum)
            if scan_g is None:
                continue
            pw = float(prog_page.get("width_bp", template.trim_width_bp))
            ph = float(prog_page.get("height_bp", template.trim_height_bp))

            # Stage 1: Extract Layer 0/1 vector primitives & Layer 2/3 text lines
            layers = extract_page_vector_layers(prog_page, scan_g, asset_dir)
            lines = build_initial_facsimile_lines(
                prog_page,
                scan_g,
                layers,
                body_size_pt=stylesheet.body_size_pt,
                bold_vector_style=inferred_fonts.math_bold_vector_style,
                body_cjk_family=inferred_fonts.body_cjk_family,
            )
            closed_boxes = detect_closed_boxes(layers, pw, ph)
            deduplicate_overlapping_lines(lines)
            bind_lines_to_stylesheet(lines, stylesheet, layers, pw, ph, closed_boxes=closed_boxes)

            # Stage 1B (v12): Upstream single-row masked Local-VL math decoding on un-formatted math prose lines!
            promote_math_lines_via_local_vl(
                scan_g,
                layers,
                lines,
                pw,
                ph,
                bold_vector_style=inferred_fonts.math_bold_vector_style,
                period_char=stylesheet.period_char,
                vl_cache_dir=out / "_vl_heal_cache",
            )
            bind_lines_to_stylesheet(lines, stylesheet, layers, pw, ph, closed_boxes=closed_boxes)

            p_work = out / f"_work_p{pnum:04d}"
            p_work.mkdir(exist_ok=True)

            # Stage 2: Optional Batched 250-DPI MLLM Line & Formula Proofreader
            n_proofread = 0
            if vlm_config is not None and vlm_is_configured(vlm_config):
                n_proofread = _proofread_lines_batch_mllm(
                    scan_g,
                    pw,
                    ph,
                    lines,
                    inferred_fonts,
                    vlm_config,
                    ren_gray=None,
                    batch_size=12,
                )

            # Stage 3A: Direct Native PDF Per-Glyph 2D Viterbi DP Subpixel Alignment + Render
            page_dict, mean_ncc = build_native_facsimile_page(
                prog_page,
                layers,
                lines,
                scan_g,
                bank,
                math_compiler,
                asset_dir,
                optical_body_stroke_pt=0.0,
            )
            _, ren_pngs, _ = emit_and_render_native_pdf(
                [page_dict], bank, p_work / "page.pdf", p_work / "render", ppi=ppi
            )
            ren1_path = ren_pngs[0]
            ren1 = cv2.imread(ren1_path, cv2.IMREAD_GRAYSCALE)
            assert ren1 is not None
            ps1, _ = evaluate_page_pair(scan_g, ren1, pnum)
            init_row = round(ps1.row_profile_corr, 4)
            init_iou = round(ps1.ink_iou, 4)

            best_page = page_dict
            best_ren_path = ren1_path
            best_ren = ren1
            best_ps = ps1
            best_stroke = 0.0
            # Keep Regular body text pure 0-Tr filled outlines (no PDFium 1px stroke snapping);
            # `2 Tr` micro-stroke is reserved strictly for genuine faux-bold on single-weight fonts!
            calibrated_strokes.append(best_stroke)

            # Stage 3A-Residual (v11): Fragmented 2D Math Cluster Merger + Residual-Driven Local-VL Healer + Wavy Hunter!
            n_repaired = 0
            # Step 1: Merge RapidOCR-shattered 2D math fragment clusters (fractions/radicals/cases) into 1 Form XObject!
            cluster_heals = heal_fragmented_math_clusters(
                scan_g,
                best_ren,
                layers,
                lines,
                pw,
                ph,
                bold_vector_style=inferred_fonts.math_bold_vector_style,
                vl_cache_dir=out / "_vl_heal_cache",
                vlm_config=vlm_config,
            )
            if cluster_heals:
                cl_pg, cl_ncc = build_native_facsimile_page(
                    prog_page,
                    layers,
                    lines,
                    scan_g,
                    bank,
                    math_compiler,
                    asset_dir,
                    optical_body_stroke_pt=best_stroke,
                )
                _, cl_pngs, _ = emit_and_render_native_pdf(
                    [cl_pg], bank, p_work / "page_cl.pdf", p_work / "render_cl", ppi=ppi
                )
                cl_ren = cv2.imread(cl_pngs[0], cv2.IMREAD_GRAYSCALE)
                if cl_ren is not None:
                    s_rf_c, r_i_c, red_c, blu_c = _compute_residual_masks(scan_g, cl_ren, layers, pw, ph)
                    kept_cl = 0
                    reverted_any = False
                    for orig_frags, merged_ln, old_diou in cluster_heals:
                        new_diou, _rf, _bf = _evaluate_line_pixel_fit(merged_ln, s_rf_c, r_i_c, red_c, blu_c, pw, ph)
                        had_broken_frag = any(
                            r"\$" in f.typst_markup
                            or r"\\" in f.typst_markup
                            or f.size_pt > 1.5 * template.body_size_pt
                            for f in orig_frags
                        )
                        if new_diou >= old_diou - 0.02 or (had_broken_frag and new_diou >= 0.15):
                            kept_cl += 1
                        else:
                            # Revert ONLY this cluster back to original fragments
                            lines[:] = [x for x in lines if x is not merged_ln] + orig_frags
                            reverted_any = True
                    if kept_cl > 0:
                        if reverted_any:
                            lines.sort(key=lambda it: (round(it.y0_bp, 1), round(it.x0_bp, 1)))
                            cl_pg, cl_ncc = build_native_facsimile_page(
                                prog_page,
                                layers,
                                lines,
                                scan_g,
                                bank,
                                math_compiler,
                                asset_dir,
                                optical_body_stroke_pt=best_stroke,
                            )
                            _, cl_pngs, _ = emit_and_render_native_pdf(
                                [cl_pg], bank, p_work / "page_cl2.pdf", p_work / "render_cl2", ppi=ppi
                            )
                            cl_ren = cv2.imread(cl_pngs[0], cv2.IMREAD_GRAYSCALE)
                        if cl_ren is not None:
                            cl_ps, _ = evaluate_page_pair(scan_g, cl_ren, pnum)
                            best_page, best_ren_path, best_ren, best_ps, mean_ncc = (
                                cl_pg,
                                cl_pngs[0],
                                cl_ren,
                                cl_ps,
                                cl_ncc,
                            )
                            n_repaired += kept_cl

            # Step 2: Per-Line High-Residual Self-Healer (LocalVL on isolated column/box crops!)
            healed_pairs = heal_high_residual_lines(
                scan_g,
                best_ren,
                layers,
                lines,
                pw,
                ph,
                bold_vector_style=inferred_fonts.math_bold_vector_style,
                vl_cache_dir=out / "_vl_heal_cache",
                vlm_config=vlm_config,
                max_heal_lines=12,
            )
            if healed_pairs:
                bind_lines_to_stylesheet(lines, stylesheet, layers, pw, ph, closed_boxes=closed_boxes)
                heal_pg, heal_ncc = build_native_facsimile_page(
                    prog_page,
                    layers,
                    lines,
                    scan_g,
                    bank,
                    math_compiler,
                    asset_dir,
                    optical_body_stroke_pt=best_stroke,
                )
                _, heal_pngs, _ = emit_and_render_native_pdf(
                    [heal_pg], bank, p_work / "page_heal.pdf", p_work / "render_heal", ppi=ppi
                )
                heal_ren = cv2.imread(heal_pngs[0], cv2.IMREAD_GRAYSCALE)
                if heal_ren is not None:
                    n_kept, n_rev = verify_healed_lines_per_line(healed_pairs, scan_g, heal_ren, layers, pw, ph)
                    if n_kept > 0 and n_rev > 0:
                        # Re-emit cleanly with ONLY the monotonically-improved healed lines!
                        heal_pg, heal_ncc = build_native_facsimile_page(
                            prog_page,
                            layers,
                            lines,
                            scan_g,
                            bank,
                            math_compiler,
                            asset_dir,
                            optical_body_stroke_pt=best_stroke,
                        )
                        _, heal_pngs, _ = emit_and_render_native_pdf(
                            [heal_pg], bank, p_work / "page_heal2.pdf", p_work / "render_heal2", ppi=ppi
                        )
                        heal_ren = cv2.imread(heal_pngs[0], cv2.IMREAD_GRAYSCALE)
                    if n_kept > 0 and heal_ren is not None:
                        heal_ps, _ = evaluate_page_pair(scan_g, heal_ren, pnum)
                        best_page, best_ren_path, best_ren, best_ps, mean_ncc = (
                            heal_pg,
                            heal_pngs[0],
                            heal_ren,
                            heal_ps,
                            heal_ncc,
                        )
                        n_repaired += n_kept

            # Hunter A: Residual Wavy Underline Detector (recovers missing `~~~~` directly from Red residual!)
            extra_uwaves = detect_residual_wavy_underlines(scan_g, best_ren, layers, lines, pw, ph)
            if extra_uwaves:
                uw_items = list(best_page.get("items", []))
                for wx0, wx1, wy in extra_uwaves:
                    uw_items.append(_build_native_uwave_path(wx0, wx1, wy))
                best_page = {**best_page, "items": uw_items}
                _, uw_pngs, _ = emit_and_render_native_pdf(
                    [best_page], bank, p_work / "page_uw.pdf", p_work / "render_uw", ppi=ppi
                )
                uw_ren = cv2.imread(uw_pngs[0], cv2.IMREAD_GRAYSCALE)
                if uw_ren is not None:
                    best_ren_path = uw_pngs[0]
                    best_ren = uw_ren
                    best_ps, _ = evaluate_page_pair(scan_g, best_ren, pnum)

            # Stage 3B: Optional Cloud 300-DPI Targeted Red/Blue Diff Micro-Repair on remaining weakest lines
            if vlm_config is not None and vlm_is_configured(vlm_config):
                weak_lines = sorted(
                    [ln for ln in lines if ln.local_ncc < 0.56],
                    key=lambda ln: ln.local_ncc,
                )[:8]
                if weak_lines:
                    snap_lines = [ln.model_copy(deep=True) for ln in lines]
                    n_repaired = _proofread_lines_batch_mllm(
                        scan_g,
                        pw,
                        ph,
                        weak_lines,
                        inferred_fonts,
                        vlm_config,
                        ren_gray=best_ren,
                        batch_size=8,
                    )
                    if n_repaired > 0:
                        rep_pg, rep_ncc = build_native_facsimile_page(
                            prog_page,
                            layers,
                            lines,
                            scan_g,
                            bank,
                            math_compiler,
                            asset_dir,
                            optical_body_stroke_pt=best_stroke,
                        )
                        _, rep_pngs, _ = emit_and_render_native_pdf(
                            [rep_pg], bank, p_work / "page_rep.pdf", p_work / "render_rep", ppi=ppi
                        )
                        rep_ren = cv2.imread(rep_pngs[0], cv2.IMREAD_GRAYSCALE)
                        if rep_ren is not None:
                            rep_ps, _ = evaluate_page_pair(scan_g, rep_ren, pnum)
                            if (0.5 * rep_ps.row_profile_corr + 0.5 * rep_ps.ink_iou) >= (
                                0.5 * best_ps.row_profile_corr + 0.5 * best_ps.ink_iou - 0.012
                            ):
                                best_page, best_ren_path, best_ren, best_ps, mean_ncc = (
                                    rep_pg,
                                    rep_pngs[0],
                                    rep_ren,
                                    rep_ps,
                                    rep_ncc,
                                )
                            else:
                                lines = snap_lines
                                n_repaired = 0

            native_pages.append(best_page)
            comp_p, diff_p = _save_compare_and_diff(out, pnum, scan_g, best_ren, best_ren_path)
            compare_images.append(comp_p)
            diff_images.append(diff_p)

            raster_figs = [fg for fg in layers.figures if fg.is_raster]
            vector_figs = [fg for fg in layers.figures if not fg.is_raster]
            tel = FacsimilePageTelemetry(
                page_number=pnum,
                lines_count=len(lines),
                rules_count=len(layers.rules),
                shaded_rects_count=len(layers.shaded_rects),
                solid_markers_count=len(layers.solid_markers),
                figures_count=len(layers.figures),
                vector_figures_count=len(vector_figs),
                raster_figures_count=len(raster_figs),
                raster_figure_specs=[
                    {
                        "asset": fg.asset_rel_path,
                        "color_mode": fg.color_mode,
                        "frame_style": fg.frame_style,
                        "border_stroke_bp": fg.border_stroke_bp,
                        "effective_dpi": fg.effective_dpi,
                        "size_bp": [fg.width_bp, fg.height_bp],
                    }
                    for fg in raster_figs
                ],
                tables_count=len(layers.genuine_table_indices),
                initial_row_corr=init_row,
                final_row_corr=round(best_ps.row_profile_corr, 4),
                final_col_corr=round(best_ps.col_profile_corr, 4),
                initial_ink_iou=init_iou,
                final_ink_iou=round(best_ps.ink_iou, 4),
                mean_line_ncc=mean_ncc,
                vfill_ratio=round(best_ps.vertical_fill_ratio, 3),
                lines_proofread=n_proofread,
                lines_micro_repaired=n_repaired,
            )
            page_tels.append(tel)
            _append_trace(
                trace_file,
                {"stage": "facsimile_page_done", "backend": "native", "optical_stroke_pt": best_stroke, **tel.model_dump()},
            )

        # Emit unified multi-page Native PDF `book.pdf` + L4 `book.native.json` (with locked stylesheet!)
        book_pdf_path = emit_native_pdf(native_pages, bank.font_specs, out / "book.pdf")
        native_json_path = out / "book.native.json"
        native_json_path.write_text(
            json.dumps(
                {
                    "backend": "native_l4_v12",
                    "stylesheet": stylesheet.model_dump(),
                    "fonts": [fs.model_dump() for fs in bank.font_specs.values()],
                    "pages": native_pages,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        n_imgs = count_pdf_image_xobjects(book_pdf_path)
        res = FacsimileResult(
            backend="native",
            book_typ_path="",
            native_display_list_path=str(native_json_path),
            stylesheet_path=str(stylesheet_path),
            book_pdf_path=book_pdf_path,
            font_palette_path=str(font_palette_path),
            trace_path=str(trace_file),
            report_path=str(out / "facsimile_report.json"),
            pages=len(native_pages),
            overflow_pages=0,
            total_image_xobjects=n_imgs,
            optical_body_stroke_pt=round(float(np.mean(calibrated_strokes)), 3) if calibrated_strokes else 0.0,
            mean_row_corr=round(float(np.mean([t.final_row_corr for t in page_tels])), 4) if page_tels else 0.0,
            mean_col_corr=round(float(np.mean([t.final_col_corr for t in page_tels])), 4) if page_tels else 0.0,
            mean_ink_iou=round(float(np.mean([t.final_ink_iou for t in page_tels])), 4) if page_tels else 0.0,
            mean_line_ncc=round(float(np.mean([t.mean_line_ncc for t in page_tels])), 4) if page_tels else 0.0,
            inferred_fonts=inferred_fonts,
            stylesheet=stylesheet,
            page_telemetry=page_tels,
            compare_images=compare_images,
            diff_images=diff_images,
        )
        (out / "facsimile_report.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
        return res

    # === Legacy Typst Page-Canvas Backend (`backend="typst"`, retained for A/B benchmarking) ===
    preamble = build_facsimile_preamble(palette, optical_stroke_pt=0.0)
    (out / "preamble.typ").write_text(preamble, encoding="utf-8")
    page_sources: list[str] = []

    for prog_page in program.content.get("pages", []):
        pnum = int(prog_page["page_number"])
        scan_g = scan_grays.get(pnum)
        if scan_g is None:
            continue
        pw = float(prog_page.get("width_bp", template.trim_width_bp))
        ph = float(prog_page.get("height_bp", template.trim_height_bp))

        layers = extract_page_vector_layers(prog_page, scan_g, asset_dir)
        lines = build_initial_facsimile_lines(
            prog_page,
            scan_g,
            layers,
            body_size_pt=template.body_size_pt,
            bold_vector_style=inferred_fonts.math_bold_vector_style,
            body_cjk_family=inferred_fonts.body_cjk_family,
        )
        backup_markups = {ln.line_id: ln.typst_markup for ln in lines}

        p_work = out / f"_work_p{pnum:04d}"
        p_work.mkdir(exist_ok=True)
        if (p_work / "assets").exists():
            shutil.rmtree(p_work / "assets")
        if any(asset_dir.iterdir()):
            shutil.copytree(asset_dir, p_work / "assets")

        n_proofread = 0
        if vlm_config is not None and vlm_is_configured(vlm_config):
            n_proofread = _proofread_lines_batch_mllm(
                scan_g,
                pw,
                ph,
                lines,
                inferred_fonts,
                vlm_config,
                ren_gray=None,
                batch_size=12,
            )

        comp1, page_typ = _safe_compile_facsimile_page(
            preamble, prog_page, layers, lines, backup_markups, palette, p_work, ppi
        )
        ren1 = cv2.imread(comp1.page_images[0], cv2.IMREAD_GRAYSCALE)
        assert ren1 is not None
        ps1, _ = evaluate_page_pair(scan_g, ren1, pnum)
        init_row = round(ps1.row_profile_corr, 4)
        init_iou = round(ps1.ink_iou, 4)

        mean_ncc = register_lines_subpixel(lines, scan_g, ren1, pw, ph, max_shift_bp=5.0)
        comp2, page_typ = _safe_compile_facsimile_page(
            preamble, prog_page, layers, lines, backup_markups, palette, p_work, ppi
        )
        ren2 = cv2.imread(comp2.page_images[0], cv2.IMREAD_GRAYSCALE)
        assert ren2 is not None
        mean_ncc = register_lines_subpixel(lines, scan_g, ren2, pw, ph, max_shift_bp=2.5)
        ps2, _ = evaluate_page_pair(scan_g, ren2, pnum)

        n_repaired = 0
        if vlm_config is not None and vlm_is_configured(vlm_config):
            weak_lines = sorted(
                [ln for ln in lines if ln.local_ncc < 0.62],
                key=lambda ln: ln.local_ncc,
            )[:8]
            if weak_lines:
                snap_lines = [ln.model_copy(deep=True) for ln in lines]
                n_repaired = _proofread_lines_batch_mllm(
                    scan_g,
                    pw,
                    ph,
                    weak_lines,
                    inferred_fonts,
                    vlm_config,
                    ren_gray=ren2,
                    batch_size=8,
                )
                if n_repaired > 0:
                    comp3, _typ3 = _safe_compile_facsimile_page(
                        preamble, prog_page, layers, lines, backup_markups, palette, p_work, ppi
                    )
                    ren3 = cv2.imread(comp3.page_images[0], cv2.IMREAD_GRAYSCALE)
                    if ren3 is not None:
                        ncc3 = register_lines_subpixel(lines, scan_g, ren3, pw, ph, max_shift_bp=3.0)
                        comp3b, typ3b = _safe_compile_facsimile_page(
                            preamble, prog_page, layers, lines, backup_markups, palette, p_work, ppi
                        )
                        ren3b = cv2.imread(comp3b.page_images[0], cv2.IMREAD_GRAYSCALE)
                        if ren3b is not None:
                            ps3, _ = evaluate_page_pair(scan_g, ren3b, pnum)
                            if (0.5 * ps3.row_profile_corr + 0.5 * ps3.ink_iou) >= (
                                0.5 * ps2.row_profile_corr + 0.5 * ps2.ink_iou - 0.015
                            ):
                                comp2, page_typ, ren2, ps2, mean_ncc = comp3b, typ3b, ren3b, ps3, ncc3
                            else:
                                lines = snap_lines
                                n_repaired = 0

        if n_repaired == 0:
            comp2, page_typ = _safe_compile_facsimile_page(
                preamble, prog_page, layers, lines, backup_markups, palette, p_work, ppi
            )
            ren2 = cv2.imread(comp2.page_images[0], cv2.IMREAD_GRAYSCALE)
            assert ren2 is not None
            ps2, _ = evaluate_page_pair(scan_g, ren2, pnum)

        page_sources.append(page_typ)
        (out / f"page-{pnum:04d}.typ").write_text(page_typ, encoding="utf-8")

        comp_p, diff_p = _save_compare_and_diff(out, pnum, scan_g, ren2, comp2.page_images[0])
        compare_images.append(comp_p)
        diff_images.append(diff_p)

        raster_figs = [fg for fg in layers.figures if fg.is_raster]
        vector_figs = [fg for fg in layers.figures if not fg.is_raster]
        tel = FacsimilePageTelemetry(
            page_number=pnum,
            lines_count=len(lines),
            rules_count=len(layers.rules),
            shaded_rects_count=len(layers.shaded_rects),
            solid_markers_count=len(layers.solid_markers),
            figures_count=len(layers.figures),
            vector_figures_count=len(vector_figs),
            raster_figures_count=len(raster_figs),
            raster_figure_specs=[
                {
                    "asset": fg.asset_rel_path,
                    "color_mode": fg.color_mode,
                    "frame_style": fg.frame_style,
                    "border_stroke_bp": fg.border_stroke_bp,
                    "effective_dpi": fg.effective_dpi,
                    "size_bp": [fg.width_bp, fg.height_bp],
                }
                for fg in raster_figs
            ],
            tables_count=len(layers.genuine_table_indices),
            initial_row_corr=init_row,
            final_row_corr=round(ps2.row_profile_corr, 4),
            final_col_corr=round(ps2.col_profile_corr, 4),
            initial_ink_iou=init_iou,
            final_ink_iou=round(ps2.ink_iou, 4),
            mean_line_ncc=mean_ncc,
            vfill_ratio=round(ps2.vertical_fill_ratio, 3),
            lines_proofread=n_proofread,
            lines_micro_repaired=n_repaired,
        )
        page_tels.append(tel)
        _append_trace(trace_file, {"stage": "facsimile_page_done", "backend": "typst", **tel.model_dump()})

    chunks = [preamble]
    for idx, psrc in enumerate(page_sources):
        if idx > 0:
            chunks.append("\n#pagebreak()\n")
        chunks.append(psrc + "#box(width: 0pt, height: 0pt)\n")
    full_book_typ = "\n".join(chunks)

    final_comp = compile_book_typst(full_book_typ, palette, out, ppi=ppi)
    overflow = max(0, final_comp.page_count - len(page_sources))

    res = FacsimileResult(
        backend="typst",
        book_typ_path=final_comp.typ_path,
        book_pdf_path=final_comp.pdf_path,
        font_palette_path=str(font_palette_path),
        trace_path=str(trace_file),
        report_path=str(out / "facsimile_report.json"),
        pages=final_comp.page_count,
        overflow_pages=overflow,
        total_image_xobjects=final_comp.total_image_xobjects,
        mean_row_corr=round(float(np.mean([t.final_row_corr for t in page_tels])), 4) if page_tels else 0.0,
        mean_col_corr=round(float(np.mean([t.final_col_corr for t in page_tels])), 4) if page_tels else 0.0,
        mean_ink_iou=round(float(np.mean([t.final_ink_iou for t in page_tels])), 4) if page_tels else 0.0,
        mean_line_ncc=round(float(np.mean([t.mean_line_ncc for t in page_tels])), 4) if page_tels else 0.0,
        inferred_fonts=inferred_fonts,
        page_telemetry=page_tels,
        compare_images=compare_images,
        diff_images=diff_images,
    )
    (out / "facsimile_report.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
    return res
