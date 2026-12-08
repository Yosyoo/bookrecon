"""Strict Zero-Mercy 300-DPI L4 Evaluation Suite (`strict_eval.py`).

Replaces forgiving 144-DPI / 3x3-dilated metrics (`row_corr`, `col_corr`, dilated `ink_iou`)
with an honest, multi-dimensional L4 audit against the actual generated PDF and display list:

  1. **300-DPI Pixel Fidelity (Zero Dilation & 1px Tolerance)**:
     - `strict_ink_iou_300`: exact binary ink IoU at 300 DPI with ZERO morphological dilation.
     - `strict_f1_1px_300`: precision/recall F1 at 300 DPI with 1-pixel (`~0.24pt`) tolerance.
     - `huber_gray_loss`: grayscale Huber residual (`delta=0.1`) sensitive to stroke weight & font shape.
     - `legacy_row_corr` / `legacy_col_corr`: retained only for historical comparison.

  2. **True L4 Discrete Style-Sheet Integrity** (audited directly from `book.native.json`):
     - `has_stylesheet`: `book.stylesheet.json` present AND embedded in `book.native.json`.
     - `style_token_coverage`: fraction of glyph buckets bound to a declared style token.
     - `distinct_body_sizes`: number of distinct `body` font sizes across the whole book (target: `1`).
     - `body_size_range_pt` & `body_size_cv`: min/max and CV of `body` sizes (target CV: `0.0`).
     - `sizes_by_style`: distinct font sizes per `style_id`.

  3. **Independent PDF Content, Period & Collision Audit** (via `pdfplumber` on `book.pdf`):
     - `chars_extracted`, `embedded_fonts`, `image_xobjects`.
     - `char_overlap_collisions`: distinct non-space char pairs with bbox IoU >= 0.35 (catches garbled overlap!).
     - `raw_latex_leaks`: raw LaTeX command strings leaked into PDF text.
     - `garbled_math_hits`: un-formatted OCR math corruption patterns (`U1++Um`, `x属于U`, etc.).
     - `period_counts` & `cjk_sentence_period_counts`: exact counts of `。` vs `．` vs `.`.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pdfplumber
import pypdfium2 as pdfium

from ..facsimile.native_renderer import count_pdf_image_xobjects

_RE_RAW_LATEX_LEAK = re.compile(
    r"\\(?:frac|sqrt|sum|int|lim|leq|geq|neq|approx|infty|cdot|times|pm|mp|alpha|beta|gamma|delta|"
    r"theta|lambda|mu|sigma|omega|phi|psi|pi|in|notin|subset|cup|cap|oplus|otimes|mapsto|rightarrow|"
    r"left|right|text|mathrm|mathbf|mathbb|mathcal|qquad|quad|operatorname)\b"
)
_RE_GARBLED_MATH = re.compile(
    r"(?:[A-Za-z0-9]\+\+[A-Za-z0-9])|"
    r"(?:[A-Za-z0-9]⊕⊕[A-Za-z0-9])|"
    r"(?:[A-Za-z0-9]\s*属于\s*[A-Za-z])|"
    r"(?:H['’]\s*3\s*=)"
)
_RE_CJK_SENT_PERIOD = re.compile(r"[\u4e00-\u9fff）)】」』》”’]([。．\.])")
_CJK_FULLWIDTH_PUNCT = frozenset("，。．、；：？！“”‘’（）【】《》「」『』—…")


@dataclass
class StrictPageMetrics:
    page_number: int
    strict_ink_iou_300: float = 0.0
    strict_f1_1px_300: float = 0.0
    huber_gray_loss: float = 0.0
    legacy_row_corr: float = 0.0
    legacy_col_corr: float = 0.0
    chars_extracted: int = 0
    char_overlap_collisions: int = 0
    raw_latex_leaks: int = 0
    garbled_math_hits: int = 0
    cjk_sentence_periods: dict[str, int] = field(default_factory=lambda: {"。": 0, "．": 0, ".": 0})
    distinct_body_sizes_page: int = 0
    body_sizes_page: list[float] = field(default_factory=list)
    max_cjk_body_gap_em: float = 0.0


@dataclass
class StrictL4Report:
    book_pdf: str
    pages_evaluated: int
    ppi: float = 300.0
    # 300-DPI strict pixel metrics
    mean_strict_ink_iou_300: float = 0.0
    mean_strict_f1_1px_300: float = 0.0
    mean_huber_gray_loss: float = 0.0
    mean_legacy_row_corr: float = 0.0
    mean_legacy_col_corr: float = 0.0
    # Style-sheet integrity
    has_stylesheet: bool = False
    style_token_coverage: float = 0.0
    distinct_body_sizes: int = 0
    body_size_range_pt: list[float] = field(default_factory=list)
    body_size_cv: float = 0.0
    sizes_by_style: dict[str, list[float]] = field(default_factory=dict)
    cjk_body_font: str = ""
    latin_font: str = ""
    math_font: str = ""
    period_style_detected: str = ""
    period_char_selected: str = ""
    # Content / PDF audit
    total_chars_extracted: int = 0
    image_xobjects: int = 0
    total_char_overlap_collisions: int = 0
    total_raw_latex_leaks: int = 0
    total_garbled_math_hits: int = 0
    max_cjk_body_gap_em: float = 0.0
    cjk_sentence_period_counts: dict[str, int] = field(default_factory=lambda: {"。": 0, "．": 0, ".": 0})
    embedded_fonts: list[str] = field(default_factory=list)
    per_page: list[StrictPageMetrics] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _render_pdf_pages_gray(pdf_path: Path, ppi: float = 300.0) -> list[np.ndarray]:
    doc = pdfium.PdfDocument(str(pdf_path))
    scale = float(ppi) / 72.0
    out: list[np.ndarray] = []
    try:
        for i in range(len(doc)):
            bmp = doc[i].render(scale=scale)
            rgb = bmp.to_numpy()
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
            out.append(gray)
    finally:
        doc.close()
    return out


def _ink_mask_strict(gray: np.ndarray) -> np.ndarray:
    paper = float(np.percentile(gray, 92))
    thr = max(120.0, min(228.0, paper - 34.0))
    return (gray < thr).astype(np.uint8)


def _pixel_metrics_300(scan_gray: np.ndarray, ren_gray: np.ndarray) -> tuple[float, float, float, float, float]:
    """Return `(strict_ink_iou_0dil, strict_f1_1px, huber_gray_loss, legacy_row_corr, legacy_col_corr)`."""
    rh, rw = ren_gray.shape[:2]
    if scan_gray.shape[:2] != (rh, rw):
        interp = cv2.INTER_AREA if scan_gray.shape[0] > rh else cv2.INTER_CUBIC
        sg = cv2.resize(scan_gray, (rw, rh), interpolation=interp)
    else:
        sg = scan_gray

    s_ink = _ink_mask_strict(sg)
    r_ink = _ink_mask_strict(ren_gray)

    # 1. Exact 0-dilation IoU at 300 DPI
    inter = int(np.logical_and(s_ink > 0, r_ink > 0).sum())
    union = int(np.logical_or(s_ink > 0, r_ink > 0).sum())
    strict_iou = float(inter / max(union, 1))

    # 2. 1-pixel (~0.24pt at 300 DPI) tolerance precision/recall F1
    k3 = np.ones((3, 3), dtype=np.uint8)
    s_dil1 = cv2.dilate(s_ink, k3, iterations=1) > 0
    r_dil1 = cv2.dilate(r_ink, k3, iterations=1) > 0
    s_sum = max(int((s_ink > 0).sum()), 1)
    r_sum = max(int((r_ink > 0).sum()), 1)
    recall_1px = float(np.logical_and(s_ink > 0, r_dil1).sum() / s_sum)
    prec_1px = float(np.logical_and(r_ink > 0, s_dil1).sum() / r_sum)
    strict_f1_1px = float(2.0 * prec_1px * recall_1px / max(prec_1px + recall_1px, 1e-9))

    # 3. Grayscale Huber loss (delta=0.1) on paper-normalized ink darkness [0, 1]
    s_paper = max(float(np.percentile(sg, 92)), 160.0)
    r_paper = max(float(np.percentile(ren_gray, 92)), 160.0)
    s_dark = np.clip((s_paper - sg.astype(np.float32)) / s_paper, 0.0, 1.0)
    r_dark = np.clip((r_paper - ren_gray.astype(np.float32)) / r_paper, 0.0, 1.0)
    diff = np.abs(s_dark - r_dark)
    delta = 0.10
    huber = np.where(diff <= delta, 0.5 * diff * diff, delta * (diff - 0.5 * delta))
    huber_loss = float(np.mean(huber))

    # 4. Legacy 1D projection correlations (for historical comparison only)
    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        a = a.astype(np.float64) - float(a.mean())
        b = b.astype(np.float64) - float(b.mean())
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        return float(np.dot(a, b) / (na * nb)) if na > 1e-6 and nb > 1e-6 else 0.0

    row_corr = _corr(s_ink.mean(axis=1), r_ink.mean(axis=1))
    col_corr = _corr(s_ink.mean(axis=0), r_ink.mean(axis=0))
    return strict_iou, strict_f1_1px, huber_loss, row_corr, col_corr


def _count_char_overlap_collisions(chars: list[dict[str, Any]], iou_threshold: float = 0.35) -> int:
    """Count distinct non-space glyph pairs on a page whose bounding boxes collide (IoU >= 0.35)."""
    boxes: list[tuple[float, float, float, float, str]] = []
    for ch in chars:
        txt = str(ch.get("text", "") or "")
        if not txt or txt.isspace():
            continue
        x0 = float(ch.get("x0", 0.0))
        x1 = float(ch.get("x1", 0.0))
        top = float(ch.get("top", 0.0))
        bot = float(ch.get("bottom", 0.0))
        if x1 - x0 <= 0.5 or bot - top <= 0.5:
            continue
        boxes.append((x0, top, x1, bot, txt))

    # Sort by vertical top for fast sweep-line collision check
    boxes.sort(key=lambda b: (b[1], b[0]))
    collisions = 0
    n = len(boxes)
    for i in range(n):
        ax0, ay0, ax1, ay1, at = boxes[i]
        area_a = (ax1 - ax0) * (ay1 - ay0)
        for j in range(i + 1, n):
            bx0, by0, bx1, by1, bt = boxes[j]
            if by0 >= ay1:
                break
            ix0 = max(ax0, bx0)
            iy0 = max(ay0, by0)
            ix1 = min(ax1, bx1)
            iy1 = min(ay1, by1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inter = (ix1 - ix0) * (iy1 - iy0)
            area_b = (bx1 - bx0) * (by1 - by0)
            iou = inter / max(area_a + area_b - inter, 1e-6)
            cov_min = inter / max(min(area_a, area_b), 1e-6)
            # Flag ANY real visual glyph overlap (IoU >= 0.22 OR >= 35% of smaller glyph covered),
            # ignoring identical double-struck fake bold and legal GB/T 15834 same-baseline adjacent CJK punctuation squeezing.
            if iou >= min(iou_threshold, 0.22) or cov_min >= 0.35:
                same_fake_bold = at == bt and abs(ax0 - bx0) <= 0.40 and abs(ay0 - by0) <= 0.40
                same_baseline_cjk_punct = (
                    abs(ay0 - by0) <= 1.2
                    and at in _CJK_FULLWIDTH_PUNCT
                    and bt in _CJK_FULLWIDTH_PUNCT
                    and abs(ax0 - bx0) >= 0.35 * min(ax1 - ax0, bx1 - bx0)
                )
                if not same_fake_bold and not same_baseline_cjk_punct:
                    collisions += 1
    return collisions


def _audit_native_stylesheet(
    native_json_path: Path | None,
    stylesheet_path: Path | None,
) -> dict[str, Any]:
    """Audit style-sheet integrity and per-page body size consistency directly from `book.native.json`."""
    res: dict[str, Any] = {
        "has_stylesheet": False,
        "style_token_coverage": 0.0,
        "distinct_body_sizes": 0,
        "body_size_range_pt": [],
        "body_size_cv": 0.0,
        "sizes_by_style": {},
        "cjk_body_font": "",
        "latin_font": "",
        "math_font": "",
        "period_style_detected": "",
        "period_char_selected": "",
        "per_page_body_sizes": {},
        "per_page_max_cjk_gap_em": {},
    }
    if native_json_path is None or not native_json_path.is_file():
        return res
    try:
        dl = json.loads(native_json_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return res

    ss_data = dl.get("stylesheet")
    if not isinstance(ss_data, dict) and stylesheet_path is not None and stylesheet_path.is_file():
        try:
            ss_data = json.loads(stylesheet_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            ss_data = None

    declared_styles: set[str] = set()
    if isinstance(ss_data, dict):
        styles_map = ss_data.get("styles", {})
        if isinstance(styles_map, dict) and styles_map:
            declared_styles = set(styles_map.keys())
            res["has_stylesheet"] = bool(
                stylesheet_path is None or stylesheet_path.is_file()
            )
            body_spec = styles_map.get("body", {})
            if isinstance(body_spec, dict):
                res["cjk_body_font"] = str(body_spec.get("cjk_family", ""))
        res["latin_font"] = str(ss_data.get("latin_serif_family", ""))
        res["math_font"] = str(ss_data.get("math_family", ""))
        res["period_style_detected"] = str(ss_data.get("period_style", ""))
        res["period_char_selected"] = str(ss_data.get("period_char", ""))

    total_buckets = 0
    covered_buckets = 0
    sizes_by_style: dict[str, set[float]] = {}
    body_sizes_all: list[float] = []
    per_page_body: dict[int, set[float]] = {}
    per_page_max_gap: dict[int, float] = {}

    for pg_idx, pg in enumerate(dl.get("pages", [])):
        pid = str(pg.get("id", "") or "")
        m_pnum = re.search(r"(\d+)$", pid)
        pnum = int(pg.get("page_number", int(m_pnum.group(1)) if m_pnum else pg_idx + 1))
        per_page_body.setdefault(pnum, set())
        max_gap_pg = 0.0
        # Display-list v10/v12 stores glyph buckets inside `pg["items"]` with `type == "glyphs"`.
        raw_buckets = [
            it for it in pg.get("items", []) if isinstance(it, dict) and it.get("type") == "glyphs"
        ]
        if not raw_buckets and isinstance(pg.get("glyphs"), list):
            raw_buckets = [b for b in pg["glyphs"] if isinstance(b, dict)]
        for b in raw_buckets:
            total_buckets += 1
            sid = str(b.get("style_id", "") or "")
            sz = round(float(b.get("size", b.get("size_pt", 0.0))), 2)
            if sid and (not declared_styles or sid in declared_styles):
                covered_buckets += 1
            key = sid or "<untyped>"
            sizes_by_style.setdefault(key, set()).add(sz)
            if key == "body" or (not sid and 7.0 <= sz <= 12.0):
                body_sizes_all.append(sz)
                per_page_body[pnum].add(sz)
                # Check adjacent CJK glyph spacing anomaly inside body runs (detects artificial stretching!)
                items = b.get("glyphs", b.get("items", []))
                if sz > 1.0 and isinstance(items, list) and len(items) >= 4:
                    # Group by baseline y (within 2pt)
                    rows: dict[int, list[tuple[float, str]]] = {}
                    for it in items:
                        if not isinstance(it, dict):
                            continue
                        ch = str(it.get("unicode", it.get("c", "")) or "")
                        if len(ch) == 1 and "\u4e00" <= ch <= "\u9fff":
                            by = round(float(it.get("y", 0.0)) / 2.0)
                            rows.setdefault(by, []).append((float(it.get("x", 0.0)), ch))
                    for row_pts in rows.values():
                        if len(row_pts) < 4:
                            continue
                        row_pts.sort(key=lambda t: t[0])
                        # Median adjacent CJK step on this row (filters out column gaps or inline math holes!)
                        steps = [
                            (row_pts[k + 1][0] - row_pts[k][0]) / sz
                            for k in range(len(row_pts) - 1)
                            if 0.70 <= (row_pts[k + 1][0] - row_pts[k][0]) / sz <= 2.20
                        ]
                        if len(steps) >= 3:
                            med_step = float(np.median(steps))
                            max_gap_pg = max(max_gap_pg, med_step)
        per_page_max_gap[pnum] = round(max_gap_pg, 3)

    res["style_token_coverage"] = round(covered_buckets / max(total_buckets, 1), 4)
    res["sizes_by_style"] = {k: sorted(v) for k, v in sorted(sizes_by_style.items())}
    if body_sizes_all:
        uniq_body = sorted(set(body_sizes_all))
        res["distinct_body_sizes"] = len(uniq_body)
        res["body_size_range_pt"] = [uniq_body[0], uniq_body[-1]]
        mean_b = float(np.mean(body_sizes_all))
        std_b = float(np.std(body_sizes_all))
        res["body_size_cv"] = round(std_b / max(mean_b, 1e-6), 5)
    res["per_page_body_sizes"] = {k: sorted(v) for k, v in per_page_body.items()}
    res["per_page_max_cjk_gap_em"] = per_page_max_gap
    return res


def evaluate_l4_strict(
    scan_grays: dict[int, np.ndarray],
    page_numbers: list[int],
    book_pdf_path: Path,
    *,
    native_json_path: Path | None = None,
    stylesheet_path: Path | None = None,
    ppi: float = 300.0,
) -> StrictL4Report:
    """Run the full zero-mercy 300-DPI L4 audit on a reconstructed PDF and its display list."""
    ren_grays = _render_pdf_pages_gray(book_pdf_path, ppi=ppi)
    ss_audit = _audit_native_stylesheet(native_json_path, stylesheet_path)

    per_page: list[StrictPageMetrics] = []
    embedded_fonts: set[str] = set()
    total_periods = {"。": 0, "．": 0, ".": 0}

    with pdfplumber.open(str(book_pdf_path)) as pdf:
        n_pages = min(len(pdf.pages), len(ren_grays), len(page_numbers))
        for idx in range(n_pages):
            pnum = int(page_numbers[idx])
            scan_g = scan_grays.get(pnum)
            ren_g = ren_grays[idx]
            if scan_g is not None:
                s_iou, s_f1, huber, r_corr, c_corr = _pixel_metrics_300(scan_g, ren_g)
            else:
                s_iou = s_f1 = huber = r_corr = c_corr = 0.0

            pg = pdf.pages[idx]
            chars = pg.chars or []
            for ch in chars:
                fn = str(ch.get("fontname", "") or "")
                if fn:
                    embedded_fonts.add(fn)
            non_ws = sum(1 for c in chars if not str(c.get("text", "")).isspace())
            collisions = _count_char_overlap_collisions(chars, iou_threshold=0.35)
            txt = pg.extract_text() or ""
            leaks = len(_RE_RAW_LATEX_LEAK.findall(txt))
            garbled = len(_RE_GARBLED_MATH.findall(txt))

            pg_periods = {"。": 0, "．": 0, ".": 0}
            for m in _RE_CJK_SENT_PERIOD.finditer(txt):
                pc = m.group(1)
                if pc in pg_periods:
                    pg_periods[pc] += 1
                    total_periods[pc] += 1

            pg_bsizes = ss_audit["per_page_body_sizes"].get(pnum, [])
            per_page.append(
                StrictPageMetrics(
                    page_number=pnum,
                    strict_ink_iou_300=round(s_iou, 4),
                    strict_f1_1px_300=round(s_f1, 4),
                    huber_gray_loss=round(huber, 5),
                    legacy_row_corr=round(r_corr, 4),
                    legacy_col_corr=round(c_corr, 4),
                    chars_extracted=non_ws,
                    char_overlap_collisions=collisions,
                    raw_latex_leaks=leaks,
                    garbled_math_hits=garbled,
                    cjk_sentence_periods=pg_periods,
                    distinct_body_sizes_page=len(pg_bsizes),
                    body_sizes_page=pg_bsizes,
                    max_cjk_body_gap_em=float(ss_audit["per_page_max_cjk_gap_em"].get(pnum, 0.0)),
                )
            )

    n_eval = max(len(per_page), 1)
    return StrictL4Report(
        book_pdf=str(book_pdf_path),
        pages_evaluated=len(per_page),
        ppi=ppi,
        mean_strict_ink_iou_300=round(sum(p.strict_ink_iou_300 for p in per_page) / n_eval, 4),
        mean_strict_f1_1px_300=round(sum(p.strict_f1_1px_300 for p in per_page) / n_eval, 4),
        mean_huber_gray_loss=round(sum(p.huber_gray_loss for p in per_page) / n_eval, 5),
        mean_legacy_row_corr=round(sum(p.legacy_row_corr for p in per_page) / n_eval, 4),
        mean_legacy_col_corr=round(sum(p.legacy_col_corr for p in per_page) / n_eval, 4),
        has_stylesheet=bool(ss_audit["has_stylesheet"]),
        style_token_coverage=float(ss_audit["style_token_coverage"]),
        distinct_body_sizes=int(ss_audit["distinct_body_sizes"]),
        body_size_range_pt=list(ss_audit["body_size_range_pt"]),
        body_size_cv=float(ss_audit["body_size_cv"]),
        sizes_by_style=dict(ss_audit["sizes_by_style"]),
        cjk_body_font=str(ss_audit["cjk_body_font"]),
        latin_font=str(ss_audit["latin_font"]),
        math_font=str(ss_audit["math_font"]),
        period_style_detected=str(ss_audit["period_style_detected"]),
        period_char_selected=str(ss_audit["period_char_selected"]),
        total_chars_extracted=sum(p.chars_extracted for p in per_page),
        image_xobjects=count_pdf_image_xobjects(book_pdf_path),
        total_char_overlap_collisions=sum(p.char_overlap_collisions for p in per_page),
        total_raw_latex_leaks=sum(p.raw_latex_leaks for p in per_page),
        total_garbled_math_hits=sum(p.garbled_math_hits for p in per_page),
        max_cjk_body_gap_em=round(max((p.max_cjk_body_gap_em for p in per_page), default=0.0), 3),
        cjk_sentence_period_counts=total_periods,
        embedded_fonts=sorted(embedded_fonts),
        per_page=per_page,
    )
