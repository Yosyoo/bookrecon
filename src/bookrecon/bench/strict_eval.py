"""Independent, one-to-one PDF audit of ink, embedded fonts, content and collisions."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pdfplumber
import pypdfium2 as pdfium

from ..pdf_inspection import count_pdf_image_xobjects

_RE_RAW_LATEX_LEAK = re.compile(
    r"\\(?:frac|sqrt|sum|int|lim|leq|geq|neq|approx|infty|cdot|times|pm|mp|alpha|beta|gamma|delta|"
    r"theta|lambda|mu|sigma|omega|phi|psi|pi|in|notin|subset|cup|cap|oplus|otimes|mapsto|rightarrow|"
    r"left|right|text|mathrm|mathbf|mathbb|mathcal|qquad|quad|operatorname)\b"
)
_RE_GARBLED_MATH = re.compile(
    r"(?:[A-Za-z0-9]\+\+[A-Za-z0-9])|"
    r"(?:[A-Za-z0-9]⊕⊕[A-Za-z0-9])|"
    r"(?:[A-Za-z0-9]==[A-Za-z0-9])"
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
    # Content / PDF audit
    total_chars_extracted: int = 0
    image_xobjects: int = 0
    total_char_overlap_collisions: int = 0
    total_raw_latex_leaks: int = 0
    total_garbled_math_hits: int = 0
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
            bmp = doc[i].render(scale=scale, grayscale=True)
            out.append(bmp.to_numpy().reshape(bmp.height, bmp.width).copy())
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


def evaluate_l4_strict(
    scan_grays: dict[int, np.ndarray],
    page_numbers: list[int],
    book_pdf_path: Path,
    *,
    ppi: float = 300.0,
) -> StrictL4Report:
    """Reject incomplete or overflowing pairs instead of dropping unpaired pages."""
    if not page_numbers or len(set(page_numbers)) != len(page_numbers) or any(
        scan_grays.get(n) is None for n in page_numbers
    ):
        raise ValueError("Need a unique source scan for each requested page")
    ren_grays = _render_pdf_pages_gray(book_pdf_path, ppi=ppi)
    per_page: list[StrictPageMetrics] = []
    embedded_fonts: set[str] = set()
    total_periods = {"。": 0, "．": 0, ".": 0}

    with pdfplumber.open(str(book_pdf_path)) as pdf:
        if len(pdf.pages) != len(page_numbers) or len(ren_grays) != len(page_numbers):
            raise ValueError("Expected one output per source page. Audit spills with the output map.")
        for idx, pnum in enumerate(page_numbers):
            s_iou, s_f1, huber, r_corr, c_corr = _pixel_metrics_300(scan_grays[pnum], ren_grays[idx])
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
        total_chars_extracted=sum(p.chars_extracted for p in per_page),
        image_xobjects=count_pdf_image_xobjects(book_pdf_path),
        total_char_overlap_collisions=sum(p.char_overlap_collisions for p in per_page),
        total_raw_latex_leaks=sum(p.raw_latex_leaks for p in per_page),
        total_garbled_math_hits=sum(p.garbled_math_hits for p in per_page),
        cjk_sentence_period_counts=total_periods,
        embedded_fonts=sorted(embedded_fonts),
        per_page=per_page,
    )
