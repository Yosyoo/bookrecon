"""Physical line assembly, grid-constrained render-and-compare decoding, and BookProgram builder (S5)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from ..glyphs.atlas import GlyphAtlas, _get_rapidocr_engine, _is_cjk_ideograph
from ..glyphs.retrieve import CandidateFont
from ..measure import iter_native_pages
from ..measure.subpixel import _estimate_skew_deg, _rotate_gray, _rotate_rgb, load_native_page_rgb
from ..nontext import (
    DocLayoutBox,
    detect_page_layout_and_nontext,
    reconstruct_photo,
    reconstruct_table,
    reconstruct_vector_diagram,
)
from ..nontext.detect import _classify_graphic_kind
from ..program import (
    BookException,
    BookProgram,
    BookSpecV2,
    DegradationParams,
    FontRef,
)
from ..util import file_hash, write_json
from .clreq import measure_line_layout, select_punctuation_profile
from .inline_visual import (
    detect_line_underlines,
    format_text_with_explicit_gaps,
    inject_wavy_underlines_into_text,
)
from .lattice import HALF_TO_FULL_PUNCT, PERIOD_CHARS, RenderCompareScorer, slot_candidates


@dataclass
class WordSlot:
    char: str
    conf: float
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass
class RawLineBox:
    words: list[WordSlot]
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    mean_conf: float


class SlotEdit(BaseModel):
    slot_index: int
    before: str
    after: str
    ocr_conf: float
    score_before: float
    score_after: float
    reason: str


class ReviewItem(BaseModel):
    page_number: int
    line_index: int
    reason: str
    text: str
    details: dict[str, Any] = Field(default_factory=dict)


class DecodedLine(BaseModel):
    line_index: int
    style_id: str
    ocr_raw_text: str
    text: str
    x_bp: float
    baseline_y_bp: float
    width_bp: float
    source_bbox_bp: tuple[float, float, float, float]
    justified: bool = False
    target_width_bp: float | None = None
    explicit_gaps: list[tuple[int, float]] = Field(default_factory=list)
    layout_consistent: bool = True
    width_residual_em: float = 0.0
    layout_block_id: int | None = None
    layout_label: str | None = None
    edits: list[SlotEdit] = Field(default_factory=list)


class DecodedRule(BaseModel):
    x0_bp: float
    y_bp: float
    x1_bp: float
    stroke_width_bp: float


def source_fragments(boxes: list[RawLineBox], scale: float) -> list[dict[str, Any]]:
    """Snapshot OCR evidence before physical rows join adjacent columns."""
    return [
        {
            "id": f"T{i}", "text": box.text,
            "bbox_bp": [round(x * scale, 3) for x in (box.x0, box.y0, box.x1, box.y1)],
            "confidence": round(box.mean_conf, 4),
        }
        for i, box in enumerate(boxes, 1)
    ]


class DecodedPage(BaseModel):
    page_number: int
    width_bp: float
    height_bp: float
    skew_deg: float
    source_fragments: list[dict[str, Any]] = Field(default_factory=list)
    lines: list[DecodedLine] = Field(default_factory=list)
    rules: list[DecodedRule] = Field(default_factory=list)
    nontext_blocks: list[dict[str, Any]] = Field(default_factory=list)
    review_items: list[ReviewItem] = Field(default_factory=list)


def detect_horizontal_rules_px(
    work_gray: np.ndarray,
    body_pitch_px: float,
    line_boxes_px: list[tuple[float, float, float, float]],
) -> list[tuple[float, float, float, float]]:
    """Detect clean horizontal header/footnote separator rules outside text boxes.

    Returns list of `(x0_px, y_center_px, x1_px, thickness_px)`.
    """
    h, w = work_gray.shape
    roi = work_gray[int(0.04 * h) : int(0.96 * h), int(0.03 * w) : int(0.97 * w)]
    otsu_t, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    bw = (work_gray <= otsu_t).astype(np.uint8) * 255
    # Ignore extreme borders
    bw[: int(0.04 * h), :] = 0
    bw[int(0.96 * h) :, :] = 0
    bw[:, : int(0.03 * w)] = 0
    bw[:, int(0.97 * w) :] = 0

    # Morphological opening with a wide horizontal kernel (>= ~3.5 CJK chars wide,
    # catching both short footnote rules and flanking header rules while rejecting char strokes)
    k_len = max(70, round(0.08 * w))
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, k_len), np.uint8))
    n_cc, _labels, stats, _ = cv2.connectedComponentsWithStats(horiz, connectivity=8)

    max_thick = max(8.0, 0.28 * body_pitch_px)
    rules: list[tuple[float, float, float, float]] = []
    for cid in range(1, n_cc):
        x, y, rw, rh, area = stats[cid]
        if rw < k_len or rh > max_thick or area < rw * 0.5:
            continue
        yc = y + 0.5 * rh
        # Skip if vertically inside the core of a detected text line
        inside_text = any(
            (by0 + 0.15 * (by1 - by0) <= yc <= by1 - 0.15 * (by1 - by0))
            and (min(x + rw, bx1) - max(x, bx0) > 0.3 * rw)
            for bx0, by0, bx1, by1 in line_boxes_px
        )
        if inside_text:
            continue
        rules.append((float(x), float(yc), float(x + rw), float(max(1.0, rh))))

    rules.sort(key=lambda r: r[1])
    return rules


def _restore_word_spaces(slots: list[WordSlot], transcript: str) -> list[WordSlot]:
    """Transfer explicit OCR boundaries only when the visible glyph sequence agrees."""
    if not slots or not any(c.isspace() for c in transcript):
        return slots
    if "".join(transcript.split()) != "".join(w.char for w in slots):
        return slots
    result = []
    cursor = 0
    for token in transcript.split():
        if cursor:
            left, right = slots[cursor-1], slots[cursor]
            if not (_is_cjk_ideograph(left.char) and _is_cjk_ideograph(right.char)):
                # Word polygons can overlap. A boundary has no measured ink.
                mid = (left.x1 + right.x0) / 2
                result.append(WordSlot(" ", min(left.conf, right.conf),
                                       min(left.x1, mid), left.y0, max(right.x0, mid), left.y1))
        result.extend(slots[cursor:cursor + len(token)])
        cursor += len(token)
    return result


def _extract_ocr_boxes(work_gray: np.ndarray) -> list[RawLineBox]:
    """Run RapidOCR with word boxes on a deskewed grayscale page."""
    engine = _get_rapidocr_engine()
    rgb = cv2.cvtColor(work_gray, cv2.COLOR_GRAY2BGR)
    res = engine(rgb, return_word_box=True)
    word_results = getattr(res, "word_results", None)
    # RapidOCR can return raw decoder metadata for a whole batch when
    # any row lacks word alignment. Preserve line text and its measured box.
    texts = getattr(res, "txts", None)
    boxes = getattr(res, "boxes", None)
    scores = getattr(res, "scores", None)
    rows = word_results or ()
    raw_lines: list[RawLineBox] = []
    for idx in range(max(len(rows), len(texts) if texts is not None else 0)):
        line_words = rows[idx] if idx < len(rows) else None
        if not isinstance(line_words, (list, tuple)) or not line_words or not all(
            isinstance(w, (list, tuple)) and len(w) == 3 and isinstance(w[0], str)
            and isinstance(w[1], (float, int, np.number)) and np.shape(w[2]) == (4, 2)
            for w in line_words
        ):
            if texts is None or boxes is None or idx >= min(len(texts), len(boxes)) or not texts[idx]:
                continue
            score = scores[idx] if scores is not None and idx < len(scores) else 0.0
            line_words = [(texts[idx], score, boxes[idx])]
        slots: list[WordSlot] = []
        for ch, conf, poly in line_words:
            s_ch = str(ch)
            if not s_ch or s_ch.isspace():
                continue
            xs = [float(pt[0]) for pt in poly]
            ys = [float(pt[1]) for pt in poly]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            # If RapidOCR merged multi-char ASCII token into one word box, split evenly into char slots
            if len(s_ch) > 1:
                step = (x1 - x0) / len(s_ch)
                for k, sub_c in enumerate(s_ch):
                    slots.append(
                        WordSlot(
                            char=sub_c,
                            conf=float(conf),
                            x0=x0 + k * step,
                            y0=y0,
                            x1=x0 + (k + 1) * step,
                            y1=y1,
                        )
                    )
            else:
                slots.append(WordSlot(char=s_ch, conf=float(conf), x0=x0, y0=y0, x1=x1, y1=y1))
        if not slots:
            continue
        slots.sort(key=lambda w: w.x0)
        if texts is not None and idx < len(texts) and texts[idx] and not any(w.char.isspace() for w in slots):
            slots = _restore_word_spaces(slots, str(texts[idx]))
        raw_lines.append(
            RawLineBox(
                words=slots,
                x0=min(w.x0 for w in slots),
                y0=min(w.y0 for w in slots),
                x1=max(w.x1 for w in slots),
                y1=max(w.y1 for w in slots),
                text="".join(w.char for w in slots),
                mean_conf=float(np.mean([w.conf for w in slots if not w.char.isspace()])),
            )
        )
    return raw_lines


def assemble_physical_lines(
    raw_boxes: list[RawLineBox],
    body_pitch_px: float,
) -> list[tuple[list[WordSlot], list[tuple[int, float]]]]:
    """Merge fragmented same-baseline OCR boxes into true physical lines, preserving structural gaps.

    Fixes RapidOCR's habit of splitting lines across `\\quad` heading gaps or running-header
    title/page-number splits. Returns list of `(merged_word_slots, explicit_gaps_px)`.
    """
    if not raw_boxes:
        return []

    # Sort top-to-bottom, left-to-right
    ordered = sorted(raw_boxes, key=lambda b: (0.5 * (b.y0 + b.y1), b.x0))
    groups: list[list[RawLineBox]] = []

    for box in ordered:
        yc = 0.5 * (box.y0 + box.y1)
        bh = max(box.y1 - box.y0, 4.0)
        placed = False
        for grp in groups:
            g_y0 = min(b.y0 for b in grp)
            g_y1 = max(b.y1 for b in grp)
            g_yc = 0.5 * (g_y0 + g_y1)
            g_h = max(g_y1 - g_y0, 4.0)
            # Same physical line if vertical centers align within 0.45 * min height
            # AND horizontal spans do not substantially overlap (distinct segments on same row)
            v_overlap = min(box.y1, g_y1) - max(box.y0, g_y0)
            if abs(yc - g_yc) <= 0.45 * min(bh, g_h) and v_overlap >= 0.35 * min(bh, g_h):
                # Ensure no horizontal collision with existing box in group
                h_collide = any(
                    (min(box.x1, b.x1) - max(box.x0, b.x0)) > 0.35 * min(box.x1 - box.x0, b.x1 - b.x0)
                    for b in grp
                )
                if not h_collide:
                    grp.append(box)
                    placed = True
                    break
        if not placed:
            groups.append([box])

    assembled: list[tuple[list[WordSlot], list[tuple[int, float]]]] = []
    for grp in sorted(groups, key=lambda g: min(b.y0 for b in g)):
        grp.sort(key=lambda b: b.x0)
        merged_words: list[WordSlot] = []
        gaps_px: list[tuple[int, float]] = []
        for idx, b in enumerate(grp):
            if idx > 0:
                prev_x1 = grp[idx - 1].x1
                gap = b.x0 - prev_x1
                if gap >= 0.65 * body_pitch_px:
                    gaps_px.append((len(merged_words), float(gap)))
            merged_words.extend(b.words)
        assembled.append((merged_words, gaps_px))

    return assembled


_MATH_SYMBOLS = frozenset(
    "∈∉⊂⊃⊆⊇∪∩∅∀∃→←↔⇒⇔≤≥≠≈≡±×÷√∞∑∫∏∂∇∠⊥∥∼△▲°℃℉′″αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩℝℤℕℚℂ"
)
_RE_FUNC_OR_INTERVAL = re.compile(
    r"(?:[A-Za-z]\s*\([^)\u4e00-\u9fff]{1,24}\))"
    r"|(?:\[[^\]\u4e00-\u9fff]*[,，\-][^\]\u4e00-\u9fff]*\])"
    r"|(?:[A-Za-z]\s*[:：]\s*[A-Za-z\[ℝℤℕ])"
)
_RE_ISOLATED_MATH_VAR = re.compile(
    r"(?:^|[\u4e00-\u9fff，。、；：（\s])(?:[A-Za-z](?:_[A-Za-z0-9]|-1|[0-9])?|[A-Z]{2,3})(?=$|[\u4e00-\u9fff，。、；：）\s])"
)
_RE_PRIME_OR_DIFF = re.compile(r"[A-Za-z]['′]|[a-z]\s*d[xyzuvt]\b|d[xyzuvt]\b")
_RE_LATEX_INLINE = re.compile(r"\\\((.+?)\\\)", re.DOTALL)
_RE_LATEX_DISPLAY = re.compile(r"\\\[(.+?)\\\]", re.DOTALL)
_RE_TALL_MATH = re.compile(r"\\(?:frac|dfrac|tfrac|cfrac|sum|int|iint|iiint|prod|binom|begin\{)|\$\$")


def _absorb_vertical_math_fragments(
    assembled: list[tuple[list[WordSlot], list[tuple[int, float]]]],
    body_pitch_px: float,
) -> tuple[
    list[tuple[list[WordSlot], list[tuple[int, float]]]],
    list[tuple[float, float, float, float]],
    list[bool],
]:
    """Absorb orphan stacked math numerator/denominator fragments into their host physical line.

    RapidOCR often splits stacked inline fractions (e.g. `\\pi / 2`) into non-CJK boxes that
    vertically overlap or hug the interior/right-tail of the host line. Absorbing them removes
    spurious orphan lines and expands the host crop box so PaddleOCR-VL-1.6 sees the full fraction,
    while strictly preserving flush-left continuation lines (e.g. footnote wrap lines).
    """
    n = len(assembled)
    if n == 0:
        return [], [], []

    boxes: list[tuple[float, float, float, float]] = []
    texts: list[str] = []
    for words, _gaps in assembled:
        x0 = min(w.x0 for w in words)
        y0 = min(w.y0 for w in words)
        x1 = max(w.x1 for w in words)
        y1 = max(w.y1 for w in words)
        boxes.append((x0, y0, x1, y1))
        texts.append("".join(w.char for w in words))

    crop_boxes = list(boxes)
    has_vfrag = [False] * n
    absorbed: set[int] = set()

    # Pass 1: Non-CJK fragments horizontally nested inside a host line's interior (never flush-left!)
    for i in range(n):
        txt = texts[i]
        if len(txt) > 12 or any(_is_cjk_ideograph(c) for c in txt):
            continue
        x0, y0, x1, y1 = boxes[i]
        w = max(x1 - x0, 1.0)
        h = max(y1 - y0, 1.0)
        yc = 0.5 * (y0 + y1)

        best_host: int | None = None
        best_dist = float("inf")
        for j in range(n):
            if j == i or j in absorbed:
                continue
            hx0, hy0, hx1, hy1 = boxes[j]
            hw = max(hx1 - hx0, 1.0)
            if len(texts[j]) < len(txt) + 2 or hw < w:
                continue
            # Strictly inside host's horizontal interior (protects flush-left footnote wrap lines!)
            if x0 < hx0 + 0.40 * body_pitch_px or x1 > hx1 + 0.60 * body_pitch_px:
                continue
            hyc = 0.5 * (hy0 + hy1)
            v_ov = min(y1, hy1) - max(y0, hy0)
            v_gap = max(0.0, max(y0 - hy1, hy0 - y1))
            v_dist = abs(yc - hyc)
            if not (v_ov >= 0.10 * h or (v_gap <= 0.25 * body_pitch_px and v_dist <= 0.90 * body_pitch_px)):
                continue
            if v_dist < best_dist:
                best_dist = v_dist
                best_host = j

        if best_host is not None:
            absorbed.add(i)
            cx0, cy0, cx1, cy1 = crop_boxes[best_host]
            crop_boxes[best_host] = (min(cx0, x0), min(cy0, y0), max(cx1, x1), max(cy1, y1))
            has_vfrag[best_host] = True

    # Pass 2: Short non-CJK stacked fraction tail sitting directly adjacent horizontally to a host line
    # (e.g., `值域 R_{f^{-1}} =` followed by stacked `[-π/2, π/2]` at the exact same vertical band)
    for i in range(n):
        if i in absorbed:
            continue
        txt = texts[i]
        if len(txt) > 10 or any(_is_cjk_ideograph(c) for c in txt):
            continue
        x0, y0, x1, y1 = crop_boxes[i]
        w = max(x1 - x0, 1.0)
        h = max(y1 - y0, 1.0)
        if w > 6.5 * body_pitch_px:
            continue
        yc = 0.5 * (y0 + y1)

        best_host = None
        best_dist = float("inf")
        for j in range(n):
            if j == i or j in absorbed:
                continue
            hx0, hy0, hx1, hy1 = crop_boxes[j]
            hh = max(hy1 - hy0, 1.0)
            if len(texts[j]) < max(4, len(txt) + 2):
                continue
            # Horizontally inside or directly adjacent to the right tail of host's expanded crop box
            if not (hx0 + 0.40 * body_pitch_px <= x0 <= hx1 + 2.4 * body_pitch_px):
                continue
            hyc = 0.5 * (hy0 + hy1)
            v_ov = min(y1, hy1) - max(y0, hy0)
            v_dist = abs(yc - hyc)
            if (v_ov >= 0.35 * min(h, hh) or v_dist <= 0.65 * max(h, hh)) and v_dist < best_dist:
                best_dist = v_dist
                best_host = j

        if best_host is not None:
            absorbed.add(i)
            cx0, cy0, cx1, cy1 = crop_boxes[best_host]
            crop_boxes[best_host] = (min(cx0, x0), min(cy0, y0), max(cx1, x1), max(cy1, y1))
            has_vfrag[best_host] = True

    out_assembled = [assembled[i] for i in range(n) if i not in absorbed]
    out_crops = [crop_boxes[i] for i in range(n) if i not in absorbed]
    out_flags = [has_vfrag[i] for i in range(n) if i not in absorbed]
    return out_assembled, out_crops, out_flags


def _line_needs_formula_vl(
    raw_text: str,
    style_id: str,
    crop_h: float,
    body_pitch_px: float,
    has_vfrag: bool,
) -> tuple[bool, bool]:
    """Universal detector for lines containing mathematical notation needing LaTeX extraction.

    Returns `(needs_vl, is_display_only)`. Pure humanities prose returns `(False, False)`.
    """
    if style_id in {"header", "folio"}:
        return False, False
    s = raw_text.strip()
    if not s:
        return False, False

    cjk_count = sum(1 for c in s if _is_cjk_ideograph(c))
    has_alpha = any(c.isascii() and c.isalpha() for c in s)
    has_math_sym = any(c in _MATH_SYMBOLS for c in s)
    has_rel = any(c in "=<>^" for c in s)

    # Display-only formula line: no CJK prose, has math symbols/operators/letters (not a bare page/year number)
    if cjk_count == 0 and (has_math_sym or has_rel or (has_alpha and len(s) <= 45)):
        # Exclude plain ASCII bibliography/URL lines (mostly multi-letter English words)
        ascii_words = re.findall(r"[A-Za-z]{4,}", s)
        if not (len(ascii_words) >= 3 and not has_math_sym and not has_rel):
            return True, True

    if has_vfrag:
        return True, False
    if crop_h >= 1.55 * body_pitch_px and (has_alpha or has_math_sym or has_rel or any(c.isdigit() for c in s)):
        return True, False
    if has_math_sym or has_rel:
        return True, False
    if _RE_FUNC_OR_INTERVAL.search(s):
        return True, False
    if _RE_PRIME_OR_DIFF.search(s):
        return True, False
    if cjk_count >= 2 and _RE_ISOLATED_MATH_VAR.search(s):
        return True, False
    return False, False


def _normalize_vl_text(vl_text: str, *, is_display_only: bool = False) -> str:
    """Normalize PaddleOCR-VL-1.6 output into clean `$...$` / `$$...$$` BookProgram text."""
    text = " ".join(vl_text.replace("\r", "\n").split()).strip()
    if not text:
        return ""

    if is_display_only:
        inner = text
        for pat in (r"^\\\[(.+)\\\]$", r"^\$\$(.+)\$\$$", r"^\\\((.+)\\\)$", r"^\$(.+)\$$"):
            m = re.match(pat, inner, re.DOTALL)
            if m:
                inner = m.group(1).strip()
                break
        if inner and not any(_is_cjk_ideograph(c) for c in inner):
            return f"$${inner}$$"

    # Convert LaTeX \(...\) and \[...\] to $...$ and $$...$$
    text = _RE_LATEX_DISPLAY.sub(lambda m: f"$${m.group(1).strip()}$$", text)
    text = _RE_LATEX_INLINE.sub(lambda m: f"${m.group(1).strip()}$", text)

    # Convert VLM wavy/underline text-decoration markup inside math delimiters to clean semantic
    # `\uwave{...}` outside math (TeX renders true wavy underlines; native backend strips cleanly)
    text = re.sub(
        r"\$\s*\\uwave\{\\text\{([^{}]+)\}\}\s*\$",
        r"\\uwave{\1}",
        text,
    )
    text = re.sub(
        r"\$\s*\\uwave\{([^{}]+[\u4e00-\u9fff][^{}]*)\}\s*\$",
        r"\\uwave{\1}",
        text,
    )
    text = re.sub(
        r"\$\s*\\(?:uline|uuline|underline|emph)\{\\text\{([^{}]+)\}\}\s*\$",
        r"\1",
        text,
    )
    text = re.sub(
        r"\$\s*\\(?:uline|uuline|underline|emph)\{([^{}]+[\u4e00-\u9fff][^{}]*)\}\s*\$",
        r"\1",
        text,
    )
    text = re.sub(r"\\uwave\{\\text\{([^{}]+)\}\}", r"\\uwave{\1}", text)
    text = re.sub(r"\\(?:uline|uuline)\{\\text\{([^{}]+)\}\}", r"\1", text)
    text = re.sub(r"\\(?:uline|uuline)\{([^{}]+)\}", r"\1", text)

    # Normalize spaces directly between CJK characters and inline $ delimiters
    # (S6's native compositor inserts publisher-exact math_gap_em at CJK-math boundaries)
    text = re.sub(r"([\u4e00-\u9fff，。、；：（）《》「」])\s+(\$)", r"\1\2", text)
    text = re.sub(r"(\$)\s+([\u4e00-\u9fff，。、；：（）《》「」])", r"\1\2", text)
    return text.strip()


class _LazyLocalVL:
    """Lazy wrapper around LocalVL so weights load only when a math-bearing line actually occurs."""

    def __init__(self, model_dir: str | Path, cache_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        self.cache_dir = Path(cache_dir)
        self._instance: Any = None

    @property
    def available(self) -> bool:
        return (self.model_dir / "model.safetensors").is_file()

    def read(self, crop: Image.Image, prompt: str, *, max_new_tokens: int = 180) -> dict[str, Any]:
        if self._instance is None:
            from ..local_vl import LocalVL

            self._instance = LocalVL(self.model_dir, self.cache_dir)
        return self._instance.read(crop, prompt, max_new_tokens=max_new_tokens)


def _snap_style_block_baselines(
    decoded_pages: list[DecodedPage],
    spec: BookSpecV2,
) -> tuple[dict[int, dict[int, float]], list[BookException]]:
    """Universal closed-form block-centered uniform baseline snapping for ALL multi-line prose styles.

    Eliminates both open-loop cumulative drift crashes (e.g. mid-paragraph leading collapses) and
    unsnapped footnote/quote baseline jitter across any book, while respecting TeX-style tall-math
    clearances (`\\lineskip`) and structural breaks (headings, rules, display equations).
    """
    body_lead = spec.grid.leading_rule.leading_pt
    body_pt = spec.styles["body"].size.size_pt
    non_block_styles = {"header", "folio", "heading"}

    # Step 1: Infer book-wide uniform leading for EVERY non-body multi-line style
    # (covers footnote, quote, secondary, secondary_1, secondary_2, etc. universally!)
    style_dys: dict[str, list[float]] = {}
    seen_multi_styles: set[str] = set()
    for dp in decoded_pages:
        lines = sorted(dp.lines, key=lambda ln: ln.baseline_y_bp)
        rule_ys = [r.y_bp for r in dp.rules]
        for ln in lines:
            if ln.style_id not in non_block_styles:
                seen_multi_styles.add(ln.style_id)
        for i in range(1, len(lines)):
            prev, cur = lines[i - 1], lines[i]
            if prev.style_id != cur.style_id or cur.style_id in non_block_styles or cur.style_id == "body":
                continue
            if any(prev.baseline_y_bp < ry < cur.baseline_y_bp for ry in rule_ys):
                continue
            dy = cur.baseline_y_bp - prev.baseline_y_bp
            if 0.42 * body_lead <= dy <= 1.18 * body_lead:
                style_dys.setdefault(cur.style_id, []).append(dy)

    style_lead: dict[str, float] = {"body": body_lead}
    for st_id in seen_multi_styles:
        if st_id == "body":
            continue
        if style_dys.get(st_id):
            # Quantize to 0.1 pt for clean uniform publisher leading
            style_lead[st_id] = round(float(np.median(style_dys[st_id])), 1)
        elif st_id in spec.styles:
            style_lead[st_id] = round(spec.styles[st_id].size.size_pt * 1.22, 1)
        else:
            style_lead[st_id] = round(body_pt * 0.80 * 1.22, 1)

    # Step 2: Per page, group consecutive same-style lines using RAW dy and solve L1-optimal anchor y0*
    snapped_by_page: dict[int, dict[int, float]] = {}
    exceptions: list[BookException] = []

    for dp in decoded_pages:
        lines = sorted(dp.lines, key=lambda ln: ln.baseline_y_bp)
        rule_ys = [r.y_bp for r in dp.rules]
        page_snap: dict[int, float] = {}

        # Build contiguous runs of identical multi-line style (never crossing another style or a rule)
        runs: list[tuple[str, list[tuple[DecodedLine, int]]]] = []
        cur_style: str | None = None
        cur_run: list[tuple[DecodedLine, int]] = []

        for ln in lines:
            if ln.style_id in non_block_styles or ln.text.startswith("$$"):
                if cur_style is not None and cur_run:
                    runs.append((cur_style, cur_run))
                cur_style = None
                cur_run = []
                continue
            L = style_lead[ln.style_id]
            if not cur_run or cur_style != ln.style_id:
                if cur_style is not None and cur_run:
                    runs.append((cur_style, cur_run))
                cur_style = ln.style_id
                cur_run = [(ln, 0)]
                continue

            prev_ln, prev_k = cur_run[-1]
            raw_dy = ln.baseline_y_bp - prev_ln.baseline_y_bp
            crossed_rule = any(prev_ln.baseline_y_bp < ry < ln.baseline_y_bp for ry in rule_ys)
            tall_math = bool(_RE_TALL_MATH.search(prev_ln.text) or _RE_TALL_MATH.search(ln.text))

            step_k: int | None = None
            if not crossed_rule:
                if tall_math and raw_dy > 1.18 * L:
                    step_k = None
                elif 0.68 * L <= raw_dy <= 1.38 * L:
                    step_k = 1
                else:
                    k_est = round(raw_dy / L)
                    if k_est in (2, 3) and abs(raw_dy - k_est * L) <= 0.25 * L:
                        step_k = k_est

            if step_k is not None:
                cur_run.append((ln, prev_k + step_k))
            else:
                if ln.style_id == "body":
                    exceptions.append(
                        BookException(
                            exception_id=f"p{dp.page_number}:l{ln.line_index}:y_break",
                            kind="vertical_grid_reset",
                            scope=f"page:{dp.page_number}:line:{ln.line_index}",
                            parameters={
                                "baseline_y_bp": ln.baseline_y_bp,
                                "step_bp": round(raw_dy, 3),
                            },
                            dl_bits=12.0,
                        )
                    )
                if cur_style is not None and cur_run:
                    runs.append((cur_style, cur_run))
                cur_style = ln.style_id
                cur_run = [(ln, 0)]

        if cur_style is not None and cur_run:
            runs.append((cur_style, cur_run))

        for st_id, run in runs:
            L = style_lead[st_id]
            if len(run) == 1:
                page_snap[run[0][0].line_index] = round(run[0][0].baseline_y_bp, 3)
                continue
            # Closed-form L1-optimal block anchor: eliminates cumulative open-loop drift completely!
            y0_star = float(np.median([ln.baseline_y_bp - k * L for ln, k in run]))
            for ln, k in run:
                page_snap[ln.line_index] = round(y0_star + k * L, 3)

        snapped_by_page[dp.page_number] = page_snap

    return snapped_by_page, exceptions


def _crop_slot_density(
    ink_density: np.ndarray,
    slot: WordSlot,
    canvas_1x: int,
) -> np.ndarray:
    cx = 0.5 * (slot.x0 + slot.x1)
    cy = 0.5 * (slot.y0 + slot.y1)
    h, w = ink_density.shape
    cx = float(np.clip(cx, 1.0, w - 2.0))
    cy = float(np.clip(cy, 1.0, h - 2.0))
    patch = cv2.getRectSubPix(ink_density, (canvas_1x, canvas_1x), (cx, cy))
    return np.clip(patch.astype(np.float32), 0.0, 1.0)


_CIRCLED_NUMS = frozenset("①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳")


def _is_folio_text(text: str) -> bool:
    s = text.strip()
    if not s or len(s) > 10:
        return False
    has_digit = any(ch.isdigit() for ch in s)
    has_cjk = any(_is_cjk_ideograph(ch) for ch in s)
    return has_digit and not has_cjk


def _looks_like_heading_text(text: str) -> bool:
    s = text.strip()
    if not s or len(s) > 28 or s.endswith(("。", "，", "；", "：")):
        return False
    if not any(_is_cjk_ideograph(ch) for ch in s):
        return False
    # Universal Chinese heading numbering patterns: 第X章/节, 1. / 2. / 1.1, 一、/二、
    if s.startswith("第") and any(k in s[:6] for k in ("章", "节", "编", "篇", "讲")):
        return True
    if s[0].isdigit() and any(ch in s[:5] for ch in (".", "．", "、")):
        return True
    return bool(s[0] in "一二三四五六七八九十" and len(s) >= 2 and s[1] in "、.")


def _match_line_to_doclayout(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    doclayout_boxes: list[DocLayoutBox] | None,
) -> tuple[int | None, str | None]:
    """Find the best containing PP-DocLayoutV3 box for a physical text line."""
    if not doclayout_boxes:
        return None, None
    xc = 0.5 * (x0 + x1)
    yc = 0.5 * (y0 + y1)
    best_idx: int | None = None
    best_area = float("inf")
    for idx, db in enumerate(doclayout_boxes):
        bx0, by0, bx1, by1 = db.bbox_px
        if bx0 - 12.0 <= xc <= bx1 + 12.0 and by0 - 8.0 <= yc <= by1 + 8.0:
            area = max(1.0, (bx1 - bx0) * (by1 - by0))
            if area < best_area:
                best_area = area
                best_idx = idx
    if best_idx is None:
        return None, None
    return best_idx, doclayout_boxes[best_idx].label


def assign_block_styles(
    assembled: list[tuple[list[WordSlot], list[tuple[int, float]]]],
    raw_rules: list[tuple[float, float, float, float]],
    spec: BookSpecV2,
    body_pitch_px: float,
    page_height_px: int,
    margin_left_px: float,
    *,
    doclayout_boxes: list[DocLayoutBox] | None = None,
) -> list[tuple[str, float]]:
    """Universal top-down style assignment: Macro Page Zones -> Contiguous Blocks -> Uniform Block Style.

    Enforces book-level structural homogeneity: lines belonging to the same paragraph block or
    footnote zone always share ONE uniform font size, eliminating per-line OCR jitter misclassifications.
    """
    n = len(assembled)
    if n == 0:
        return []

    s = spec.scale_pt_per_px
    body_pt = spec.styles["body"].size.size_pt
    body_lead_px = spec.grid.leading_rule.leading_pt / s

    # Resolve canonical semantic style keys & sizes from BookSpecV2 (no book-specific hardcoding)
    smaller = sorted(
        [(k, st.size.size_pt) for k, st in spec.styles.items() if k != "body" and st.size.size_pt < 0.92 * body_pt],
        key=lambda kv: kv[1],
    )
    larger = sorted(
        [(k, st.size.size_pt) for k, st in spec.styles.items() if k != "body" and st.size.size_pt > 1.15 * body_pt],
        key=lambda kv: kv[1],
    )
    footnote_key, footnote_pt = smaller[0] if smaller else ("secondary", round(body_pt * 0.80, 3))
    quote_key, quote_pt = smaller[-1] if smaller else ("secondary", round(body_pt * 0.857, 3))
    header_key, header_pt = ("header", footnote_pt if smaller else round(body_pt * 0.82, 3))
    folio_key, folio_pt = ("folio", quote_pt if smaller else round(body_pt * 0.857, 3))
    heading_key, heading_pt = larger[0] if larger else ("heading", round(body_pt * 1.25, 3))

    # Precompute simple per-line geometry (+ PP-DocLayoutV3 semantic label when available)
    line_meta = []
    for idx, (words, _gaps) in enumerate(assembled):
        x0 = min(sl.x0 for sl in words)
        y0 = min(sl.y0 for sl in words)
        x1 = max(sl.x1 for sl in words)
        y1 = max(sl.y1 for sl in words)
        txt = "".join(sl.char for sl in words)
        dl_idx, dl_lbl = _match_line_to_doclayout(x0, y0, x1, y1, doclayout_boxes)
        line_meta.append(
            {
                "idx": idx,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "yc": 0.5 * (y0 + y1),
                "h": y1 - y0,
                "text": txt,
                "dl_idx": dl_idx,
                "dl_lbl": dl_lbl,
            }
        )

    assigned: dict[int, tuple[str, float]] = {}

    # Step 0: Direct PP-DocLayoutV3 structural anchors (zero fragile heuristics when available!)
    if doclayout_boxes:
        for lm in line_meta:
            lbl = lm["dl_lbl"]
            if lbl == "header":
                assigned[lm["idx"]] = (header_key, header_pt / s)
            elif lbl == "number":
                assigned[lm["idx"]] = (folio_key, folio_pt / s)
            elif lbl == "footnote":
                assigned[lm["idx"]] = (footnote_key, footnote_pt / s)
            elif lbl in {"doc_title", "paragraph_title"}:
                assigned[lm["idx"]] = (heading_key, heading_pt / s)

    # ------------------------------------------------------------------
    # Step 1: Macro Page Zones (Header, Folio, Footnote) via rules & layout geometry
    # ------------------------------------------------------------------
    top_rules = [r for r in raw_rules if r[1] < 0.16 * page_height_px]
    bottom_rules = [r for r in raw_rules if 0.42 * page_height_px <= r[1] <= 0.92 * page_height_px]

    # 1a. Header zone: any line above or inline with a top header rule, or isolated top-10% line
    if top_rules:
        y_hdr = max(r[1] for r in top_rules)
        for lm in line_meta:
            if lm["yc"] <= y_hdr + 0.55 * body_pitch_px:
                assigned[lm["idx"]] = (header_key, header_pt / s)
    elif n >= 2:
        lm0, lm1 = line_meta[0], line_meta[1]
        if lm0["yc"] < 0.10 * page_height_px and (lm1["yc"] - lm0["yc"]) >= 1.55 * body_lead_px:
            assigned[lm0["idx"]] = (header_key, header_pt / s)

    # 1b. Folio (page number) zone: bottom-most short numeric line separated from body/footnotes
    if n >= 2:
        last = line_meta[-1]
        prev = line_meta[-2]
        if (
            last["idx"] not in assigned
            and last["yc"] > 0.88 * page_height_px
            and _is_folio_text(last["text"])
            and (last["yc"] - prev["yc"]) >= 1.15 * body_lead_px
        ):
            assigned[last["idx"]] = (folio_key, folio_pt / s)

    # Estimate typical main-area CJK line height BEFORE validating footnote rules
    # (prevents mistaking a math plot x-axis or table border for a footnote separator!)
    prelim_main = [lm for lm in line_meta if lm["idx"] not in assigned]
    prelim_heights = [lm["h"] for lm in prelim_main if len(lm["text"]) >= 10]
    med_main_h = float(np.median(prelim_heights)) if prelim_heights else body_pitch_px

    # 1c. Footnote zone: lines below a lower horizontal rule ONLY when they exhibit footnote evidence
    # (circled markers, smaller glyph height, or tighter leading — never normal body below a diagram axis!)
    if bottom_rules:
        for r in sorted(bottom_rules, key=lambda x: x[1]):
            y_fn = r[1]
            below = [lm for lm in line_meta if lm["idx"] not in assigned and lm["yc"] > y_fn]
            if not below:
                continue
            has_circled = any(bool(lm["text"]) and lm["text"][0] in _CIRCLED_NUMS for lm in below)
            below_h = float(np.median([lm["h"] for lm in below if len(lm["text"]) >= 4] or [below[0]["h"]]))
            below_dys = [below[k]["yc"] - below[k - 1]["yc"] for k in range(1, len(below))]
            below_lead = float(np.median(below_dys)) if below_dys else body_lead_px
            is_smaller = below_h < 0.90 * med_main_h
            is_tighter = bool(below_dys) and below_lead < 0.88 * body_lead_px
            if has_circled or is_smaller or is_tighter:
                for lm in below:
                    assigned[lm["idx"]] = (footnote_key, footnote_pt / s)
                break

    main_meta = [lm for lm in line_meta if lm["idx"] not in assigned]
    main_heights = [lm["h"] for lm in main_meta if len(lm["text"]) >= 10]
    med_main_h = float(np.median(main_heights)) if main_heights else med_main_h

    # 1d. Rule-less footnote zone fallback (e.g., thin rule faded or omitted):
    # require explicit footnote markers (`①–⑳` or `*`/`†` note marker) so unmarked bottom
    # exercise/small_body or dense body lines are NEVER falsely stolen into footnotes!
    if not bottom_rules and len(main_meta) >= 4:
        fn_tail: list[int] = []
        j = len(main_meta) - 1
        has_any_marker = False
        while j >= 1:
            cur = main_meta[j]
            prv = main_meta[j - 1]
            dy = cur["yc"] - prv["yc"]
            starts_note = bool(cur["text"]) and (cur["text"][0] in _CIRCLED_NUMS or cur["text"][0] in "†‡")
            prv_starts_note = bool(prv["text"]) and (prv["text"][0] in _CIRCLED_NUMS or prv["text"][0] in "†‡")
            if starts_note or prv_starts_note:
                has_any_marker = True
            is_tight = dy < 0.84 * body_lead_px and cur["h"] < 0.92 * med_main_h
            if is_tight or (dy < 0.92 * body_lead_px and (starts_note or prv_starts_note)):
                if cur["idx"] not in fn_tail:
                    fn_tail.append(cur["idx"])
                if prv["idx"] not in fn_tail:
                    fn_tail.append(prv["idx"])
                j -= 1
            else:
                break
        fn_prose_lines = sum(
            1
            for idx_fn in fn_tail
            if len(line_meta[idx_fn]["text"]) >= 12
            or (bool(line_meta[idx_fn]["text"]) and line_meta[idx_fn]["text"][0] in _CIRCLED_NUMS)
        )
        if (
            has_any_marker
            and len(fn_tail) >= 2
            and fn_prose_lines >= 2
            and min(line_meta[i]["yc"] for i in fn_tail) > 0.55 * page_height_px
        ):
            for idx_fn in fn_tail:
                assigned[idx_fn] = (footnote_key, footnote_pt / s)

    # ------------------------------------------------------------------
    # Step 2: Segment Main Text Area into Contiguous Structural Blocks
    # ------------------------------------------------------------------
    rem = [lm for lm in line_meta if lm["idx"] not in assigned]
    if not rem:
        return [assigned[i] for i in range(n)]

    blocks: list[list[dict[str, Any]]] = [[rem[0]]]
    for k in range(1, len(rem)):
        prev_lm = rem[k - 1]
        cur_lm = rem[k]
        dy = cur_lm["yc"] - prev_lm["yc"]

        # Start a new block if there is clear vertical spacing (> 1.38 * body_leading)
        # OR a sustained transition into/out of a deeply indented quote block
        prev_indented = prev_lm["x0"] >= margin_left_px + 1.35 * body_pitch_px
        cur_indented = cur_lm["x0"] >= margin_left_px + 1.35 * body_pitch_px
        next_indented = (
            k + 1 < len(rem) and rem[k + 1]["x0"] >= margin_left_px + 1.35 * body_pitch_px
        )
        entering_quote = (not prev_indented) and cur_indented and next_indented and (dy > 1.05 * body_lead_px)
        exiting_quote = prev_indented and (not cur_indented) and len(blocks[-1]) >= 2 and all(
            b["x0"] >= margin_left_px + 1.2 * body_pitch_px for b in blocks[-1]
        )

        if dy > 1.38 * body_lead_px or entering_quote or exiting_quote:
            blocks.append([cur_lm])
        else:
            blocks[-1].append(cur_lm)

    # ------------------------------------------------------------------
    # Step 3: Assign ONE Uniform Style Per Block (Strict Block Homogeneity!)
    # ------------------------------------------------------------------
    for blk in blocks:
        if len(blk) >= 2:
            # Multi-line block: separate sustained-indent `quote`, flush-left smaller `small_body`
            # (e.g. textbook exercises/problem sets), and standard `body` purely from pitch & leading!
            dys = [blk[i]["yc"] - blk[i - 1]["yc"] for i in range(1, len(blk))]
            b_lead = float(np.median(dys))
            sustained_lefts = [lm["x0"] for lm in blk[1:]]
            # True sustained-indent quote requires wrapped continuation lines staying indented
            # (i.e., at least one indented line follows a near-full-width previous line, NOT just
            # consecutive short 1-line indented paragraphs like `2.(1) ...` / `成立。`!).
            max_line_w = max(lm["x1"] - lm["x0"] for lm in blk)
            has_wrapped_indent = any(
                (blk[i]["x0"] >= margin_left_px + 1.25 * body_pitch_px)
                and ((blk[i - 1]["x1"] - blk[i - 1]["x0"]) >= max(16.0 * body_pitch_px, 0.72 * max_line_w))
                for i in range(1, len(blk))
            )
            all_indented = (
                bool(sustained_lefts)
                and min(sustained_lefts) >= margin_left_px + 1.25 * body_pitch_px
                and has_wrapped_indent
            )
            b_h = float(np.median([lm["h"] for lm in blk]))
            # Measure true CJK horizontal pitch (immune to vertical OCR box padding!)
            blk_pitches: list[float] = []
            for lm in blk:
                ws = assembled[lm["idx"]][0]
                for wi in range(1, len(ws)):
                    a, b = ws[wi - 1], ws[wi]
                    if _is_cjk_ideograph(a.char) and _is_cjk_ideograph(b.char):
                        dx = 0.5 * (b.x0 + b.x1) - 0.5 * (a.x0 + a.x1)
                        aw = max(a.x1 - a.x0, 4.0)
                        if 0.72 * aw <= dx <= 1.45 * aw:
                            blk_pitches.append(float(dx))
            b_pitch = float(np.median(blk_pitches)) if len(blk_pitches) >= 3 else body_pitch_px
            is_smaller_block = (
                (b_pitch <= 0.90 * body_pitch_px and b_lead <= 0.95 * body_lead_px)
                or (b_lead <= 0.90 * body_lead_px and b_h <= 0.93 * med_main_h)
            )

            if all_indented and bool(smaller):
                style_pair = (quote_key, quote_pt / s)
            elif all_indented and b_h <= 0.95 * med_main_h:
                style_pair = ("quote", body_pitch_px)
            elif is_smaller_block:
                small_pt = quote_pt if smaller else (body_pt * 0.86)
                style_pair = ("small_body", small_pt / s)
            else:
                style_pair = ("body", body_pitch_px)
            for lm in blk:
                assigned[lm["idx"]] = style_pair
        else:
            # Isolated single-line block (separated by vertical whitespace above & below)
            lm = blk[0]
            # If PP-DocLayoutV3 explicitly classified this line as prose `text`, do NOT let a
            # short wrap word (e.g. `函数` above a display equation) get promoted into a heading!
            if lm["dl_lbl"] == "text":
                is_hdg = _looks_like_heading_text(lm["text"]) and not any(
                    c in "=<>∈→←≤≥" for c in lm["text"]
                )
            else:
                is_hdg = _looks_like_heading_text(lm["text"]) or (
                    len(lm["text"]) <= 22
                    and not lm["text"].endswith(("。", "，", "；", "="))
                    and not any(c in "=<>∈→←≤≥" for c in lm["text"])
                    and any(_is_cjk_ideograph(c) for c in lm["text"])
                    and lm["h"] >= 1.15 * med_main_h
                )
            ws = assembled[lm["idx"]][0]
            s_pitches = [
                0.5 * (ws[wi].x0 + ws[wi].x1) - 0.5 * (ws[wi - 1].x0 + ws[wi - 1].x1)
                for wi in range(1, len(ws))
                if _is_cjk_ideograph(ws[wi - 1].char) and _is_cjk_ideograph(ws[wi].char)
                and 0.72 * max(ws[wi - 1].x1 - ws[wi - 1].x0, 4.0)
                <= 0.5 * (ws[wi].x0 + ws[wi].x1) - 0.5 * (ws[wi - 1].x0 + ws[wi - 1].x1)
                <= 1.45 * max(ws[wi - 1].x1 - ws[wi - 1].x0, 4.0)
            ]
            s_pitch = float(np.median(s_pitches)) if len(s_pitches) >= 3 else body_pitch_px
            if is_hdg:
                assigned[lm["idx"]] = (heading_key, heading_pt / s)
            elif (s_pitch <= 0.90 * body_pitch_px or lm["h"] <= 0.88 * med_main_h) and len(lm["text"]) >= 6:
                small_pt = quote_pt if smaller else (body_pt * 0.86)
                assigned[lm["idx"]] = ("small_body", small_pt / s)
            else:
                assigned[lm["idx"]] = ("body", body_pitch_px)

    # Step 3b: Enforce strict per-paragraph homogeneity across PP-DocLayoutV3 `text` blocks!
    # A single paragraph detected by PP-DocLayoutV3 NEVER mixes `body` and `quote`/`secondary` lines:
    # if its continuation lines return to the left margin, the entire paragraph (including its
    # 2-em indented first line) is `body`; only sustained-indent boxes remain `quote`.
    if doclayout_boxes:
        by_dl: dict[int, list[dict[str, Any]]] = {}
        for lm in line_meta:
            if lm["dl_lbl"] == "text" and lm["dl_idx"] is not None:
                by_dl.setdefault(lm["dl_idx"], []).append(lm)
        for dl_lines in by_dl.values():
            if len(dl_lines) < 2:
                continue
            styles_in_box = {assigned[lm["idx"]][0] for lm in dl_lines if lm["idx"] in assigned}
            if "body" in styles_in_box and styles_in_box != {"body"}:
                # Preserve `small_body` if the majority of lines in this paragraph box are small_body
                if sum(1 for lm in dl_lines if assigned[lm["idx"]][0] == "small_body") > len(dl_lines) // 2:
                    small_pt = quote_pt if smaller else (body_pt * 0.86)
                    for lm in dl_lines:
                        assigned[lm["idx"]] = ("small_body", small_pt / s)
                else:
                    for lm in dl_lines:
                        assigned[lm["idx"]] = ("body", body_pitch_px)

    # Step 3c: Page-wide small_body homogeneity (prevents one exercise item with tall inline math
    # from jumping back to large `body` size when both neighbors above & below are `small_body`!)
    ordered_main = [lm for lm in line_meta if assigned.get(lm["idx"], ("", 0))[0] in {"body", "small_body"}]
    if len(ordered_main) >= 3:
        small_pt = quote_pt if smaller else (body_pt * 0.86)
        sb_count = sum(1 for lm in ordered_main if assigned[lm["idx"]][0] == "small_body")
        for k_m in range(1, len(ordered_main) - 1):
            cur_lm = ordered_main[k_m]
            if assigned[cur_lm["idx"]][0] != "body":
                continue
            prev_st = assigned[ordered_main[k_m - 1]["idx"]][0]
            next_st = assigned[ordered_main[k_m + 1]["idx"]][0]
            if prev_st == "small_body" and next_st == "small_body":
                assigned[cur_lm["idx"]] = ("small_body", small_pt / s)
            elif sb_count >= max(3, int(0.65 * len(ordered_main))):
                # Whole page is predominantly a small_body section (e.g. 总习题三): check CJK pitch
                ws = assembled[cur_lm["idx"]][0]
                ps = [
                    0.5 * (ws[wi].x0 + ws[wi].x1) - 0.5 * (ws[wi - 1].x0 + ws[wi - 1].x1)
                    for wi in range(1, len(ws))
                    if _is_cjk_ideograph(ws[wi - 1].char)
                    and _is_cjk_ideograph(ws[wi].char)
                    and 0.72 * max(ws[wi - 1].x1 - ws[wi - 1].x0, 4.0)
                    <= 0.5 * (ws[wi].x0 + ws[wi].x1) - 0.5 * (ws[wi - 1].x0 + ws[wi - 1].x1)
                    <= 1.45 * max(ws[wi - 1].x1 - ws[wi - 1].x0, 4.0)
                ]
                if not ps or float(np.median(ps)) <= 0.94 * body_pitch_px:
                    assigned[cur_lm["idx"]] = ("small_body", small_pt / s)

    return [assigned[i] for i in range(n)]


def _decode_line_slots(
    words: list[WordSlot],
    ink_density: np.ndarray,
    scorer: RenderCompareScorer,
    size_px: float,
    *,
    force_expand: bool = False,
    outlier_boxes: list[tuple[float, float, float, float]] | None = None,
) -> tuple[str, list[SlotEdit], list[dict[str, Any]]]:
    """Grid-constrained forward-domain render-and-compare decoding over line character slots."""
    chars_out: list[str] = []
    edits: list[SlotEdit] = []
    uncertain: list[dict[str, Any]] = []
    n = len(words)
    cjk_count = sum(1 for w in words if _is_cjk_ideograph(w.char))
    is_cjk_line = cjk_count >= max(2, n // 3)

    def _local_cjk_punct_context(i: int, ch: str) -> bool:
        """True only when immediate neighbors indicate Chinese fullwidth punctuation, not math/ASCII."""
        prev_c = words[i - 1].char if i > 0 else ""
        next_c = words[i + 1].char if i + 1 < n else ""
        prev_cjk = _is_cjk_ideograph(prev_c) or prev_c in "）》」』”’"
        next_cjk = _is_cjk_ideograph(next_c) or next_c in "（《「『“‘"
        if ch in (",", ".", ":", ";", "?", "!"):
            # Chinese prose punctuation when adjacent to CJK on either side (e.g. "x^2,合理", "N,当"),
            # while protecting decimals (3.14), ratios (1:2), and math tuples (a, b).
            is_math_num = (prev_c.isdigit() and next_c.isdigit()) or (
                prev_c.isascii() and prev_c.isalpha() and next_c.isascii() and next_c.isalpha()
            )
            return (prev_cjk or next_cjk) and not is_math_num
        if ch == "(":
            return next_cjk
        if ch == ")":
            return prev_cjk
        if ch == "-":
            # Never turn math minus (x - A) into em-dash; require wide slot or CJK neighbors
            return prev_cjk and next_cjk
        return False

    for idx, w in enumerate(words):
        if w.char.isspace():
            chars_out.append(w.char)
            continue
        # Check if this slot overlaps an S4 atlas outlier
        is_outlier = False
        if outlier_boxes:
            cx, cy = 0.5 * (w.x0 + w.x1), 0.5 * (w.y0 + w.y1)
            for ox0, oy0, ox1, oy1 in outlier_boxes:
                if ox0 - 2 <= cx <= ox1 + 2 and oy0 - 2 <= cy <= oy1 + 2:
                    is_outlier = True
                    break

        is_cjk_punct_ctx = (
            is_cjk_line
            and (w.char in HALF_TO_FULL_PUNCT or w.char in PERIOD_CHARS)
            and _local_cjk_punct_context(idx, w.char)
        )
        expand = force_expand or is_outlier or (w.conf < 0.96)
        need_check = expand or is_cjk_punct_ctx
        if not need_check:
            chars_out.append(w.char)
            continue

        patch = _crop_slot_density(ink_density, w, scorer.canvas_1x)
        atlas_nbrs = scorer.nearest_atlas_chars(patch, top_k=5) if expand else None
        # Only offer half->full punctuation candidate when local context is genuinely Chinese prose
        cands = slot_candidates(
            w.char,
            w.conf,
            is_cjk_context=is_cjk_punct_ctx,
            force_expand=expand,
            atlas_neighbors=atlas_nbrs,
        )
        if not is_cjk_punct_ctx and w.char in HALF_TO_FULL_PUNCT:
            full_eq = HALF_TO_FULL_PUNCT[w.char]
            cands = [c for c in cands if c != full_eq]
        if not is_cjk_punct_ctx and w.char in PERIOD_CHARS:
            cands = [c for c in cands if c == w.char]
        if len(cands) <= 1:
            chars_out.append(w.char)
            continue

        # Estimate slot horizontal space (distance to next char if adjacent, else bbox width)
        slot_w = w.x1 - w.x0
        if idx + 1 < n:
            next_gap = words[idx + 1].x0 - w.x0
            if 0.35 * size_px <= next_gap <= 1.35 * size_px:
                slot_w = max(slot_w, next_gap)

        # Score each candidate: OCR log-prior + forward-degraded pixel score
        ocr_p = max(0.05, min(0.995, w.conf))
        scored: list[tuple[float, float, str]] = []
        for cand in cands:
            pix = scorer.score_candidate(
                patch, cand, size_px=size_px, slot_width_px=slot_w, is_cjk_context=is_cjk_punct_ctx
            )
            if cand == w.char:
                ocr_prior = 0.14 * math.log(ocr_p / (1.0 - ocr_p)) / 4.0
            else:
                ocr_prior = 0.0
            if is_cjk_punct_ctx and cand == HALF_TO_FULL_PUNCT.get(w.char):
                ocr_prior = 0.06
            total = pix + ocr_prior
            scored.append((total, pix, cand))

        scored.sort(key=lambda t: -t[0])
        best_tot, best_pix, best_ch = scored[0]
        orig_entry = next(t for t in scored if t[2] == w.char)
        orig_tot, orig_pix, _ = orig_entry

        # Require a tangible margin AND a credible absolute visual fit before mutating text
        if is_cjk_punct_ctx:
            min_gain = 0.04
            min_abs_pix = -0.10
        elif w.conf < 0.85:
            min_gain = 0.03
            min_abs_pix = 0.30
        else:
            min_gain = 0.08
            min_abs_pix = 0.40
        if best_ch != w.char and (best_tot - orig_tot) >= min_gain and best_pix >= min_abs_pix:
            edits.append(
                SlotEdit(
                    slot_index=idx,
                    before=w.char,
                    after=best_ch,
                    ocr_conf=round(w.conf, 4),
                    score_before=round(orig_pix, 4),
                    score_after=round(best_pix, 4),
                    reason=(
                        "fullwidth_punct"
                        if w.char in HALF_TO_FULL_PUNCT
                        else ("atlas_outlier" if is_outlier else "render_compare")
                    ),
                )
            )
            if best_ch:
                chars_out.append(best_ch)
        else:
            chars_out.append(w.char)

        # Flag low-margin uncertain slots for review queue
        if len(scored) >= 2 and (scored[0][0] - scored[1][0]) < 0.04 and w.conf < 0.85:
            uncertain.append(
                {
                    "slot_index": idx,
                    "top1": scored[0][2],
                    "top2": scored[1][2],
                    "margin": round(scored[0][0] - scored[1][0], 4),
                    "ocr_conf": round(w.conf, 4),
                }
            )

    return "".join(chars_out), edits, uncertain


def decode_page_array(
    gray: np.ndarray,
    page_number: int,
    spec: BookSpecV2,
    scorer: RenderCompareScorer,
    *,
    raw_boxes_override: list[RawLineBox] | None = None,
    outlier_boxes: list[tuple[float, float, float, float]] | None = None,
    deskew: bool = True,
    vl_runner: Any = None,
    assets_dir: str | Path | None = None,
    vlm_config: Any = None,
    rgb: np.ndarray | None = None,
    source_pdf_path: str | Path | None = None,
) -> DecodedPage:
    """Run S5 non-text segmentation, physical line assembly, render-and-compare decoding, and layout checks."""
    skew = _estimate_skew_deg(gray) if (deskew and raw_boxes_override is None) else 0.0
    work = _rotate_gray(gray, skew) if abs(skew) >= 0.08 else gray
    work_rgb: np.ndarray | None = (
        (_rotate_rgb(rgb, skew) if abs(skew) >= 0.08 else rgb)
        if (rgb is not None and rgb.shape[:2] == gray.shape[:2])
        else None
    )
    h, w = work.shape
    s = spec.scale_pt_per_px
    body_pt = spec.styles["body"].size.size_pt
    body_pitch_px = body_pt * (1.0 + spec.styles["body"].tracking_em) / s

    # Expected full-line text width in bp from BookSpecV2
    margins = spec.margins_odd_pt if (page_number % 2 == 1) else spec.margins_even_pt
    if margins is None:
        margins = spec.margins_odd_pt or spec.margins_even_pt
    full_width_bp = (
        (margins[1] - margins[0]) if margins is not None else spec.grid.n_chars * body_pt
    )
    margin_left_bp = margins[0] if margins is not None else 50.0
    margin_right_bp = margins[1] if margins is not None else (margin_left_bp + full_width_bp)

    # Normalized ink density for render-and-compare crops
    paper = float(np.percentile(work, 92))
    ink = min(scorer.degradation.ink_level, paper - 30.0)
    span_t = max(paper - ink, 25.0)
    ink_density = np.clip((paper - work.astype(np.float32)) / span_t, 0.0, 1.0)

    # Stage 0.5: Run PP-DocLayoutV3 once to get BOTH non-text regions AND semantic paragraph/title boxes
    if raw_boxes_override is None:
        nontext_regions, doclayout_boxes = detect_page_layout_and_nontext(
            work,
            body_pitch_px=body_pitch_px,
            margin_left_px=margin_left_bp / s,
            margin_right_px=margin_right_bp / s,
            work_rgb=work_rgb,
        )
        # Lazy RGB upgrade: ONLY load native RGB when the page actually contains a graphic region!
        if (
            work_rgb is None
            and source_pdf_path is not None
            and any(r.kind in {"vector_diagram", "photo"} for r in nontext_regions)
        ):
            raw_rgb = load_native_page_rgb(source_pdf_path, page_number, target_shape=gray.shape[:2])
            if raw_rgb is not None:
                work_rgb = _rotate_rgb(raw_rgb, skew) if abs(skew) >= 0.08 else raw_rgb
                roi_band = work[int(0.08 * h) : int(0.92 * h), int(0.05 * w) : int(0.95 * w)]
                otsu_t, _ = cv2.threshold(roi_band, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
                bw_ref = (work <= otsu_t).astype(np.uint8) * 255
                for reg in nontext_regions:
                    if reg.kind in {"vector_diagram", "photo"}:
                        gk, fill, mid, has_c, is_ht, dot_d = _classify_graphic_kind(
                            work, bw_ref, reg.bbox_px, work_rgb=work_rgb
                        )
                        reg.kind = gk
                        reg.ink_fill = fill
                        reg.midtone_ratio = mid
                        reg.has_color = has_c
                        reg.is_halftone = is_ht
                        reg.halftone_dot_density = dot_d
    else:
        nontext_regions, doclayout_boxes = [], []

    raw_boxes = raw_boxes_override if raw_boxes_override is not None else _extract_ocr_boxes(work)
    if nontext_regions:
        filtered_raw: list[RawLineBox] = []
        for box in raw_boxes:
            bxc = 0.5 * (box.x0 + box.x1)
            byc = 0.5 * (box.y0 + box.y1)
            box_area = max(1.0, (box.x1 - box.x0) * (box.y1 - box.y0))
            inside_nt = False
            for r in nontext_regions:
                rx0, ry0, rx1, ry1 = r.bbox_px
                if (rx0 - 4 <= bxc <= rx1 + 4) and (ry0 - 4 <= byc <= ry1 + 4):
                    inside_nt = True
                    break
                iw = max(0.0, min(box.x1, rx1 + 4) - max(box.x0, rx0 - 4))
                ih = max(0.0, min(box.y1, ry1 + 4) - max(box.y0, ry0 - 4))
                if (iw * ih) / box_area >= 0.35:
                    inside_nt = True
                    break
            if not inside_nt:
                filtered_raw.append(box)
        raw_boxes = filtered_raw

    fragments = source_fragments(raw_boxes, s)
    assembled_raw = assemble_physical_lines(raw_boxes, body_pitch_px=body_pitch_px)
    assembled, crop_boxes_px, has_vfrag_flags = _absorb_vertical_math_fragments(
        assembled_raw, body_pitch_px=body_pitch_px
    )

    # Detect horizontal rules BEFORE style assignment so header/footnote zones are anchored structurally!
    raw_line_boxes_px = [
        (
            min(sl.x0 for sl in words),
            min(sl.y0 for sl in words),
            max(sl.x1 for sl in words),
            max(sl.y1 for sl in words),
        )
        for words, _gaps in assembled
        if words
    ]
    raw_rules = detect_horizontal_rules_px(work, body_pitch_px, raw_line_boxes_px)
    # Exclude rules belonging to detected tables/diagrams so they never trigger false footnote splits!
    if nontext_regions and raw_rules:
        raw_rules = [
            rr
            for rr in raw_rules
            if not any(
                (r.bbox_px[1] - 12 <= rr[1] <= r.bbox_px[3] + 12)
                and (min(rr[2], r.bbox_px[2]) - max(rr[0], r.bbox_px[0]) > 0.25 * (rr[2] - rr[0]))
                for r in nontext_regions
            )
        ]

    # Top-down block-homogeneous style assignment (anchored by PP-DocLayoutV3 when available!)
    block_styles = assign_block_styles(
        assembled,
        raw_rules=raw_rules,
        spec=spec,
        body_pitch_px=body_pitch_px,
        page_height_px=h,
        margin_left_px=margin_left_bp / s,
        doclayout_boxes=doclayout_boxes or None,
    )

    decoded_lines: list[DecodedLine] = []
    reviews: list[ReviewItem] = []

    for l_idx, (words, gaps_px) in enumerate(assembled):
        if not words:
            continue
        raw_text = "".join(sl.char for sl in words)
        style_id, size_px = block_styles[l_idx]
        cx0, cy0, cx1, cy1 = crop_boxes_px[l_idx]
        crop_h = cy1 - cy0
        has_vfrag = has_vfrag_flags[l_idx]

        x0_px = min(sl.x0 for sl in words)
        y0_px = min(sl.y0 for sl in words)
        x1_px = max(sl.x1 for sl in words)
        y1_px = max(sl.y1 for sl in words)

        # Optional PaddleOCR-VL-1.6 math-line extraction (runs ONLY on formula-bearing lines)
        used_vl = False
        is_display_formula = False
        dec_text = raw_text
        edits: list[SlotEdit] = []
        uncertain: list[dict[str, Any]] = []
        line_gaps_px = list(gaps_px)

        if vl_runner is not None:
            # Measure true vertical ink extent ONLY on normal prose lines (never tight footnotes/headers!)
            # so tall symbols like `∫`, `∑`, or stacked fractions trigger VL even if RapidOCR drops `∫`!
            eff_crop_h = crop_h
            if style_id in {"body", "small_body", "quote"}:
                probe_y0 = max(0, math.floor(cy0 - 0.34 * body_pitch_px))
                probe_y1 = min(h, math.ceil(cy1 + 0.34 * body_pitch_px))
                # Clamp tall-ink probe against adjacent physical lines so tightly spaced
                # small_body/note paragraphs never bridge into neighboring lines!
                for o_idx, (o_words, _o_gaps) in enumerate(assembled):
                    if o_idx == l_idx or not o_words:
                        continue
                    ox0, oy0, ox1, oy1 = crop_boxes_px[o_idx]
                    if min(cx1, ox1) - max(cx0, ox0) > 0.15 * min(cx1 - cx0, ox1 - ox0):
                        if oy1 <= cy0 + 2.0:
                            probe_y0 = max(probe_y0, math.floor(0.5 * (oy1 + cy0)))
                        elif oy0 >= cy1 - 2.0:
                            probe_y1 = min(probe_y1, math.ceil(0.5 * (cy1 + oy0)))
                probe_x0 = max(0, math.floor(cx0))
                probe_x1 = min(w, math.ceil(cx1))
                ink_strip = ink_density[probe_y0:probe_y1, probe_x0:probe_x1]
                if ink_strip.size > 0:
                    row_has = (ink_strip >= 0.40).sum(axis=1) >= 2
                    ys_ink = np.nonzero(row_has)[0]
                    if len(ys_ink) >= 2:
                        ink_h = float(ys_ink[-1] - ys_ink[0] + 1)
                        if ink_h >= 1.55 * body_pitch_px:
                            eff_crop_h = max(eff_crop_h, ink_h)
                            cy0 = min(cy0, float(probe_y0 + int(ys_ink[0])))
                            cy1 = max(cy1, float(probe_y0 + int(ys_ink[-1]) + 1))
            needs_vl, is_disp = _line_needs_formula_vl(
                raw_text, style_id, eff_crop_h, body_pitch_px, has_vfrag
            )
            if needs_vl:
                pad_x = max(10, round(0.40 * body_pitch_px))
                pad_y = max(8, round(0.28 * body_pitch_px))
                rx0 = max(0, math.floor(cx0) - pad_x)
                ry0 = max(0, math.floor(cy0) - pad_y)
                rx1 = min(w, math.ceil(cx1) + pad_x)
                ry1 = min(h, math.ceil(cy1) + pad_y)
                # Clamp VL crop against adjacent physical lines (vertical AND horizontal siblings!)
                # so close lines or 2-column exercise items never bleed into each other's VL crop.
                for o_idx, (o_words, _o_gaps) in enumerate(assembled):
                    if o_idx == l_idx or not o_words:
                        continue
                    ox0, oy0, ox1, oy1 = crop_boxes_px[o_idx]
                    h_ov = min(cx1, ox1) - max(cx0, ox0)
                    v_ov = min(cy1, oy1) - max(cy0, oy0)
                    if h_ov > 0.15 * min(cx1 - cx0, ox1 - ox0):
                        if oy1 <= cy0 + 2.0:
                            ry0 = max(ry0, math.floor(0.5 * (oy1 + cy0)))
                        elif oy0 >= cy1 - 2.0:
                            ry1 = min(ry1, math.ceil(0.5 * (cy1 + oy0)))
                    elif v_ov > 0.25 * min(cy1 - cy0, oy1 - oy0):
                        if ox1 <= cx0 + 2.0:
                            rx0 = max(rx0, math.floor(0.5 * (ox1 + cx0)))
                        elif ox0 >= cx1 - 2.0:
                            rx1 = min(rx1, math.ceil(0.5 * (cx1 + ox0)))
                if rx1 > rx0 + 4 and ry1 > ry0 + 4:
                    pil_crop = Image.fromarray(work[ry0:ry1, rx0:rx1])
                    prompt = "Formula Recognition:" if is_disp else "OCR:"
                    try:
                        vl_resp = vl_runner.read(pil_crop, prompt)
                        vl_norm = _normalize_vl_text(
                            str(vl_resp.get("text", "")), is_display_only=is_disp
                        )
                    except (OSError, RuntimeError, ValueError):
                        vl_norm = ""
                    if vl_norm:
                        orig_cjk = sum(1 for c in raw_text if _is_cjk_ideograph(c))
                        new_cjk = sum(1 for c in vl_norm if _is_cjk_ideograph(c))
                        # Guard against VL dropping a prose line OR accidentally reading multiple neighboring CJK lines!
                        not_truncated = orig_cjk < 4 or new_cjk >= int(0.45 * orig_cjk)
                        not_multiline_bleed = not (orig_cjk >= 6 and new_cjk >= int(1.65 * orig_cjk) and "$" not in vl_norm)
                        if not_truncated and not_multiline_bleed:
                            dec_text = vl_norm
                            used_vl = True
                            is_display_formula = dec_text.startswith("$$") and dec_text.endswith("$$")
                            # Preserve early leading prefix gap (e.g. after `例1`/`解`) even when VL rewrote math!
                            if not is_display_formula and line_gaps_px:
                                kept_lead = [
                                    (gi, gg)
                                    for gi, gg in line_gaps_px
                                    if 1 <= gi <= 6 and gg >= 0.55 * body_pitch_px
                                ]
                                line_gaps_px = kept_lead[:1]
                            else:
                                line_gaps_px = []

        if not used_vl:
            # First pass: grid-constrained render-and-compare decoding
            dec_text, edits, uncertain = _decode_line_slots(
                words,
                ink_density,
                scorer,
                size_px=size_px,
                force_expand=False,
                outlier_boxes=outlier_boxes,
            )

        # Pixel-level inline wavy-underline (`\uwave`) detection directly from scan pixels
        # (independent of whether OCR/VL happened to emit `\uwave{...}` markup!)
        if style_id in {"body", "small_body", "quote"} and not is_display_formula:
            next_y0_px = (
                min(sl.y0 for sl in assembled[l_idx + 1][0])
                if (l_idx + 1 < len(assembled) and assembled[l_idx + 1][0])
                else None
            )
            uw_spans = detect_line_underlines(
                ink_density,
                words,
                body_pitch_px=body_pitch_px,
                next_line_y0_px=next_y0_px,
            )
            if uw_spans:
                dec_text = inject_wavy_underlines_into_text(dec_text, uw_spans)

        raw_x_bp = min(x0_px, cx0) * s if used_vl else x0_px * s
        raw_x1_bp = max(x1_px, cx1) * s if used_vl else x1_px * s
        width_bp = raw_x1_bp - raw_x_bp
        if is_display_formula:
            # Center display formula math axis cleanly onto the scanned box vertical midpoint
            baseline_y_bp = 0.5 * (cy0 + cy1) * s + 0.25 * body_pt
        else:
            # CJK baseline sits ~0.86 of host line box height from top (unaffected by absorbed fractions!)
            baseline_y_bp = (y0_px + 0.86 * (y1_px - y0_px)) * s

        # Universal margin snapping for body lines (eliminates left-edge OCR jitter!)
        x_bp = raw_x_bp
        is_indent = False
        is_flush_left = False
        if style_id == "body" and not is_display_formula and margins is not None:
            if abs(raw_x_bp - margin_left_bp) <= 0.70 * body_pt:
                x_bp = margin_left_bp
                is_flush_left = True
            elif abs(raw_x_bp - (margin_left_bp + 2.0 * body_pt)) <= 0.80 * body_pt:
                x_bp = margin_left_bp + 2.0 * body_pt
                is_indent = True
        else:
            is_indent = abs(raw_x_bp - (margin_left_bp + 2.0 * body_pt)) <= 0.75 * body_pt
            is_flush_left = abs(raw_x_bp - margin_left_bp) <= 0.75 * body_pt

        expected_w = margin_right_bp - x_bp
        # A body line is justified if it starts at flush-left or 2-em indent AND reaches the right margin
        reaches_right = abs(raw_x1_bp - margin_right_bp) <= 1.15 * body_pt
        has_inline_latex = "$" in dec_text
        is_full_line = (
            style_id == "body"
            and not is_display_formula
            and not line_gaps_px
            and (is_flush_left or is_indent)
            and reaches_right
            and (
                (width_bp >= 0.72 * full_width_bp)
                if has_inline_latex
                else (len(dec_text) >= 12)
            )
        )

        layout_ok = True
        width_res_em = 0.0
        target_w: float | None = expected_w if is_full_line else None

        # Step 3: S6 Publisher Layout-Consistency Check + Targeted Re-decoding (skip for LaTeX lines)
        if is_full_line and target_w is not None and not has_inline_latex and not used_vl:
            an = measure_line_layout(
                dec_text,
                body_pt,
                profile_name=spec.punctuation_profile,
                target_width_bp=target_w,
            )
            layout_ok = an.layout_consistent
            width_res_em = an.width_residual_em

            if not layout_ok:
                # Layout inconsistency detected! Force-expand ALL slots on this line
                dec_text2, edits2, uncertain2 = _decode_line_slots(
                    words,
                    ink_density,
                    scorer,
                    size_px=size_px,
                    force_expand=True,
                    outlier_boxes=outlier_boxes,
                )
                an2 = measure_line_layout(
                    dec_text2,
                    body_pt,
                    profile_name=spec.punctuation_profile,
                    target_width_bp=target_w,
                )
                if abs(an2.width_residual_em) <= abs(an.width_residual_em) + 0.05:
                    dec_text, edits, uncertain = dec_text2, edits2, uncertain2
                    layout_ok = an2.layout_consistent
                    width_res_em = an2.width_residual_em

                if not layout_ok:
                    reviews.append(
                        ReviewItem(
                            page_number=page_number,
                            line_index=l_idx,
                            reason="layout_inconsistency",
                            text=dec_text,
                            details={
                                "width_residual_em": width_res_em,
                                "target_width_bp": round(target_w, 2),
                            },
                        )
                    )

        for u in uncertain:
            reviews.append(
                ReviewItem(
                    page_number=page_number,
                    line_index=l_idx,
                    reason="low_margin_slot",
                    text=dec_text,
                    details=u,
                )
            )

        gaps_bp = [(idx, round(g * s, 3)) for idx, g in line_gaps_px]
        sb_x0, sb_y0, sb_x1, sb_y1 = crop_boxes_px[l_idx] if used_vl else (x0_px, y0_px, x1_px, y1_px)
        dl_idx, dl_lbl = _match_line_to_doclayout(x0_px, y0_px, x1_px, y1_px, doclayout_boxes or None)
        decoded_lines.append(
            DecodedLine(
                line_index=l_idx,
                style_id=style_id,
                ocr_raw_text=raw_text,
                text=dec_text,
                x_bp=round(x_bp, 3),
                baseline_y_bp=round(baseline_y_bp, 3),
                width_bp=round(width_bp, 3),
                source_bbox_bp=(
                    round(sb_x0 * s, 3),
                    round(sb_y0 * s, 3),
                    round(sb_x1 * s, 3),
                    round(sb_y1 * s, 3),
                ),
                justified=is_full_line,
                target_width_bp=round(target_w, 3) if target_w is not None else None,
                explicit_gaps=gaps_bp,
                layout_consistent=layout_ok,
                width_residual_em=round(width_res_em, 4),
                layout_block_id=dl_idx,
                layout_label=dl_lbl,
                edits=edits,
            )
        )

    # Reconstruct detected non-text regions (tables, pure-vector diagrams, photos) and attach captions/notes
    nontext_out: list[dict[str, Any]] = []
    if nontext_regions:
        consumed_line_ids: set[int] = set()
        deferred_consumed_ids: set[int] = set()
        re_tbl_cap = re.compile(r"^(?:表|Table)\s*[\d一二三四五六七八九十]")
        re_fig_cap = re.compile(r"^(?:图|Figure|Fig\.?)\s*[\d一二三四五六七八九十]")
        re_tbl_note = re.compile(r"^(?:资料来源|来源|注\s*[：:]|说明\s*[：:])")
        out_assets = Path(assets_dir) if assets_dir is not None else None

        for reg in nontext_regions:
            rx0_bp, ry0_bp, rx1_bp, ry1_bp = (v * s for v in reg.bbox_px)
            cap_text = ""
            note_text = ""

            if reg.kind == "display_formula":
                # Recognize whole multi-line display formula (e.g. piecewise `\begin{cases}` / arrays)
                # as ONE intact unit via PaddleOCR-VL-1.6!
                fx0 = max(0, math.floor(reg.bbox_px[0]) - 10)
                fy0 = max(0, math.floor(reg.bbox_px[1]) - 10)
                fx1 = min(w, math.ceil(reg.bbox_px[2]) + 10)
                fy1 = min(h, math.ceil(reg.bbox_px[3]) + 10)
                if vl_runner is not None and fx1 > fx0 + 4 and fy1 > fy0 + 4:
                    f_crop = Image.fromarray(work[fy0:fy1, fx0:fx1])
                    try:
                        f_resp = vl_runner.read(f_crop, "Formula Recognition:", max_new_tokens=384)
                        f_norm = _normalize_vl_text(str(f_resp.get("text", "")), is_display_only=True)
                    except (OSError, RuntimeError, ValueError):
                        f_norm = ""
                    if f_norm:
                        decoded_lines.append(
                            DecodedLine(
                                line_index=len(decoded_lines),
                                style_id="body",
                                ocr_raw_text=f_norm,
                                text=f_norm,
                                x_bp=round(rx0_bp, 3),
                                baseline_y_bp=round(0.5 * (ry0_bp + ry1_bp) + 0.25 * body_pt, 3),
                                width_bp=round(rx1_bp - rx0_bp, 3),
                                source_bbox_bp=(
                                    round(rx0_bp, 3),
                                    round(ry0_bp, 3),
                                    round(rx1_bp, 3),
                                    round(ry1_bp, 3),
                                ),
                                justified=False,
                                target_width_bp=None,
                            )
                        )
                continue

            if reg.kind == "table":
                # Table caption: short line immediately above the table
                cap_bbox: tuple[float, float, float, float] | None = None
                note_bbox: tuple[float, float, float, float] | None = None
                for ln in decoded_lines:
                    if ln.line_index in consumed_line_ids or ln.style_id in {"header", "folio"}:
                        continue
                    gap_above = ry0_bp - ln.baseline_y_bp
                    if 0.0 <= gap_above <= 2.4 * body_pt and re_tbl_cap.match(ln.text.strip()):
                        cap_text = format_text_with_explicit_gaps(
                            ln.text.strip(), ln.explicit_gaps, min_gap_bp=0.65 * body_pt
                        )
                        cap_bbox = tuple(round(float(v), 2) for v in ln.source_bbox_bp)
                        consumed_line_ids.add(ln.line_index)
                        break
                # Table source note: tight block immediately below the table starting with 资料来源/注：
                note_lines: list[DecodedLine] = []
                for ln in sorted(decoded_lines, key=lambda x: x.baseline_y_bp):
                    if ln.line_index in consumed_line_ids or ln.style_id in {"header", "folio"}:
                        continue
                    if not note_lines:
                        gap_below = ln.baseline_y_bp - ry1_bp
                        if 0.0 <= gap_below <= 2.2 * body_pt and re_tbl_note.match(ln.text.strip()):
                            note_lines.append(ln)
                    else:
                        dy_n = ln.baseline_y_bp - note_lines[-1].baseline_y_bp
                        if 0.0 < dy_n <= 1.15 * body_pt * 1.25:
                            note_lines.append(ln)
                        else:
                            break
                if note_lines:
                    note_text = "".join(nl.text.strip() for nl in note_lines)
                    note_bbox = (
                        round(min(float(nl.source_bbox_bp[0]) for nl in note_lines), 2),
                        round(min(float(nl.source_bbox_bp[1]) for nl in note_lines), 2),
                        round(max(float(nl.source_bbox_bp[2]) for nl in note_lines), 2),
                        round(max(float(nl.source_bbox_bp[3]) for nl in note_lines), 2),
                    )
                    for nl in note_lines:
                        consumed_line_ids.add(nl.line_index)

                rec_nt = reconstruct_table(
                    work,
                    reg,
                    s,
                    vl_runner,
                    caption=cap_text,
                    caption_bbox_bp=cap_bbox,
                    note=note_text,
                    note_bbox_bp=note_bbox,
                )
                nontext_out.append(rec_nt.model_dump())
            else:
                # Figure caption: short line immediately below the figure overlapping horizontally
                best_cap: DecodedLine | None = None
                best_gap = float("inf")
                cap_bbox_fig: tuple[float, float, float, float] | None = None
                re_fig_cap_tail = re.compile(r"((?:图|Figure|Fig\.?)\s*[\d一二三四五六七八九十][\d.\-—]*)\s*$")
                for ln in decoded_lines:
                    if ln.line_index in consumed_line_ids or ln.style_id in {"header", "folio"}:
                        continue
                    gap_below = ln.baseline_y_bp - ry1_bp
                    if not (0.0 <= gap_below <= 2.6 * body_pt):
                        continue
                    lx0, lx1 = ln.x_bp, ln.x_bp + ln.width_bp
                    h_ov = min(lx1, rx1_bp + body_pt) - max(lx0, rx0_bp - body_pt)
                    if h_ov <= 0.0:
                        continue
                    if re_fig_cap.match(ln.text.strip()) and gap_below < best_gap:
                        best_gap = gap_below
                        best_cap = ln
                    elif best_cap is None and lx0 < rx0_bp - 2.0 * body_pt:
                        # Detach a trailing caption when adjacent prose shares its baseline.
                        m_tail = re_fig_cap_tail.search(ln.text.strip())
                        if m_tail and m_tail.start() >= 2:
                            cap_text = m_tail.group(1).strip()
                            ln.text = ln.text.strip()[: m_tail.start()].rstrip()
                            new_x1 = min(lx1, rx0_bp - 4.0)
                            ln.width_bp = round(max(12.0, new_x1 - lx0), 3)
                            sb_old = ln.source_bbox_bp
                            ln.source_bbox_bp = (sb_old[0], sb_old[1], round(new_x1, 3), sb_old[3])
                            cap_bbox_fig = (
                                round(rx0_bp, 2),
                                round(float(sb_old[1]), 2),
                                round(rx1_bp, 2),
                                round(float(sb_old[3]), 2),
                            )
                            break
                if best_cap is not None:
                    cap_bbox_fig = tuple(round(float(v), 2) for v in best_cap.source_bbox_bp)
                    # If side-by-side captions got merged by assemble_physical_lines via explicit_gaps, split!
                    _fig_cap_pat = r"(?:图|Fig\.?|Figure)\s*\d"
                    if best_cap.explicit_gaps and len(re.findall(_fig_cap_pat, best_cap.text, flags=re.IGNORECASE)) >= 2:
                        parts_cap = [
                            p.strip()
                            for p in re.split(rf"(?={_fig_cap_pat})", best_cap.text, flags=re.IGNORECASE)
                            if p.strip()
                        ]
                        # Assign left part to left figure, right part to right figure
                        sibling_figs = sorted(
                            [
                                r
                                for r in nontext_regions
                                if r.kind in {"vector_diagram", "photo"}
                                and abs(r.bbox_px[3] - reg.bbox_px[3]) <= 1.5 * body_pitch_px
                            ],
                            key=lambda r: r.bbox_px[0],
                        )
                        if len(parts_cap) == len(sibling_figs):
                            pos_idx = next(
                                (k for k, r in enumerate(sibling_figs) if r.region_index == reg.region_index),
                                0,
                            )
                            cap_text = parts_cap[pos_idx]
                            cap_bbox_fig = (
                                round(rx0_bp, 2),
                                round(float(best_cap.source_bbox_bp[1]), 2),
                                round(rx1_bp, 2),
                                round(float(best_cap.source_bbox_bp[3]), 2),
                            )
                            deferred_consumed_ids.add(best_cap.line_index)
                        else:
                            cap_text = best_cap.text.strip()
                            consumed_line_ids.add(best_cap.line_index)
                    else:
                        cap_text = format_text_with_explicit_gaps(
                            best_cap.text.strip(), best_cap.explicit_gaps, min_gap_bp=0.65 * body_pt
                        )
                        consumed_line_ids.add(best_cap.line_index)

                if reg.kind == "vector_diagram":
                    fig_path = (
                        out_assets / f"fig-p{page_number:04d}-{reg.region_index:02d}.pdf"
                        if out_assets is not None
                        else Path(f"fig-p{page_number:04d}-{reg.region_index:02d}.pdf")
                    )
                    rec_nt = reconstruct_vector_diagram(
                        work,
                        reg,
                        s,
                        fig_path,
                        caption=cap_text,
                        caption_bbox_bp=cap_bbox_fig,
                        vlm_config=vlm_config,
                        cjk_font_path=scorer.font.path,
                        cjk_font_face_index=scorer.font.face_index,
                    )
                else:
                    photo_path = (
                        out_assets / f"photo-p{page_number:04d}-{reg.region_index:02d}.png"
                        if out_assets is not None
                        else Path(f"photo-p{page_number:04d}-{reg.region_index:02d}.png")
                    )
                    rec_nt = reconstruct_photo(
                        work,
                        reg,
                        s,
                        photo_path,
                        caption=cap_text,
                        caption_bbox_bp=cap_bbox_fig,
                        work_rgb=work_rgb,
                    )
                nontext_out.append(rec_nt.model_dump())

        consumed_line_ids |= deferred_consumed_ids
        if consumed_line_ids:
            decoded_lines = [ln for ln in decoded_lines if ln.line_index not in consumed_line_ids]
        # 2D row-banded reading order: cluster items sharing the same horizontal row band
        # (within 0.45 * body_pt or >= 35% vertical overlap, non-overlapping horizontally)
        # and sort strictly left-to-right within each band so minor scan skew never swaps columns!
        row_bands: list[list[DecodedLine]] = []
        for ln in sorted(decoded_lines, key=lambda x: (x.baseline_y_bp, x.x_bp)):
            ly0, ly1 = ln.source_bbox_bp[1], ln.source_bbox_bp[3]
            lh = max(ly1 - ly0, body_pt * 0.8)
            lx0, lx1 = ln.x_bp, ln.x_bp + max(ln.width_bp, 1.0)
            placed = False
            for band in row_bands:
                by0 = min(b.source_bbox_bp[1] for b in band)
                by1 = max(b.source_bbox_bp[3] for b in band)
                bh = max(by1 - by0, body_pt * 0.8)
                v_ov = min(ly1, by1) - max(ly0, by0)
                same_y = (v_ov >= 0.35 * min(lh, bh)) or (
                    abs(ln.baseline_y_bp - band[0].baseline_y_bp) <= 0.45 * body_pt
                )
                if same_y:
                    h_overlap = any(
                        (min(lx1, b.x_bp + max(b.width_bp, 1.0)) - max(lx0, b.x_bp))
                        > 0.20 * min(lx1 - lx0, max(b.width_bp, 1.0))
                        for b in band
                    )
                    if not h_overlap:
                        band.append(ln)
                        placed = True
                        break
            if not placed:
                row_bands.append([ln])
        row_bands.sort(key=lambda b: float(np.median([x.baseline_y_bp for x in b])))
        ordered_lines: list[DecodedLine] = []
        for band in row_bands:
            band.sort(key=lambda x: x.x_bp)
            ordered_lines.extend(band)
        decoded_lines = ordered_lines
        for new_i, ln in enumerate(decoded_lines):
            ln.line_index = new_i

    decoded_rules = [
        DecodedRule(
            x0_bp=round(rx0 * s, 3),
            y_bp=round(ry * s, 3),
            x1_bp=round(rx1 * s, 3),
            stroke_width_bp=round(max(0.35, min(2.0, rth * s * 0.6)), 3),
        )
        for rx0, ry, rx1, rth in raw_rules
    ]

    return DecodedPage(
        page_number=page_number,
        width_bp=round(w * s, 3),
        height_bp=round(h * s, 3),
        skew_deg=round(skew, 4),
        source_fragments=fragments,
        lines=decoded_lines,
        rules=decoded_rules,
        nontext_blocks=nontext_out,
        review_items=reviews,
    )


def decode_book_to_program(
    pdf_path: str | Path,
    spec: BookSpecV2,
    cjk_font: CandidateFont,
    degradation: DegradationParams,
    output_dir: str | Path,
    *,
    atlas: GlyphAtlas | None = None,
    max_pages: int | None = None,
    page_numbers: list[int] | None = None,
    use_paddle_vl: bool = True,
    vl_model_dir: str | Path | None = None,
    vl_cache_dir: str | Path | None = None,
) -> tuple[BookProgram, list[DecodedPage]]:
    """Run S5 across a scanned book and assemble a recompilable `BookProgram` (L4 deliverable)."""
    from ..local_vl import default_vl_model_dir

    vl_dir_eff = Path(vl_model_dir) if vl_model_dir is not None else default_vl_model_dir()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = Path(pdf_path)

    s = spec.scale_pt_per_px
    body_pt = spec.styles["body"].size.size_pt
    body_pitch_px = body_pt * (1.0 + spec.styles["body"].tracking_em) / s

    # Map S4 atlas outliers by page number so S5 automatically scrutinizes them
    outliers_by_page: dict[int, list[tuple[float, float, float, float]]] = {}
    if atlas is not None:
        for o in atlas.outliers:
            outliers_by_page.setdefault(o.page_number, []).append(o.bbox_px)

    scorer = RenderCompareScorer(
        font=cjk_font,
        pitch_px=body_pitch_px,
        degradation=degradation,
        atlas=atlas,
    )

    vl_runner: _LazyLocalVL | None = None
    if use_paddle_vl:
        cand_vl = _LazyLocalVL(vl_dir_eff, vl_cache_dir or (out / "vl-cache"))
        if cand_vl.available:
            vl_runner = cand_vl

    decoded_pages: list[DecodedPage] = []
    all_reviews: list[ReviewItem] = []

    for pnum, gray, _pw, _ph in iter_native_pages(
        path, page_numbers=page_numbers, max_pages=max_pages
    ):
        dp = decode_page_array(
            gray,
            page_number=pnum,
            spec=spec,
            scorer=scorer,
            outlier_boxes=outliers_by_page.get(pnum),
            vl_runner=vl_runner,
            assets_dir=out / "assets",
            source_pdf_path=path,
        )
        decoded_pages.append(dp)
        all_reviews.extend(dp.review_items)

    # Auto-select best publisher punctuation profile (founder-default / indesign-cjk / ctex)
    full_samples = [
        (ln.text, ln.target_width_bp)
        for dp in decoded_pages
        for ln in dp.lines
        if ln.justified and ln.target_width_bp is not None and "$" not in ln.text
    ]
    best_prof, prof_scores = select_punctuation_profile(full_samples, body_pt)
    spec_updated = spec.model_copy(update={"punctuation_profile": best_prof})

    # Universal closed-form block-centered uniform baseline snapping for ALL multi-line styles
    snapped_by_page, exceptions = _snap_style_block_baselines(decoded_pages, spec_updated)
    content_pages: list[dict[str, Any]] = []
    line_breaks_record: dict[str, list[str]] = {}

    for dp in decoded_pages:
        snapped_y = snapped_by_page.get(dp.page_number, {})
        lines_out = []
        for ln in dp.lines:
            d = ln.model_dump()
            if ln.line_index in snapped_y:
                d["baseline_y_bp"] = snapped_y[ln.line_index]
            lines_out.append(d)

        content_pages.append(
            {
                "page_number": dp.page_number,
                "width_bp": dp.width_bp,
                "height_bp": dp.height_bp,
                "lines": lines_out,
                "source_fragments": dp.source_fragments,
                "rules": [r.model_dump() for r in dp.rules],
                "nontext_blocks": dp.nontext_blocks,
            }
        )
        line_breaks_record[str(dp.page_number)] = [ln.text for ln in dp.lines]

    program = BookProgram(
        source_sha256=file_hash(path),
        spec=spec_updated,
        degradation=degradation,
        fonts=[
            FontRef(
                font_id=cjk_font.font_id,
                kind="library",
                path=cjk_font.path,
                sha256=cjk_font.sha256,
            )
        ],
        content={
            "pages": content_pages,
            "punctuation_profile_scores": prof_scores,
        },
        layout={
            "line_breaks": line_breaks_record,
        },
        exceptions=exceptions,
    )

    write_json(out / "content.json", [dp.model_dump() for dp in decoded_pages])
    write_json(out / "review_queue.json", [r.model_dump() for r in all_reviews])
    write_json(out / "book.program.json", program.model_dump())
    return program, decoded_pages
