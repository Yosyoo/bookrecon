"""Recover monospaced type size from independently matched scan widths and Typst advance."""

from __future__ import annotations

import io
from collections import Counter
from functools import lru_cache
from statistics import median
from typing import Any

import pdfplumber
import typst

from ..glyphs.role_font_matcher import _family_matches_embedded
from ..ir.nodes import CodeBlockNode
from ..typst_engine.ir_compiler import encode_typst_string_literal


@lru_cache(maxsize=32)
def mono_advance_em(family: str, font_paths: tuple[str, ...]) -> float | None:
    """Reject substitution and proportional faces. Cache one small probe per font."""
    src = (
        "#set page(width: auto, height: auto, margin: 0pt)\n"
        f"#show raw: set text(font: {encode_typst_string_literal(family)}, size: 10pt, tracking: 0em)\n"
        '#raw("iMW0")'
    )
    try:
        data = typst.compile(src.encode(), font_paths=list(font_paths))
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            chars = pdf.pages[0].chars
            if len(chars) != 4 or not all(
                _family_matches_embedded(family, family, [ch["fontname"]]) for ch in chars
            ):
                return None
            widths = [ch["adv"] / ch["size"] for ch in chars]
            if min(widths) > 0 and max(widths) - min(widths) < 1e-5:
                return median(widths)
    except (typst.TypstError, OSError, ValueError, ZeroDivisionError):
        return None
    return None


def calibrate_code_size(
    node: CodeBlockNode, source_page: dict[str, Any], family: str, font_paths: tuple[str, ...]
) -> None:
    """Use unique, ordered, complete ASCII lines. No reconstruction of individual line positions."""

    def key(text: str) -> str:
        return "".join(text.split())

    lines = [line.strip() for line in node.code.splitlines()]
    counts = Counter(key(line) for line in lines)
    source = source_page.get("lines") or []
    keys = [key(str(ln.get("ocr_raw_text") or ln.get("text") or "")) for ln in source]
    frequencies = Counter(keys)
    lookup = {k: idx for idx, k in enumerate(keys) if frequencies[k] == 1}
    widths = []
    previous = -1
    for line in lines:
        token = key(line)
        if not line.isascii() or not line.isprintable() or len(token) < 8 or counts[token] != 1:
            continue
        idx = lookup.get(token, -1)
        if idx <= previous:
            continue
        ln = source[idx]
        box = ln.get("source_bbox_bp")
        if not box or len(box) != 4 or ln.get("is_watermark_artifact") or ln.get("is_formula"):
            continue
        width = float(box[2]) - float(box[0])
        if width <= 0:
            continue
        widths.append((width, len(line), str(ln.get("line_id") or ln.get("id") or f"L{idx + 1}")))
        previous = idx
    if len(widths) < 2:
        return
    # Two uncertain OCR endpoints can cost roughly one cell each. Require a
    # majority of independent lines to agree to within that uncertainty.
    pitch = median(w / n for w, n, _ in widths)
    inliers = [(w, n, lid) for w, n, lid in widths if abs(w - pitch * n) <= 2 * pitch]
    if len(inliers) * 2 <= len(widths):
        return
    advance = mono_advance_em(family, font_paths)
    if not advance:
        return
    size = median(w / n for w, n, _ in inliers) / advance
    if not 5.5 <= size <= 18.0:  # CodeBlockNode compiler contract
        return
    node.font_size_pt = round(size, 2)
    node.geometry_hints["code_measurement"] = {
        "advance_em": advance,
        "font_family": family,
        "source_lines": [lid for _, _, lid in inliers],
        "size_pt": node.font_size_pt,
    }
    for _, _, lid in inliers:
        if lid not in node.evidence_refs:
            node.evidence_refs.append(lid)
