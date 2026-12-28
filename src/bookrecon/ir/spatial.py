"""Measured evidence for parallel content. No text is emitted from OCR here."""
from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from statistics import median

from ..harness.text_regions import sanitize_explicit_gaps


def norm_tokens(text: str) -> str:
    cleaned = re.sub(r"#[a-zA-Z0-9_-]+(?:\([^)]*\))?", " ", text)
    return "".join(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]+", cleaned)).lower()


def _lines(page):
    for i, ln in enumerate((page or {}).get("lines") or [], 1):
        box = ln.get("source_bbox_bp")
        if not box or len(box) != 4 or ln.get("is_watermark_artifact") or ln.get("is_formula"):
            continue
        if not all(math.isfinite(v) for v in box) or box[2] <= box[0] or box[3] <= box[1]:
            continue
        text = ln.get("text") or ""
        if text.strip():
            yield str(ln.get("line_id") or ln.get("id") or f"L{i}"), text, box, ln.get("explicit_gaps")


def spatial_hints(page, figures):
    """Source-side neighbours, never inferred ownership or forced reading order."""
    hints = []
    for fid, fig in figures.items():
        x0, y0, x1, y1 = fig.box
        left, right = [], []
        for _, text, (a, b, c, d), _ in _lines(page):
            if not y0 <= (b + d) / 2 <= y1:
                continue
            if c <= x0:
                left.append((b, text[:14]))
            elif a >= x1:
                right.append((b, text[:14]))
        row = [f"{fid} x={x0:.0f}..{x1:.0f} y={y0:.0f}..{y1:.0f}"]
        for side, items in (("left", left), ("right", right)):
            if items:
                items.sort()
                row.append(f"text on {side}: " + " … ".join(dict.fromkeys([items[0][1], items[-1][1]])))
        hints.append(" | ".join(row))
    return "\n".join(hints)


def measured_tracks(cells, page, em, source_ids=None):
    """Recover shared whitespace when OCR joined several streams into one physical row.

    Require unique text support in every VLM-selected cell, repeated across
    distinct baselines. Intersect gap intervals so short lines cannot widen
    the gutter. Never split or rearrange the model's text.
    """
    normalized = [norm_tokens(c) for c in cells]
    rows = []
    for lid, text, (x0, y0, x1, y1), gaps in _lines(page):
        if source_ids is not None and lid not in source_ids:
            continue
        gaps = sanitize_explicit_gaps(text, gaps, x1 - x0)
        if len(gaps) != len(cells) - 1 or any(w < em for _, w in gaps):
            continue
        indices = [0, *(i for i, _ in gaps), len(text)]
        parts = [text[a:b] for a, b in itertools.pairwise(indices)]
        keys = [norm_tokens(t) for t in parts]
        if not all(len(k) >= 3 and k in cell and sum(k in c for c in normalized) == 1
                   for k, cell in zip(keys, normalized, strict=True)):
            continue
        units = [sum(1 if ord(c) > 127 else 0.5 for c in part if not c.isspace()) for part in parts]
        pitch = (x1 - x0 - sum(w for _, w in gaps)) / sum(units)
        x = x0
        spans = []
        for i, unit in enumerate(units):
            edge = x + unit * pitch
            spans.append((x, edge))
            if i < len(gaps):
                x = edge + gaps[i][1]
        rows.append((lid, (y0 + y1) / 2, spans))

    if len(rows) < 2 or max(r[1] for r in rows) - min(r[1] for r in rows) < em:
        return None
    bounds = [(min(t[0] for t in col), max(t[1] for t in col))
              for col in zip(*(r[2] for r in rows), strict=True)]
    gaps = [b[0] - a[1] for a, b in itertools.pairwise(bounds)]
    widths = [round(b - a, 2) for a, b in bounds]
    if min(gaps) < em / 2 or min(widths) < 2 * em or max(gaps) > min(widths):
        return None
    return widths, round(median(gaps), 2), [r[0] for r in rows]


def insertion_slot(nodes, figures, group, page):
    """Choose a provisional slot by source order, leaving semantic attachment to QA."""
    target = min(figures[k].box[1] for k in group)
    keys = [norm_tokens(getattr(n, "text", "") or getattr(n, "markup", "") or
                        getattr(n, "beside_text", "") or " ".join(getattr(n, "items", []))) for n in nodes]
    tops = [[figures[k].box[1] for k in getattr(n, "asset_refs", []) if k in figures] for n in nodes]
    for _, text, box, _ in _lines(page):
        key = norm_tokens(text)
        if len(key) < 4:
            continue
        hits = [i for i, t in enumerate(keys) if key in t]
        if len(hits) == 1:
            tops[hits[0]].append(box[1])
    return next((i for i, ys in enumerate(tops) if ys and min(ys) > target), len(nodes))


def parallel_recovery_candidate(plan, source_page, recovered_ids):
    """Offer a parallel alternative only for unbound assets with a unique, adjacent text peer.

    Keep explicit model bindings and ambiguous bands untouched. The alternative
    competes with the standalone placement under the usual render checks.
    """
    blocks = list(plan.blocks)
    for fig_id in sorted(recovered_ids):
        fig = plan.figures.get(fig_id)
        if not fig or fig.caption:
            continue
        pos = next((i for i, b in enumerate(blocks) if b.role == "figure" and b.refs == [fig_id]), None)
        if pos is None:
            continue
        x0, y0, x1, y1 = fig.box
        peers = []
        for _, text, (a, b, c, d), _ in _lines(source_page):
            if not y0 <= (b + d) / 2 <= y1:
                continue
            if c <= x0 or a >= x1:
                peers.append(("left" if a >= x1 else "right", norm_tokens(text)))
        if len(peers) != 1:
            continue
        side, key = peers[0]
        if len(key) < 2:
            continue
        matches = [i for i, block in enumerate(blocks)
                   if block.role in {"heading", "paragraph", "rich"} and norm_tokens(block.text) == key]
        if len(matches) != 1 or abs(matches[0] - pos) != 1:
            continue
        peer = blocks[matches[0]]
        if peer.refs:
            continue
        lo, hi = sorted((matches[0], pos))
        blocks[lo:hi+1] = [blocks[pos].model_copy(update={"role": f"side-{side}", "text": peer.text, "source_ids": peer.source_ids})]
    return plan.model_copy(update={"blocks": blocks}) if blocks != plan.blocks else None


def fragment_tracks(page, cells, em, *, figure=None, side="right"):
    """Measure two model-selected tracks from paired, unmerged OCR boxes."""
    if len(cells) != 2:
        return None
    cells = [norm_tokens(cell) for cell in cells]
    matches = [[], []]
    raw = (page or {}).get("source_fragments") or []
    counts = Counter(norm_tokens(item.get("text", "")) for item in raw)
    ids = Counter(item.get("id") for item in raw)
    artifacts = [ln["source_bbox_bp"] for ln in (page or {}).get("lines", [])
                 if ln.get("is_watermark_artifact") and ln.get("source_bbox_bp")]
    for item in raw:
        if not item.get("id") or ids[item["id"]] != 1:
            continue
        if item.get("is_watermark_artifact") or item.get("confidence", 0) < 0.90:
            continue
        key = norm_tokens(item.get("text", ""))
        box = item.get("bbox_bp")
        if len(key) < 4 or not box or len(box) != 4 or not all(math.isfinite(z) for z in box):
            continue
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        if any(a <= (box[0]+box[2])/2 <= c and b <= (box[1]+box[3])/2 <= d for a, b, c, d in artifacts):
            continue
        if counts[key] == 1 and sum(cell.count(key) for cell in cells) == 1:
            matches[int(key in cells[1])].append((item["id"], box))
    # Require two distinct baselines of uniquely paired text on BOTH sides.
    pairs = []
    for a, b in itertools.product(*matches):
        left, right = (a, b) if side == "right" else (b, a)
        l, r = left[1], right[1]
        if min(l[3], r[3]) <= max(l[1], r[1]):
            continue
        if r[0] - l[2] < em/2:
            return None
        pairs.append((a, b))
    if not pairs:
        return None
    for track in zip(*pairs):
        centers = [(box[1]+box[3])/2 for _, box in track]
        if max(centers) - min(centers) < em:
            return None
    x0 = min(b[1][0] for _, b in pairs)
    x1 = max(b[1][2] for _, b in pairs)
    if figure is not None:
        x0 = min(x0, figure.box[0])
        x1 = max(x1, figure.box[2])
    main_left = min(a[1][0] for a, _ in pairs)
    main_right = max(a[1][2] for a, _ in pairs)
    gap = x0 - main_right if side == "right" else main_left - x1
    widths = [main_right-main_left, x1-x0]
    if gap < em/2 or gap > min(widths) or min(widths) < 2*em or min(x0, main_left) < 0:
        return None
    return widths, gap, list(dict.fromkeys(fid for pair in pairs for fid, _ in pair))
