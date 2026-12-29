"""Recover separation of sequential semantic regions from a real typeset page.

A gap moves every subsequent block. Solve the resulting cumulative displacement
problem by weighted isotonic regression. No source lines are inserted into the
paragraph, and no coordinate is used as a placement instruction.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from statistics import median

from ..ir.nodes import FlowGap, HeadingNode, PageIR, ParagraphNode, ProseStream


@dataclass(frozen=True)
class Anchor:
    index: int
    ids: tuple[str, ...]
    source_y: float
    render_y: float
    height: float
    weight: int


def _letters(s):
    return "".join(ch for ch in unicodedata.normalize("NFKC", s).lower() if ch.isalnum())


def _windows(s):
    for i in range(len(s) - 5):
        yield s[i : i + 6], i


def _unique(records):
    found = {}
    for key, value in records:
        found[key] = value if key not in found else None
    return found


def measure_anchors(
    ir: PageIR, fragments: list[dict], glyphs: list[tuple[str, float]]
) -> list[Anchor]:
    """Use unique shared text windows to associate source, semantic node and PDF.

    A source fragment votes once. Equations, nested layouts and note bodies do
    not independently pull the surrounding stream toward their own baselines.
    """
    owners = []
    for i, node in enumerate(ir.root_nodes):
        if isinstance(node, (ParagraphNode, HeadingNode)) and node.id:
            text = re.sub(r"#fn\[(?:[^\[\]]|\[[^\[\]]*\])*\]|#\w+|`[^`]*`", " ", node.text)
            owners.extend((k, i) for k, _ in _windows(_letters(text)))
    owner = _unique(owners)
    if not owner:
        return []
    src = _unique((k, i) for i, f in enumerate(fragments) for k, _ in _windows(_letters(f["text"])))
    stream = [(ch, y) for text, y in glyphs for ch in _letters(text)]
    ix = _unique(_windows("".join(ch for ch, _ in stream)))
    votes = defaultdict(lambda: defaultdict(list))
    for key, i in owner.items():
        f, j = src.get(key), ix.get(key)
        if i is None or f is None or j is None:
            continue
        votes[i][f].append(median(y for _, y in stream[j : j + 6]))
    result = []
    for i in sorted(votes):
        node = ir.root_nodes[i]
        if (
            i
            and isinstance(node, ParagraphNode)
            and node.region_ref
            and isinstance(ir.root_nodes[i - 1], ParagraphNode)
            and ir.root_nodes[i - 1].region_ref == node.region_ref
        ):
            continue
        samples = []
        for f, ys in votes[i].items():
            item = fragments[f]
            x, top, right, bottom = item["bbox_bp"]
            if (
                (item.get("confidence") or 0) < 0.9
                or right - x < bottom - top
                or bottom <= top
                or not all(map(math.isfinite, (x, top, right, bottom)))
            ):
                continue
            samples.append((item["id"], (top + bottom) / 2, median(ys), bottom - top))
        if not samples:
            continue
        # Keep one-line fragments from acting as independent prose frames.
        if isinstance(node, ParagraphNode) and (
            len(samples) < 2
            or max(s[1] for s in samples) - min(s[1] for s in samples)
            < median(s[3] for s in samples) * 0.75
        ):
            continue
        sy = median(s[1] for s in samples)
        shift = median(s[1] - s[2] for s in samples)
        result.append(
            Anchor(
                i,
                tuple(s[0] for s in samples),
                sy,
                sy - shift,
                median(s[3] for s in samples),
                len(samples),
            )
        )
    return result


def fit_gaps(ir: PageIR, anchors: list[Anchor], capacity_pt: float = math.inf) -> list[FlowGap]:
    """Project desired shifts onto 0 <= d1 <= ... <= dn <= capacity, then difference."""
    if ir.layout_mode != "flow" or len(anchors) < 2 or not capacity_pt > 0:
        return []
    pools = []
    for i, a in enumerate(anchors):
        if i and (a.source_y <= anchors[i - 1].source_y or a.render_y <= anchors[i - 1].render_y):
            return []  # parallel or reordered evidence cannot define a monotone chain
        pools.append((i, a.weight, a.source_y - a.render_y))
        while len(pools) > 1 and pools[-2][2] > pools[-1][2]:
            _, w, d = pools.pop()
            start, v, c = pools.pop()
            pools.append((start, v + w, (c * v + d * w) / (v + w)))
    gaps = []
    applied = 0.0
    for start, _, shift in pools:
        anchor = anchors[start]
        shift = min(shift, capacity_pt)
        step = shift - applied
        if step < 0.5 * anchor.height:
            continue
        i = anchor.index
        gaps.append(
            FlowGap(
                before_id=ir.root_nodes[i].id,
                after_id=ir.root_nodes[i - 1].id if i else None,
                space_pt=round(step, 3),
                source_ids=list(anchor.ids),
            )
        )
        applied = shift
    return gaps


def stream_trials(ir: PageIR, regions, bounds, *, body_style_id: str):
    """Share one bounded line-breaking policy across measured body paragraphs.

    The model decides which regions hold prose. A mixed, ungrounded or
    independently styled block must not inherit a neighbouring policy.
    """
    if ir.layout_mode != "flow" or ir.prose_streams:
        return
    nodes = []
    for node in ir.root_nodes:
        if not isinstance(node, ParagraphNode) or not node.region_ref or not node.id:
            continue
        reg = regions.get(node.region_ref)
        if (
            not reg
            or not reg.reliable
            or reg.style_id not in {"body", "text"}
            or reg.layout_role not in (None, "text", "paragraph")
            or reg.hanging_indent_em
            or node.geometry
            or node.hanging_indent_em
            or node.style_ref not in (None, body_style_id)
            or re.search(r"#(?!noindent\[)", node.text)
        ):
            continue
        if not reg.char_pitch_pt or reg.full_line_count < 2:
            continue
        nodes.append(node)
    if not nodes:
        return
    regions = list(dict.fromkeys(node.region_ref for node in nodes))
    lo, hi = bounds.tracking_em
    for tracking in dict.fromkeys((0.0, lo, hi, lo / 2, hi / 2)):
        if not lo <= tracking <= hi:
            continue
        for mode in ("simple", "optimized"):
            yield ProseStream(
                node_ids=[node.id for node in nodes],
                region_ids=regions,
                linebreaks=mode,
                tracking_delta_em=tracking,
            )
