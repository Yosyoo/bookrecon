"""Measure isolated narrow strips. A visual model decides whether to use them."""

from __future__ import annotations

from itertools import pairwise
from statistics import median
from typing import Literal

from pydantic import BaseModel


class MarginStrip(BaseModel):
    side: Literal["left", "right"]
    center_pt: float
    top_pt: float
    size_pt: float
    evidence_refs: list[str]
    hints: list[str]
    groups: list[str] = []


def measure_strips(page: dict, left: float, right: float) -> dict[str, MarginStrip]:
    """Require a tall seed and a clear gutter. Never merge distinct strip candidates."""
    width = page.get("width_bp", 0)
    height = page.get("height_bp", 0)
    boxes = [(f["bbox_bp"], f) for f in page.get("source_fragments", []) if f.get("bbox_bp")]
    strips = {}
    for side in ("left", "right"):

        def outside(b, side=side):
            x0, y0, x1, y1 = b
            gap = left - x1 if side == "left" else x0 - (width - right)
            return 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height and gap >= (x1 - x0) / 2

        seeds = [b for b, _ in boxes if outside(b) and b[3] - b[1] >= 2.5 * (b[2] - b[0])]
        if not seeds:
            continue
        x = median((b[0] + b[2]) / 2 for b in seeds)
        size = median(b[2] - b[0] for b in seeds)
        if not all(b[0] <= x <= b[2] for b in seeds):
            continue
        column = sorted(
            (
                (b, f)
                for b, f in boxes
                if outside(b) and b[0] <= x <= b[2] and b[2] - b[0] <= 2 * size
            ),
            key=lambda item: item[0][1],
        )
        if any(b[1] - a[3] > 2 * size for (a, _), (b, _) in pairwise(column)):
            continue
        strips[side] = MarginStrip(
            side=side,
            center_pt=x,
            top_pt=column[0][0][1],
            size_pt=size,
            evidence_refs=[f["id"] for _, f in column],
            hints=[f["text"] for _, f in column],
        )
    return strips
