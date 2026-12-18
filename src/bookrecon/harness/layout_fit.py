"""Bounded physical parameter proposals. Every proposal needs a new render."""

from __future__ import annotations

import re
from statistics import median

from ..bench.layout import LayoutDelta


def solve_book_leading(deltas: list[LayoutDelta], scale: float, theme: str) -> float | None:
    """Invert line pitch = fixed line box + leading. Each non-overflow page casts one body vote."""
    residuals = [
        d.pitch_delta_pt
        for d in deltas
        if d.pitch_delta_pt is not None and not d.overflow_comparable_only
    ]
    lead = re.search(r"(?m)^#let BODY_LEADING = ([\d.]+)pt$", theme)
    if len(residuals) < 2 or not lead or float(lead[1]) <= 0:
        return None
    error = median(residuals)
    # Ignore sub-pixel residuals at 144 ppi and require sign consensus.
    if abs(error) < 0.25 or sum(x * error > 0 for x in residuals) < 0.75 * len(residuals):
        return None
    current = max(0.92, min(1.06, scale))
    trial = round(max(0.92, min(1.06, current * (1 - error / float(lead[1])))), 3)
    return trial if trial != current else None


def propose_table_inset(
    body: str, delta: LayoutDelta, height_pt: float, fraction: float = 1.0
) -> str | None:
    """Single ruled table with matching topology. Only adjust symmetric padding."""
    a, b = delta.source, delta.render
    if not a.grid or not b.grid or a.grid_rows < 2 or a.grid_rows != b.grid_rows:
        return None
    if abs((a.grid.right - a.grid.left) - (b.grid.right - b.grid.left)) > 3:
        return None
    if delta.grid_height_pp is None or delta.grid_height_pp >= -1:
        return None
    # Only the literal spacing form emitted by the native table builder.
    if len(re.findall(r"#table\s*\(", body)) != 1:
        return None
    match = re.search(
        r"#table\s*\([^\[\]#]*?\binset:\s*\(x:\s*[\d.]+pt,\s*y:\s*(\d+(?:\.\d+)?)pt\s*\)", body
    )
    if not match:
        return None
    extra = -delta.grid_height_pp * height_pt / (200 * a.grid_rows)
    y = float(match[1]) + fraction * extra
    return body[: match.start(1)] + f"{y:.2f}" + body[match.end(1) :]
