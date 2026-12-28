"""Localize suspected omissions for visual review without replaying OCR into the plan."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .source_coverage import Fragment


def omission_crops(
    scan: np.ndarray,
    page: dict[str, Any],
    ref_to_source: dict[int, int],
    missing_indices: list[int],
    *,
    fragments: list[Fragment] | None = None,
    fragment_issues: list[str] | None = None,
    limit: int = 3,
) -> tuple[list[np.ndarray], list[dict]]:
    """Group vertically connected missing lines. Keep full horizontal context for reading order."""
    height = float(page.get("height_bp") or 0)
    if not math.isfinite(height) or height <= 0:
        return [], []
    lines = page.get("lines") or []
    rows = []
    for ref in missing_indices:
        idx = ref_to_source.get(ref)
        if idx is None or not 0 <= idx < len(lines):
            continue
        line = lines[idx]
        box = line.get("source_bbox_bp")
        if not box or len(box) != 4 or line.get("is_watermark_artifact"):
            continue
        y0, y1 = float(box[1]), float(box[3])
        if 0 <= y0 < y1 <= height:
            # Include a line-height of context on either side before merging.
            rows.append((max(0, 2*y0-y1), min(height, 2*y1-y0), idx, ""))
    wanted = {fid for issue in fragment_issues or [] if issue.startswith("missing:")
              for fid in issue.removeprefix("missing:").split(",")}
    for fragment in fragments or []:
        _, y0, _, y1 = fragment.box
        if fragment.id in wanted and 0 <= y0 < y1 <= height:
            rows.append((max(0, 2*y0-y1), min(height, 2*y1-y0), -1, fragment.id))
    bands = []
    for top, bottom, idx, fid in sorted(rows):
        if bands and top <= bands[-1][1]:
            start, end, indices = bands[-1]
            bands[-1] = (start, max(end, bottom), [*indices, (idx, fid)])
        else:
            bands.append((top, bottom, [(idx, fid)]))
    scale = scan.shape[0] / height
    crops, evidence = [], []
    for top, bottom, indices in sorted(sorted(bands, key=lambda b: -len(b[2]))[:limit]):
        y0, y1 = math.floor(top*scale), math.ceil(bottom*scale)
        if y0 == 0 and y1 >= scan.shape[0]:
            continue
        crops.append(scan[y0:y1])
        evidence.append({
            "y_bp": [round(top, 2), round(bottom, 2)],
            "line_ids": [str(lines[i].get("line_id") or lines[i].get("id") or f"L{i+1}") for i, _ in indices if i >= 0],
            "fragment_ids": [fid for _, fid in indices if fid],
        })
    return crops, evidence
