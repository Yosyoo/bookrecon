"""Bounded relative grids for comparing plans independently of the VLM."""

import math
import re
from collections import Counter


def walk(tree, w, h, depth=0):
    if depth > 22 or min(w, h) <= 0:
        raise ValueError("invalid grid depth or dimensions")
    if isinstance(tree, str):
        yield tree, w, h
        return
    axis, weights, children = tree
    if axis not in ("x", "y") or len(weights) != len(children) or not 2 <= len(children) <= 40:
        raise ValueError("each grid must have matching x or y tracks and children")
    if not all(type(v) in (int, float) and 0 < v <= 1e6 and math.isfinite(v) for v in weights):
        raise ValueError("invalid track weight")
    for weight, child in zip(weights, children, strict=True):
        frac = weight / sum(weights)
        yield from walk(
            child, w * frac if axis == "x" else w, h * frac if axis == "y" else h, depth + 1
        )


def validate_plan(plan, free, count, images, size, *, max_leaves=40):
    names = set(images)
    frames = list(images)
    ids = []
    for image, refs in plan.get("embedded", {}).items():
        if image not in images or not refs or not all(type(i) is int for i in refs):
            raise ValueError("invalid embedded lettering")
        ids.extend(refs)
    for s in plan["streams"]:
        n = s["name"]
        if n in names or not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]*", n):
            raise ValueError("invalid or repeated stream name")
        names.add(n)
        if s["role"] not in ("body", "heading", "caption", "note", "running", "aside"):
            raise ValueError("invalid stream role")
        if not s["paragraphs"] or not s["frames"] or (not free and s["frames"] != [n]):
            raise ValueError("missing paragraphs or invalid frame chain")
        for para in s["paragraphs"]:
            if not para or any(type(i) is not int for i in para):
                raise ValueError("expected nonempty lists of integer row IDs")
            ids.extend(para)
        if not isinstance(s["frames"], list) or any(
            not isinstance(k, str) or not k for k in s["frames"]
        ):
            raise ValueError("invalid frame identifier")
        frames.extend(s["frames"])
    if len(set(frames)) != len(frames) or "_" in frames:
        raise ValueError("frame names must be unique")
    expected = Counter(range(1, count + 1))
    if Counter(ids) != expected:
        raise ValueError(
            f"missing {list(expected - Counter(ids))}, duplicate/unknown {list(Counter(ids) - expected)}"
        )
    if not free:
        if (
            type(plan["columns"]) is not int
            or not 1 <= plan["columns"] <= 4
            or Counter(plan["sequence"]) != Counter(frames)
        ):
            raise ValueError("invalid columns or sequence")
        return {}
    leaves = list(walk(plan["tree"], *size))
    if len(leaves) > max_leaves or Counter(n for n, _, _ in leaves if n != "_") != Counter(frames):
        raise ValueError(f"every named frame and image must occur once in tree, max {max_leaves} leaves")
    slots = {n: (w, h) for n, w, h in leaves if n != "_"}
    for n, (_, _, w, h) in images.items():
        if slots[n][0] < w or slots[n][1] < h:
            raise ValueError(f"{n} needs {w}x{h} pt, allocated {slots[n]}")
    return slots


def partition(boxes, rect, gap, depth=0, *, padding=None):
    """Recursively cut at whitespace. Restrict small overlaps to detector noise."""
    if depth > 16 or not boxes:
        raise ValueError("no slicing partition")
    if len(boxes) == 1:
        key, b = next(iter(boxes.items()))
        leaf = key
        for i in (0, 1):
            lo, hi = rect[i], rect[i + 2]
            pad = (padding or {}).get(key, (gap, gap))[i]
            start, end = max(lo, b[i] - pad), min(hi, b[i + 2] + pad)
            if end <= start:
                raise ValueError("empty leaf")
            tracks = [(start - lo, "_"), (end - start, leaf), (hi - end, "_")]
            keep = [(w, t) for w, t in tracks if w > 0.001]
            if len(keep) > 1:
                leaf = ["xy"[i], [w for w, t in keep], [t for w, t in keep]]
        return leaf
    candidates = []
    for i in (0, 1):
        ordered = sorted(boxes, key=lambda k: boxes[k][i])
        for j in range(1, len(ordered)):
            a, b = ordered[:j], ordered[j:]
            u = max(boxes[k][i + 2] for k in a)
            v = min(boxes[k][i] for k in b)
            if v - u >= -gap / 2:
                candidates.append((v - u, i, (v + u) / 2, a, b))
    if not candidates:
        raise ValueError("non-slicing or overlapping regions")
    _, i, cut, a, b = max(candidates)
    left, right = list(rect), list(rect)
    left[i + 2] = right[i] = cut
    return [
        "xy"[i],
        [cut - rect[i], rect[i + 2] - cut],
        [
            partition({k: boxes[k] for k in keys}, bounds, gap, depth + 1, padding=padding)
            for keys, bounds in ((a, left), (b, right))
        ],
    ]


def coalesce(rects, chains, pitch, tolerance=0):
    """Fuse adjacent aligned detections along a semantic chain, never across an obstacle."""
    boxes = dict(rects)
    result = []
    for chain in chains:
        merged = []
        for key in chain:
            if merged:
                prior = merged[-1]
                x, y, r, b = boxes[prior]
                u, v, s, t = boxes[key]
                span = [min(x, u), y, max(r, s), t]
                aligned = abs(x - u) <= pitch and min(r, s) > max(x, u) and t > b
                if (
                    aligned
                    and -pitch / 4 <= v - b <= pitch / 2
                    and not any(
                        min(right, span[2]) - max(left, span[0]) > tolerance
                        and min(bottom, span[3]) - max(top, span[1]) > tolerance
                        for k, (left, top, right, bottom) in boxes.items()
                        if k not in (key, prior)
                    )
                ):
                    boxes[prior] = span
                    del boxes[key]
                    continue
            merged.append(key)
        result.append(merged)
    return boxes, result
