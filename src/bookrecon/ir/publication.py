"""Bounded publication choices for the research agents. Never evaluate model source."""

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .experimental_grid import walk


class Mark(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    phrase: str = Field(min_length=1, max_length=96)
    occurrence: int | None = Field(default=None, ge=1, le=1000)
    effect: Literal["bold", "italic", "sup", "sub", "bold-italic"]


class Treatment(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    first: int = Field(gt=0)
    align: Literal["start", "center", "end"] = "start"
    emphasis: bool = False
    accent: bool = False
    marks: list[Mark] = Field(default_factory=list, max_length=16)


def _tracks(raw, *, measured=False):
    """Parse weighted children without evaluating expressions or doing IO."""
    token = re.compile(r"\s*([xy]|[IR][1-9][0-9]*|_|[0-9]+(?:\.[0-9]+)?|[(),])")
    pos = 0

    def take():
        nonlocal pos
        found = token.match(raw, pos)
        if not found:
            raise ValueError(f"expected track token at {pos}")
        pos = found.end()
        return found[1]

    def parse(depth):
        if depth > 10:
            raise ValueError("grid too deep")
        name = take()
        if name not in ("x", "y"):
            if name.startswith(("R", "I", "_")):
                return name
            raise ValueError(f"expected leaf or axis at {pos}")
        if take() != "(":
            raise ValueError(f"expected opening parenthesis at {pos}")
        weights, children = [], []
        for _ in range(40):
            weight = "1" if measured else take()
            if not weight[0].isdigit():
                raise ValueError(f"missing track weight at {pos}")
            weights.append(float(weight))
            children.append(parse(depth + 1))
            sep = take()
            if sep == ")":
                return [name, weights, children]
            if sep != ",":
                raise ValueError(f"expected comma or closing parenthesis at {pos}")
        raise ValueError("too many tracks")

    tree = parse(0)
    if raw[pos:].strip():
        raise ValueError(f"unexpected trailing input at {pos}")
    return tree


def relative_program(raw, expected, *, measured=False):
    """Closed grammar with bounded depth, track count and leaf names. No IO operators."""
    if type(raw) is not str or len(raw) > 4096 or raw.count("[") > 160:
        raise ValueError("expected compact grid JSON")
    try:
        tree = (
            json.loads(raw)
            if not measured and raw.lstrip().startswith(("[", '"'))
            else _tracks(raw, measured=measured)
        )
    except RecursionError as exc:
        raise ValueError("grid nesting exceeded") from exc

    def check(node, depth=0):
        if depth > 10:
            raise ValueError("grid too deep")
        if type(node) is str:
            if node != "_" and node not in expected:
                raise ValueError(
                    f"unknown grid leaf {node[:24]!r}, allowed {sorted(expected)} or _"
                )
            return
        if (
            type(node) is not list
            or len(node) != 3
            or node[0] not in ("x", "y")
            or type(node[1]) is not list
            or type(node[2]) is not list
            or len(node[2]) > 40
            or not all(type(w) in (int, float) and 0.001 <= w <= 10000 for w in node[1])
        ):
            raise ValueError(
                f"invalid grid node at depth {depth}, expected [axis,weights[],children[]]"
            )
        for child in node[2]:
            check(child, depth + 1)

    check(tree)
    leaves = list(walk(tree, 1, 1))
    names = [key for key, _, _ in leaves if key != "_"]
    if len(leaves) > 120 or len(names) != len(expected) or set(names) != set(expected):
        raise ValueError(
            f"grid must use every frame and asset once, missing {sorted(set(expected) - set(names))}, "
            f"repeated {sorted({k for k in names if names.count(k) > 1})}, leaves {len(leaves)}/120"
        )
    return tree


def annotate(paragraphs, marks):
    """Locate unique literal phrases. No model-provided text enters typesetting."""
    ranges = [[] for p in paragraphs]
    for index, mark in enumerate(marks, 1):
        hits = []
        for i, p in enumerate(paragraphs):
            start = p.find(mark.phrase)
            while start >= 0:
                hits.append((i, start))
                start = p.find(mark.phrase, start + 1)
        if mark.occurrence is not None:
            hits = hits[mark.occurrence - 1 : mark.occurrence]
        if mark.phrase != mark.phrase.strip():
            raise ValueError(f"mark {index} needs an exact trimmed phrase without outer spaces")
        if len(hits) == 0:
            raise ValueError(
                f"mark {index} ({mark.phrase!r}) not found in stream OCR text; copy exact substring or omit mark"
            )
        if len(hits) > 1:
            raise ValueError(
                f"mark {index} ({mark.phrase!r}) matched {len(hits)} times; specify 1-based "
                f"occurrence (1..{len(hits)}) or use a longer unique phrase"
            )
        i, start = hits[0]
        ranges[i].append((start, start + len(mark.phrase), mark.effect))
    output = []
    for p, spans in zip(paragraphs, ranges, strict=True):
        parts = []
        cursor = 0
        for start, end, effect in sorted(spans):
            if start < cursor:
                raise ValueError("overlapping inline marks")
            if start > cursor:
                parts.append((p[cursor:start], None))
            parts.append((p[start:end], effect))
            cursor = end
        if cursor < len(p):
            parts.append((p[cursor:], None))
        output.append(parts)
    return output
