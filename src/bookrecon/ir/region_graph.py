"""Typed flow topology independent of placement and decorative paint order."""

from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from .publication import Treatment


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Stream(Strict):
    role: Literal["body", "heading", "caption", "note", "running", "aside", "embedded"]
    order: list[PositiveInt] = Field(min_length=1)
    starts: list[PositiveInt]
    style: Literal[
        "plain",
        "accent",
        "strong",
        "center",
        "indented",
        "display",
        "upright",
        "paired",
        "spaced",
        "formula",
    ] = "plain"
    asset: str | None = None


class Composition(Strict):
    streams: list[Stream] = Field(min_length=1)
    panels: list[PositiveInt] = Field(default_factory=list)
    rules: list[PositiveInt] = Field(default_factory=list)
    width: Literal["tight", "normal", "wide"] = "normal"
    treatments: list[Treatment] = Field(default_factory=list, max_length=24)
    grid: str | None = Field(default=None, max_length=4096)


class Relation(Strict):
    kind: Literal["flows_to", "contains", "caption_of", "embedded_in", "excludes"]
    source: str
    target: str


class Surface(Strict):
    box: list[float] = Field(min_length=4, max_length=4)
    fill: str = Field(pattern=r"^#[0-9a-f]{6}$")


class RegionGraph(Strict):
    composition: Composition
    edges: list[Relation]
    surfaces: dict[str, Surface]
    colors: dict[int, str]
    formulas: dict[int, str] = Field(default_factory=dict)

    @classmethod
    def bind(cls, composition, evidence, assets, paint, colors, drafts=None):
        rects = {f"R{i}": rect for i, rect, _, _ in evidence}
        rows = {i: {k for k, _ in obs} for i, _, _, obs in evidence}
        counts = Counter(i for stream in composition.streams for i in stream.order)
        expected = Counter(rows.keys())
        if counts != expected:
            raise ValueError(
                f"missing regions {list(expected - counts)}, duplicate/unknown {list(counts - expected)}"
            )
        edges = []
        formulas = {}
        eligible = {
            s.order[0]
            for s in composition.streams
            if s.role != "embedded" and s.style not in ("formula", "paired", "spaced", "upright")
        }
        for choice in composition.treatments:
            if choice.first not in eligible:
                raise ValueError(
                    f"treatment first={choice.first} unavailable or repeated, "
                    f"remaining eligible first IDs {sorted(eligible)}"
                )
            eligible.remove(choice.first)

        def edge(kind, a, b):
            edges.append(Relation(kind=kind, source=a, target=b))

        for stream in composition.streams:
            available = set.union(*(rows[i] for i in stream.order))
            if len(set(stream.starts)) != len(stream.starts) or set(stream.starts) - available:
                raise ValueError(f"invalid OCR paragraph starts for regions {stream.order}, choose distinct row IDs from {sorted(available)}")
            if stream.asset is not None and (
                stream.asset not in assets or stream.role not in ("caption", "embedded")
            ):
                raise ValueError("asset requires caption or embedded role and known ID")
            if stream.role == "embedded" and (not stream.asset or stream.starts):
                raise ValueError("embedded lettering requires asset and empty starts")
            if stream.style == "formula":
                first = stream.order[0]
                if len(stream.order) != 1 or first not in (drafts or {}) or stream.role != "body":
                    raise ValueError("formula requires one measured math region with body role")
                formulas[first] = drafts[first]
            if stream.style == "upright":
                x, y, r, b = rects[f"R{stream.order[0]}"]
                if len(stream.order) != 1 or b - y < 3 * (r - x):
                    raise ValueError("upright requires a single tall narrow region")
            prior = None
            for i in stream.order:
                key = f"R{i}"
                if prior and stream.role != "embedded":
                    edge("flows_to", prior, key)
                prior = key
                if stream.asset:
                    edge(
                        "embedded_in" if stream.role == "embedded" else "caption_of",
                        key,
                        stream.asset,
                    )
                if stream.role != "embedded":
                    for asset in assets:
                        edge("excludes", key, asset)
                else:
                    x, y, w, h = assets[stream.asset]
                    a, b, c, d = rects[key]
                    if not (x <= a < c <= x + w and y <= b < d <= y + h):
                        raise ValueError(
                            f"region {i} {rects[key]} outside {stream.asset} {[x, y, x + w, y + h]}. Assign visible external text to its own stream"
                        )
        rects.update({k: [x, y, x + w, y + h] for k, (x, y, w, h) in assets.items()})
        surfaces = {}
        for kind in ("panels", "rules"):
            for i in getattr(composition, kind):
                name = kind + str(i)
                if name in surfaces or i > len(paint[kind]):
                    raise ValueError(f"unknown or duplicate {name}")
                surface = Surface.model_validate(paint[kind][i - 1])
                surfaces[name] = surface
                if kind == "panels":
                    x, y, r, b = surface.box
                    for key, (u, v, s, t) in rects.items():
                        if x <= u < s <= r and y <= v < t <= b:
                            edge("contains", name, key)
        return cls(
            composition=composition,
            edges=edges,
            surfaces=surfaces,
            colors=colors,
            formulas=formulas,
        )


def vertical_route(evidence):
    """A model may choose column-major prose. No edges are assigned automatically."""
    pending = {i: r for i, r, kind, _ in evidence if kind == "text"}
    route = []
    prior = None
    while pending:
        if prior:
            x, y, right, bottom = prior
            neighbors = [
                (max(0, b - bottom), i)
                for i, (a, b, c, t) in pending.items()
                if b > y and t > bottom and min(right, c) - max(x, a) > 0.5 * min(right - x, c - a)
            ]
        else:
            neighbors = []
        if neighbors:
            _, key = min(neighbors)
        else:
            key = min(pending, key=lambda i: (pending[i][1], pending[i][0]))
        prior = pending.pop(key)
        route.append(key)
    return route
