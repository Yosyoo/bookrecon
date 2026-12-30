"""Book-level ownership of logical text, independent of physical tracks."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator

from .nodes import PageIR


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class InlineRun(Record):
    kind: Literal["text", "strong", "emphasis", "math"] = "text"
    text: str = Field(min_length=1)
    note_id: str | None = None
    source_ids: list[str] = Field(default_factory=list)


class ContentStream(Record):
    """A frame chain consumes each paragraph once, in logical order."""

    balance_last_band: bool = False
    role: Literal["body", "aside"] = "body"
    paragraphs: list[Annotated[list[InlineRun], Field(min_length=1)]] = Field(min_length=1)
    frames: list[str] = Field(min_length=1)


class Footnote(Record):
    paragraphs: list[Annotated[list[InlineRun], Field(min_length=1)]] = Field(min_length=1)


class Track(Record):
    weight: PositiveFloat = 1
    kind: Literal["flow", "figure", "table", "group"] = "flow"
    bands: list["Band"] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_children(self) -> Self:
        if bool(self.bands) != (self.kind == "group"):
            raise ValueError("only a group contains nonempty bands")
        return self


class Band(Record):
    tracks: list[Track] = Field(min_length=1)
    weight: PositiveFloat = 1


def leaves(bands: list[Band], width: float, gap: float):
    """Depth-first physical frame names belong to leaves only."""
    for band in bands:
        available = width - (len(band.tracks) - 1) * gap
        if available <= 0:
            raise ValueError("no track space")
        weight = sum(t.weight for t in band.tracks)
        for track in band.tracks:
            if track.bands:
                yield from leaves(track.bands, available * track.weight / weight, gap)
            else:
                yield track


class Region(Record):
    """Half-open spans between shared grid lines, in physical order."""

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    cols: int = Field(default=1, ge=1)
    rows: int = Field(default=1, ge=1)
    kind: Literal["flow", "figure"] = "flow"


class RegionGraph(Record):
    columns: list[PositiveFloat] = Field(min_length=1)
    rows: list[PositiveFloat] = Field(min_length=1)
    regions: list[Region] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_boxes(self) -> Self:
        used = set()
        for r in self.regions:
            if r.x + r.cols > len(self.columns) or r.y + r.rows > len(self.rows):
                raise ValueError("region outside grid")
            cells = {(x, y) for x in range(r.x, r.x + r.cols) for y in range(r.y, r.y + r.rows)}
            if used & cells:
                raise ValueError("overlapping regions")
            used.update(cells)
        return self

    def edges(self, names: list[str]):
        """Directed clearance edges and shared alignment lines, separate from flow."""
        if len(names) != len(self.regions):
            raise ValueError("region name count")
        for i, a in enumerate(self.regions):
            for j, b in enumerate(self.regions):
                if a.x + a.cols == b.x and max(a.y, b.y) < min(a.y + a.rows, b.y + b.rows):
                    yield names[i], "left_of", names[j]
                if a.y + a.rows == b.y and max(a.x, b.x) < min(a.x + a.cols, b.x + b.cols):
                    yield names[i], "above", names[j]
                if i < j and a.y == b.y:
                    yield names[i], "align_top", names[j]
                if i < j and a.x == b.x:
                    yield names[i], "align_left", names[j]


class Master(Record):
    bands: list[Band] = Field(default_factory=list)
    graph: RegionGraph | None = None

    @model_validator(mode="after")
    def layout(self) -> Self:
        if bool(self.bands) == bool(self.graph):
            raise ValueError("choose a region graph or a band tree")
        return self


class Design(Record):
    width: PositiveFloat = 400
    height: PositiveFloat = 480
    margin: PositiveFloat = 24
    gutter: PositiveFloat = 12
    body_size: PositiveFloat = 10
    leading: PositiveFloat = 5
    font: str = "Libertinus Serif"


class Sheet(Record):
    master: str
    # Instances in band / track order. Chain order is stored separately.
    frames: list[str]
    heading: str = ""
    bottom_note: str = ""


class BookIR(Record):
    """Persist selected PageIRs losslessly. Only explicit bindings enable threading."""

    schema_version: Literal["1"] = "1"
    pages: list[PageIR] = Field(default_factory=list)
    design: Design | None = None
    masters: dict[str, Master] = Field(default_factory=dict)
    sheets: list[Sheet] = Field(default_factory=list)
    streams: dict[str, ContentStream] = Field(default_factory=dict)
    pagination: Literal["fixed", "repeat"] = "fixed"
    page_limit: int = Field(default=128, ge=1)
    footnotes: dict[str, Footnote] = Field(default_factory=dict)
    tables: dict[str, list[list[str]]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def relationships(self) -> Self:
        if not self.pages and not self.sheets:
            raise ValueError("empty book")
        if len({p.page_number for p in self.pages}) != len(self.pages):
            raise ValueError("duplicate source page")
        if self.pages and self.sheets and len(self.pages) != len(self.sheets):
            raise ValueError("source and sheet counts differ")
        ids = set()
        flow = {}
        tables = set()
        d = self.design
        if not self.sheets:
            if self.streams or self.tables or self.footnotes or self.pagination != "fixed":
                raise ValueError("bindings without physical sheets")
            return self
        if d is None:
            raise ValueError("bound frames need explicit design metrics")
        if min(d.width, d.height) <= 2 * d.margin:
            raise ValueError("empty trim")
        for i, sheet in enumerate(self.sheets):
            if sheet.master not in self.masters:
                raise ValueError("unknown master")
            master = self.masters[sheet.master]
            if master.graph:
                tracks = master.graph.regions
                if d.width - 2 * d.margin <= (len(master.graph.columns) - 1) * d.gutter:
                    raise ValueError("no grid width")
            else:
                tracks = list(leaves(master.bands, d.width - 2 * d.margin, d.gutter))
            if len(tracks) != len(sheet.frames):
                raise ValueError("frame count differs from master")
            for key, track in zip(sheet.frames, tracks, strict=True):
                if not key or key in ids:
                    raise ValueError("duplicate or empty frame")
                ids.add(key)
                if track.kind == "flow":
                    flow[key] = i
                elif track.kind == "table":
                    tables.add(key)
        if tables != self.tables.keys():
            raise ValueError("table binding mismatch")
        for rows in self.tables.values():
            if not rows or not rows[0] or len({len(row) for row in rows}) != 1:
                raise ValueError("invalid table shape")
        refs = [
            r.note_id
            for s in self.streams.values()
            for p in s.paragraphs
            for r in p
            if r.note_id is not None
        ]
        if len(refs) != len(set(refs)) or set(refs) != self.footnotes.keys() or "" in refs:
            raise ValueError("footnotes require unique anchors")
        if any(
            r.note_id is not None for n in self.footnotes.values() for p in n.paragraphs for r in p
        ):
            raise ValueError("nested footnote reference")
        for stream in self.streams.values():
            last = -1
            for key in stream.frames:
                if key not in flow:
                    raise ValueError("duplicate ownership or invalid flow target")
                current = flow.pop(key)
                if current < last:
                    raise ValueError("backward page continuation")
                last = current
        if flow:
            raise ValueError("unowned frames")
        return self
