"""Version 2 native composition contract; canonical coordinates are top-left bp.

Semantic atoms describe fixed line membership. They are deliberately independent
of shaping spans and drawing operations. Geometry correction is upstream of this
contract and is never optimized by the compositor.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from .models import Box, Evidence, FontSpec, Model, Point

IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
Matrix = tuple[float, float, float, float, float, float]


class PathCommand(Model):
    op: Literal["M", "L", "C", "Q", "Z"]
    points: list[Point] = Field(default_factory=list)

    @model_validator(mode="after")
    def arity(self):
        if len(self.points) != {"M": 1, "L": 1, "C": 3, "Q": 2, "Z": 0}[self.op]:
            raise ValueError("Path command arity mismatch")
        return self


class ClipSpec(Model):
    commands: list[PathCommand] = Field(min_length=1)
    transform: Matrix = IDENTITY
    fill_rule: Literal["nonzero", "evenodd"] = "nonzero"


class PathSpec(Model):
    id: str
    kind: Literal["path"] = "path"
    commands: list[PathCommand] = Field(min_length=1)
    stroke: str | None = "000000"
    fill: str | None = None
    stroke_width: float = Field(default=0.4, gt=0)
    fill_rule: Literal["nonzero", "evenodd"] = "nonzero"
    transform: Matrix = IDENTITY
    clips: list[ClipSpec] = Field(default_factory=list)
    layer: float = 0
    evidence: list[Evidence] = Field(default_factory=list)


class NativeTextStyle(Model):
    id: str
    font_id: str
    latin_font_id: str | None = None
    math_font_id: str | None = None
    size_bp: float = Field(default=10, ge=2, le=150)
    tracking_em: float = Field(default=0, ge=-0.1, le=0.5)
    latin_tracking_em: float | None = Field(default=None, ge=-0.1, le=0.5)
    word_space: float = Field(default=1, ge=0.5, le=2)
    cjk_punctuation: str = "“”‘’—…·"
    cjk_latin_gap_em: float = Field(default=0.15, ge=0, le=0.6)
    math_gap_em: float = Field(default=0.15, ge=0, le=0.6)
    features: dict[str, int] = Field(default_factory=lambda: {"kern": 1, "liga": 1})
    color: str = "000000"
    language: str = "zh-CN"
    direction: Literal["ltr"] = "ltr"


class MathNode(Model):
    kind: Literal[
        "text", "identifier", "operator", "row", "fraction", "sqrt", "scripts", "delimited", "latex"
    ] = "text"
    text: str = ""
    children: list[MathNode] = Field(default_factory=list)
    left: str = "["
    right: str = "]"
    # Optical parameters are explicit and separate from semantic structure.
    parameters: dict[str, float] = Field(default_factory=dict)
    math_variant: Literal["literal", "upright", "italic"] = "literal"

    @model_validator(mode="after")
    def structure(self):
        counts = {
            "text": (0, 0),
            "identifier": (0, 0),
            "operator": (0, 0),
            "latex": (0, 0),
            "row": (1, 1000),
            "fraction": (2, 2),
            "sqrt": (1, 1),
            "scripts": (2, 3),
            "delimited": (1, 1),
        }
        lo, hi = counts[self.kind]
        if not lo <= len(self.children) <= hi:
            raise ValueError(f"{self.kind}: invalid child count")
        if self.kind == "delimited" and (self.left, self.right) != ("[", "]"):
            raise ValueError("Native delimiter adapter currently supports square brackets")
        allowed = {
            "text": set(),
            "identifier": set(),
            "operator": set(),
            "latex": set(),
            "row": {"gap_bp"},
            "fraction": {
                "child_scale",
                "padding_bp",
                "axis_bp",
                "rule_bp",
                "gap_above_bp",
                "gap_below_bp",
            },
            "sqrt": {"lead_bp", "gap_bp", "bar_y_bp", "rule_bp"},
            "scripts": {"scale", "gap_bp", "sup_y_bp", "sub_y_bp"},
            "delimited": {
                "gap_bp",
                "hook_bp",
                "top_bp",
                "bottom_bp",
                "rule_bp",
                "left_inset_bp",
                "right_inset_bp",
            },
        }
        if set(self.parameters) - allowed[self.kind]:
            raise ValueError(f"{self.kind}: unsupported optical parameter")
        for key, value in self.parameters.items():
            if abs(value) > 1000:
                raise ValueError("Math optical parameter outside supported bounds")
            if (
                key not in {"axis_bp", "bar_y_bp", "top_bp", "bottom_bp", "sup_y_bp", "sub_y_bp"}
                and value < 0
            ):
                raise ValueError("Math width, gap or scale cannot be negative")
            if key in {"rule_bp", "scale", "child_scale"} and value == 0:
                raise ValueError("Math rule and scale must be positive")
            if key in {"scale", "child_scale"} and not 0.3 <= value <= 1.5:
                raise ValueError("Math child scale must be between .3 and 1.5")
        if self.kind not in {"text", "identifier", "operator"} and self.math_variant != "literal":
            raise ValueError("Math variant belongs to a literal, identifier or operator leaf")
        return self


class TextAtom(Model):
    id: str
    kind: Literal["text"] = "text"
    text: str
    style_id: str | None = None
    raise_bp: float = 0


class MathAtom(Model):
    id: str
    kind: Literal["math"] = "math"
    expression: MathNode
    style_id: str | None = None
    optical_style: Literal["text", "display"] = "text"
    raise_bp: float = 0


Atom = Annotated[TextAtom | MathAtom, Field(discriminator="kind")]


class GapSpec(Model):
    after_atom_id: str
    natural_bp: float = 0
    min_bp: float = 0
    max_bp: float = 0

    @model_validator(mode="after")
    def bounds(self):
        if not self.min_bp <= self.natural_bp <= self.max_bp:
            raise ValueError("Gap natural size must lie inside its bounds")
        return self


class Landmark(Model):
    atom_id: str
    edge: Literal["start", "end"] = "start"
    x: float
    tolerance_bp: float = Field(default=1, ge=0)


class NativeLineSpec(Model):
    id: str
    kind: Literal["line"] = "line"
    origin: Point
    vertical_anchor: Literal["baseline", "bbox_center"] = "baseline"
    source_bbox: Box | None = None
    style_id: str
    atoms: list[Atom] = Field(min_length=1)
    gaps: list[GapSpec] = Field(default_factory=list)
    landmarks: list[Landmark] = Field(default_factory=list)
    cjk_tracking_adjust_em: float = Field(default=0, ge=-0.08, le=0.08)
    target_width: float | None = Field(default=None, gt=0)
    target_width_kind: Literal["advance", "ink"] = "advance"
    layer: float = 0
    evidence: list[Evidence] = Field(default_factory=list)

    @model_validator(mode="after")
    def references(self):
        ids = [a.id for a in self.atoms]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate semantic atom ID")
        if len({g.after_atom_id for g in self.gaps}) != len(self.gaps):
            raise ValueError("Duplicate gap")
        if any(g.after_atom_id not in ids[:-1] for g in self.gaps):
            raise ValueError("Gap must reference a non-final atom")
        if any(l.atom_id not in ids for l in self.landmarks):
            raise ValueError("Landmark references unknown atom")
        return self


class AbsoluteTextSpec(Model):
    id: str
    kind: Literal["text"] = "text"
    text: str
    style_id: str
    origin: Point
    layer: float = 0
    transform: Matrix = IDENTITY
    clips: list[ClipSpec] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)


class ImageSpec(Model):
    id: str
    kind: Literal["image"] = "image"
    path: str
    bbox: Box
    fit: Literal["contain", "cover", "stretch"] = "contain"
    layer: float = 0
    transform: Matrix = IDENTITY
    clips: list[ClipSpec] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    reason: str = ""
    replaces: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def rectangle(self):
        if self.bbox[2] <= self.bbox[0] or self.bbox[3] <= self.bbox[1]:
            raise ValueError("Image rectangle must have positive area")
        return self


class LocalFormulaSpec(Model):
    """Optional, measured TeX box. It cannot control page or paragraph layout."""

    id: str
    kind: Literal["local_formula"] = "local_formula"
    latex: str
    style_id: str
    origin: Point
    optical_style: Literal["text", "display"] = "display"
    layer: float = 0
    evidence: list[Evidence] = Field(default_factory=list)
    reason: str


class LocalPDFSpec(Model):
    """Explicit source retention or a prebuilt vector asset, with its own extent."""

    id: str
    kind: Literal["pdf"] = "pdf"
    path: str
    page_index: int = Field(default=0, ge=0)
    bbox: Box
    layer: float = 0
    reason: str
    evidence: list[Evidence] = Field(default_factory=list)


NativeItem = Annotated[
    PathSpec | AbsoluteTextSpec | NativeLineSpec | ImageSpec | LocalFormulaSpec | LocalPDFSpec,
    Field(discriminator="kind"),
]


class NativePage(Model):
    id: str
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    items: list[NativeItem] = Field(default_factory=list)
    source_image: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class NativeDocument(Model):
    schema_version: Literal["2.0"] = "2.0"
    id: str
    revision: int = Field(default=0, ge=0)
    fonts: dict[str, FontSpec]
    styles: dict[str, NativeTextStyle]
    pages: list[NativePage] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_references(self):
        ids = [p.id for p in self.pages] + [i.id for p in self.pages for i in p.items]
        ids += [
            atom.id
            for page in self.pages
            for item in page.items
            if isinstance(item, NativeLineSpec)
            for atom in item.atoms
        ]
        if len(ids) != len(set(ids)):
            raise ValueError("Page, item and semantic atom IDs must be unique")
        if any(key != font.id for key, font in self.fonts.items()):
            raise ValueError("Font key and ID mismatch")
        for key, style in self.styles.items():
            if key != style.id:
                raise ValueError("Style key and ID mismatch")
            for font_id in [style.font_id, style.latin_font_id, style.math_font_id]:
                if font_id and font_id not in self.fonts:
                    raise ValueError(f"{style.id}: missing font {font_id}")
        for page in self.pages:
            for item in page.items:
                if isinstance(item, (AbsoluteTextSpec, NativeLineSpec, LocalFormulaSpec)):
                    if item.style_id not in self.styles:
                        raise ValueError(f"{item.id}: missing style")
                    if isinstance(item, NativeLineSpec):
                        for atom in item.atoms:
                            if atom.style_id and atom.style_id not in self.styles:
                                raise ValueError(f"{atom.id}: missing style")
        return self

    def save(self, path: str | Path):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path):
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
