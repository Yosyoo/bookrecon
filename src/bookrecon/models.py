"""Stable, versioned interchange contracts. All layout coordinates are top-left PDF bp."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Box = tuple[float, float, float, float]
Point = tuple[float, float]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, allow_inf_nan=False)


class Evidence(Model):
    asset_id: str
    polygon: list[Point] = Field(min_length=3)
    note: str = ""


class FontSpec(Model):
    id: str
    path: str
    sha256: str = ""
    face_index: int = 0
    family: str = ""
    role: Literal["cjk", "latin", "math"] = "cjk"


class StyleSpec(Model):
    id: str
    cjk_font: str
    latin_font: str
    math_font: str
    size: float = Field(default=10, ge=3, le=72)
    cjk_tracking: float = Field(default=0, ge=-0.08, le=0.15)
    latin_tracking: float = Field(default=0, ge=-3, le=5)
    word_space: float = Field(default=1, ge=0.7, le=1.3)
    cjk_latin_space: float = Field(default=0.15, ge=0, le=0.5)
    punct_style: Literal["plain", "quanjiao", "banjiao", "kaiming"] = "plain"
    color: str = "000000"
    role: str = "body"


class RunSpec(Model):
    kind: Literal["text", "math"] = "text"
    text: str
    style_id: str | None = None
    display: bool = False
    raise_bp: float = Field(default=0, ge=-50, le=50)
    kern_before: float = Field(default=0, ge=-20, le=50)


class LineSpec(Model):
    id: str
    page_id: str
    bbox: Box
    baseline: float
    vertical_anchor: Literal["baseline", "bbox_center"] = "baseline"
    style_id: str
    runs: list[RunSpec] = Field(min_length=1)
    order: int = 0
    role: str = "body"
    region_id: str | None = None
    status: Literal["candidate", "confirmed", "review"] = "candidate"
    verified_by: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    evidence: list[Evidence] = Field(default_factory=list)
    dx: float = Field(default=0, ge=-72, le=72)
    dy: float = Field(default=0, ge=-72, le=72)
    cjk_tracking_adjust_em: float = Field(default=0, ge=-0.08, le=0.08)
    target_width: float | None = Field(default=None, gt=0)
    active: bool = True

    @property
    def text(self) -> str:
        return "".join(r.text for r in self.runs)


class Primitive(Model):
    kind: Literal["line", "rect", "polyline", "bezier", "ellipse"]
    points: list[Point]
    stroke: str = "000000"
    fill: str | None = None
    width: float = Field(default=0.4, gt=0, le=10)
    dashed: bool = False


class ElementSpec(Model):
    id: str
    page_id: str
    kind: Literal["image", "crop", "vector", "table", "formula"]
    bbox: Box
    asset_path: str | None = None
    source_bbox: Box | None = None
    reason: str = ""
    replaces: list[str] = Field(default_factory=list)
    primitives: list[Primitive] = Field(default_factory=list)
    related_ids: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)


class GeometrySpec(Model):
    source_image: str
    corrected_image: str
    source_size: tuple[int, int]
    corrected_size: tuple[int, int]
    source_to_corrected: list[list[float]]
    corrected_to_source: list[list[float]]
    dense_map_path: str | None = None
    valid_mask_path: str | None = None
    deskew_degrees: float = 0
    notes: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


class TemplateSpec(Model):
    id: str
    role: str = "body"
    fields: dict[str, float | str] = Field(default_factory=dict)


class PageSpec(Model):
    id: str
    physical_page: int = Field(ge=1)
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    printed_label: str | None = None
    printed_label_confirmed: bool = False
    split: Literal["development", "calibration", "test", "batch", "synthetic"] = "batch"
    template_id: str | None = None
    geometry: GeometrySpec | None = None
    lines: list[LineSpec] = Field(default_factory=list)
    elements: list[ElementSpec] = Field(default_factory=list)
    native_passthrough: bool = False
    notes: list[str] = Field(default_factory=list)


class Issue(Model):
    target_id: str
    issue_kind: str
    explanation: str
    evidence: list[Evidence] = Field(default_factory=list)
    severity: Literal["info", "warning", "error"] = "warning"


class BookSpec(Model):
    schema_version: str = "1.0"
    id: str
    title: str
    input_pdf: str
    input_sha256: str
    input_page_count: int = Field(ge=1)
    revision: int = 0
    content_revision: int = 0
    fonts: dict[str, FontSpec]
    styles: dict[str, StyleSpec]
    templates: dict[str, TemplateSpec] = Field(default_factory=dict)
    pages: list[PageSpec]
    issues: list[Issue] = Field(default_factory=list)
    pending_content: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def unique_ids(self) -> BookSpec:
        ids = [p.id for p in self.pages]
        ids += [l.id for p in self.pages for l in p.lines]
        ids += [e.id for p in self.pages for e in p.elements]
        if len(ids) != len(set(ids)):
            raise ValueError("Page, line and element IDs must be unique")
        for page in self.pages:
            if page.template_id and page.template_id not in self.templates:
                raise ValueError(f"{page.id}: unknown template")
            for item in [*page.lines, *page.elements]:
                if item.page_id != page.id:
                    raise ValueError(f"{item.id}: page ownership mismatch")
                x0, y0, x1, y1 = item.bbox
                if x0 >= x1 or y0 >= y1:
                    raise ValueError(f"{item.id}: empty or reversed bounds")
            for line in page.lines:
                if line.style_id not in self.styles:
                    raise ValueError(f"{line.id}: unknown style {line.style_id}")
                for run in line.runs:
                    if run.style_id and run.style_id not in self.styles:
                        raise ValueError(f"{line.id}: unknown run style {run.style_id}")
        for style in self.styles.values():
            for font_id in [style.cjk_font, style.latin_font, style.math_font]:
                if font_id not in self.fonts:
                    raise ValueError(f"{style.id}: unknown font {font_id}")
        return self

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> BookSpec:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def content_fingerprint(self) -> str:
        data = [
            (p.id, [(l.id, [(r.kind, r.text) for r in l.runs], l.order) for l in p.lines])
            for p in self.pages
        ]
        return hashlib.sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest()


class Operation(Model):
    kind: Literal[
        "set_style_fields",
        "assign_style",
        "set_page_template_fields",
        "set_local_layout",
        "choose_candidate",
        "propose_content_revision",
        "confirm_content",
        "use_source_crop",
        "add_vector",
    ]
    target_id: str
    values: dict[str, Any] = Field(default_factory=dict)
    evidence: list[Evidence] = Field(default_factory=list)


class Proposal(Model):
    schema_version: str = "1.0"
    base_revision: int
    task_kind: Literal["infer", "rank", "review", "manual"]
    observations: list[Issue] = Field(default_factory=list)
    operations: list[Operation] = Field(default_factory=list)


class RenderArtifact(Model):
    pdf_path: str
    page_images: dict[str, str]
    metrics: dict[str, dict[str, Any]]
    tex_path: str
    page_order: list[str]
    warnings: list[str] = Field(default_factory=list)
    backend: Literal["native-v2", "legacy-xelatex"] = "legacy-xelatex"
    scene_path: str | None = None
    display_list_path: str | None = None
    layout_constraints_satisfied: bool = True

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")


class Evaluation(Model):
    status: Literal["passed", "needs_review", "failed"]
    pages: dict[str, dict[str, Any]]
    summary: dict[str, Any]
    issues: list[Issue] = Field(default_factory=list)


class UsageRecord(Model):
    provider: str
    task: str
    model: str
    request_hash: str
    elapsed_seconds: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost: float | None = None
    currency: str = "CNY"
    cost_kind: Literal["reported", "estimated", "unknown"] = "unknown"
    cached: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)
