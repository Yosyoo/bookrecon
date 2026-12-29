"""Typed recursive layout tree (`PageIR`) supporting Flow, Grid, Anchored, and Blank page modes."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from ..design.specs import LayoutMode
from .marginalia import MarginStrip

AnchorZone = Literal["top", "upper_center", "center", "lower_center", "bottom"]
AlignKind = Literal["left", "center", "right", "justify"]
ConstraintKind = Literal[
    "keep_together",
    "align",
    "anchored_at",
    "beside",
    "after",
    "min_gap_before",
    "min_gap_after",
]


class SpatialConstraint(BaseModel):
    """Explicit relational layout constraint between IR nodes or against the page frame."""

    type: ConstraintKind
    target_id: str | None = None
    relative_to: str = "main_frame"
    value: str | float | None = None


class BaseIRNode(BaseModel):
    """Common metadata shared by every IR tree node."""

    id: str = ""
    semantic_role: str | None = None
    style_ref: str | None = None
    evidence_refs: list[str] = Field(default_factory=list)
    geometry_hints: dict[str, Any] = Field(default_factory=dict)
    constraints: list[SpatialConstraint] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class HeaderSlotNode(BaseIRNode):
    type: Literal["header_slot"] = "header_slot"
    text: str
    folio: str | None = None
    is_odd: bool | None = None


class FooterSlotNode(BaseIRNode):
    type: Literal["footer_slot"] = "footer_slot"
    text: str
    is_odd: bool | None = None


class BlankPageNode(BaseIRNode):
    type: Literal["blank_page"] = "blank_page"
    reason: str = "intentional_blank"


class HeadingNode(BaseIRNode):
    type: Literal["heading"] = "heading"
    level: Literal[1, 2, 3] = 2
    text: str
    align: Literal["left", "center"] = "left"
    indent_em: float = 0.0
    is_typst_markup: bool = False
    region_ref: str | None = None


class ParagraphGeometry(BaseModel):
    """Single-source physical paragraph geometry in explicit page/frame coordinates (pt/bp)."""

    frame_left_pt: float = 0.0
    frame_right_pt: float = 0.0
    region_offset_pt: float = 0.0
    paragraph_left_indent_pt: float = 0.0
    paragraph_right_indent_pt: float = 0.0
    first_line_indent_pt: float | None = None
    continuation_indent_pt: float = 0.0
    hanging_indent_pt: float = 0.0
    marker_width_pt: float = 0.0
    alignment: AlignKind | None = None
    paragraph_role: str = "body"
    evidence_refs: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    provenance: str = "measured"


class ParagraphNode(BaseIRNode):
    type: Literal["paragraph"] = "paragraph"
    text: str
    indent_em: float | None = None
    hanging_indent_em: float | None = None
    align: AlignKind | None = None
    geometry: ParagraphGeometry | None = None
    is_typst_markup: bool = False
    region_ref: str | None = None


class CodeBlockNode(BaseIRNode):
    """Indentation-preserving literal source-code listing (immune to Typst/protocol metacharacters)."""

    type: Literal["code_block"] = "code_block"
    code: str
    language: str = ""
    preserve_indent: bool = True
    line_numbers: bool = False
    font_size_pt: float | None = None
    region_ref: str | None = None


class EquationNode(BaseIRNode):
    type: Literal["equation"] = "equation"
    latex: str
    display: bool = True
    tag: str | None = None


class FigureGroupNode(BaseIRNode):
    """Tightly bound figure asset(s) + caption + optional source note + side/row geometry."""

    type: Literal["figure_group"] = "figure_group"
    asset_refs: list[str] = Field(default_factory=list)
    caption: str = ""
    source_note: str = ""
    caption_gap_pt: float | None = None
    arrangement: Literal["block", "row", "side_left", "side_right"] = "block"
    wrap_prose: bool = False
    # Per-band excluded depth as a fraction of asset width, measured from its outside edge.
    exclusion_depths: list[float] = Field(default_factory=list)
    beside_text: str = ""
    beside_is_typst_markup: bool = False


class TableNode(BaseIRNode):
    type: Literal["table"] = "table"
    caption: str = ""
    note: str = ""
    typst_markup: str = ""
    rows: list[list[str]] = Field(default_factory=list)
    header_rows: int = 1


class TOCEntryNode(BaseIRNode):
    type: Literal["toc_entry"] = "toc_entry"
    title: str
    page_label: str = ""
    level: int = Field(default=1, ge=1, le=5)
    indent_em: float = 0.0
    leader_fill: str = "."
    bold: bool = False
    font_role: Literal["body", "heading", "kaiti", "fangsong"] = "body"
    font_size_pt: float | None = None
    row_gap_pt: float | None = None
    gap_before_pt: float | None = None
    is_typst_markup: bool = False


class QuoteNode(BaseIRNode):
    type: Literal["quote"] = "quote"
    text: str
    bordered: bool = False
    continuation: bool = False
    is_typst_markup: bool = False


class ExerciseNode(BaseIRNode):
    type: Literal["exercise"] = "exercise"
    text: str
    is_typst_markup: bool = True
    region_ref: str | None = None


class ColumnsNode(BaseIRNode):
    type: Literal["columns"] = "columns"
    items: list[str] = Field(default_factory=list)
    is_typst_markup: bool = True
    region_ref: str | None = None


class KVGridNode(BaseIRNode):
    type: Literal["kv_grid"] = "kv_grid"
    rows: list[list[str]] = Field(default_factory=list)
    paired: bool = False
    is_typst_markup: bool = True
    region_ref: str | None = None


class RichTypstNode(BaseIRNode):
    """Controlled compatibility escape hatch for constrained Typst body snippets."""

    type: Literal["rich_typst"] = "rich_typst"
    markup: str
    region_ref: str | None = None


class FlowGroupNode(BaseIRNode):
    type: Literal["flow_group"] = "flow_group"
    children: list[IRNode] = Field(default_factory=list)
    region_ref: str | None = None


class GridGroupNode(BaseIRNode):
    type: Literal["grid_group"] = "grid_group"
    region_ref: str | None = None
    columns: int = Field(default=1, ge=1, le=4)
    track_weights: list[float] = Field(default_factory=list)
    # An independent side stack reserves its physical width. The prose track reflows.
    fixed_track_pt: list[float | None] = Field(default_factory=list)
    row_gutter_pt: float = 4.0
    column_gutter_pt: float = 12.0
    children: list[IRNode] = Field(default_factory=list)


class AnchoredGroupNode(BaseIRNode):
    """Vertically anchored design group (e.g. title top series, centered title/author, bottom colophon)."""

    type: Literal["anchored_group"] = "anchored_group"
    zone: AnchorZone = "center"
    y_frac: float | None = Field(default=None, ge=0.0, le=1.0)
    x_frac: float | None = Field(default=None, ge=0.0, le=1.0)
    gap_before_pt: float | None = None
    align: Literal["left", "center", "right"] = "center"
    children: list[IRNode] = Field(default_factory=list)


IRNode = Annotated[
    HeaderSlotNode
    | FooterSlotNode
    | BlankPageNode
    | HeadingNode
    | ParagraphNode
    | CodeBlockNode
    | EquationNode
    | FigureGroupNode
    | TableNode
    | TOCEntryNode
    | QuoteNode
    | ExerciseNode
    | ColumnsNode
    | KVGridNode
    | RichTypstNode
    | FlowGroupNode
    | GridGroupNode
    | AnchoredGroupNode,
    Field(discriminator="type"),
]

FlowGroupNode.model_rebuild()
GridGroupNode.model_rebuild()
AnchoredGroupNode.model_rebuild()


class FlowGap(BaseModel):
    """Additional separation at a semantic boundary, relative to natural flow."""

    before_id: str
    after_id: str | None = None
    space_pt: float = Field(gt=0, allow_inf_nan=False)
    source_ids: list[str] = Field(min_length=1)


class ProseStream(BaseModel):
    """Ordered semantic paragraphs sharing a natural line-breaking policy."""

    node_ids: list[str] = Field(min_length=1)
    region_ids: list[str] = Field(min_length=1)
    linebreaks: Literal["simple", "optimized"]
    tracking_delta_em: float = Field(ge=-0.025, le=0.035)


class PageIR(BaseModel):
    """Complete hierarchical semantic & spatial representation of one reconstructed page."""

    schema_version: str = "17.2"
    page_number: int = 1
    template_id: str | None = None
    semantic_role: str = "body"
    layout_mode: LayoutMode = "flow"
    top_offset_pt: float | None = None
    toc_row_gap_pt: float | None = None
    margins: list[MarginStrip] = Field(default_factory=list)
    header: HeaderSlotNode | None = None
    footer: FooterSlotNode | None = None
    root_nodes: list[IRNode] = Field(default_factory=list)
    flow_gaps: list[FlowGap] = Field(default_factory=list)
    prose_streams: list[ProseStream] = Field(default_factory=list)
    constraints: list[SpatialConstraint] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)

    def iter_nodes(self) -> list[IRNode]:
        """Pre-order traversal of all nodes in the page tree."""
        out: list[IRNode] = []

        def _visit(node: IRNode) -> None:
            out.append(node)
            if isinstance(node, (FlowGroupNode, GridGroupNode, AnchoredGroupNode)):
                for ch in node.children:
                    _visit(ch)

        for n in self.root_nodes:
            _visit(n)
        return out

    def validate_tree(self) -> list[str]:
        """Return a list of structural integrity issues (empty list means valid IR tree)."""
        errors: list[str] = []
        nodes = self.iter_nodes()

        boundaries = {node.id: self.root_nodes[i-1].id if i else None
                      for i, node in enumerate(self.root_nodes) if node.id}
        seen_boundaries = set()
        assigned = set()
        for stream in self.prose_streams:
            roots = [node for node in self.root_nodes if node.id in stream.node_ids]
            if (self.layout_mode != "flow" or [n.id for n in roots] != stream.node_ids
                    or assigned.intersection(stream.node_ids)
                    or any(not isinstance(n, ParagraphNode) or not n.region_ref for n in roots)
                    or list(dict.fromkeys(n.region_ref for n in roots)) != stream.region_ids):
                errors.append("invalid_prose_stream")
            assigned.update(stream.node_ids)
        for gap in self.flow_gaps:
            if (self.layout_mode != "flow" or gap.before_id not in boundaries
                    or boundaries[gap.before_id] != gap.after_id or gap.before_id in seen_boundaries):
                errors.append(f"invalid_flow_boundary:{gap.before_id}")
            seen_boundaries.add(gap.before_id)

        # Check duplicate non-empty IDs
        seen_ids: set[str] = set()
        for n in nodes:
            if n.id:
                if n.id in seen_ids:
                    errors.append(f"duplicate_node_id:{n.id}")
                seen_ids.add(n.id)

        # Check duplicate figure asset references
        seen_figs: set[str] = set()
        for n in nodes:
            if isinstance(n, FigureGroupNode):
                if not n.asset_refs:
                    errors.append(f"empty_figure_refs:{n.id or 'anon'}")
                for ref in n.asset_refs:
                    if ref in seen_figs:
                        errors.append(f"duplicate_figure_ref:{ref}")
                    seen_figs.add(ref)

        # Check constraint targets exist when specified
        for c in self.constraints:
            if c.target_id and c.target_id not in seen_ids:
                errors.append(f"unknown_constraint_target:{c.target_id}")
        for n in nodes:
            for c in n.constraints:
                if c.target_id and c.target_id not in seen_ids:
                    errors.append(f"unknown_constraint_target:{c.target_id}")

        # Blank page consistency
        if self.layout_mode == "blank":
            non_blank = [n for n in nodes if not isinstance(n, BlankPageNode)]
            if non_blank:
                errors.append("blank_mode_has_non_blank_nodes")
        elif not nodes:
            errors.append("empty_non_blank_page")

        return errors
