"""Three-tier publication design specification: GlobalDesign, PageTemplate[], and ComponentLibrary.

Replaces the single-theme assumption so that title pages, copyright pages, blank pages, TOCs,
chapter openers, prose body, code listings, and dense tabular pages share ONE book-wide
identity (`GlobalDesign` + `ComponentSpec`) while retaining independent `PageTemplate` rules.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from ..discovery.clustering import (
    BookDiscoveryResult,
    DiscoveredCluster,
    TemplateMatchResult,
    match_page_to_clusters,
)
from ..discovery.features import PageLayoutFeatures
from ..evidence.models import EvidenceValue

LayoutMode = Literal["flow", "grid", "anchored", "blank"]


class FrameSpec(BaseModel):
    """Per-template page frame overrides (optional; falls back to `GlobalDesign` when None)."""

    margin_inner_pt: EvidenceValue | None = None
    margin_outer_pt: EvidenceValue | None = None
    margin_top_pt: EvidenceValue | None = None
    margin_bottom_pt: EvidenceValue | None = None
    columns: int = Field(default=1, ge=1, le=4)
    column_gutter_pt: float = 14.0


class TypographyOverride(BaseModel):
    """Per-template typographic overrides (optional; falls back to `GlobalDesign` when None)."""

    font_role: Literal["body", "heading", "kaiti", "fangsong", "mono"] | None = None
    font_size_pt: EvidenceValue | None = None
    leading_pt: EvidenceValue | None = None
    tracking_em: EvidenceValue | None = None
    first_line_indent_em: float | None = None
    paragraph_gap_pt: float | None = None


class PageTemplate(BaseModel):
    """Publication layout template for one discovered page archetype within a book."""

    template_id: str
    semantic_role: str = "body"
    cluster_id: str | None = None
    layout_mode: LayoutMode = "flow"
    frame: FrameSpec = Field(default_factory=FrameSpec)
    typography: TypographyOverride = Field(default_factory=TypographyOverride)
    show_header: bool = True
    show_footer: bool = True
    # Causal layout geometry & rhythm controls (all grounded in cluster evidence or solver)
    top_offset_pt: float | None = None
    toc_row_pitch_pt: float | None = None
    toc_row_gap_pt: float | None = None
    toc_font_size_pt: float | None = None
    figure_caption_gap_pt: float | None = None
    anchored_zones: dict[str, float] = Field(default_factory=dict)
    leading_scale: float = 1.0
    block_gap_scale: float = 1.0
    body_width_delta_pt: float = 0.0
    components: list[str] = Field(default_factory=list)
    exemplar_pages: list[int] = Field(default_factory=list)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    notes: str = ""


class ComponentSpec(BaseModel):
    """Reusable publication component shared across page templates."""

    component_id: str
    kind: Literal[
        "running_header",
        "running_footer",
        "heading_group",
        "figure_group",
        "table_block",
        "toc_entry",
        "code_block",
        "anchored_group",
        "theorem_box",
        "callout_box",
        "quote_block",
        "custom",
    ]
    typst_macro: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    description: str = ""


class GlobalDesign(BaseModel):
    """Book-wide shared visual identity (only properties that genuinely hold across the book)."""

    trim_width_pt: float
    trim_height_pt: float
    language: Literal["zh", "en", "mixed"] = "zh"
    period_char: Literal["。", "．"] = "。"
    body_font: str = ""
    heading_font: str = ""
    secondary_font: str = ""
    mono_font: str = "DejaVu Sans Mono"
    base_body_size_pt: EvidenceValue | None = None
    base_leading_pt: EvidenceValue | None = None
    base_tracking_em: EvidenceValue | None = None
    base_margin_inner_pt: EvidenceValue | None = None
    base_margin_outer_pt: EvidenceValue | None = None
    base_margin_top_pt: EvidenceValue | None = None
    base_margin_bottom_pt: EvidenceValue | None = None
    mirrored_margins: bool = True
    folio_style: Literal["arabic", "roman", "mixed"] = "arabic"


class BookDesignSpec(BaseModel):
    """Complete Stage 2 multi-tier publication design specification for a book."""

    schema_version: str = "17.1"
    source_sha256: str = ""
    design_version: str = "1"
    global_design: GlobalDesign
    templates: dict[str, PageTemplate] = Field(default_factory=dict)
    components: dict[str, ComponentSpec] = Field(default_factory=dict)
    cluster_to_template: dict[str, str] = Field(default_factory=dict)

    def resolve_template(
        self,
        *,
        cluster_id: str | None = None,
        semantic_role: str | None = None,
    ) -> PageTemplate | None:
        """Resolve a page's template by cluster ID first, then semantic role, or return None (`unknown`)."""
        if cluster_id and cluster_id != "unknown":
            tid = self.cluster_to_template.get(cluster_id)
            if tid and tid in self.templates:
                return self.templates[tid]
        if semantic_role:
            for tmpl in self.templates.values():
                if tmpl.semantic_role == semantic_role:
                    return tmpl
        return None

    def register_template(self, template: PageTemplate) -> None:
        """Register a newly discovered or VLM-refined page template (e.g., from an `unknown` page)."""
        self.templates[template.template_id] = template
        if template.cluster_id:
            self.cluster_to_template[template.cluster_id] = template.template_id


def default_component_library() -> dict[str, ComponentSpec]:
    """Standard domain-agnostic reusable publication components backed by `book_theme.typ`."""
    specs = [
        ComponentSpec(
            component_id="running_header",
            kind="running_header",
            typst_macro="page-header",
            description="Book-wide running header with mirrored alignment and optional vector logo",
        ),
        ComponentSpec(
            component_id="running_footer",
            kind="running_footer",
            typst_macro="page-footer",
            description="Book-wide running footer / folio slot",
        ),
        ComponentSpec(
            component_id="heading_group",
            kind="heading_group",
            typst_macro="h2",
            description="Hierarchical heading with locked typography and keep-with-next",
        ),
        ComponentSpec(
            component_id="figure_group",
            kind="figure_group",
            typst_macro="block-figure",
            description="Figure asset tightly bound to caption and optional source note",
        ),
        ComponentSpec(
            component_id="table_block",
            kind="table_block",
            typst_macro="table-block",
            description="Structured table with caption, ruled/booktabs geometry, and note",
        ),
        ComponentSpec(
            component_id="toc_entry",
            kind="toc_entry",
            typst_macro="leader-row",
            description="Table-of-contents row with level indent, dot/dash leader, and flush-right folio",
        ),
        ComponentSpec(
            component_id="code_block",
            kind="code_block",
            typst_macro="code-block",
            description="Indentation-preserving monospace source listing with safe literal escaping",
        ),
        ComponentSpec(
            component_id="anchored_group",
            kind="anchored_group",
            typst_macro="anchored-zone",
            description="Vertically anchored text/publication group for title, copyright, and cover pages",
        ),
    ]
    return {s.component_id: s for s in specs}


def _hint_to_initial_template(cl: DiscoveredCluster, idx: int) -> PageTemplate:
    """Create an initial evidence-backed `PageTemplate` draft from an unsupervised cluster."""
    tid = f"T{idx:02d}"
    hint = cl.hint
    show_hdr = bool(cl.summary.get("header_present_frac", 0.0) >= 0.45)

    if hint == "blank":
        return PageTemplate(
            template_id="T_blank",
            semantic_role="blank",
            cluster_id=cl.cluster_id,
            layout_mode="blank",
            show_header=False,
            show_footer=False,
            exemplar_pages=cl.representative_pages(),
            confidence=0.98,
        )
    if hint == "sparse_anchored":
        return PageTemplate(
            template_id=tid,
            semantic_role="title_or_frontmatter",
            cluster_id=cl.cluster_id,
            layout_mode="anchored",
            show_header=show_hdr,
            show_footer=False,
            components=["anchored_group"],
            exemplar_pages=cl.representative_pages(),
            confidence=0.72,
        )
    if hint == "toc_like":
        return PageTemplate(
            template_id=tid,
            semantic_role="toc",
            cluster_id=cl.cluster_id,
            layout_mode="grid",
            typography=TypographyOverride(first_line_indent_em=0.0, paragraph_gap_pt=2.0),
            show_header=show_hdr,
            show_footer=True,
            components=["running_header", "toc_entry"],
            exemplar_pages=cl.representative_pages(),
            confidence=0.78,
        )
    if hint == "chapter_opener_like":
        return PageTemplate(
            template_id=tid,
            semantic_role="chapter_opener",
            cluster_id=cl.cluster_id,
            layout_mode="flow",
            show_header=False,
            show_footer=True,
            components=["heading_group"],
            exemplar_pages=cl.representative_pages(),
            confidence=0.74,
        )
    if hint == "indented_ragged":
        return PageTemplate(
            template_id=tid,
            semantic_role="code_or_listing",
            cluster_id=cl.cluster_id,
            layout_mode="flow",
            typography=TypographyOverride(first_line_indent_em=0.0),
            show_header=show_hdr,
            show_footer=True,
            components=["running_header", "code_block"],
            exemplar_pages=cl.representative_pages(),
            confidence=0.70,
        )
    if hint == "multi_column":
        return PageTemplate(
            template_id=tid,
            semantic_role="multi_column",
            cluster_id=cl.cluster_id,
            layout_mode="grid",
            frame=FrameSpec(columns=2),
            show_header=show_hdr,
            show_footer=True,
            components=["running_header"],
            exemplar_pages=cl.representative_pages(),
            confidence=0.75,
        )
    if hint == "table_or_grid":
        return PageTemplate(
            template_id=tid,
            semantic_role="tabular",
            cluster_id=cl.cluster_id,
            layout_mode="grid",
            show_header=show_hdr,
            show_footer=True,
            components=["running_header", "table_block"],
            exemplar_pages=cl.representative_pages(),
            confidence=0.74,
        )
    if hint == "figure_heavy":
        return PageTemplate(
            template_id=tid,
            semantic_role="illustrated_body",
            cluster_id=cl.cluster_id,
            layout_mode="flow",
            show_header=show_hdr,
            show_footer=True,
            components=["running_header", "figure_group"],
            exemplar_pages=cl.representative_pages(),
            confidence=0.72,
        )
    return PageTemplate(
        template_id=tid,
        semantic_role="body",
        cluster_id=cl.cluster_id,
        layout_mode="flow",
        show_header=show_hdr,
        show_footer=True,
        components=["running_header", "heading_group", "figure_group"],
        exemplar_pages=cl.representative_pages(),
        confidence=0.80,
    )


def _populate_template_measurements(
    tmpl: PageTemplate,
    cl: DiscoveredCluster,
    member_features: list[PageLayoutFeatures],
    *,
    trim_width_pt: float,
    trim_height_pt: float,
    base_margin_top_pt: float | None = None,
    base_body_size_pt: float = 10.5,
    body_linebox_ratio: float = 0.80,
) -> PageTemplate:
    """Populate objective geometry & rhythm priors on `PageTemplate` from its cluster features."""
    if not member_features or tmpl.layout_mode == "blank":
        return tmpl

    n_sup = len(member_features)
    pitches_pt = [
        f.median_line_pitch_frac * trim_height_pt
        for f in member_features
        if f.median_line_pitch_frac > 0.005
    ]
    top_ws_pt = [f.top_whitespace_frac * trim_height_pt for f in member_features if f.top_whitespace_frac > 0.02]
    ml_pt = [min(f.margin_left_frac, f.margin_right_frac) * trim_width_pt for f in member_features]
    mr_pt = [max(f.margin_left_frac, f.margin_right_frac) * trim_width_pt for f in member_features]

    updates: dict[str, Any] = {}
    if tmpl.semantic_role == "toc" and pitches_pt:
        med_pitch = round(float(np.median(pitches_pt)), 2)
        if 8.0 <= med_pitch <= 36.0:
            updates["toc_row_pitch_pt"] = med_pitch
            # Dynamic Typst-measured linebox height (`body_linebox_ratio * body_size_pt`) — never hardcoded!
            eff_ratio = max(0.55, min(1.15, float(body_linebox_ratio)))
            est_linebox = max(5.0, eff_ratio * float(base_body_size_pt))
            updates["toc_row_gap_pt"] = round(max(1.0, min(16.0, med_pitch - est_linebox)), 2)

    if top_ws_pt and base_margin_top_pt is not None and tmpl.semantic_role in {
        "toc",
        "chapter_opener",
        "title_or_frontmatter",
    }:
        med_top_ws = float(np.median(top_ws_pt))
        extra_top = med_top_ws - float(base_margin_top_pt)
        if 10.0 <= extra_top <= 0.42 * trim_height_pt:
            updates["top_offset_pt"] = round(extra_top, 2)

    # Record cluster-level frame evidence ONLY for specialized multi-column / TOC layouts whose
    # framing genuinely differs from body prose (never overwrite body or noisy rule-bearing pages
    # with coarse 96-DPI cluster bounding boxes!).
    if tmpl.semantic_role in {"toc", "multi_column"} and ml_pt and mr_pt:
        med_outer = round(float(np.median(ml_pt)), 2)
        med_inner = round(float(np.median(mr_pt)), 2)
        if 24.0 <= med_outer <= 0.30 * trim_width_pt and 24.0 <= med_inner <= 0.32 * trim_width_pt:
            updates["frame"] = tmpl.frame.model_copy(
                update={
                    "margin_outer_pt": EvidenceValue(
                        value=med_outer,
                        unit="pt",
                        source=f"cluster:{cl.cluster_id}",
                        provenance_kind="statistical",
                        confidence=min(0.78, 0.50 + 0.04 * n_sup),
                        support_count=n_sup,
                        applicable_scope="template",
                    ),
                    "margin_inner_pt": EvidenceValue(
                        value=med_inner,
                        unit="pt",
                        source=f"cluster:{cl.cluster_id}",
                        provenance_kind="statistical",
                        confidence=min(0.78, 0.50 + 0.04 * n_sup),
                        support_count=n_sup,
                        applicable_scope="template",
                    ),
                }
            )
    return tmpl.model_copy(update=updates) if updates else tmpl


def build_design_spec_from_discovery(
    discovery: BookDiscoveryResult,
    *,
    trim_width_pt: float,
    trim_height_pt: float,
    source_sha256: str = "",
    body_size_pt: EvidenceValue | None = None,
    body_leading_pt: EvidenceValue | None = None,
    margin_inner_pt: EvidenceValue | None = None,
    margin_outer_pt: EvidenceValue | None = None,
    margin_top_pt: EvidenceValue | None = None,
    margin_bottom_pt: EvidenceValue | None = None,
    body_linebox_ratio: float = 0.80,
) -> BookDesignSpec:
    """Construct an initial multi-template `BookDesignSpec` from Stage 1 unsupervised clustering."""
    global_design = GlobalDesign(
        trim_width_pt=round(trim_width_pt, 2),
        trim_height_pt=round(trim_height_pt, 2),
        base_body_size_pt=body_size_pt,
        base_leading_pt=body_leading_pt,
        base_margin_inner_pt=margin_inner_pt,
        base_margin_outer_pt=margin_outer_pt,
        base_margin_top_pt=margin_top_pt,
        base_margin_bottom_pt=margin_bottom_pt,
    )
    spec = BookDesignSpec(
        source_sha256=source_sha256,
        global_design=global_design,
        components=default_component_library(),
    )
    feat_by_page = {f.page_number: f for f in discovery.features}
    base_m_top = float(margin_top_pt.value) if (margin_top_pt and isinstance(margin_top_pt.value, (int, float))) else None
    base_bsz = float(body_size_pt.value) if (body_size_pt and isinstance(body_size_pt.value, (int, float))) else 10.5

    t_idx = 1
    for cl in discovery.clusters:
        tmpl = _hint_to_initial_template(cl, t_idx)
        members = [feat_by_page[p] for p in cl.page_numbers if p in feat_by_page]
        tmpl = _populate_template_measurements(
            tmpl,
            cl,
            members,
            trim_width_pt=trim_width_pt,
            trim_height_pt=trim_height_pt,
            base_margin_top_pt=base_m_top,
            base_body_size_pt=base_bsz,
            body_linebox_ratio=body_linebox_ratio,
        )
        if cl.hint != "blank":
            t_idx += 1
        spec.register_template(tmpl)
    return spec


def resolve_effective_page_geometry(
    template: PageTemplate | None,
    global_design: GlobalDesign | None,
    *,
    is_odd: bool,
    fallback_m_l: float,
    fallback_m_r: float,
    fallback_m_top: float,
    fallback_m_bot: float,
    base_body_leading_pt: float = 6.0,
    semantic_page_type: str | None = None,
) -> dict[str, Any]:
    """Compute effective page margins and typographic parameters by layering `PageTemplate` over `GlobalDesign`.

    Guarantees causal propagation: modifying a template's margins, `body_width_delta_pt`,
    `leading_scale`, `typography.leading_pt`, `typography.tracking_em`, `block_gap_scale`,
    `top_offset_pt`, `toc_row_gap_pt`, or `figure_caption_gap_pt` directly alters compiled Typst output.
    """
    m_l = float(fallback_m_l)
    m_r = float(fallback_m_r)
    m_top = float(fallback_m_top)
    m_bot = float(fallback_m_bot)

    if global_design is not None:
        g_in = global_design.base_margin_inner_pt
        g_out = global_design.base_margin_outer_pt
        g_top = global_design.base_margin_top_pt
        g_bot = global_design.base_margin_bottom_pt
        if g_in is not None and g_out is not None:
            m_l = float(g_in.value) if is_odd else float(g_out.value)
            m_r = float(g_out.value) if is_odd else float(g_in.value)
        if g_top is not None:
            m_top = float(g_top.value)
        if g_bot is not None:
            m_bot = float(g_bot.value)

    leading_scale = 1.0
    tracking_em = 0.0
    block_gap_scale = 1.0
    width_delta = 0.0
    top_offset_pt = 0.0
    toc_row_gap_pt: float | None = None
    toc_row_pitch_pt: float | None = None
    toc_font_size_pt: float | None = None
    figure_caption_gap_pt: float | None = None

    if template is not None:
        f = template.frame
        is_body_semantic = semantic_page_type in {"body", "prose", "illustrated_body", "chapter_opener", "code"}
        allow_frame_override = (
            f.margin_inner_pt is not None
            and f.margin_outer_pt is not None
            and (
                f.margin_inner_pt.locked
                or f.margin_outer_pt.locked
                or (
                    not is_body_semantic
                    and template.semantic_role in {"toc", "multi_column"}
                    and float(f.margin_inner_pt.confidence) >= 0.72
                )
            )
        )
        if allow_frame_override:
            # Apply template frame override only if explicitly locked or non-conflicting specialized layout
            m_l = float(f.margin_inner_pt.value) if is_odd else float(f.margin_outer_pt.value)
            m_r = float(f.margin_outer_pt.value) if is_odd else float(f.margin_inner_pt.value)
        if f.margin_top_pt is not None:
            m_top = float(f.margin_top_pt.value)
        if f.margin_bottom_pt is not None:
            m_bot = float(f.margin_bottom_pt.value)

        width_delta = float(template.body_width_delta_pt or 0.0)
        if abs(width_delta) > 1e-4:
            # Symmetric delta widens (+delta) or narrows (-delta) the text frame
            half = 0.5 * width_delta
            m_l = max(18.0, m_l - half)
            m_r = max(18.0, m_r - half)

        leading_scale = float(template.leading_scale or 1.0)
        if (
            template.typography.leading_pt is not None
            and isinstance(template.typography.leading_pt.value, (int, float))
            and base_body_leading_pt > 0.5
        ):
            leading_scale = round(
                max(0.75, min(1.40, float(template.typography.leading_pt.value) / base_body_leading_pt)),
                4,
            )
        if (
            template.typography.tracking_em is not None
            and isinstance(template.typography.tracking_em.value, (int, float))
        ):
            tracking_em = float(template.typography.tracking_em.value)

        block_gap_scale = float(template.block_gap_scale or 1.0)
        top_offset_pt = float(template.top_offset_pt or 0.0)
        toc_row_gap_pt = template.toc_row_gap_pt
        toc_row_pitch_pt = template.toc_row_pitch_pt
        toc_font_size_pt = template.toc_font_size_pt
        figure_caption_gap_pt = template.figure_caption_gap_pt

    return {
        "m_l": round(m_l, 2),
        "m_r": round(m_r, 2),
        "m_top": round(m_top, 2),
        "m_bot": round(m_bot, 2),
        "leading_scale": round(leading_scale, 4),
        "tracking_em": round(tracking_em, 4),
        "block_gap_scale": round(block_gap_scale, 4),
        "body_width_delta_pt": round(width_delta, 2),
        "top_offset_pt": round(top_offset_pt, 2),
        "toc_row_gap_pt": toc_row_gap_pt,
        "toc_row_pitch_pt": toc_row_pitch_pt,
        "toc_font_size_pt": toc_font_size_pt,
        "figure_caption_gap_pt": figure_caption_gap_pt,
    }


def match_or_register_page_template(
    page_feat: PageLayoutFeatures,
    discovery: BookDiscoveryResult,
    design_spec: BookDesignSpec,
    *,
    vlm_page_type: str | None = None,
) -> tuple[PageTemplate, TemplateMatchResult]:
    """Match any page against `discovery` and resolve (or dynamically register) a `PageTemplate`.

    Never silently returns `None`: out-of-distribution (`unknown`) pages keep `match.is_unknown=True`
    for auditability while registering a clean extension template (`T_ext_*`) so downstream IR,
    solver, and attribution layers always operate on a concrete template.
    """
    match = match_page_to_clusters(page_feat, discovery)
    tmpl = None
    if not match.is_unknown:
        tmpl = design_spec.resolve_template(cluster_id=match.matched_cluster_id)
    if tmpl is None and vlm_page_type:
        role_alias = {
            "title": "title_or_frontmatter",
            "frontmatter": "title_or_frontmatter",
            "copyright": "title_or_frontmatter",
            "colophon": "title_or_frontmatter",
            "toc": "toc",
            "blank": "blank",
            "code": "code_or_listing",
            "body": "body",
        }.get(vlm_page_type, vlm_page_type)
        tmpl = design_spec.resolve_template(semantic_role=role_alias)

    if tmpl is not None:
        return tmpl, match

    # Register an explicit template for this unseen/rare archetype (never leave template_id=None)
    if page_feat.is_blank or vlm_page_type == "blank":
        new_t = PageTemplate(
            template_id="T_blank",
            semantic_role="blank",
            cluster_id="C_blank",
            layout_mode="blank",
            show_header=False,
            show_footer=False,
            exemplar_pages=[page_feat.page_number],
            confidence=0.95,
            notes="Dynamically registered blank template for unseen blank page.",
        )
    else:
        ext_idx = 1 + sum(1 for k in design_spec.templates if k.startswith("T_ext_"))
        role = vlm_page_type or (
            "toc"
            if page_feat.leader_dot_line_frac >= 0.15
            else (
                "title_or_frontmatter"
                if page_feat.line_count <= 10 and (page_feat.max_internal_gap_frac >= 0.14 or page_feat.centered_line_frac >= 0.3)
                else "body"
            )
        )
        mode: LayoutMode = (
            "anchored"
            if role in {"title", "title_or_frontmatter", "frontmatter", "copyright", "colophon"}
            else ("grid" if role in {"toc", "index", "tabular", "multi_column"} else "flow")
        )
        new_t = PageTemplate(
            template_id=f"T_ext_{ext_idx:02d}",
            semantic_role=role,
            cluster_id=f"C_ext_{ext_idx:02d}",
            layout_mode=mode,
            show_header=bool(page_feat.has_header_band),
            show_footer=bool(page_feat.has_footer_band),
            exemplar_pages=[page_feat.page_number],
            confidence=max(0.45, match.confidence),
            notes=f"Dynamically registered template for out-of-distribution page {page_feat.page_number} ({match.reason}).",
        )
    design_spec.register_template(new_t)
    return new_t, match


class TemplateResolutionRecord(BaseModel):
    """Full auditable decision record separating VisualCluster, SemanticPageType, PageTemplate, and LayoutMode."""

    page_number: int
    raw_cluster_id: str = "unknown"
    vlm_semantic_type: str | None = None
    template_candidates: list[dict[str, Any]] = Field(default_factory=list)
    selected_template_id: str
    selected_semantic_role: str
    selected_layout_mode: LayoutMode
    match_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    semantic_conflict: bool = False
    rejected_templates: list[str] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)
    provisional: bool = False
    is_unknown: bool = False
    geometry_source: str = "global_design"
    effective_frame_pt: dict[str, float] = Field(default_factory=dict)


_SEMANTIC_ROLE_ALIAS: dict[str, str] = {
    "title": "title_or_frontmatter",
    "cover": "title_or_frontmatter",
    "frontmatter": "title_or_frontmatter",
    "copyright": "title_or_frontmatter",
    "colophon": "title_or_frontmatter",
    "toc": "toc",
    "contents": "toc",
    "index": "toc",
    "blank": "blank",
    "code": "code_or_listing",
    "table": "tabular",
    "tabular": "tabular",
    "chapter_opener": "chapter_opener",
    "body": "body",
    "prose": "body",
    "illustrated_body": "illustrated_body",
}


def _roles_semantically_compatible(vlm_role: str, template_role: str) -> bool:
    """True when VLM semantic page type and a candidate PageTemplate role do not conflict."""
    v = _SEMANTIC_ROLE_ALIAS.get(vlm_role.strip().lower(), vlm_role.strip().lower())
    t = _SEMANTIC_ROLE_ALIAS.get(template_role.strip().lower(), template_role.strip().lower())
    if v == t:
        return True
    if v in {"body", "illustrated_body", "code_or_listing", "chapter_opener"} and t in {
        "body",
        "illustrated_body",
        "general",
    }:
        return True
    return bool(v == "title_or_frontmatter" and t in {"title_or_frontmatter", "anchored"})


def reconcile_page_template_with_vlm_semantics(
    *,
    page_number: int,
    current_template: PageTemplate,
    match: TemplateMatchResult,
    design_spec: BookDesignSpec,
    vlm_page_type: str | None,
    page_feat: PageLayoutFeatures | None = None,
) -> tuple[PageTemplate, TemplateResolutionRecord]:
    """Resolve conflicts between unsupervised VisualCluster template and real VLM SemanticPageType."""
    candidates_log: list[dict[str, Any]] = []
    for c in match.top_candidates:
        cid = str(c.get("cluster_id", ""))
        cand_t = design_spec.resolve_template(cluster_id=cid)
        candidates_log.append(
            {
                "cluster_id": cid,
                "template_id": cand_t.template_id if cand_t else None,
                "semantic_role": cand_t.semantic_role if cand_t else str(c.get("hint", "")),
                "layout_mode": cand_t.layout_mode if cand_t else None,
                "distance": c.get("distance"),
            }
        )

    if not vlm_page_type:
        rec = TemplateResolutionRecord(
            page_number=page_number,
            raw_cluster_id=match.matched_cluster_id,
            vlm_semantic_type=None,
            template_candidates=candidates_log,
            selected_template_id=current_template.template_id,
            selected_semantic_role=current_template.semantic_role,
            selected_layout_mode=current_template.layout_mode,
            match_confidence=match.confidence,
            semantic_conflict=False,
            provisional=current_template.template_id.startswith("T_ext_"),
            is_unknown=match.is_unknown,
        )
        return current_template, rec

    canon_role = _SEMANTIC_ROLE_ALIAS.get(vlm_page_type.strip().lower(), vlm_page_type.strip().lower())
    # If the page only matched a fallback provisional extension (`T_ext_*`), prefer a real declared
    # template matching `canon_role` when one exists in `design_spec.templates`!
    if current_template.template_id.startswith("T_ext_"):
        real_match = next(
            (
                t
                for t in design_spec.templates.values()
                if not t.template_id.startswith(("T_ext_", "T_prov_"))
                and _roles_semantically_compatible(canon_role, t.semantic_role)
            ),
            None,
        )
        if real_match is not None:
            rec = TemplateResolutionRecord(
                page_number=page_number,
                raw_cluster_id=match.matched_cluster_id,
                vlm_semantic_type=vlm_page_type,
                template_candidates=candidates_log,
                selected_template_id=real_match.template_id,
                selected_semantic_role=real_match.semantic_role,
                selected_layout_mode=real_match.layout_mode,
                match_confidence=max(0.70, match.confidence),
                semantic_conflict=False,
                provisional=False,
                is_unknown=False,
            )
            return real_match, rec

    if _roles_semantically_compatible(canon_role, current_template.semantic_role):
        rec = TemplateResolutionRecord(
            page_number=page_number,
            raw_cluster_id=match.matched_cluster_id,
            vlm_semantic_type=vlm_page_type,
            template_candidates=candidates_log,
            selected_template_id=current_template.template_id,
            selected_semantic_role=current_template.semantic_role,
            selected_layout_mode=current_template.layout_mode,
            match_confidence=match.confidence,
            semantic_conflict=False,
            provisional=current_template.template_id.startswith("T_ext_"),
            is_unknown=match.is_unknown,
        )
        return current_template, rec

    rejected = [current_template.template_id]
    reasons = [
        f"semantic_conflict:vlm={vlm_page_type}({canon_role})!=template={current_template.template_id}({current_template.semantic_role})"
    ]

    for c in match.top_candidates:
        cand_t = design_spec.resolve_template(cluster_id=str(c.get("cluster_id", "")))
        if cand_t is not None and _roles_semantically_compatible(canon_role, cand_t.semantic_role):
            rec = TemplateResolutionRecord(
                page_number=page_number,
                raw_cluster_id=match.matched_cluster_id,
                vlm_semantic_type=vlm_page_type,
                template_candidates=candidates_log,
                selected_template_id=cand_t.template_id,
                selected_semantic_role=cand_t.semantic_role,
                selected_layout_mode=cand_t.layout_mode,
                match_confidence=max(0.55, match.confidence),
                semantic_conflict=True,
                rejected_templates=rejected,
                rejection_reasons=reasons,
                provisional=False,
                is_unknown=False,
            )
            return cand_t, rec

    existing = design_spec.resolve_template(semantic_role=canon_role)
    if existing is not None:
        rec = TemplateResolutionRecord(
            page_number=page_number,
            raw_cluster_id=match.matched_cluster_id,
            vlm_semantic_type=vlm_page_type,
            template_candidates=candidates_log,
            selected_template_id=existing.template_id,
            selected_semantic_role=existing.semantic_role,
            selected_layout_mode=existing.layout_mode,
            match_confidence=0.75,
            semantic_conflict=True,
            rejected_templates=rejected,
            rejection_reasons=reasons,
            provisional=existing.template_id.startswith(("T_ext_", "T_prov_")),
            is_unknown=False,
        )
        return existing, rec

    if canon_role == "blank":
        new_t = PageTemplate(
            template_id="T_blank",
            semantic_role="blank",
            cluster_id="C_blank",
            layout_mode="blank",
            show_header=False,
            show_footer=False,
            exemplar_pages=[page_number],
            confidence=0.95,
            notes="Registered semantic blank template after resolving visual cluster conflict.",
        )
        design_spec.register_template(new_t)
    else:
        desired_mode: LayoutMode = (
            "anchored"
            if canon_role == "title_or_frontmatter"
            else ("grid" if canon_role in {"toc", "tabular", "multi_column"} else "flow")
        )
        tid = f"T_prov_{canon_role}"
        if tid in design_spec.templates:
            new_t = design_spec.templates[tid]
        else:
            new_t = PageTemplate(
                template_id=tid,
                semantic_role=canon_role,
                cluster_id=None,
                layout_mode=desired_mode,
                show_header=(
                    bool(page_feat.has_header_band)
                    if page_feat is not None
                    else (canon_role not in {"title_or_frontmatter", "blank"})
                ),
                show_footer=(
                    bool(page_feat.has_footer_band)
                    if page_feat is not None
                    else (canon_role not in {"title_or_frontmatter", "blank"})
                ),
                exemplar_pages=[page_number],
                confidence=0.72,
                notes=f"Provisional semantic template created for `{canon_role}` after rejecting `{current_template.template_id}`.",
            )
            design_spec.register_template(new_t)

    rec = TemplateResolutionRecord(
        page_number=page_number,
        raw_cluster_id=match.matched_cluster_id,
        vlm_semantic_type=vlm_page_type,
        template_candidates=candidates_log,
        selected_template_id=new_t.template_id,
        selected_semantic_role=new_t.semantic_role,
        selected_layout_mode=new_t.layout_mode,
        match_confidence=new_t.confidence,
        semantic_conflict=True,
        rejected_templates=rejected,
        rejection_reasons=reasons,
        provisional=(new_t.template_id.startswith("T_prov_")),
        is_unknown=False,
    )
    return new_t, rec
