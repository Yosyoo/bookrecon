"""BookRecon Global Book-Hierarchy Constrained VLM Engine (`hierarchical_vlm.py`).

Replaces Red/Blue pixel-diff local fitting (which induces per-page spacing reward hacking)
with a principled 3-stage publishing architecture:

  - **Stage 0 (Objective Physical Metrology — Deterministic)**:
    Trim size, odd/even margins, body size & leading (S2/S3), multi-script font catalog +
    S4/visual font arbitration, 2D period topology (`．` vs `。`), circled footnote detection,
    pre-vectorized figure PDFs & measured `#table` assets (`nontext/`), and high-recall
    PaddleOCR/VL text+formula reference transcripts.

  - **Stage 1 (Cross-Page Global Book Hierarchy Inversion -> Locked `book_theme.typ`)**:
    VLM observes sampled pages across the entire book jointly (plus header/footer zoom strips)
    and outputs ONE strictly typed `BookHierarchySpec` JSON covering every hierarchy level
    (`h1`, `h2`, `theorem_box`, `theorem_inline`, `example_block`, `proof_block`, `sidebar_wrap`,
    `quote_box`, `exercise_block`, `footnote`, `header`, `footer`).
    `compile_book_theme_typst` compiles `BookHierarchySpec` deterministically into locked Typst 0.15
    macros — including `#wrap-box` (1:1 rectangular wrap-around) and `#side-figure` (1:1 mixed
    text-figure side-by-side layout).

  - **Stage 2 (Constrained Per-Page Semantic & Spatial Composition)**:
    VLM reads each clean original scan + Paddle reference + vector figure manifest and emits ONLY
    declarative calls to the locked `book_theme.typ` macros. `enforce_page_hierarchy_constraints`
    hard-blocks per-page `#set par/text/page`, negative `#v(-...)`, and ad-hoc style drift so
    every instance of a hierarchy level across the entire book renders identically.

  - **Stage 3 (Two-Tier Relational & Spatial Visual QA — ZERO Red/Blue Pixel Diff!)**:
    * Tier A (Cross-Page Global Calibration): VLM inspects clean `[Scan | Render]` pairs across
      pages to calibrate book-wide `BookHierarchySpec` parameters (header/footer alignment,
      theorem styling, global leading scale) ONCE for the entire book.
    * Tier B (Per-Page Relational Audit): VLM inspects clean `[Scan | Render]` side-by-side
      (NO Red/Blue pixel soup!) to verify where every word/line sits (column/wrap split points),
      each figure/box's relative position & width, hierarchy tags, and missing/garbled formulas.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import pdfplumber
import pypdfium2 as pdfium
from pydantic import BaseModel, Field, ValidationError
from pypdf import PdfReader

from ..bench.layout import (
    CharPositionMetrics,
    LayoutDelta,
    LayoutIR,
    compare_layout,
    measure_layout,
)
from ..config import VLMConfig
from ..content.formula_onnx import recognize_page_display_formulas_onnx
from ..design import (
    BookDesignSpec,
    PageTemplate,
    build_design_spec_from_discovery,
    estimate_page_body_frame,
    match_or_register_page_template,
    reconcile_page_template_with_vlm_semantics,
    reproject_text_regions_to_frame,
    resolve_effective_page_geometry,
)
from ..design.style_discovery import (
    StyleDictionary,
    audit_page_style_runs,
    audit_style_dictionary_in_pdf,
    compile_style_dictionary_typst,
    discover_book_visual_styles,
    interpret_visual_styles_vlm,
    match_style_dictionary_fonts,
)
from ..discovery import (
    BookDiscoveryResult,
    cluster_book_pages,
    discover_book_page_types,
    extract_page_layout_features,
)
from ..evidence import (
    BookEvidenceStore,
    EvidenceValue,
    FailureRecord,
    PageEvidence,
    PageReconstructionStatus,
)
from ..evidence.watermarks import mark_watermark_artifact_lines
from ..glyphs.font_catalog import (
    InferredFontPalette,
    discover_multiscript_catalog,
    infer_book_font_palette_mllm,
)
from ..glyphs.font_detector_onnx import classify_page_lines_onnx
from ..glyphs.role_font_matcher import (
    RoleFontSample,
    match_role_font_with_real_typst,
    preflight_resolve_typst_fonts,
    verify_pdf_embedded_fonts,
)
from ..ir import PageIR, page_plan_to_ir
from ..ir.marginalia import measure_strips
from ..ir.spatial import parallel_recovery_candidate, spatial_hints
from ..nontext.layout import run_doclayout_bp
from ..program import BookProgram
from ..punctuation import infer_book_period_style, normalize_text_period_style
from ..quality import assess_report
from ..solver import (
    SolverParameterBounds,
    TypographyParams,
    solve_page_ir_with_real_typst,
)
from ..solver.flow_spacing import fit_gaps, measure_anchors, stream_trials
from ..spec.book_census import (
    WholeBookCensus,
    build_whole_book_detail_crops,
    build_whole_book_visual_boards,
    probe_exemplar_period_style,
    render_whole_book_exemplars,
    scan_whole_book_census,
)
from ..spec.template import BookTemplate
from ..typst_engine.compiler import (
    MITEX_PACKAGE_SPEC,
    TypstCompileResult,
    compile_book_typst,
    measure_typst_linebox_ratio,
    mitex_available,
)
from ..typst_engine.ir_compiler import compile_page_ir, flow_theme
from ..typst_engine.palette import BookTypstPalette, build_typst_palette
from ..util import file_hash, stable_hash, write_json
from ..verification import (
    AttributedError,
    FeedbackRouter,
    attribute_book_errors,
    attribute_page_errors,
    build_page_verification_dimensions,
    has_reliable_geometry_trigger,
    summarize_verification_by_page_type,
)
from ..verification.page_dimensions import lost_dominant_dark_region
from ..vlm_client import call_mllm_vision, vlm_is_configured
from .figure_verify import (
    FigureAssetCheck,
    collect_expected_figures,
    verify_pdf_vector_figures,
)
from .layout_fit import propose_table_inset, solve_book_leading
from .master_ornament import (
    HeaderLogoSpec,
    HeaderMasterAssets,
    _edit_distance,
    extract_book_header_master_assets,
)
from .omissions import omission_crops
from .page_metrology import (
    _RE_CJK,
    _RE_NUM_TAG,
    _analyze_book_rule_geometry,
    _append_trace,
    _build_contact_sheet,
    _build_header_footer_zoom_sheet,
    _build_page_reference_manifest,
    _cjk_bigrams,
    _infer_book_printed_parities,
    _merge_inferred_fonts_into_palette,
    _split_page_slots,
    _strip_code_fence,
    analyze_page_top_header_hint,
    cluster_book_heading_tiers,
    parse_manifest_paragraph_truth,
)
from .page_plan import (
    PagePlan,
    classify_plan_error,
    figure_catalog,
    fix_spacing_call,
    recover_plan_references,
    typst_error,
    unwrap_plan_response,
)
from .prompts import (
    build_cluster_semantic_calibration_prompt,
    build_stage1_hierarchy_prompt,
    build_stage2_compose_prompt,
    build_stage3a_global_calibration_prompt,
    build_stage3b_relational_qa_prompt,
    build_theme_api_doc,
    compound_side_prompt,
    final_review_prompt,
    incomplete_plan_retry_prompt,
    margin_strip_prompt,
    notation_hints,
    omission_evidence_prompt,
    page_theme_summary,
    repair_plan_prompt,
    source_fragment_prompt,
    truncated_plan_prompt,
)
from .source_coverage import Fragment, collect_fragments, coverage, expand_references, issues
from .standalone_spacing import STANDALONE_PAGE_TYPES, try_standalone_spacing_variant
from .table_builder import emit_complex_table_typst, extract_complex_table_from_scan
from .text_regions import (
    RegionBlockFeedback,
    associate_regions_to_blocks,
    extract_text_regions,
)
from .theme_cache import publish_theme, require_manifest, theme_directory, valid_theme

FontRole = Literal["body", "heading", "secondary", "fangsong", "mono"]
AlignRole = Literal["left", "center", "right"]


class PageGeometrySpec(BaseModel):
    """Book-wide locked master page geometry (applied identically across EVERY page, mirrored for odd/even)."""

    margin_inner_pt: float = 52.0  # gutter/binding side: LEFT on printed ODD, RIGHT on printed EVEN
    margin_outer_pt: float = 48.0  # fore-edge side: RIGHT on printed ODD, LEFT on printed EVEN
    margin_top_pt: float = 64.0
    margin_bottom_pt: float = 56.0
    header_ascent_pt: float = 18.0
    footer_descent_pt: float = 16.0


class HeaderMasterSpec(BaseModel):
    present: bool = True
    has_folio: bool = False
    odd_align: Literal["left", "center", "right", "split"] = "right"
    even_align: Literal["left", "center", "right", "split"] = "left"
    rule_style: Literal["none", "full_below", "flanking_short", "double_below", "box_frame"] = "none"
    font_role: FontRole = "body"
    weight: Literal["light", "regular", "bold"] = "regular"
    size_pt: float = 8.0
    odd_logo: HeaderLogoSpec | None = None
    even_logo: HeaderLogoSpec | None = None


class FooterMasterSpec(BaseModel):
    present: bool = False
    odd_align: AlignRole = "right"
    even_align: AlignRole = "left"
    decoration: Literal["plain", "dots", "dashes", "brackets"] = "plain"
    size_pt: float = 9.0


class HeadingLevelSpec(BaseModel):
    font_role: FontRole = "heading"
    bold: bool = True
    size_pt: float = 13.0
    align: AlignRole = "left"
    indent_em: float = 0.0
    space_above_em: float = 0.9
    space_below_em: float = 0.45
    tracking_em: float = 0.0


class TheoremBoxSpec(BaseModel):
    stroke_pt: float = 0.65
    fill_luma: int = 255
    radius_pt: float = 0.0
    inset_x_pt: float = 9.5
    inset_y_pt: float = 7.5
    title_font_role: FontRole = "heading"
    title_bold: bool = True
    space_v_em: float = 0.45


class TheoremInlineSpec(BaseModel):
    whole_bold: bool = True
    font_role: FontRole = "heading"
    indent_em: float = 2.0
    space_above_em: float = 0.45
    space_below_em: float = 0.35


class ExampleBlockSpec(BaseModel):
    has_top_rule: bool = False
    has_bottom_rule: bool = False
    rule_pt: float = 0.5
    lead_font_role: FontRole = "heading"
    lead_bold: bool = True
    space_v_em: float = 0.45


class ProofBlockSpec(BaseModel):
    lead_font_role: FontRole = "heading"
    lead_bold: bool = True
    qed_style: Literal["solid_square", "hollow_square", "none"] = "none"


class SidebarWrapSpec(BaseModel):
    stroke_pt: float = 0.65
    shadow_pt: float = 4.2
    fill_luma: int = 255
    font_role: FontRole = "body"
    size_pt: float = 8.8
    default_width_pct: float = 38.0


class QuoteBoxSpec(BaseModel):
    stroke_pt: float = 0.65
    fill_luma: int = 255
    font_role: FontRole = "secondary"
    size_pt: float = 9.5
    inset_pt: float = 9.0


class IndentQuoteSpec(BaseModel):
    """Unbordered indented secondary-font blockquote (standard in humanities/history/social monographs)."""

    font_role: FontRole = "secondary"
    size_pt: float = 9.8
    left_indent_em: float = 2.0
    right_indent_em: float = 0.0
    first_line_indent_em: float = 2.0
    space_v_em: float = 0.45
    leading_pt: float | None = None
    tracking_em: float | None = None


class CalloutBoxSpec(BaseModel):
    """Shaded / accent-bar callout or algorithm/code box (modern textbooks & journals)."""

    fill_luma: int = 246
    stroke_pt: float = 0.5
    accent_left_pt: float = 0.0
    radius_pt: float = 0.0
    font_role: FontRole = "body"
    size_pt: float = 9.2
    inset_x_pt: float = 9.0
    inset_y_pt: float = 6.5


class TableBlockSpec(BaseModel):
    """Locked book-wide table, caption, and source-note styling."""

    font_role: FontRole = "body"
    size_pt: float = 8.4
    caption_font_role: FontRole = "heading"
    caption_size_pt: float = 9.0
    note_font_role: FontRole = "body"
    note_size_pt: float = 8.0
    note_align: AlignRole = "left"
    note_indent_em: float = 2.0
    space_v_em: float = 0.50


class ExerciseBlockSpec(BaseModel):
    font_role: FontRole = "body"
    size_pt: float = 9.2
    indent_em: float = 2.0
    leading_scale: float = 0.92
    spacing_em: float = 0.45


class FootnoteSpec(BaseModel):
    separator_pct: float = 30.0
    font_role: FontRole = "body"
    size_pt: float = 8.2
    indent_em: float = 2.0
    marker_style: Literal["circled", "arabic"] = "arabic"


class BookHierarchySpec(BaseModel):
    """Book-wide locked L4 semantic hierarchy & style contract (enforced identically on EVERY page)."""

    book_genre: str = "Academic textbook"
    body_indent_em: float = 2.0
    body_justify: bool = True
    body_leading_scale: float = 1.0
    paragraph_gap_em: float = 0.0
    period_style: Literal["fullwidth_dot", "hollow_circle"] = "hollow_circle"
    period_char: Literal["．", "。"] = "。"
    ineq_style: Literal["slanted", "flat"] = "flat"
    bold_vector_style: Literal["bold_upright", "blackboard"] = "bold_upright"
    figure_caption_font_role: FontRole = "heading"
    figure_caption_bold: bool = False
    page_geometry: PageGeometrySpec = Field(default_factory=PageGeometrySpec)
    header: HeaderMasterSpec = Field(default_factory=HeaderMasterSpec)
    footer: FooterMasterSpec = Field(default_factory=FooterMasterSpec)
    h1: HeadingLevelSpec = Field(
        default_factory=lambda: HeadingLevelSpec(size_pt=14.0, align="center", space_above_em=1.2, space_below_em=0.8)
    )
    h2: HeadingLevelSpec = Field(
        default_factory=lambda: HeadingLevelSpec(size_pt=11.5, align="left", space_above_em=0.85, space_below_em=0.4)
    )
    h3: HeadingLevelSpec = Field(
        default_factory=lambda: HeadingLevelSpec(size_pt=10.5, align="left", space_above_em=0.6, space_below_em=0.3)
    )
    theorem_box: TheoremBoxSpec = Field(default_factory=TheoremBoxSpec)
    theorem_inline: TheoremInlineSpec = Field(default_factory=TheoremInlineSpec)
    example_block: ExampleBlockSpec = Field(default_factory=ExampleBlockSpec)
    proof_block: ProofBlockSpec = Field(default_factory=ProofBlockSpec)
    sidebar_wrap: SidebarWrapSpec = Field(default_factory=SidebarWrapSpec)
    quote_box: QuoteBoxSpec = Field(default_factory=QuoteBoxSpec)
    indent_quote: IndentQuoteSpec = Field(default_factory=IndentQuoteSpec)
    callout_box: CalloutBoxSpec = Field(default_factory=CalloutBoxSpec)
    table_block: TableBlockSpec = Field(default_factory=TableBlockSpec)
    exercise_block: ExerciseBlockSpec = Field(default_factory=ExerciseBlockSpec)
    footnote: FootnoteSpec = Field(default_factory=FootnoteSpec)
    custom_theme_typst: str = ""
    custom_api_summary: str = ""
    notes: str = ""


class RelationalPageTelemetry(BaseModel):
    page_number: int
    compiled: bool = False
    compiled_via_ir: bool = False
    visual_verified: bool = False
    page_status: PageReconstructionStatus = "reconstructed"
    page_count: int = 1
    overflow_pt: float = 0.0
    template_id: str | None = None
    template_match_confidence: float | None = None
    template_match_is_unknown: bool = False
    layout_mode: str = "flow"
    is_blank_page: bool = False
    lost_dark_region: bool = False
    solver_evaluations: int = 0
    solver_improved: bool = False
    solver_params: dict[str, Any] = Field(default_factory=dict)
    feedback_actions_count: int = 0
    attributed_errors: list[dict[str, Any]] = Field(default_factory=list)
    image_xobjects: int = 0
    char_overlap_collisions: int = 0
    cjk_recall: float = 0.0
    bigram_recall: float = 0.0
    num_token_recall: float = 1.0
    formula_recall: float = 1.0
    figure_recall: float = 1.0
    bare_math_leaks: int = 0
    literal_dollar_leaks: int = 0
    style_violations_stripped: int = 0
    missing_lines: list[str] = Field(default_factory=list)
    missing_ref_indices: list[int] = Field(default_factory=list)
    fragment_issues: list[str] = Field(default_factory=list)
    fragment_coverage: list[dict] = Field(default_factory=list)
    # Source token deficits (including multiplicity), used only within a run.
    text_deficits: dict[str, int] = Field(default_factory=dict, exclude=True)
    missing_formulas: list[str] = Field(default_factory=list)
    missing_figures: list[str] = Field(default_factory=list)
    unverified_figures: list[str] = Field(default_factory=list)
    figure_verifications: list[FigureAssetCheck] = Field(default_factory=list)
    missing_blockquote: bool = False
    qa_defects_found: int = 0
    rounds_executed: int = 0
    output_page_start: int | None = None
    layout: LayoutDelta | None = None
    region_feedback: list[RegionBlockFeedback] = Field(default_factory=list)
    missing_tables: int = 0
    figure_fidelity_verdicts: list[dict[str, Any]] = Field(default_factory=list)
    visual_verify_blocker: str = ""
    render_revision: int = 0
    verified_render_sha256: str = ""
    verification_dimensions: dict[str, Any] | None = None


_IR_ENGINE_VERSION = "17.0"
_VERIFICATION_SCHEMA_VERSION = "18.0"


class HierarchicalVLMResult(BaseModel):
    engine_version: str = _IR_ENGINE_VERSION
    figure_policy: str = "strict-vector"
    book_typ_path: str
    book_pdf_path: str
    hierarchy_spec_path: str
    theme_typ_path: str
    trace_path: str
    report_path: str
    discovery_path: str | None = None
    book_design_path: str | None = None
    style_dictionary_path: str | None = None
    template_assignments_path: str | None = None
    verification_path: str | None = None
    solver_trace_path: str | None = None
    feedback_trace_path: str | None = None
    book_attribution: dict[str, Any] | None = None
    pages: int
    overflow_pages: int
    total_image_xobjects: int
    total_collisions: int
    mean_cjk_recall: float
    total_style_violations_stripped: int
    compare_images: list[str] = Field(default_factory=list)
    page_telemetry: list[RelationalPageTelemetry] = Field(default_factory=list)
    whole_book_census_path: str | None = None
    whole_book_pages_scanned: int = 0
    whole_book_total_pages: int = 0
    spec_cache_hit: bool = False
    theme_manifest_sha256: str | None = None
    tables_subinspected: int = 0
    layout_review_pages: list[int] = Field(default_factory=list)


_THEME_API_DOC = build_theme_api_doc(include_blockquote=True)


def _font_role_var(role: FontRole) -> str:
    return {
        "body": "FONT_BODY",
        "heading": "FONT_HEADING",
        "secondary": "FONT_SECONDARY",
        "fangsong": "FONT_FANGSONG",
        "mono": "FONT_MONO",
    }.get(role, "FONT_BODY")


def _detect_circled_footnotes(program: BookProgram) -> bool:
    """Detect circled footnote markers ONLY when they appear in the bottom footnote zone or footnote role."""
    hits = 0
    for pg in program.content.get("pages", []):
        ph = float(pg.get("height_bp", 600.0) or 600.0)
        for ln in pg.get("lines", []) or []:
            txt = str(ln.get("text", "")).strip()
            if not txt or not re.match(r"^[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]", txt):
                continue
            role = str(ln.get("style_id", "body"))
            sb = ln.get("source_bbox_bp")
            in_bottom_zone = bool(sb and len(sb) == 4 and float(sb[1]) >= 0.70 * ph)
            if in_bottom_zone or role in ("footnote", "secondary_1"):
                hits += 1
    return hits >= 1


def _detect_book_language(program: BookProgram) -> Literal["zh", "en"]:
    """Detect primary book script/language (`zh` vs `en`) from decoded page lines."""
    cjk_n = 0
    lat_n = 0
    for pg in program.content.get("pages", []):
        for ln in pg.get("lines", []) or []:
            t = str(ln.get("text", ""))
            cjk_n += len(_RE_CJK.findall(t))
            lat_n += len(re.findall(r"[A-Za-z]", t))
    if cjk_n == 0 and lat_n >= 20:
        return "en"
    if (cjk_n + lat_n) > 0 and (cjk_n / (cjk_n + lat_n)) < 0.12 and lat_n >= 40:
        return "en"
    return "zh"


def _measure_indent_quote_line_grid(
    program: BookProgram,
    body_pt: float,
    *,
    quote_linebox_ratio: float = 0.86,
) -> tuple[float | None, float | None]:
    """Measure exact pixel-verified `(leading_pt, tracking_em)` for blockquote lines across the book."""
    q_dys: list[float] = []
    q_char_pitches: list[float] = []
    for pg in program.content.get("pages", []):
        pw = float(pg.get("width_bp", 420.0) or 420.0)
        ph = float(pg.get("height_bp", 595.0) or 595.0)
        qlines: list[tuple[float, float, float, str]] = []
        for ln in pg.get("lines", []) or []:
            role = str(ln.get("style_id", "body"))
            if role not in ("quote", "secondary_2"):
                continue
            sb = ln.get("source_bbox_bp")
            txt = str(ln.get("text", "")).strip()
            if not txt or not sb or len(sb) != 4:
                continue
            bx0, by0, bx1, _by1 = (float(v) for v in sb)
            if by0 < 0.08 * ph or by0 > 0.90 * ph:
                continue
            qlines.append((by0, bx0, bx1, txt))
        if len(qlines) < 3:
            continue
        qlines.sort(key=lambda item: item[0])
        for i in range(1, len(qlines)):
            dy = qlines[i][0] - qlines[i - 1][0]
            if 0.85 * body_pt <= dy <= 2.35 * body_pt:
                q_dys.append(dy)
        for _y0, x0, x1, txt in qlines:
            lw = x1 - x0
            if lw < 0.55 * pw:
                continue
            # Effective em-width count: CJK / fullwidth = 1.0, narrow ASCII = 0.5
            eff_n = sum(1.0 if ord(ch) > 127 else 0.5 for ch in txt if not ch.isspace())
            if eff_n >= 18.0:
                q_char_pitches.append(lw / eff_n)

    q_leading: float | None = None
    if len(q_dys) >= 4:
        med_dy = float(np.median(q_dys))
        q_leading = max(2.0, round(med_dy - quote_linebox_ratio * body_pt, 2))
    q_tracking: float | None = None
    if len(q_char_pitches) >= 4:
        med_cp = float(np.median(q_char_pitches))
        q_tracking = round(max(-0.04, min(0.12, med_cp / max(body_pt, 6.0) - 1.0)), 4)
    return q_leading, q_tracking


def _detect_slanted_inequalities(program: BookProgram) -> bool:
    """Detect Chinese GB slanted inequalities (`⩽` / `⩾`) vs flat (`≤` / `≥`) from decoded lines."""
    slanted = 0
    flat = 0
    for pg in program.content.get("pages", []):
        for ln in pg.get("lines", []) or []:
            t = str(ln.get("text", ""))
            slanted += t.count("⩽") + t.count("⩾") + t.count(r"\leqslant") + t.count(r"\geqslant")
            flat += t.count("≤") + t.count("≥")
    return slanted >= 2 and slanted >= flat


def compile_book_theme_typst(
    spec: BookHierarchySpec,
    palette: BookTypstPalette,
    template: BookTemplate,
    program: BookProgram,
    inferred_fonts: InferredFontPalette | None = None,
    *,
    use_mitex: bool | None = None,
    style_dict: StyleDictionary | None = None,
) -> str:
    """Deterministically compile `BookHierarchySpec` into a locked, bug-free Typst 0.15 `book_theme.typ`."""
    mitex_on = mitex_available() if use_mitex is None else bool(use_mitex)
    body_pt = round(template.body_size_pt, 2)
    raw_pitch = round(template.body_leading_pt, 2)
    book_lang = _detect_book_language(program)
    is_cjk_book = book_lang == "zh"
    pw = round(template.trim_width_bp, 2)
    ph = round(template.trim_height_bp, 2)

    lat_primary = (
        palette.latin_sans_family
        if (inferred_fonts is not None and inferred_fonts.primary_latin_role == "sans")
        else palette.latin_family
    )
    body_cjk = inferred_fonts.body_cjk_family if inferred_fonts is not None else palette.songti_family
    head_cjk = inferred_fonts.heading_cjk_family if inferred_fonts is not None else palette.heiti_family
    sec_cjk = inferred_fonts.secondary_cjk_family if inferred_fonts is not None else palette.kaiti_family
    fang_cjk = inferred_fonts.fangsong_family if inferred_fonts is not None else palette.fangsong_family
    # Measure exact Typst 0.15 zero-leading line-box height ratio for the active body font (~30ms cached).
    # Clamp `body_leading_scale` tightly around 1.0 because `raw_pitch` is ALREADY exact S2 optical pitch!
    probe_font = body_cjk if is_cjk_book else lat_primary
    font_dirs_t = tuple(getattr(palette, "font_dirs", ()) or ())
    linebox_ratio = measure_typst_linebox_ratio(probe_font, font_dirs_t, is_cjk=is_cjk_book)
    base_lead = max(2.2, round((raw_pitch - linebox_ratio * body_pt) * max(0.92, min(1.06, spec.body_leading_scale)), 2))
    par_spacing = round(max(base_lead, base_lead + max(0.0, spec.paragraph_gap_em) * body_pt), 2)
    # The discrete S3 pitch is measured in square CJK ems. Proportional
    # Latin type uses its own advances until a script-specific fit is available.
    body_tracking = 0.0
    if is_cjk_book and "body" in program.spec.styles:
        body_tracking = round(max(0.0, min(0.18, float(program.spec.styles["body"].tracking_em))), 4)
    body_wt = palette.body_weight or "regular"
    justify_str = "true" if spec.body_justify else "false"

    # Header rule & optional master vector/alpha logo rendering logic
    hdr = spec.header
    hdr_fvar = _font_role_var(hdr.font_role)

    def _decorated_title_expr(logo: HeaderLogoSpec | None) -> str:
        if logo is None:
            return "title"
        img_box = (
            f'box(baseline: {logo.baseline_pct:.1f}%, '
            f'image("{logo.asset_rel}", width: {logo.width_pt:.2f}pt, height: {logo.height_pt:.2f}pt))'
        )
        if logo.side == "right":
            return f"[#title#h({logo.gap_pt:.2f}pt)#{img_box}]"
        return f"[#{img_box}#h({logo.gap_pt:.2f}pt)#title]"

    odd_title_expr = _decorated_title_expr(hdr.odd_logo)
    even_title_expr = _decorated_title_expr(hdr.even_logo)

    if hdr.rule_style == "full_below":
        hdr_body = (
            "  stack(dir: ttb, spacing: 3.5pt, content_line, line(length: 100%, stroke: 0.5pt + black))"
        )
    elif hdr.rule_style == "double_below":
        hdr_body = (
            "  stack(dir: ttb, spacing: 2.5pt, content_line, line(length: 100%, stroke: 0.8pt + black), "
            "line(length: 100%, stroke: 0.4pt + black))"
        )
    elif hdr.rule_style == "box_frame":
        hdr_body = (
            "  align(if outer_folio { center } else if is_odd { right } else { left }, "
            "box(stroke: 0.5pt + black, inset: (x: 7pt, y: 2.5pt), content_line))"
        )
    elif hdr.rule_style == "flanking_short":
        def _flank_cols(al: str) -> str:
            if al == "center":
                return "(1fr, auto, 1fr)"
            if al == "left":
                return "(26pt, auto, 1fr)"
            return "(1fr, auto, 26pt)"

        hdr_body = (
            "  let fl_rule = box(width: 100%, move(dy: -2.2pt, line(length: 100%, stroke: 0.45pt + luma(80))))\n"
            f"  if is_odd {{\n"
            f"    grid(columns: {_flank_cols(hdr.odd_align)}, column-gutter: 5pt, align: bottom, fl_rule, dec_title, fl_rule)\n"
            "  } else {\n"
            f"    grid(columns: {_flank_cols(hdr.even_align)}, column-gutter: 5pt, align: bottom, fl_rule, dec_title, fl_rule)\n"
            "  }"
        )
    else:
        hdr_body = "  content_line"

    def _align_expr(al: str) -> str:
        if al == "split":
            return (
                "if folio != none { grid(columns: (1fr, auto), align: horizon, dec_title, folio) } else { align(left)[#dec_title] }"
            )
        if al == "left":
            return "align(left)[#if folio != none { [#folio #h(1.0em) #dec_title] } else { dec_title }]"
        if al == "center":
            return "align(center)[#dec_title]"
        return "align(right)[#if folio != none { [#dec_title #h(1.0em) #folio] } else { dec_title }]"

    # Centered and flanked headers do not include the folio in their title.
    # Reserve symmetric outer tracks, keeping the title centered without overlay.
    if hdr.rule_style == "flanking_short":
        needs_outer_folio = "true"
    else:
        needs_outer_folio = (
            f'if is_odd {{ {str(hdr.odd_align == "center").lower()} }} '
            f'else {{ {str(hdr.even_align == "center").lower()} }}'
        )
    odd_hdr_expr = _align_expr(hdr.odd_align)
    even_hdr_expr = _align_expr(hdr.even_align)

    ftr = spec.footer
    ftr_txt = {
        "dots": "[· #num ·]",
        "dashes": "[- #num -]",
        "brackets": "[\\[#num\\]]",
    }.get(ftr.decoration, "[#num]")

    tb = spec.theorem_box
    tb_fill = f"luma({tb.fill_luma})" if tb.fill_luma < 252 else "none"
    tb_wt = '"bold"' if tb.title_bold else '"regular"'

    ti = spec.theorem_inline
    ti_wt = '"bold"' if ti.whole_bold else '"regular"'

    ex = spec.example_block
    ex_wt = '"bold"' if ex.lead_bold else '"regular"'
    ex_top = "true" if ex.has_top_rule else "false"
    ex_bot = "true" if ex.has_bottom_rule else "false"

    pr = spec.proof_block
    pr_wt = '"bold"' if pr.lead_bold else '"regular"'
    if pr.qed_style == "solid_square":
        qed_def = "#let qed = [#h(1fr)#box(width: 4.2pt, height: 4.2pt, fill: black)]"
    elif pr.qed_style == "hollow_square":
        qed_def = "#let qed = [#h(1fr)#box(width: 4.5pt, height: 4.5pt, stroke: 0.6pt + black)]"
    else:
        qed_def = "#let qed = []"

    sb = spec.sidebar_wrap
    sb_fill = f"luma({sb.fill_luma})" if sb.fill_luma < 252 else "none"
    sb_shadow = max(sb.stroke_pt, sb.shadow_pt)

    qb = spec.quote_box
    qb_fill = f"luma({qb.fill_luma})" if qb.fill_luma < 252 else "none"

    iq = spec.indent_quote
    cb = spec.callout_box
    cb_fill = f"luma({cb.fill_luma})" if cb.fill_luma < 252 else "none"
    cb_stroke = (
        f"(left: {cb.accent_left_pt:.2f}pt + black, top: {cb.stroke_pt:.2f}pt + luma(140), "
        f"right: {cb.stroke_pt:.2f}pt + luma(140), bottom: {cb.stroke_pt:.2f}pt + luma(140))"
        if cb.accent_left_pt > 0.5
        else f"{cb.stroke_pt:.2f}pt + luma(130)"
    )
    tbl = spec.table_block

    fn = spec.footnote
    fn_num = '"①"' if fn.marker_style == "circled" else '"1"'
    fn_fvar = _font_role_var(fn.font_role)
    if fn.marker_style == "circled":
        fn_rules = [
            f"#set footnote(numbering: {fn_num})",
            "#show footnote: set super(size: 0.62em, baseline: -0.35em)",
            f"#set footnote.entry(gap: 0.42em, separator: line(length: {fn.separator_pct:.0f}%, stroke: 0.5pt))",
            "#show footnote.entry: it => {",
            "  let loc = it.note.location()",
            "  let num = numbering(it.note.numbering, ..counter(footnote).at(loc))",
            f"  set text(font: {fn_fvar}, size: {fn.size_pt:.2f}pt)",
            "  set par(first-line-indent: 0pt, hanging-indent: 0pt)",
            f"  [#h({fn.indent_em:.2f}em)#num#h(0.65em)#it.note.body]",
            "}",
        ]
    else:
        fn_rules = [
            f"#set footnote(numbering: {fn_num})",
            f"#set footnote.entry(indent: {fn.indent_em:.2f}em, gap: 0.42em, separator: line(length: {fn.separator_pct:.0f}%, stroke: 0.5pt))",
            f"#show footnote.entry: set text(font: {fn_fvar}, size: {fn.size_pt:.2f}pt)",
        ]

    h1 = spec.h1
    h2 = spec.h2
    h3 = spec.h3
    h1_wt = '"bold"' if h1.bold else '"regular"'
    h2_wt = '"bold"' if h2.bold else '"regular"'
    h3_wt = '"bold"' if h3.bold else '"regular"'

    exl = spec.exercise_block
    exl_lead = max(2.0, round(base_lead * min(0.86, exl.leading_scale), 2))
    pg_geom = spec.page_geometry

    def _emit_heading_macro(name: str, hs: HeadingLevelSpec, wt_str: str) -> list[str]:
        fvar = _font_role_var(hs.font_role)
        return [
            f"#let {name}(align: auto, indent: auto, size: auto, weight: auto, tracking: auto, above: auto, body) = context {{",
            "  let in_anc = IN_ANCHORED_STATE.get()",
            "  let active_sid = ACTIVE_STYLE_STATE.get()",
            "  let active_s = if active_sid != none { BOOK_STYLES.at(active_sid, default: none) } else { none }",
            f"  let sp_abv = if above != auto {{ above }} else if in_anc {{ 0pt }} else {{ {hs.space_above_em:.2f}em }}",
            "  if sp_abv != 0pt { v(sp_abv) }",
            "  set par(first-line-indent: 0pt)",
            f"  let al = if align == auto {{ if indent != auto and indent != 0em and indent != 0pt {{ left }} else {{ {hs.align} }} }} else {{ align }}",
            f"  let ind = if indent == auto {{ if al == left {{ {hs.indent_em:.2f}em }} else {{ 0em }} }} else {{ indent }}",
            f"  let eff_font = if active_s != none {{ active_s.font }} else {{ {fvar} }}",
            f"  let eff_sz = if size != auto {{ size }} else if active_s != none {{ active_s.size }} else {{ {hs.size_pt:.2f}pt }}",
            f"  let eff_wt = if weight != auto {{ weight }} else if active_s != none {{ active_s.weight }} else {{ {wt_str} }}",
            f"  let eff_tr = if tracking != auto {{ tracking }} else if active_s != none {{ active_s.tracking }} else {{ {hs.tracking_em:.2f}em }}",
            "  let styled = text(font: eff_font, weight: eff_wt, size: eff_sz, tracking: eff_tr)[#body]",
            "  if al == left and ind != 0em and ind != 0pt { pad(left: ind)[#std.align(left)[#styled]] } else { std.align(al)[#styled] }",
            f"  if not in_anc {{ v({hs.space_below_em:.2f}em) }}",
            "}",
        ]

    tbl_note_fvar = _font_role_var(tbl.note_font_role)
    tbl_note_expr = (
        f"align(center)[#text(font: {tbl_note_fvar}, size: nt_sz)[#note]]"
        if tbl.note_align == "center"
        else f"block(width: 100%)[#set par(first-line-indent: 0pt, justify: true); #text(font: {tbl_note_fvar}, size: nt_sz)[#h({tbl.note_indent_em:.2f}em)#note]]"
    )
    slanted_ineq_rules = (
        ["#show sym.lt.eq: sym.lt.eq.slant", "#show sym.gt.eq: sym.gt.eq.slant"]
        if spec.ineq_style == "slanted"
        else []
    )
    fig_cap_fvar = _font_role_var(spec.figure_caption_font_role)
    fig_cap_wt = '"bold"' if (spec.figure_caption_bold or spec.figure_caption_font_role == "heading") else '"regular"'
    fig_cap_expr = f"text(font: {fig_cap_fvar}, weight: {fig_cap_wt}, size: 8.8pt)[#caption]"
    fig_row_cap_expr = f"text(font: {fig_cap_fvar}, weight: {fig_cap_wt}, size: 8.8pt)[#it.caption]"
    fig_note_expr = f"text(font: {tbl_note_fvar}, size: 8.0pt)[#note]"

    mitex_header_lines = (
        [f'#import "{MITEX_PACKAGE_SPEC}": mitex, mi']
        if mitex_on
        else [
            "// Offline fallback when `@preview/mitex` is unavailable",
            "#let mi(s) = raw(if type(s) == content { s.text } else { str(s) })",
            "#let mitex(s) = align(center)[#mi(s)]",
        ]
    )

    lines = [
        "// =============================================================================",
        "// BookRecon LOCKED Global Book Hierarchy Theme (`book_theme.typ`)",
        "// Compiled deterministically from `BookHierarchySpec` — identical across ALL pages!",
        "// =============================================================================",
        *mitex_header_lines,
        f'#let FONT_BODY = ((name: "{lat_primary}", covers: "latin-in-cjk"), "{body_cjk}", "FZShuSong-Z01", "Songti SC")',
        f'#let FONT_HEADING = ((name: "{palette.latin_sans_family}", covers: "latin-in-cjk"), "{head_cjk}", "Heiti SC")',
        f'#let FONT_SECONDARY = ((name: "{lat_primary}", covers: "latin-in-cjk"), "{sec_cjk}", "Kaiti SC")',
        f'#let FONT_FANGSONG = ((name: "{lat_primary}", covers: "latin-in-cjk"), "{fang_cjk}", "STFangsong")',
        f'#let FONT_MONO = "{palette.latin_mono_family}"',
        f'#let FONT_MATH = "{palette.math_family}"',
        f"#let PAGE_W = {pw:.2f}pt",
        f"#let PAGE_H = {ph:.2f}pt",
        f"#let MARGIN_INNER = {pg_geom.margin_inner_pt:.2f}pt",
        f"#let MARGIN_OUTER = {pg_geom.margin_outer_pt:.2f}pt",
        f"#let MARGIN_TOP = {pg_geom.margin_top_pt:.2f}pt",
        f"#let MARGIN_BOTTOM = {pg_geom.margin_bottom_pt:.2f}pt",
        f"#let HEADER_ASCENT = {pg_geom.header_ascent_pt:.2f}pt",
        f"#let FOOTER_DESCENT = {pg_geom.footer_descent_pt:.2f}pt",
        f"#let BODY_SIZE = {body_pt:.2f}pt",
        f"#let BODY_LINEBOX_RATIO = {linebox_ratio:.4f}",
        f"#let BODY_TRACKING = {body_tracking:.4f}em",
        f"#let BODY_LEADING = {base_lead:.2f}pt",
        f"#let PAR_SPACING = {par_spacing:.2f}pt",
        "#let IS_ODD_PAGE = true",
        '#let FIG_SCALE_STATE = state("bookrecon-fig-scale", 1.0)',
        '#let LEAD_SCALE_STATE = state("bookrecon-lead-scale", 1.0)',
        '#let IN_ANCHORED_STATE = state("bookrecon-in-anchored", false)',
        '#let ACTIVE_STYLE_STATE = state("bookrecon-active-style", none)',
        compile_style_dictionary_typst(style_dict).rstrip("\n"),
        "#let arc(body) = context {",
        "  let m = measure($#body$)",
        "  let w = m.width",
        "  let bow = calc.min(2.6pt, calc.max(1.5pt, w * 0.08))",
        "  math.attach(math.limits($#body$), t: move(dy: 1.5pt, curve(",
        "    stroke: 0.55pt + black,",
        "    curve.move((0.5pt, bow)),",
        "    curve.quad((w * 0.5, -bow * 0.65), (w - 0.5pt, bow)),",
        "  )))",
        "}",
        "",
        (
            f'#set text(font: FONT_BODY, size: BODY_SIZE, weight: "{body_wt}", tracking: BODY_TRACKING, lang: "zh", region: "cn", cjk-latin-spacing: auto)'
            if is_cjk_book
            else f'#set text(font: FONT_BODY, size: BODY_SIZE, weight: "{body_wt}", tracking: BODY_TRACKING, lang: "en")'
        ),
        f"#set par(leading: BODY_LEADING, spacing: PAR_SPACING, justify: {justify_str}, first-line-indent: (amount: {spec.body_indent_em:.2f}em, all: true))",
        "#show math.equation: set text(font: FONT_MATH)",
        "#show raw: set text(font: (FONT_MONO, ..FONT_BODY))",
        *slanted_ineq_rules,
        "#show math.equation.where(block: true): set block(above: 0.44em, below: 0.44em)",
        "#set math.cases(gap: 0.16em)",
        *fn_rules,
        "",
        "// --- Page Master: Running Header & Footer (Odd/Even Mirrored) ---",
        "#let page-header(title, folio: none, is_odd: true) = {",
        "  set par(first-line-indent: 0pt)",
        f'  set text(font: {hdr_fvar}, size: {hdr.size_pt:.2f}pt, weight: "{hdr.weight}")',
        f"  let dec_title = if is_odd {{ {odd_title_expr} }} else {{ {even_title_expr} }}",
        f"  let content_line = if is_odd {{ {odd_hdr_expr} }} else {{ {even_hdr_expr} }}",
        f"  let outer_folio = {needs_outer_folio}",
        "  let band = {",
        hdr_body if hdr.rule_style == "flanking_short" else "  content_line",
        "  }",
        "  let content_line = if folio != none and outer_folio {",
        "    let l = if is_odd { hide(folio) } else { folio }",
        "    let r = if is_odd { folio } else { hide(folio) }",
        "    grid(columns: (auto, 1fr, auto), column-gutter: 1em, align: horizon, l, band, r)",
        "  } else { band }",
        "  content_line" if hdr.rule_style == "flanking_short" else hdr_body,
        "}",
        "",
        "#let page-footer(num, is_odd: true) = {",
        "  set par(first-line-indent: 0pt)",
        f"  set text(font: FONT_BODY, size: {ftr.size_pt:.2f}pt)",
        f"  if is_odd {{ align({ftr.odd_align}){ftr_txt} }} else {{ align({ftr.even_align}){ftr_txt} }}",
        "}",
        "",
        "// --- Book-Wide Locked Hierarchy Macros ---",
        *_emit_heading_macro("h1", h1, h1_wt),
        "",
        *_emit_heading_macro("h2", h2, h2_wt),
        "",
        *_emit_heading_macro("h3", h3, h3_wt),
        "",
        "#let center-line(body) = { set par(first-line-indent: 0pt); align(center)[#body] }",
        "#let right-line(body) = { set par(first-line-indent: 0pt); align(right)[#body] }",
        "",
        "#let lead(body) = text(font: "
        + f"{_font_role_var(pr.lead_font_role)}, weight: {pr_wt}"
        + ")[#body]",
        qed_def,
        "",
        "#let noindent(body) = { set par(first-line-indent: 0pt); body }",
        "",
        "#let par-geom(left: 0pt, right: 0pt, first: auto, hanging: 0pt, body) = {",
        "  pad(left: left, right: right)[",
        "    #if first != auto {",
        "      set par(first-line-indent: (amount: first, all: true), hanging-indent: hanging)",
        "      body",
        "      parbreak()",
        "    } else {",
        "      set par(hanging-indent: hanging)",
        "      body",
        "      parbreak()",
        "    }",
        "  ]",
        "}",
        "",
        "#let theorem-box(title: none, body) = {",
        f"  v({tb.space_v_em:.2f}em)",
        f"  block(width: 100%, stroke: {tb.stroke_pt:.2f}pt + black, fill: {tb_fill}, radius: {tb.radius_pt:.2f}pt, inset: (x: {tb.inset_x_pt:.1f}pt, y: {tb.inset_y_pt:.1f}pt), breakable: false)[",
        "    #set par(first-line-indent: 0pt)",
        f"    #if title != none {{ [#text(font: {_font_role_var(tb.title_font_role)}, weight: {tb_wt})[#title]#v(0.28em)] }}",
        "    #body",
        "  ]",
        f"  v({tb.space_v_em:.2f}em)",
        "}",
        "",
        "#let theorem-inline(body) = {",
        f"  v({ti.space_above_em:.2f}em)",
        f"  block(width: 100%, breakable: true)[#set par(first-line-indent: 0pt, justify: true); #text(font: {_font_role_var(ti.font_role)}, weight: {ti_wt})[#h({ti.indent_em:.2f}em)#body]]",
        f"  v({ti.space_below_em:.2f}em)",
        "}",
        "",
        f"#let example-block(top-rule: {ex_top}, bottom-rule: {ex_bot}, body) = {{",
        f"  v({ex.space_v_em:.2f}em)",
        f"  if top-rule {{ line(length: 100%, stroke: {ex.rule_pt:.2f}pt + black); v(0.35em) }}",
        "  block(width: 100%, breakable: true)[#set par(first-line-indent: 0pt); #body]",
        f"  if bottom-rule {{ v(0.35em); line(length: 100%, stroke: {ex.rule_pt:.2f}pt + black) }}",
        f"  v({ex.space_v_em:.2f}em)",
        "}",
        "",
        "#let indent-quote(body) = {",
        f"  v({iq.space_v_em:.2f}em, weak: true)",
        f"  pad(left: {iq.left_indent_em:.2f}em, right: {iq.right_indent_em:.2f}em)[",
        f"    #set text(font: {_font_role_var(iq.font_role)}, size: {body_pt if abs(iq.size_pt - body_pt) <= 0.6 else iq.size_pt:.2f}pt, "
        + (f"tracking: {iq.tracking_em:.4f}em)" if iq.tracking_em is not None else "tracking: BODY_TRACKING)"),
        (
            f"    #context {{ let ls = LEAD_SCALE_STATE.get(); set par(leading: {iq.leading_pt:.2f}pt * ls, spacing: {iq.leading_pt:.2f}pt * ls, first-line-indent: (amount: {iq.first_line_indent_em:.2f}em, all: true), justify: true); body }}"
            if iq.leading_pt is not None
            else f"    #set par(first-line-indent: (amount: {iq.first_line_indent_em:.2f}em, all: true), justify: true)\n    #body"
        ),
        "  ]",
        f"  v({iq.space_v_em:.2f}em, weak: true)",
        "}",
        "",
        "#let blockquote(body) = indent-quote(body)",
        "#let indent-body(body) = { body }",
        "",
        "#let quote-box(body) = {",
        "  v(0.35em)",
        f"  block(width: 100%, stroke: {qb.stroke_pt:.2f}pt + black, fill: {qb_fill}, inset: {qb.inset_pt:.1f}pt, breakable: false)[",
        f"    #set text(font: {_font_role_var(qb.font_role)}, size: {qb.size_pt:.2f}pt)",
        "    #set par(first-line-indent: 0pt)",
        "    #body",
        "  ]",
        "  v(0.35em)",
        "}",
        "",
        "#let callout-box(title: none, body) = {",
        "  v(0.40em)",
        f"  block(width: 100%, stroke: {cb_stroke}, fill: {cb_fill}, radius: {cb.radius_pt:.2f}pt, inset: (x: {cb.inset_x_pt:.1f}pt, y: {cb.inset_y_pt:.1f}pt), breakable: false)[",
        f"    #set text(font: {_font_role_var(cb.font_role)}, size: {cb.size_pt:.2f}pt)",
        "    #set par(first-line-indent: 0pt)",
        "    #if title != none { [#text(font: FONT_HEADING, weight: \"bold\")[#title]#v(0.25em)] }",
        "    #body",
        "  ]",
        "  v(0.40em)",
        "}",
        "",
        "#let vcell(body) = {",
        "  set par(first-line-indent: 0pt, leading: 0.16em)",
        "  if type(body) == str {",
        "    align(center + horizon)[#body.clusters().join(linebreak())]",
        "  } else {",
        "    align(center + horizon)[#body]",
        "  }",
        "}",
        "",
        "#let table-block(caption: none, caption-align: center, note: none, size: none, compact: false, body) = {",
        f"  let v_sp = if compact {{ 0.22em }} else {{ {tbl.space_v_em:.2f}em }}",
        f"  let t_sz = if size != none {{ size }} else if compact {{ {max(5.8, tbl.size_pt - 1.6):.2f}pt }} else {{ {tbl.size_pt:.2f}pt }}",
        f"  let cap_sz = if compact {{ {max(7.2, tbl.caption_size_pt - 1.0):.2f}pt }} else {{ {tbl.caption_size_pt:.2f}pt }}",
        f"  let nt_sz = if compact {{ {max(6.4, tbl.note_size_pt - 1.0):.2f}pt }} else {{ {tbl.note_size_pt:.2f}pt }}",
        "  v(v_sp)",
        "  block(width: 100%, breakable: true)[",
        "    #set par(first-line-indent: 0pt, leading: if compact { 0.42em } else { 0.55em })",
        f"    #if caption != none {{ align(caption-align)[#text(font: {_font_role_var(tbl.caption_font_role)}, weight: \"bold\", size: cap_sz)[#caption]]; v(if compact {{ 0.14em }} else {{ 0.28em }}) }}",
        f"    #set text(font: {_font_role_var(tbl.font_role)}, size: t_sz)",
        "    #align(center)[#body]",
        f"    #if note != none {{ v(if compact {{ 0.12em }} else {{ 0.25em }}); {tbl_note_expr} }}",
        "  ]",
        "  v(v_sp)",
        "}",
        "",
        "#let exercise-block(body) = {",
        f"  set text(font: {_font_role_var(exl.font_role)}, size: {exl.size_pt:.2f}pt)",
        f"  show math.equation: set text(font: FONT_MATH, size: {exl.size_pt:.2f}pt)",
        f"  set par(first-line-indent: (amount: {exl.indent_em:.2f}em, all: true), leading: {exl_lead:.2f}pt, spacing: {max(exl_lead, round(exl.spacing_em * exl.size_pt, 2)):.2f}pt)",
        "  body",
        "}",
        "",
        "// --- Orthogonal Universal Layout Primitives (Hanging Indent, Leader Row, Equation Tag) ---",
        "#let hanging(indent: 2em, size: none, body) = {",
        "  if size != none {",
        "    set text(size: size)",
        "    set par(first-line-indent: 0pt, hanging-indent: indent, justify: true)",
        "    body",
        "  } else {",
        "    set par(first-line-indent: 0pt, hanging-indent: indent, justify: true)",
        "    body",
        "  }",
        "}",
        "",
        "#let leader-row(indent: 0em, fill: \".\", size: none, bold: false, font-role: \"body\", left_part, right_part) = context {",
        "  let active_sid = ACTIVE_STYLE_STATE.get()",
        "  let active_s = if active_sid != none { BOOK_STYLES.at(active_sid, default: none) } else { none }",
        "  let f = if active_s != none { active_s.font } else if font-role == \"heading\" { FONT_HEADING } else if font-role == \"secondary\" { FONT_SECONDARY } else if font-role == \"fangsong\" { FONT_FANGSONG } else { FONT_BODY }",
        "  let wt = if bold { \"bold\" } else if active_s != none { active_s.weight } else { \"regular\" }",
        "  let sz = if size != none { size } else if active_s != none { active_s.size } else { BODY_SIZE }",
        "  set par(first-line-indent: 0pt)",
        "  set text(font: f, weight: wt, size: sz)",
        "  let row_content = [#left_part#h(0.35em)#box(width: 1fr, repeat(gap: 0.18em)[#fill])#h(0.35em)#right_part]",
        "  block(width: 100%)[#pad(left: indent)[#row_content]]",
        "}",
        "",
        "// --- 1:1 Mixed Text-Figure, Equation-Tag & Wrap-Around Primitives ---",
        "#let eq-tag(tag: none, body) = {",
        "  v(0.20em)",
        "  let inner = { set par(first-line-indent: 0pt); body }",
        "  grid(columns: (3.6em, 1fr, 3.6em), align: horizon, [], align(center)[#inner], align(right)[#if tag != none { tag }])",
        "  v(0.20em)",
        "}",
        "",
        f"#let wrap-box(side: left, width: {sb.default_width_pct:.0f}%, note: [], beside: [], below: none) = {{",
        "  let card = block(",
        "    width: 100%,",
        f"    stroke: (top: {sb.stroke_pt:.2f}pt + black, left: {sb.stroke_pt:.2f}pt + black, right: {sb_shadow:.2f}pt + black, bottom: {sb_shadow:.2f}pt + black),",
        f"    fill: {sb_fill},",
        "    inset: (x: 7.5pt, y: 6.5pt),",
        "  )[",
        f"    #set text(font: {_font_role_var(sb.font_role)}, size: {sb.size_pt:.2f}pt)",
        "    #set par(first-line-indent: 0pt, justify: true)",
        "    #note",
        "  ]",
        "  let prose = [#set par(first-line-indent: 0pt, justify: true); #beside]",
        "  if side == left {",
        "    grid(columns: (width, 1fr), column-gutter: 12pt, align: top, card, prose)",
        "  } else {",
        "    grid(columns: (1fr, width), column-gutter: 12pt, align: top, prose, card)",
        "  }",
        "  if below != none {",
        "    v(0.15em)",
        "    block(width: 100%, breakable: true)[#set par(first-line-indent: 0pt); #below]",
        "  }",
        "}",
        "",
        "#let side-figure(side: right, width: 38%, fig: none, caption: none, below: none, body) = {",
        "  let img_blk = block(width: 100%)[",
        "    #set par(first-line-indent: 0pt)",
        "    #if fig != none { align(center)[#image(fig, width: 100%)] }",
        f"    #if caption != none {{ v(0.2em); align(center)[#{fig_cap_expr}] }}",
        "  ]",
        "  let txt_blk = [#set par(justify: true); #body]",
        "  if side == right {",
        "    grid(columns: (1fr, width), column-gutter: 12pt, align: top, txt_blk, img_blk)",
        "  } else {",
        "    grid(columns: (width, 1fr), column-gutter: 12pt, align: top, img_blk, txt_blk)",
        "  }",
        "  if below != none {",
        "    v(0.20em)",
        "    block(width: 100%, breakable: true)[#below]",
        "  }",
        "}",
        "",
        "#let figure-row(items: (), fig-width: 86%, max-height: none, widths: none, gaps: none) = context {",
        "  let fs = FIG_SCALE_STATE.get()",
        "  v(0.18em)",
        "  let n = calc.max(1, items.len())",
        "  let cells = items.map(it => block(width: 100%)[",
        "    #set par(first-line-indent: 0pt)",
        '    #if "fig" in it {',
        '      let w_eff = (if "width" in it { it.width } else { fig-width }) * fs',
        '      if max-height != none { align(center)[#image(it.fig, width: w_eff, height: max-height * fs, fit: "contain")] } else { align(center)[#image(it.fig, width: w_eff)] }',
        "    }",
        f'    #if "caption" in it and it.caption != none {{ v(0.18em); align(center)[#{fig_row_cap_expr}] }}',
        "  ])",
        "  let use_exact = (",
        "    type(widths) == array",
        "    and type(gaps) == array",
        "    and items.len() >= 2",
        "    and widths.len() == items.len()",
        "    and gaps.len() == items.len() - 1",
        "    and widths.all(w => type(w) == length and w > 0pt)",
        "    and gaps.all(g => type(g) == length and g >= 0pt)",
        "  )",
        "  let fallback = grid(",
        "    columns: (1fr,) * n,",
        "    column-gutter: 12pt,",
        "    align: bottom + center,",
        "    ..cells,",
        "  )",
        "  if use_exact {",
        "    let total_w = widths.sum(default: 0pt) + gaps.sum(default: 0pt)",
        "    layout(size => {",
        "      if total_w <= size.width {",
        "        align(center)[#grid(",
        "          columns: widths,",
        "          column-gutter: gaps,",
        "          align: bottom + center,",
        "          ..cells,",
        "        )]",
        "      } else {",
        "        fallback",
        "      }",
        "    })",
        "  } else {",
        "    fallback",
        "  }",
        "  v(0.18em)",
        "}",
        "",
        "#let block-figure(fig: none, width: 60%, caption: none, note: none, caption-gap: 0.22em) = context {",
        "  let fs = FIG_SCALE_STATE.get()",
        "  v(0.30em)",
        "  align(center)[",
        "    #set par(first-line-indent: 0pt)",
        "    #if fig != none { image(fig, width: width * fs) }",
        f"    #if caption != none {{ v(caption-gap); {fig_cap_expr} }}",
        f"    #if note != none {{ v(0.14em); {fig_note_expr} }}",
        "  ]",
        "  v(0.30em)",
        "}",
        "",
        "#let two-col(left_item, right_item) = {",
        "  grid(columns: (1fr, 1fr), column-gutter: 12pt, [#set par(first-line-indent: 0pt); #left_item], [#set par(first-line-indent: 0pt); #right_item])",
        "}",
        "",
        "#let three-col(a, b, c) = {",
        "  grid(columns: (1fr, 1fr, 1fr), column-gutter: 10pt, [#set par(first-line-indent: 0pt); #a], [#set par(first-line-indent: 0pt); #b], [#set par(first-line-indent: 0pt); #c])",
        "}",
        "",
        "#let multi-col(cols: 2, body) = {",
        "  columns(cols, gutter: 14pt)[#body]",
        "}",
        "",
        "#let text-region(left: 0pt, width: auto, size: none, pitch: none, indent: 2em, hanging: 0em, tracking: none, body) = {",
        "  let inner = context {",
        "    let ls = LEAD_SCALE_STATE.get()",
        "    let eff_sz = if size != none { size } else { BODY_SIZE }",
        "    let eff_lead = if pitch != none {",
        "      calc.max(1.5pt, (pitch - eff_sz * BODY_LINEBOX_RATIO) * ls)",
        "    } else {",
        "      BODY_LEADING * ls",
        "    }",
        "    set par(leading: eff_lead, spacing: eff_lead, justify: true, first-line-indent: (amount: indent, all: true), hanging-indent: hanging)",
        "    if size != none and tracking != none {",
        "      set text(size: size, tracking: tracking)",
        "      body",
        "      parbreak()",
        "    } else if size != none {",
        "      set text(size: size)",
        "      body",
        "      parbreak()",
        "    } else if tracking != none {",
        "      set text(tracking: tracking)",
        "      body",
        "      parbreak()",
        "    } else {",
        "      body",
        "      parbreak()",
        "    }",
        "  }",
        "  let framed = if width != auto {",
        "    block(width: width, breakable: true)[#inner]",
        "  } else {",
        "    block(width: 100%, breakable: true)[#inner]",
        "  }",
        "  if left != 0pt { pad(left: left)[#framed] } else { framed }",
        "}",
        "",
        "#let kv-grid(cols: 2, paired: false, items) = {",
        "  set par(first-line-indent: 0pt, justify: false)",
        "  let col_spec = if paired and calc.rem(cols, 2) == 0 {",
        "    (auto, 1fr) * int(cols / 2)",
        "  } else if cols == 2 {",
        "    (auto, 1fr)",
        "  } else {",
        "    (1fr,) * cols",
        "  }",
        "  grid(columns: col_spec, column-gutter: 10pt, row-gutter: 0.35em, align: top, ..items)",
        "}",
        "",
        "#let blank-page() = box(width: 0pt, height: 0pt)[]",
        "",
        "#let code-block(code, lang: \"\", size: none) = context {",
        "  let active_sid = ACTIVE_STYLE_STATE.get()",
        "  let active_s = if active_sid != none { BOOK_STYLES.at(active_sid, default: none) } else { none }",
        "  let eff_font = if active_s != none { active_s.font } else { (FONT_MONO, ..FONT_BODY) }",
        "  let eff_sz = if size != none { size } else if active_s != none { active_s.size } else { BODY_SIZE * 0.88 }",
        "  let ls = LEAD_SCALE_STATE.get()",
        "  set par(first-line-indent: 0pt, justify: false, leading: calc.max(2.5pt, BODY_LEADING * 0.85 * ls))",
        "  block(width: 100%, inset: (x: 4pt, y: 3pt), breakable: true)[",
        "    #set text(font: eff_font, size: eff_sz, tracking: 0em)",
        "    #show raw: set text(font: eff_font, size: eff_sz, tracking: 0em)",
        "    #raw(code, block: true)",
        "  ]",
        "}",
        "",
        "#let anchored-page(body) = {",
        "  set par(first-line-indent: 0pt, justify: false)",
        "  IN_ANCHORED_STATE.update(true)",
        "  block(width: 100%, height: 100%)[#body]",
        "  IN_ANCHORED_STATE.update(false)",
        "}",
        "",
        "#let anchored-zone(zone: \"center\", align: center, y-frac: none, body) = {",
        "  set par(first-line-indent: 0pt, justify: false)",
        "  let inner = block(width: 100%)[#std.align(align)[#body]]",
        "  if y-frac != none {",
        "    place(top + left, dy: y-frac * 100%)[#inner]",
        "  } else {",
        "    inner",
        "  }",
        "}",
        "",
        "#let fn(body) = footnote(body)",
        "",
        "#let uwave(body) = context {",
        "  let m = measure(body)",
        "  let w = m.width",
        "  let amp = 0.85pt",
        "  let period = 4.5pt",
        "  let n = calc.max(2, int(calc.round(w / period)))",
        "  let step = w / n",
        "  box(width: w)[#set par(first-line-indent: 0pt);#body#place(bottom + left, dx: 0pt, dy: 3.1pt, curve(",
        "    stroke: 0.55pt + black,",
        "    curve.move((0pt, 0pt)),",
        "    ..for i in range(n) {",
        "      let x0 = i * step",
        "      let xm = (i + 0.5) * step",
        "      let x1 = (i + 1.0) * step",
        "      (",
        "        curve.quad((x0 + step * 0.25, -amp * 1.4), (xm, 0pt)),",
        "        curve.quad((xm + step * 0.25, amp * 1.4), (x1, 0pt)),",
        "      )",
        "    },",
        "  ))]",
        "}",
        "",
        "// Suppress unused-variable warning in Typst if `ex_wt` referenced later",
        f"#let _EX_LEAD_WT = {ex_wt}",
        "",
    ]
    lines.append(flow_theme())
    custom_code = (spec.custom_theme_typst or "").strip()
    if custom_code:
        lines.extend(
            [
                "// --- Book-Specific Locked Theme Extensions (Stage 1 VLM-Defined) ---",
                custom_code,
                "",
            ]
        )
    return "\n".join(lines)


def _sanitize_and_validate_custom_theme(
    base_theme_typ: str,
    raw_custom_typ: str,
    palette: BookTypstPalette,
    work_dir: Path,
) -> tuple[str, str | None]:
    """Sanitize and compile-verify Stage 1 VLM-authored `custom_theme_typst` extensions.

    Returns `(validated_code, rejection_reason)`. Any unsafe directive (`#set page`, `#import`,
    `#read`, `image(...)`) or compile error rejects the extension cleanly without breaking the book.
    """
    code = _strip_code_fence(raw_custom_typ or "").strip()
    if not code:
        return "", None
    for pat in (
        r"#\s*set\s+page\b",
        r"#\s*pagebreak\b",
        r"#\s*import\b",
        r"#\s*include\b",
        r"#\s*read\b",
        r"#\s*sys\b",
        r"#\s*plugin\b",
        r"\bimage\s*\(",
    ):
        if re.search(pat, code):
            return "", f"forbidden directive matching `{pat}`"
    probe_dir = work_dir / "_probe_custom_theme"
    probe_dir.mkdir(parents=True, exist_ok=True)
    probe_src = (
        base_theme_typ
        + "\n// --- Custom Theme Probe ---\n"
        + code
        + "\n#set page(width: PAGE_W, height: PAGE_H)\nOK\n"
    )
    try:
        compile_book_typst(probe_src, palette, probe_dir, ppi=72.0)
        return code, None
    except Exception as exc:  # noqa: BLE001
        return "", str(exc)[:220]


def _format_typst_compile_error(err_msg: str, cand_body: str, header_line_offset: int) -> str:
    """Format a Typst compile error with 1-based line numbers & ±4-line snippet inside `cand_body`."""
    m = re.search(r":(\d+):(\d+)", err_msg)
    body_lines = cand_body.splitlines()
    if not m or not body_lines:
        return err_msg
    abs_line = int(m.group(1))
    col = int(m.group(2))
    rel_line = abs_line - header_line_offset
    if 1 <= rel_line <= len(body_lines):
        lo = max(1, rel_line - 4)
        hi = min(len(body_lines), rel_line + 4)
        ctx = []
        for ln_no in range(lo, hi + 1):
            marker = ">>>" if ln_no == rel_line else "   "
            ctx.append(f"{marker} {ln_no:3d}: {body_lines[ln_no - 1]}")
        return f"{err_msg}\n\nOffending region in your page body (line {rel_line}, col {col}):\n" + "\n".join(ctx)
    return err_msg


def _fix_math_and_bare_frac(src: str, *, slanted_ineq: bool = False) -> str:
    """Fix VLM Typst math slips strictly (LaTeX escapes inside `$...$`, `bar(lambda)`, `0inU_1`, `dots.c`, `<=`->`⩽`, bare `frac(...)`)."""
    latex_to_typst_tokens = (
        (r"\\varepsilon\b", "epsilon"),
        (r"\\epsilon\b", "epsilon"),
        (r"\\varphi\b", "phi"),
        (r"\\phi\b", "phi.alt"),
        (r"\\psi\b", "psi"),
        (r"\\xi\b", "xi"),
        (r"\\eta\b", "eta"),
        (r"\\mu\b", "mu"),
        (r"\\rho\b", "rho"),
        (r"\\tau\b", "tau"),
        (r"\\Delta\b", "Delta"),
        (r"\\Gamma\b", "Gamma"),
        (r"\\Sigma\b", "Sigma"),
        (r"\\Omega\b", "Omega"),
        (r"\\leqslant\b", "⩽"),
        (r"\\geqslant\b", "⩾"),
        (r"\\leq\b", "<="),
        (r"\\geq\b", ">="),
        (r"\\neq\b", "!="),
        (r"\\ne\b", "!="),
        (r"\\pm\b", "plus.minus"),
        (r"\\mp\b", "minus.plus"),
        (r"\\cdots\b", "dots.c"),
        (r"\\ldots\b", "dots"),
        (r"\\dots\b", "dots"),
        (r"\\infty\b", "infinity"),
        (r"\\forall\b", "forall"),
        (r"\\exists\b", "exists"),
        (r"\\rightarrow\b", "->"),
        (r"\\to\b", "->"),
        (r"\\cdot\b", "dot.c"),
        (r"\\times\b", "times"),
        (r"\\oplus\b", "plus.o"),
        (r"\\cup\b", "union"),
        (r"\\cap\b", "sect"),
        (r"\\subseteq\b", "subset.eq"),
        (r"\\subset\b", "subset"),
        (r"\\sim\b", "tilde"),
        (r"\\in\b", " in "),
        (r"\\notin\b", " in.not "),
        (r"\\int\b", "integral"),
        (r"\\sum\b", "sum"),
        (r"\\lim\b", "lim"),
        (r"\\mathrm\{d\}", "dif"),
        (r"\\text\{d\}", "dif"),
        (r"\\diff\b", "dif"),
        (r"\\alpha\b", "alpha"),
        (r"\\beta\b", "beta"),
        (r"\\gamma\b", "gamma"),
        (r"\\delta\b", "delta"),
        (r"\\lambda\b", "lambda"),
        (r"\\theta\b", "theta"),
        (r"\\sigma\b", "sigma"),
        (r"\\omega\b", "omega"),
        (r"\\pi\b", "pi"),
        (r"\\(sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|ln|log|exp|max|min|sup|inf|det|dim)\b", r"\1"),
    )

    def _clean_math(m: re.Match[str]) -> str:
        inner = m.group(0)
        for pat, rep in latex_to_typst_tokens:
            inner = re.sub(pat, rep, inner)
        # Recover common stripped-escape typos and bare LaTeX Greek/symbol names in Typst math
        inner = re.sub(r"\b(?:varphi|arepsilon)\b", lambda mm: "phi" if mm.group(0) == "varphi" else "epsilon", inner)
        inner = re.sub(r"\bvarepsilon\b", "epsilon", inner)
        inner = re.sub(r"\bvartheta\b", "theta.alt", inner)
        inner = re.sub(r"\bvarrho\b", "rho.alt", inner)
        inner = re.sub(r"\bcdots\b", "dots.c", inner)
        inner = re.sub(r"\b(?:ldots|ots)\b", "dots", inner)
        inner = re.sub(r"\binfty\b", "infinity", inner)
        inner = re.sub(r"\bleqslant\b", "⩽", inner)
        inner = re.sub(r"\bgeqslant\b", "⩾", inner)
        inner = re.sub(r"\bdiff\b", "dif", inner)
        inner = re.sub(r"\\(?:widehat|overparen|wideparen)\s*\{([^{}]+)\}", r"arc(\1)", inner)
        inner = re.sub(r"\bbar\s*\(\s*([A-Za-z\\]+)\s*\)", r"overline(\1)", inner)
        # Pure Typst 0.15 grammar fix: `sqrt(n, x)` takes only 1 arg -> `root(n, x)` for nth roots!
        inner = re.sub(r"\bsqrt\s*\(\s*([^,()]+?)\s*,", r"root(\1,", inner)
        if slanted_ineq:
            inner = inner.replace("<=", "⩽").replace(">=", "⩾").replace("≤", "⩽").replace("≥", "⩾")
        # Upgrade baseline `dots` between binary operators (`+ dots +`, `- dots -`, `times dots times`, `plus.o dots plus.o`) to centered `dots.c`
        inner = re.sub(
            r"((?:\+|-|times|plus\.o|=)\s*)dots(?![.\w])(\s*(?:\+|-|times|plus\.o|=))",
            r"\1dots.c\2",
            inner,
        )
        # Handle OCR-glued membership notation (`0inU_1`, `0in U_1`, `x inU_1`, `xin V`) without breaking
        # standard functions/words like `sinX`, `minA`, `binX`, `dimV`!
        _no_in_word = r"(?!(?:sin|min|bin|lin|pin|tin|win|fin|gin|hin|kin|din|dim))"
        inner = re.sub(r"(?<![A-Za-z])([0-9])\s*in([A-Z])", r"\1 in \2", inner)
        inner = re.sub(r"(?<![A-Za-z])([0-9])in\s+([A-Z])", r"\1 in \2", inner)
        inner = re.sub(r"(?<![A-Za-z])([A-Za-z])\s+in([A-Z])", r"\1 in \2", inner)
        inner = re.sub(rf"(?<![A-Za-z]){_no_in_word}([a-z])in\s+([A-Z])", r"\1 in \2", inner)
        inner = re.sub(rf"(?<![A-Za-z]){_no_in_word}([a-z])in([A-Z])", r"\1 in \2", inner)
        inner = re.sub(r'"in"', " in ", inner)
        return inner

    s = re.sub(r"\$[^$]+\$", _clean_math, src)

    # Wrap accidental bare `frac(a, b)` outside `$...$` in `$...$` and convert leaked `quad` spacers outside math
    parts = re.split(r"(\$[^$]+\$)", s)
    for idx in range(0, len(parts), 2):
        seg = parts[idx]
        if "frac(" in seg:
            seg = re.sub(r"(?<![A-Za-z0-9#])frac\(([^()]+,\s*[^()]+)\)", r"$frac(\1)$", seg)
        if "quad" in seg:
            seg = re.sub(r"(?<=[;；,，])\s*\\?q?quad\s*(?=[（(])", " #h(2em)", seg)
        parts[idx] = seg
    return "".join(parts)


def _unwrap_macro_blocks(src: str, macro_names: tuple[str, ...]) -> tuple[str, int]:
    """Deterministically unwrap `#<macro>[...]` blocks (balanced brackets) while preserving inner content."""
    pat = re.compile(r"#(?:" + "|".join(re.escape(m) for m in macro_names) + r")\s*\[")
    count = 0
    while True:
        m = pat.search(src)
        if not m:
            break
        idx = m.end()
        depth = 1
        in_str = False
        in_math = False
        esc = False
        while idx < len(src) and depth > 0:
            ch = src[idx]
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"' and not in_math:
                in_str = not in_str
            elif ch == "$" and not in_str:
                in_math = not in_math
            elif not in_str and not in_math:
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
            idx += 1
        if depth != 0:
            break
        inner = src[m.end() : idx - 1].strip()
        src = src[: m.start()] + inner + src[idx:]
        count += 1
    return src, count


def _match_paragraph_indent_truth(
    prose_cjk: str,
    truth: list[tuple[str, str]],
) -> str | None:
    """Match a rendered paragraph's leading CJK signature against measured scan paragraph starts."""
    if len(prose_cjk) < 3 or not truth:
        return None
    best_kind: str | None = None
    best_score = 0.0
    probe6 = prose_cjk[:6]
    probe4 = prose_cjk[:4]
    for ref_cjk, kind in truth:
        if len(ref_cjk) < 3:
            continue
        k = min(len(probe4), len(ref_cjk))
        if k >= 4 and prose_cjk[:k] == ref_cjk[:k]:
            return kind
        # Allow 1 OCR char typo inside the leading 6-char window
        w = min(len(probe6), len(ref_cjk), 6)
        if w >= 4:
            common = sum(1 for a, b in zip(probe6[:w], ref_cjk[:w]) if a == b)
            # Also check ordered character overlap (handles 1 inserted/deleted OCR char)
            overlap = sum(min(probe6[:w].count(c), ref_cjk[: w + 1].count(c)) for c in set(probe6[:w]))
            sc = max(common / w, overlap / w)
            if sc >= 0.78 and sc > best_score:
                best_score = sc
                best_kind = kind
    return best_kind


def _enforce_paragraph_indentation(
    src: str,
    par_indent_truth: list[tuple[str, str]],
) -> tuple[str, int]:
    """Deterministically align prose paragraph `#noindent[...]` wrappers to measured scan `[PAR-INDENT-2em]`/`[PAR-FLUSH-0em]`."""
    if not par_indent_truth:
        return src, 0
    _skip_macros = (
        "#header-slot",
        "#footer-slot",
        "#h1",
        "#h2",
        "#h3",
        "#center-line",
        "#right-line",
        "#table-block",
        "#table(",
        "#figure-row",
        "#block-figure",
        "#side-figure",
        "#wrap-box",
        "#theorem-box",
        "#theorem-inline",
        "#example-block",
        "#quote-box",
        "#callout-box",
        "#blockquote",
        "#indent-quote",
        "#exercise-block",
        "#eq-tag",
        "#hanging",
        "#leader-row",
        "#two-col",
        "#three-col",
        "#multi-col",
        "#text-region",
        "#kv-grid",
        "#v(",
        "//",
    )
    _opaque_open = (
        "#blockquote[",
        "#indent-quote[",
        "#table-block(",
        "#table(",
        "#quote-box[",
        "#theorem-box(",
        "#callout-box(",
        "#hanging(",
        "#hanging[",
        "#leader-row(",
        "#kv-grid(",
    )
    fixes = 0
    lines = src.splitlines()
    out_lines: list[str] = []
    opaque_depth = 0
    i = 0
    while i < len(lines):
        ln = lines[i]
        st = ln.strip()
        if opaque_depth > 0:
            opaque_depth += st.count("[") + st.count("(") - st.count("]") - st.count(")")
            opaque_depth = max(0, opaque_depth)
            out_lines.append(ln)
            i += 1
            continue
        if any(st.startswith(op) for op in _opaque_open):
            delta = st.count("[") + st.count("(") - st.count("]") - st.count(")")
            opaque_depth = max(0, delta)
            out_lines.append(ln)
            i += 1
            continue
        # Skip blank, closing-only, display equation, or structural macro lines
        if (
            not st
            or st in ("]", ")", "],", "),", "$")
            or st.startswith("$ ")
            or st.startswith(_skip_macros)
        ):
            out_lines.append(ln)
            i += 1
            continue

        lead_ws = ln[: len(ln) - len(ln.lstrip(" \t"))]
        # Case 1: Line starts with `#noindent[` -> check whether scan truth says `indent_2em`!
        m_ni = re.match(r"^#noindent\s*\[(.*)$", st)
        if m_ni:
            # Find balanced end of `#noindent[...]` (may span 1 or multiple lines)
            block_lines = [ln]
            depth = 1
            in_str = False
            in_math = False
            esc = False
            rest_first = m_ni.group(1)
            for ch in rest_first:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"' and not in_math:
                    in_str = not in_str
                elif ch == "$" and not in_str:
                    in_math = not in_math
                elif not in_str and not in_math:
                    if ch == "[":
                        depth += 1
                    elif ch == "]":
                        depth -= 1
            j = i
            while depth > 0 and j + 1 < len(lines):
                j += 1
                block_lines.append(lines[j])
                for ch in lines[j]:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"' and not in_math:
                        in_str = not in_str
                    elif ch == "$" and not in_str:
                        in_math = not in_math
                    elif not in_str and not in_math:
                        if ch == "[":
                            depth += 1
                        elif ch == "]":
                            depth -= 1
            if depth == 0:
                joined = "\n".join(block_lines)
                m_full = re.match(r"^([ \t]*)#noindent\s*\[(.*)\]\s*$", joined, flags=re.DOTALL)
                if m_full:
                    inner = m_full.group(2)
                    # Strip `#lead[...]` / `$...$` for leading CJK probe
                    probe_src = re.sub(r"\$[^$]*\$", "", inner.splitlines()[0])
                    cjk = "".join(_RE_CJK.findall(probe_src))
                    truth_kind = _match_paragraph_indent_truth(cjk, par_indent_truth)
                    if truth_kind == "indent_2em":
                        # Unwrap erroneous `#noindent[...]` -> restore native 2em first-line indent!
                        out_lines.append(f"{m_full.group(1)}{inner.strip()}")
                        fixes += 1
                        i = j + 1
                        continue
            out_lines.extend(block_lines)
            i = j + 1
            continue

        # Case 2: Plain prose paragraph line (including `#lead[...] ...`) -> check if scan truth says `flush_0em`!
        # Only inspect lines that start a paragraph (previous emitted line is blank, display eq, or container open `[`)
        prev_st = out_lines[-1].strip() if out_lines else ""
        is_par_start = (
            not prev_st
            or prev_st.endswith(("$", "[", "]"))
            or prev_st.startswith(("#h1", "#h2", "#h3", "#figure-row", "#block-figure", "#table-block", "#eq-tag"))
        )
        if is_par_start and not st.startswith("#") or (is_par_start and st.startswith("#lead[")):
            probe_src = re.sub(r"\$[^$]*\$", "", st)
            cjk = "".join(_RE_CJK.findall(probe_src))
            truth_kind = _match_paragraph_indent_truth(cjk, par_indent_truth)
            if truth_kind == "flush_0em":
                # Collect any immediately contiguous plain prose lines belonging to this paragraph
                j = i
                para_lines = [st]
                while j + 1 < len(lines):
                    nxt_st = lines[j + 1].strip()
                    if (
                        not nxt_st
                        or nxt_st in ("]", ")", "$")
                        or nxt_st.startswith(("$ ", "#"))
                    ):
                        break
                    j += 1
                    para_lines.append(nxt_st)
                merged = "\n".join(para_lines)
                out_lines.append(f"{lead_ws}#noindent[{merged}]")
                fixes += 1
                i = j + 1
                continue

        out_lines.append(ln)
        i += 1
    return "\n".join(out_lines), fixes


def enforce_page_hierarchy_constraints(
    src: str,
    *,
    period_char: str | None = None,
    slanted_ineq: bool = False,
    allow_blockquote: bool = True,
    par_indent_truth: list[tuple[str, str]] | None = None,
    page_type: str | None = None,
) -> tuple[str, int, str | None]:
    """Hard-enforce Book-Wide Style Constraints on a single page's Typst body!

    Returns `(cleaned_typst, style_violations_stripped, fatal_error)`.
    """
    s = _strip_code_fence(src)
    if not s:
        return "", 0, "Empty Typst output"
    for bad in (r"#\s*read\b", r"#\s*include\b", r"#\s*import\b", r"#\s*sys\b", r"#\s*plugin\b"):
        if re.search(bad, s):
            return "", 0, f"Forbidden directive matching {bad}"

    violations = 0

    # 1. Strip any top-level overrides of `#set page/par/text` or `#pagebreak` (preserve cell-level `#set` inside `#table(...)`!)
    cleaned_lines: list[str] = []
    in_table_depth = 0
    for ln in s.splitlines():
        st = ln.strip()
        is_inside_table = in_table_depth > 0
        if not is_inside_table and st.startswith(("#set page(", "#set par(", "#set text(", "#pagebreak(")):
            violations += 1
            continue
        if st.startswith(("#set page(", "#pagebreak(")):
            violations += 1
            continue
        # Strip negative `#v(-...)` spacing reward-hacking!
        if re.fullmatch(r"#?v\s*\(\s*-[^)]+\)", st):
            violations += 1
            continue
        cleaned_lines.append(ln)
        if "#table(" in st or in_table_depth > 0:
            in_table_depth += st.count("(") - st.count(")")
            in_table_depth = max(0, in_table_depth)
    s = "\n".join(cleaned_lines)

    # Strip inline negative `#v(-...)`
    s, n_neg = re.subn(r"#v\s*\(\s*-[^)]+\)", "", s)
    violations += n_neg

    # Clamp `spacing: 0pt` if any slipped into a `#grid`/`#par` call
    s, n_sp0 = re.subn(r"(\bspacing\s*:\s*)0(?:pt|em)?(?=\s*[,)])", r"\1BODY_LEADING", s)
    violations += n_sp0

    # 2. Repair accidental Chinese fullwidth punctuation inside macro parens `(...)`
    def _fix_code_args(m: re.Match[str]) -> str:
        inner = m.group(2)
        if "[" in inner or '"' in inner:
            return m.group(0)
        fixed = inner.replace("，", ",").replace("：", ":").replace("；", ";")
        return f"{m.group(1)}({fixed})"

    s = re.sub(r"(#?[A-Za-z][A-Za-z0-9_-]*)\(([^()\[\]\"]{1,240})\)", _fix_code_args, s)
    s = re.sub(r"(\])\s*，(?=\s*[A-Za-z_][A-Za-z0-9_-]*\s*:)", r"\1,", s)

    # 2B. Auto-escape unmatched leading `*` before CJK optional headings/theorems (e.g. `*<Title>` -> `\*<Title>`)
    def _escape_opt_star(m: re.Match[str]) -> str:
        prefix, body = m.group(1), m.group(2)
        # Only escape if `*` is unmatched inside that content block (NOT balanced `*bold*`)
        if body.count("*") == 0:
            return f"{prefix}\\*{body}"
        return m.group(0)

    s = re.sub(
        r"(#(?:theorem-inline|h1|h2|h3|lead)\[\s*)\*([\u4e00-\u9fff§][^\]\n]*)",
        _escape_opt_star,
        s,
    )

    # 3. Convert LaTeX math delimiters, fix `#mi("\frac...")` unescaped double-quoted strings -> raw backticks,
    #    and repair Typst math slips
    def _fix_mitex_quoted(m: re.Match[str]) -> str:
        fn_name, inner = m.group(1), m.group(2)
        if "`" not in inner and "\\" in inner:
            # Convert single-escaped LaTeX inside `"..."` (which fails Typst string parsing) into raw backticks
            cleaned_inner = inner.replace("\\\\", "\x00DBL\x00")
            if "\\" in cleaned_inner:
                return f"#{fn_name}(`{inner}`)"
        return m.group(0)

    s = re.sub(r"#(mi|mitex)\(\"([^\n\"]+)\"\)", _fix_mitex_quoted, s)
    s = re.sub(r"\\\((.+?)\\\)", r"$\1$", s)
    s = re.sub(r"\\\[(.+?)\\\]", r"$ \1 $", s, flags=re.DOTALL)
    s = _fix_math_and_bare_frac(s, slanted_ineq=slanted_ineq)

    # 3B. Strip accidental decorative dots/dashes inside `#page-footer([· 55 ·], ...)`, duplicate markers inside `#fn[① ...]`,
    # convert LaTeX-style uncalled `#noindent <line>` into `#noindent[<line>]`, and escape numbered CJK exercise items
    # (`1. 求...`, `6. 求...`) as `1\. ` so Typst does NOT parse them as `#enum` (which ignores `first-line-indent: 2em`!).
    s = re.sub(r"(#page-footer\s*\(\s*\[)\s*[·•\-—–\[\(【\s]*([0-9A-Za-z]+)[·•\-—–\]\)】\s]*(\])", r"\1\2\3", s)
    s = re.sub(r"(#fn\s*\[\s*)[①②③④⑤⑥⑦⑧⑨⑩]\s*", r"\1", s)
    s = re.sub(r"(?m)^([ \t]*)#noindent[ \t]+(?![\[\(])(.+)$", r"\1#noindent[\2]", s)
    s = re.sub(r'(?m)^[^\n]*#(?:image|block-figure|side-figure)\([^)]*"None"[^)]*\)\s*$', "", s)
    s = re.sub(r"(?m)^([ \t]*)(\d{1,2})\.([ \t]+(?=[\u4e00-\u9fff（(\[$#]))", r"\1\2\\.\3", s)

    # 3C. Deterministic blockquote gating (physically prevents secondary-font Kaiti leaks on pages without blockquotes!)
    if not allow_blockquote:
        s, n_bq = _unwrap_macro_blocks(s, ("blockquote", "indent-quote"))
        violations += n_bq

    # 3D. Deterministic paragraph first-line indentation enforcement (`2em` vs `0em` from measured scan coordinates!)
    # Applied uniformly across all page types (no page-type shortcut bypassing physical indentation protection);
    # structural macros (`#kv-grid`, `#leader-row`, `#hanging`, `#table-block`, headings) are already exempted.
    _ = page_type
    if par_indent_truth:
        s, _n_ind_fix = _enforce_paragraph_indentation(s, par_indent_truth)

    # 4. Enforce locked book-wide period glyph (`．` vs `。`) on prose lines (never inside raw backtick LaTeX)
    if period_char in ("。", "．"):
        p_lines: list[str] = []
        for ln in s.splitlines():
            st = ln.strip()
            if st.startswith(("//", "#let ", "#set ", "#show ")):
                p_lines.append(ln)
            elif "`" in ln:
                # Split on raw backticks so LaTeX inside `#mi(\`...\`)` / `#mitex(\`...\`)` is never altered
                segs = ln.split("`")
                for si in range(0, len(segs), 2):
                    segs[si] = normalize_text_period_style(segs[si], period_char)
                p_lines.append("`".join(segs))
            else:
                p_lines.append(normalize_text_period_style(ln, period_char))
        s = "\n".join(p_lines)

    return s.strip(), violations, None


def _page_setup_block(
    pw: float,
    ph: float,
    m_l: float,
    m_r: float,
    m_top: float,
    m_bot: float,
    *,
    is_odd: bool,
    header_content: str | None,
    footer_content: str | None,
    header_ascent: float,
    footer_descent: float,
    micro_scale: float = 1.0,
    text_scale: float = 1.0,
    fig_scale: float = 1.0,
    tracking_em: float = 0.0,
    block_gap_scale: float = 1.0,
    margin_width_delta_pt: float = 0.0,
    margin_left_delta_pt: float = 0.0,
    margin_right_delta_pt: float = 0.0,
    first_line_indent_em: float | None = None,
    font_family_override: str | None = None,
    font_weight_override: str | None = None,
) -> str:
    odd_s = "true" if is_odd else "false"
    hdr_arg = f"header: [{header_content}], " if header_content else "header: none, "
    ftr_arg = f"footer: [{footer_content}], " if footer_content else "footer: none, "
    eff_ml = max(18.0, m_l - 0.5 * margin_width_delta_pt + margin_left_delta_pt)
    eff_mr = max(18.0, m_r - 0.5 * margin_width_delta_pt + margin_right_delta_pt)
    fit_lines = ""
    eff_lead = round(float(micro_scale), 4)
    eff_gap = round(float(block_gap_scale), 4)
    if abs(eff_lead - 1.0) > 0.002 or abs(eff_gap - 1.0) > 0.002:
        eq_gap = round(max(0.16, 0.44 * eff_lead * eff_gap), 3)
        fit_lines += (
            f"#LEAD_SCALE_STATE.update({eff_lead:.3f})\n"
            f"#set par(leading: BODY_LEADING * {eff_lead:.3f}, spacing: PAR_SPACING * {eff_lead * eff_gap:.3f})\n"
            f"#show math.equation.where(block: true): set block(above: {eq_gap:.3f}em, below: {eq_gap:.3f}em)\n"
        )
    else:
        fit_lines += "#LEAD_SCALE_STATE.update(1.000)\n"
    if text_scale < 0.995:
        fit_lines += f"#set text(size: BODY_SIZE * {text_scale:.3f})\n"
    if abs(tracking_em) > 0.0004:
        fit_lines += f"#set text(tracking: BODY_TRACKING + ({tracking_em:+.4f}em))\n"
    if first_line_indent_em is not None:
        fit_lines += f"#set par(first-line-indent: (amount: {max(0.0, first_line_indent_em):.2f}em, all: true))\n"
    if font_family_override:
        fit_lines += f'#set text(font: "{font_family_override}")\n'
    if font_weight_override:
        fit_lines += f'#set text(weight: "{font_weight_override}")\n'
    return (
        f"#let IS_ODD_PAGE = {odd_s}\n"
        f"#FIG_SCALE_STATE.update({fig_scale:.3f})\n"
        f"#set page(width: {pw:.2f}pt, height: {ph:.2f}pt, "
        f"margin: (left: {eff_ml:.2f}pt, right: {eff_mr:.2f}pt, top: {m_top:.2f}pt, bottom: {m_bot:.2f}pt), "
        f"header-ascent: {header_ascent:.2f}pt, footer-descent: {footer_descent:.2f}pt, "
        f"{hdr_arg}{ftr_arg})\n"
        f"{fit_lines}"
    )


_LATEX_BARE_MATH_ALIASES: dict[str, str] = {
    "varphi": "phi",
    "varepsilon": "epsilon",
    "vartheta": "theta.alt",
    "varrho": "rho.alt",
    "varsigma": "sigma.alt",
    "varpi": "pi.alt",
    "cdots": "dots.c",
    "ldots": "dots",
    "infty": "infinity",
    "cdot": "dot.c",
    "leqslant": "⩽",
    "geqslant": "⩾",
    "leq": "<=",
    "geq": ">=",
    "neq": "!=",
    "pm": "plus.minus",
    "mp": "minus.plus",
}


def _auto_fix_unknown_math_var(typst_src: str, err_msg: str) -> str | None:
    """Deterministically repair Typst 0.15 `unknown variable` & `unclosed delimiter` slips (0ms, 0 tokens)."""
    if "unclosed delimiter" in err_msg.lower():
        in_str = False
        in_math = False
        esc = False
        depth = 0
        for ch in typst_src:
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == '"' and not in_math:
                in_str = not in_str
            elif ch == "$" and not in_str:
                in_math = not in_math
            elif not in_str and not in_math:
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
        if 1 <= depth <= 3:
            return typst_src.rstrip() + ("\n" + "]" * depth)
        return None
    m_var = re.search(r"unknown variable:\s*([A-Za-z]{2,10})\b", err_msg)
    if not m_var:
        return None
    ident = m_var.group(1)
    _common_math_ops = {
        "rank", "diag", "span", "sgn", "sign", "tr", "trace", "ker", "im", "img",
        "hom", "Hom", "End", "Aut", "Gal", "Spec", "proj", "grad", "div", "curl", "rot",
        "supp", "diam", "dist", "vol", "area", "var", "Var", "Cov", "cov", "corr",
        "argmax", "argmin", "ess", "lcm", "gcd", "mod", "ord", "deg", "Re", "Im",
        "sech", "csch", "arccot", "arcsec", "arccsc", "arsinh", "arcosh", "artanh",
        "adj", "codim", "coker", "Id", "Res", "conv", "aff",
    }
    _std_differentials = {"dx", "dy", "dz", "dt", "du", "dv", "ds", "dr", "dw"}
    if ident in _LATEX_BARE_MATH_ALIASES:
        repl = _LATEX_BARE_MATH_ALIASES[ident]
    elif ident in _common_math_ops:
        repl = f'op("{ident}")'
    elif ident in _std_differentials:
        repl = f"dif {ident[1]}"
    else:
        repl = " ".join(ident)
    pat = re.compile(rf"(?<![A-Za-z]){re.escape(ident)}(?![A-Za-z])")
    changed = False

    def _fix_math_span(mm: re.Match[str]) -> str:
        nonlocal changed
        span = mm.group(0)
        new_span, n = pat.subn(repl, span)
        if n > 0:
            changed = True
        return new_span

    fixed = re.sub(r"\$[^$]+\$", _fix_math_span, typst_src)
    return fixed if changed else None


def _clamp_page_geometry(pg: PageGeometrySpec, pw: float, ph: float) -> PageGeometrySpec:
    """Keep VLM-chosen book-wide margins within clean, readable publishing bounds."""
    max_h = max(60.0, 0.28 * pw)
    max_v = max(68.0, 0.22 * ph)
    m_in = round(max(26.0, min(max_h, float(pg.margin_inner_pt))), 2)
    m_out = round(max(26.0, min(max_h, float(pg.margin_outer_pt))), 2)
    m_top = round(max(38.0, min(max_v, float(pg.margin_top_pt))), 2)
    m_bot = round(max(36.0, min(max_v, float(pg.margin_bottom_pt))), 2)
    h_asc = round(max(8.0, min(m_top - 14.0, float(pg.header_ascent_pt))), 2)
    f_des = round(max(8.0, min(m_bot - 14.0, float(pg.footer_descent_pt))), 2)
    return PageGeometrySpec(
        margin_inner_pt=m_in,
        margin_outer_pt=m_out,
        margin_top_pt=m_top,
        margin_bottom_pt=m_bot,
        header_ascent_pt=h_asc,
        footer_descent_pt=f_des,
    )


def _book_default_page_geometry(
    template: BookTemplate,
    geom: dict[str, Any],
    program: BookProgram | None = None,
) -> PageGeometrySpec:
    """Derive an exact book-wide mirrored page geometry from S2/S3 body grid + whole-book census."""
    pw = float(template.trim_width_bp)
    ph = float(template.trim_height_bp)
    in_f = geom.get("margin_inner_frac")
    out_f = geom.get("margin_outer_frac")
    top_f = geom.get("margin_top_frac")
    bot_f = geom.get("margin_bottom_frac")
    hdr_bot_f = geom.get("header_bottom_frac")
    ftr_top_f = geom.get("footer_top_frac")

    m_in = float(in_f) * pw if isinstance(in_f, (int, float)) else float(template.margin_inner_bp or 50.0)
    m_out = float(out_f) * pw if isinstance(out_f, (int, float)) else float(template.margin_outer_bp or 48.0)

    # Preserve directly measured whole-book physical census margins whenever available!
    # Do NOT blindly overwrite physical scan margins with `n_chars * char_pitch` when they diverge
    # (e.g. mixed Latin/code/technical books where CJK char counts underestimate true physical width).
    has_census_lr = isinstance(in_f, (int, float)) and isinstance(out_f, (int, float))
    census_body_w = pw - (m_in + m_out)
    if program is not None and "body" in program.spec.styles:
        st_b = program.spec.styles["body"]
        char_pitch = float(st_b.size.size_pt) * (1.0 + float(st_b.tracking_em))
        s3_body_w = float(program.spec.grid.n_chars) * char_pitch
        if 0.62 * pw <= s3_body_w <= 0.88 * pw:
            if not has_census_lr or not (0.58 * pw <= census_body_w <= 0.88 * pw):
                target_lr = pw - s3_body_w
                cur_lr = max(m_in + m_out, 1.0)
                ratio_in = max(0.38, min(0.65, m_in / cur_lr))
                m_in = target_lr * ratio_in
                m_out = target_lr * (1.0 - ratio_in)
            elif abs(s3_body_w - census_body_w) <= 0.035 * pw:
                # Gently blend only when S3 grid and physical census closely agree (pure CJK prose)
                blended_w = 0.70 * census_body_w + 0.30 * s3_body_w
                target_lr = pw - blended_w
                cur_lr = max(m_in + m_out, 1.0)
                ratio_in = max(0.38, min(0.65, m_in / cur_lr))
                m_in = target_lr * ratio_in
                m_out = target_lr * (1.0 - ratio_in)

    m_top = float(top_f) * ph if isinstance(top_f, (int, float)) else float(template.margin_top_bp or 64.0)
    m_bot = float(bot_f) * ph if isinstance(bot_f, (int, float)) else float(template.margin_bottom_bp or 56.0)

    # Place header & footer at exact physical y measured on the whole-book scans (not hugging the body!)
    if isinstance(hdr_bot_f, (int, float)) and 0.02 <= hdr_bot_f <= 0.14:
        hdr_asc = max(12.0, m_top - float(hdr_bot_f) * ph)
    else:
        hdr_asc = max(12.0, min(28.0, m_top * 0.34))
    if isinstance(ftr_top_f, (int, float)) and 0.86 <= ftr_top_f <= 0.98:
        ftr_des = max(12.0, float(ftr_top_f) * ph - (ph - m_bot))
    else:
        ftr_des = max(12.0, min(28.0, m_bot * 0.34))

    return _clamp_page_geometry(
        PageGeometrySpec(
            margin_inner_pt=m_in,
            margin_outer_pt=m_out,
            margin_top_pt=m_top,
            margin_bottom_pt=m_bot,
            header_ascent_pt=hdr_asc,
            footer_descent_pt=ftr_des,
        ),
        pw,
        ph,
    )


def infer_book_hierarchy_spec(
    program: BookProgram,
    scan_grays: dict[int, np.ndarray],
    template: BookTemplate,
    inferred_fonts: InferredFontPalette,
    vlm_config: VLMConfig,
    trace_file: Path,
    *,
    printed_parity: dict[int, bool] | None = None,
    rule_geom: dict[str, Any] | None = None,
    whole_book_census: WholeBookCensus | None = None,
    exemplar_grays: dict[int, np.ndarray] | None = None,
    boards_output_dir: Path | None = None,
    heading_tiers: list[dict[str, Any]] | None = None,
) -> BookHierarchySpec:
    """Stage 1: Whole-Book Cross-Page VLM Hierarchy Inversion -> Locked `BookHierarchySpec`."""
    if not vlm_is_configured(vlm_config):
        raise RuntimeError("Book hierarchy requires a configured multimodal VLM")
    period_style, period_char, period_votes = infer_book_period_style(program, scan_grays)
    # Upgrade period detection with whole-book exemplar 2D topology when target-page sample has low votes!
    if whole_book_census is not None and exemplar_grays:
        local_votes = sum(int(v) for v in period_votes.values()) if isinstance(period_votes, dict) else 0
        if local_votes < 5:
            wb_period = probe_exemplar_period_style(exemplar_grays, whole_book_census)
            if wb_period is not None:
                period_style, period_char, period_votes = wb_period
    has_circled_fn = _detect_circled_footnotes(program) or (
        whole_book_census is not None and whole_book_census.footnote_marker_style == "circled"
    )
    parities = (
        printed_parity
        if printed_parity is not None
        else _infer_book_printed_parities(program, float(template.trim_height_bp))
    )
    geom = (
        rule_geom
        if rule_geom is not None
        else _analyze_book_rule_geometry(program, scan_grays, parities)
    )

    # Seed defaults directly from objective pixel-measured header/footer/divider geometry!
    hdr_rule_default = str(geom.get("header_rule_style") or "none")
    ftr_present_default = bool(geom.get("footer_present", False))
    ftr_dec_default = str(geom.get("footer_decoration") or "plain")
    if geom.get("source") == "whole_book_census":
        has_body_dividers = float(geom.get("body_divider_rule_frac", 0.0)) >= 0.35
    else:
        has_body_dividers = int(geom.get("body_divider_rule_pages", 0)) >= max(
            2, (int(geom.get("pages_analyzed", 1)) + 1) // 2
        )

    has_slanted_ineq = _detect_slanted_inequalities(program)
    default_pg = _book_default_page_geometry(template, geom, program=program)


    detail_sheet: np.ndarray | None = None
    if whole_book_census is not None and exemplar_grays:
        sheet, hf_sheet = build_whole_book_visual_boards(exemplar_grays, whole_book_census)
        detail_sheet = build_whole_book_detail_crops(exemplar_grays, whole_book_census)
        if boards_output_dir is not None:
            if sheet is not None:
                cv2.imwrite(str(boards_output_dir / "whole_book_contact.png"), sheet)
            if hf_sheet is not None:
                cv2.imwrite(str(boards_output_dir / "whole_book_hf.png"), hf_sheet)
            if detail_sheet is not None:
                cv2.imwrite(str(boards_output_dir / "whole_book_details.png"), detail_sheet)
    else:
        sheet = _build_contact_sheet(scan_grays, max_pages=4, printed_parity=parities)
        hf_sheet = _build_header_footer_zoom_sheet(scan_grays, max_pages=4, printed_parity=parities)

    if sheet is None:
        raise RuntimeError("No visual evidence for book hierarchy")

    imgs = [sheet]
    if hf_sheet is not None:
        imgs.append(hf_sheet)
    if detail_sheet is not None:
        imgs.append(detail_sheet)

    census_banner = ""
    if whole_book_census is not None:
        census_banner = (
            f"WHOLE-BOOK CENSUS COVERAGE: scanned {whole_book_census.pages_scanned} strided odd/even spread pages "
            f"across the ENTIRE {whole_book_census.total_pages}-page book ({whole_book_census.scan_seconds:.1f}s)!\n"
            f"- Whole-book archetype distribution: {whole_book_census.archetype_counts}\n"
            f"- Selected diverse whole-book exemplar pages shown in Image 1: {whole_book_census.exemplar_roles}\n"
            f"- Image 3 (when present) shows crisp native-resolution zoomed details of tables, footnotes, quotes, openers, and theorems!\n"
        )

    prompt = build_stage1_hierarchy_prompt(
        has_detail_sheet=(detail_sheet is not None),
        census_banner=census_banner,
        geom=geom,
        trim_w_bp=float(template.trim_width_bp),
        trim_h_bp=float(template.trim_height_bp),
        body_size_pt=float(template.body_size_pt),
        body_leading_pt=float(template.body_leading_pt),
        default_pg=default_pg,
        period_votes=period_votes,
        period_style=period_style,
        period_char=period_char,
        has_circled_fn=has_circled_fn,
        inferred_fonts=inferred_fonts,
        hdr_rule_default=hdr_rule_default,
        ftr_present_default=ftr_present_default,
        ftr_dec_default=ftr_dec_default,
        has_body_dividers=has_body_dividers,
        heading_tiers=heading_tiers,
    )
    raw = call_mllm_vision(prompt, imgs, vlm_config, max_tokens=2600, temperature=0.0)
    if not raw:
        raise RuntimeError("No VLM response for book hierarchy")
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        raise RuntimeError("Missing book hierarchy JSON")
    try:
        data = json.loads(m.group(0))
        # Reject empty and unrelated JSON before measured fields and schema defaults
        # could make them appear to be a real book design.
        if not isinstance(data, dict) or not any(
            isinstance(data.get(key), dict) and data[key]
            for key in ("page_geometry", "header", "footer", "h1", "h2", "h3", "table_block", "footnote")
        ):
            raise ValueError("No page design or role specification")
        # Always enforce objectively pixel-measured physical facts!
        data["period_style"] = period_style
        data["period_char"] = period_char
        data["ineq_style"] = "slanted" if (has_slanted_ineq or data.get("ineq_style") == "slanted") else "flat"
        data["bold_vector_style"] = inferred_fonts.math_bold_vector_style
        # Honor 300-DPI deterministic ONNX + Font Forensic Arbiter role-font classifications!
        if inferred_fonts.source == "mllm_arbitrated" or inferred_fonts.onnx_role_votes:
            data["figure_caption_font_role"] = inferred_fonts.caption_cjk_role
            data["figure_caption_bold"] = inferred_fonts.caption_cjk_role == "heading"
            if isinstance(data.get("header"), dict):
                data["header"]["font_role"] = inferred_fonts.header_cjk_role
                data["header"]["weight"] = inferred_fonts.header_cjk_weight
            if isinstance(data.get("footnote"), dict):
                data["footnote"]["font_role"] = inferred_fonts.footnote_cjk_role
            if isinstance(data.get("table_block"), dict):
                data["table_block"]["note_font_role"] = inferred_fonts.source_note_cjk_role
                data["table_block"]["caption_font_role"] = inferred_fonts.caption_cjk_role
            if isinstance(data.get("indent_quote"), dict):
                data["indent_quote"]["font_role"] = inferred_fonts.quote_cjk_role
        # Footnote marker style is a local typographic feature judged visually by the VLM
        # (never force-overridden from body-text occurrences of ①②③); only fall back if missing.
        if isinstance(data.get("footnote"), dict) and data["footnote"].get("marker_style") not in ("circled", "arabic"):
            data["footnote"]["marker_style"] = "circled" if has_circled_fn else "arabic"
        if isinstance(data.get("header"), dict):
            if float(geom.get("header_rule_confidence", 0.0)) >= 0.80:
                data["header"]["rule_style"] = hdr_rule_default
            if geom.get("header_odd_align") and geom.get("header_even_align"):
                data["header"]["odd_align"] = geom["header_odd_align"]
                data["header"]["even_align"] = geom["header_even_align"]
            elif geom.get("header_odd_align") == "right" and not geom.get("header_even_align"):
                data["header"]["odd_align"] = "right"
                if data["header"].get("even_align") == "right":
                    data["header"]["even_align"] = "left"
        if isinstance(data.get("footer"), dict):
            if geom.get("source") == "whole_book_census":
                data["footer"]["present"] = ftr_present_default
            if geom.get("footer_odd_align") and geom.get("footer_even_align"):
                data["footer"]["odd_align"] = geom["footer_odd_align"]
                data["footer"]["even_align"] = geom["footer_even_align"]
            elif geom.get("footer_odd_align") == "right" and not geom.get("footer_even_align"):
                data["footer"]["odd_align"] = "right"
                if data["footer"].get("even_align") == "right":
                    data["footer"]["even_align"] = "left"
            if ftr_dec_default in ("dots", "dashes", "brackets"):
                data["footer"]["decoration"] = ftr_dec_default
        # Note: whether body horizontal rules belong to `#example-block` (vs tables/section dividers/footnotes)
        # is a semantic visual decision left to the VLM in Stage 1 / Stage 3A — NEVER hard-overwritten here.
        spec = BookHierarchySpec.model_validate(data)
        spec = spec.model_copy(
            update={
                "page_geometry": _clamp_page_geometry(
                    spec.page_geometry, float(template.trim_width_bp), float(template.trim_height_bp)
                )
            }
        )
        _append_trace(
            trace_file,
            {
                "stage": "hierarchy_spec_inferred",
                "genre": spec.book_genre,
                "page_geometry": spec.page_geometry.model_dump(),
                "rule_geom": geom,
                "header": spec.header.model_dump(),
                "footer": spec.footer.model_dump(),
                "qed": spec.proof_block.qed_style,
                "example_rules": (spec.example_block.has_top_rule, spec.example_block.has_bottom_rule),
                "period": spec.period_char,
                "footnote_marker": spec.footnote.marker_style,
            },
        )
        return spec
    except Exception as exc:
        _append_trace(trace_file, {"stage": "hierarchy_spec_invalid", "type": type(exc).__name__})
        raise RuntimeError("Invalid VLM book hierarchy") from exc


def _render_pdf_range(doc: pdfium.PdfDocument, start: int, count: int, ppi: float) -> list[np.ndarray]:
    """Render the actual PDF, including every spill, independently of Typst's PNG export."""
    images = []
    for index in range(start, start + count):
        page = doc[index]
        try:
            bitmap = page.render(scale=ppi / 72.0, grayscale=True)
            try:
                images.append(bitmap.to_numpy().reshape(bitmap.height, bitmap.width).copy())
            finally:
                bitmap.close()
        finally:
            page.close()
    return images


def _render_digest(images: list[np.ndarray]) -> str:
    """Bind visual approval to the ordered, full-resolution render submitted for review."""
    digest = hashlib.sha256()
    for image in images:
        digest.update(str(image.shape).encode("ascii"))
        digest.update(image.tobytes())
    return digest.hexdigest()


def _check_assembled_render(tel: RelationalPageTelemetry, digest: str) -> None:
    if tel.visual_verified and tel.verified_render_sha256 != digest:
        tel.visual_verified = False
        tel.visual_verify_blocker = "assembled_render_changed"


def _write_comparisons(out: Path, number: int, scan: np.ndarray, renders: list[np.ndarray]) -> list[str]:
    paths = []
    for index, render in enumerate(renders):
        suffix = f"-spill{index:02d}" if index else ""
        path = out / f"compare-p{number:04d}{suffix}.png"
        if not cv2.imwrite(str(path), _build_clean_side_by_side(scan, render)):
            raise OSError(f"Failed to write comparison for page {number}, output {index + 1}")
        paths.append(str(path))
    return paths


def _build_clean_side_by_side(scan_gray: np.ndarray, ren_gray: np.ndarray, target_h: int = 1240) -> np.ndarray:
    """Build a CLEAN 2-panel `[ORIGINAL SCAN | CURRENT RENDER]` image (ZERO Red/Blue pixel soup!)."""
    rh, rw = ren_gray.shape[:2]
    sc_rs = cv2.resize(scan_gray, (rw, rh), interpolation=cv2.INTER_AREA)
    scale = min(1.0, target_h / max(rh, 1))
    nh, nw = max(260, round(rh * scale)), max(180, round(rw * scale))
    sc_b = cv2.cvtColor(cv2.resize(sc_rs, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    rn_b = cv2.cvtColor(cv2.resize(ren_gray, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    sep = np.full((nh, 8, 3), 205, dtype=np.uint8)
    body = np.hstack([sc_b, sep, rn_b])
    hdr = np.full((26, body.shape[1], 3), 238, dtype=np.uint8)
    cv2.putText(hdr, "LEFT: ORIGINAL SCAN (GROUND TRUTH)", (12, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.putText(hdr, "RIGHT: CURRENT SEMANTIC TYPST RENDER", (nw + 20, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (25, 25, 25), 1, cv2.LINE_AA)
    return np.vstack([hdr, body])


def _has_formula_evidence(line: dict[str, Any]) -> bool:
    """Only explicit math evidence can turn an OCR line into a required formula.

    Plain operators also occur in programs, markup and URLs. Keep those lines
    in the visual manifest without penalizing the model for treating them as text.
    """
    text = str(line.get("text", "")).strip()
    return bool(text) and bool(
        line.get("is_formula")
        or re.search(r"\\(?:frac|lim|int|sum|sqrt)\b|\$[^$\n]+\$", text)
    )


def _math_markup_leaks(rendered: str) -> int:
    """MiTeX can typeset foreign syntax as mathematical italic Unicode letters."""
    # Dotted operators can abut variables on both sides. Require mathematics
    # glyphs so ordinary filenames, domain names and code stay literal.
    dotted = sum(
        len(re.findall(r"dots?\.[chvd]", unicodedata.normalize("NFKC", run)))
        for run in re.findall(r"[\U0001D400-\U0001D7FFℎ.]+", rendered) if "." in run
    )
    # Only normalize for this audit. Retain original glyphs and text for all recall scores.
    text = unicodedata.normalize("NFKC", rendered)
    return dotted + len(re.findall(
        r"\b(?:quad|qquad|plus\.o|noindent)\b|(?:frac|overline|limits)\("
        r"|bold\(upright\(|(?:sub|sup)set\.eq|in\.not\b", text,
    ))


def _verify_page_structural(
    pdf_path: Path,
    page_number: int,
    ref_cjk: str,
    ref_lines: list[str],
    ref_formulas: list[str],
    expected_figures: list[str],
    composed_typst: str,
    actual_pages: int,
    image_xobjects: int,
    violations_stripped: int,
    *,
    fragments: Sequence[Fragment] = (),
    require_blockquote: bool = False,
    expected_tables: int = 0,
    output_page_indices: Sequence[int] | None = None,
    pdf_reader: PdfReader | None = None,
    asset_sha_cache: dict[Path, tuple[str | None, str | None]] | None = None,
    is_blank_page: bool = False,
    template_id: str | None = None,
) -> RelationalPageTelemetry:
    """Objective non-pixel structural & content verifier (recall, overflow, collisions, figure & formula presence)."""
    from ..bench.strict_eval import _count_char_overlap_collisions
    from ..solver.vertical_budget import measure_pdf_overflow_pt

    with pdfplumber.open(pdf_path) as pdf:
        pages = pdf.pages if output_page_indices is None else [pdf.pages[i] for i in output_page_indices]
        ext_all = "\n".join(pg.extract_text() or "" for pg in pages)
        # Physical glyph stream is independent of how pdfplumber merges neighbouring columns.
        glyphs = "".join(ch["text"] for pg in pages for ch in pg.chars)
        collisions = sum(_count_char_overlap_collisions(pg.chars or []) for pg in pages)
    ov_meas = measure_pdf_overflow_pt(pdf_path) if actual_pages > 1 and output_page_indices is None else None
    overflow_pt = float(ov_meas.overflow_pt) if ov_meas is not None else 0.0

    ledger = coverage(fragments, glyphs)
    ext_cjk_stream = "".join(_RE_CJK.findall(ext_all))
    ext_compact = re.sub(r"\s+", "", ext_all)
    # A source-supported currency or code symbol is not a leaked math delimiter.
    literal_dollars = max(0, ext_all.count("$") - sum(line.count("$") for line in ref_lines))
    bare_math_leaks = _math_markup_leaks(ext_all)

    missing_ref_indices: list[int] = []
    # Intentional blank page with zero non-watermark reference content is valid (not content loss!)
    if is_blank_page and not ref_cjk and not ref_lines:
        cjk_recall = bigram_recall = 1.0
        missing_lines: list[str] = []
        num_token_recall = 1.0
    else:
        ext_latin = Counter(re.findall(r"[a-z]{2,}", ext_all.lower()))
        # CJK & bigram recall (with automatic Latin word-token recall on non-CJK / English pages!)
        if len(ref_cjk) >= 12:
            rc, ec = _cjk_bigrams(ref_cjk), _cjk_bigrams(ext_cjk_stream)
            bigram_recall = round(sum(min(v, ec[k]) for k, v in rc.items()) / max(sum(rc.values()), 1), 4)
            c_ref = {ch: ref_cjk.count(ch) for ch in set(ref_cjk)}
            cjk_recall = round(sum(min(v, ext_cjk_stream.count(ch)) for ch, v in c_ref.items()) / max(len(ref_cjk), 1), 4)
        else:
            ref_words = re.findall(r"[A-Za-z]{2,}", " ".join(ref_lines).lower())
            if ref_words:
                ref_wc = Counter(ref_words)
                w_rec = round(sum(min(v, ext_latin[k]) for k, v in ref_wc.items()) / max(len(ref_words), 1), 4)
                cjk_recall = bigram_recall = w_rec
            elif ref_cjk:
                c_ref = {ch: ref_cjk.count(ch) for ch in set(ref_cjk)}
                cjk_recall = bigram_recall = round(
                    sum(min(v, ext_cjk_stream.count(ch)) for ch, v in c_ref.items()) / max(len(ref_cjk), 1), 4
                )
            else:
                cjk_recall = bigram_recall = 1.0

        missing_lines = []
        ref_num_tags: list[str] = []
        ext_bg = _cjk_bigrams(ext_cjk_stream)
        for ref_idx, rl in enumerate(ref_lines):
            ref_num_tags.extend(_RE_NUM_TAG.findall(rl))
            rl_cjk = "".join(_RE_CJK.findall(rl))
            if len(rl_cjk) >= 4:
                rl_bg = _cjk_bigrams(rl_cjk)
                hit_bg = sum(min(cnt, ext_bg[bg]) for bg, cnt in rl_bg.items())
                missing = hit_bg / max(sum(rl_bg.values()), 1) < 0.55 and rl_cjk[:6] not in ext_cjk_stream
            else:
                toks = _RE_NUM_TAG.findall(rl)
                words = Counter(re.findall(r"[a-z]{2,}", rl.lower()))
                # A Latin prose line may have no numeric tags. Require a multi-word
                # reference and majority loss, never a single OCR token or variable.
                missing = (bool(toks) and all(t not in ext_compact for t in toks)) or (
                    len(words) >= 3 and len(re.findall(r"(?<!\S)[A-Za-z]{2,}", rl)) >= 3
                    and 2 * (words & ext_latin).total() < words.total()
                )
            if missing:
                missing_lines.append(rl[:95])
                missing_ref_indices.append(ref_idx)

        num_token_recall = (
            round((Counter(ref_num_tags) & Counter(_RE_NUM_TAG.findall(ext_all))).total() / len(ref_num_tags), 4)
            if ref_num_tags
            else 1.0
        )

    ref_tokens = Counter(ref_cjk)
    ref_tokens.update(re.findall(r"[a-z0-9]", " ".join(ref_lines).lower()))
    deficits = ref_tokens - Counter(glyphs.lower())
    missing_formulas: list[str] = []
    formula_recall = 1.0
    if ref_formulas:
        disp_blocks = re.findall(r"\$\s+[^$]+?\s+\$", composed_typst) + re.findall(r"#mitex\s*\(", composed_typst)
        all_math = re.findall(r"\$[^$]+\$", composed_typst) + re.findall(r"#(?:mi|mitex)\s*\(", composed_typst)
        if not all_math or len(all_math) < len(ref_formulas):
            formula_recall = round(min(1.0, len(all_math) / max(len(ref_formulas), 1)), 4)
            missing_formulas = [rf[:95] for rf in ref_formulas[:5]]
        elif len(ref_formulas) >= 2 and len(disp_blocks) == 0 and any(len(rf) >= 18 for rf in ref_formulas):
            formula_recall = 0.75
            missing_formulas = [rf[:95] for rf in ref_formulas[:4]]

    fig_summary = verify_pdf_vector_figures(
        pdf_path,
        expected_figures,
        composed_typst,
        page_indices=output_page_indices,
        reader=pdf_reader,
        asset_sha_cache=asset_sha_cache,
    )
    missing_figures = fig_summary.missing_figures
    unverified_figures = fig_summary.unverified_figures
    figure_recall = fig_summary.figure_recall

    missing_blockquote = bool(
        require_blockquote and "#blockquote" not in composed_typst and "#indent-quote" not in composed_typst
    )
    tel = RelationalPageTelemetry(
        page_number=page_number,
        compiled=True,
        page_count=actual_pages,
        overflow_pt=overflow_pt,
        template_id=template_id,
        is_blank_page=is_blank_page,
        layout_mode="blank" if is_blank_page else "flow",
        image_xobjects=image_xobjects,
        char_overlap_collisions=collisions,
        cjk_recall=cjk_recall,
        bigram_recall=bigram_recall,
        num_token_recall=num_token_recall,
        formula_recall=formula_recall,
        figure_recall=figure_recall,
        bare_math_leaks=bare_math_leaks,
        literal_dollar_leaks=literal_dollars,
        style_violations_stripped=violations_stripped,
        missing_lines=missing_lines,
        missing_ref_indices=missing_ref_indices,
        fragment_coverage=ledger, fragment_issues=issues(ledger),
        text_deficits=dict(deficits),
        missing_formulas=missing_formulas[:5],
        missing_figures=missing_figures,
        unverified_figures=unverified_figures,
        figure_verifications=fig_summary.checks,
        missing_blockquote=missing_blockquote,
        missing_tables=max(0, expected_tables - len(re.findall(r"#table\s*\(", composed_typst))),
    )
    tel.attributed_errors = [
        err.model_dump() for err in attribute_page_errors(tel.model_dump(), template_id=template_id)
    ]
    return tel


def _structural_score(tel: RelationalPageTelemetry, *, include_char_pos: bool = True) -> float:
    """Pure structural/content/relational quality score (NO pixel-overlap reward hacking!)."""
    if not tel.compiled:
        return -1e6
    sc = 0.0
    sc -= 200.0 * max(0, tel.page_count - 1)
    if tel.missing_blockquote:
        sc -= 140.0
    sc -= 80.0 * (len(tel.missing_figures) + tel.missing_tables)
    sc -= 15.0 * len(tel.unverified_figures)
    sc -= 10.0 * (1 - tel.num_token_recall)
    if tel.layout:
        sc -= tel.layout.penalty if include_char_pos else tel.layout.penalty_without_char_pos()
    sc -= 25.0 * tel.bare_math_leaks
    sc -= 25.0 * tel.literal_dollar_leaks
    sc -= 1.5 * tel.char_overlap_collisions
    sc -= 12.0 * len(tel.missing_lines)
    sc -= 15.0 * len(tel.missing_formulas)
    sc += 60.0 * tel.cjk_recall
    sc += 40.0 * tel.bigram_recall
    sc += 25.0 * tel.formula_recall
    sc += 20.0 * tel.figure_recall
    return sc


def _needs_fresh_composition(tel: RelationalPageTelemetry, ref_lines: list[str]) -> bool:
    """A block patch is ill-defined if most of the page has no target blocks."""
    return (
        not tel.is_blank_page and len(ref_lines) >= 2
        and 2 * len(tel.missing_lines) > len(ref_lines) and tel.cjk_recall < 0.5
    )


def _content_regressed(tel: RelationalPageTelemetry, prev: RelationalPageTelemetry) -> bool:
    return (
        tel.missing_tables > prev.missing_tables
        or bool(Counter(tel.fragment_issues) - Counter(prev.fragment_issues))
        or bool(Counter(tel.text_deficits) - Counter(prev.text_deficits))
        or bool(Counter(tel.missing_lines) - Counter(prev.missing_lines))
        or bool(Counter(tel.missing_formulas) - Counter(prev.missing_formulas))
        or bool(Counter(tel.missing_figures) - Counter(prev.missing_figures))
        or bool(Counter(tel.unverified_figures + tel.missing_figures)
                - Counter(prev.unverified_figures + prev.missing_figures))
        or len(tel.unverified_figures) > len(prev.unverified_figures)
        or tel.bare_math_leaks > prev.bare_math_leaks
        or tel.literal_dollar_leaks > prev.literal_dollar_leaks
        or tel.missing_blockquote > prev.missing_blockquote
        or tel.formula_recall < prev.formula_recall
        or tel.figure_recall < prev.figure_recall
        or tel.num_token_recall < prev.num_token_recall
        or (tel.page_count < prev.page_count and tel.cjk_recall < prev.cjk_recall)
        or tel.cjk_recall < prev.cjk_recall - 0.008
        or tel.bigram_recall < prev.bigram_recall - 0.008
    )


def _base_structural_score(tel: RelationalPageTelemetry) -> float:
    """Structural quality score excluding `char_pos` penalty so estimation noise or match loss cannot override structure."""
    return _structural_score(tel, include_char_pos=False)


def _normalize_matched_spans(
    spans: list[tuple[int, int]],
    source_chars: int,
) -> list[tuple[int, int]] | None:
    """Validate and merge `[start, end)` source-character spans; return `None` if any span is invalid."""
    if not spans:
        return None
    cleaned: list[tuple[int, int]] = []
    for s, e in spans:
        si, ei = int(s), int(e)
        if si < 0 or ei <= si or (source_chars > 0 and ei > source_chars):
            return None
        cleaned.append((si, ei))
    cleaned.sort()
    merged: list[tuple[int, int]] = []
    for s, e in cleaned:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _effective_matched_spans(cp: CharPositionMetrics) -> list[tuple[int, int]] | None:
    """Return canonical merged `[start, end)` source-char spans, or `None` if exact set equality is unprovable."""
    if cp.matched_source_spans:
        merged = _normalize_matched_spans(cp.matched_source_spans, cp.source_chars)
        if merged is None or sum(e - s for s, e in merged) != cp.matched_chars:
            return None
        return merged
    if (
        cp.source_chars > 0
        and cp.matched_chars == cp.source_chars
        and cp.match_coverage >= 1.0 - 1e-6
    ):
        return [(0, cp.source_chars)]
    return None


def _compare_char_positions(
    tel: RelationalPageTelemetry,
    prev: RelationalPageTelemetry,
) -> tuple[int, str]:
    """Compare character-position evidence when structural metrics are tied.

    Returns `(cmp, safe_reason)` where `+1` means `tel` is stably better, `-1` worse, `0` tied/incomparable.
    """
    if tel.page_count != 1 or prev.page_count != 1:
        return 0, "position_not_comparable_overflow"
    if not tel.layout or not prev.layout:
        return 0, "tie_no_layout_evidence"
    if tel.layout.overflow_comparable_only or prev.layout.overflow_comparable_only:
        return 0, "position_not_comparable_overflow"
    tel_cp = tel.layout.char_pos
    prev_cp = prev.layout.char_pos
    if tel_cp is None or prev_cp is None:
        return 0, "tie_no_position_evidence"
    if (
        tel_cp.p50_pt is None
        or prev_cp.p50_pt is None
        or tel_cp.p95_pt is None
        or prev_cp.p95_pt is None
    ):
        return 0, "tie_incomplete_position_metrics"
    if (
        tel_cp.source_char_position_kind != prev_cp.source_char_position_kind
        or tel_cp.char_centers_estimated != prev_cp.char_centers_estimated
    ):
        return 0, "position_not_comparable_source_kind"
    if tel_cp.source_chars != prev_cp.source_chars:
        return 0, "position_not_comparable_source_chars"
    if (
        tel_cp.matched_chars < 12
        or prev_cp.matched_chars < 12
        or tel_cp.match_coverage < 0.4
        or prev_cp.match_coverage < 0.4
    ):
        return 0, "position_not_comparable_low_coverage"

    # Aggregate P50/P95 are comparable ONLY on the exact same matched source-character set.
    if tel_cp.matched_chars < prev_cp.matched_chars:
        return 0, "position_not_comparable_match_loss"
    if tel_cp.matched_chars != prev_cp.matched_chars:
        return 0, "position_not_comparable_matched_set"

    tel_spans = _effective_matched_spans(tel_cp)
    prev_spans = _effective_matched_spans(prev_cp)
    if tel_spans is None or prev_spans is None or tel_spans != prev_spans:
        return 0, "position_not_comparable_matched_set"

    is_est = bool(tel_cp.char_centers_estimated or tel_cp.source_char_position_kind == "estimated_from_line_box")
    p50_tol = 3.0 if is_est else 1.0
    p95_tol = 4.0 if is_est else 1.5
    dp50 = prev_cp.p50_pt - tel_cp.p50_pt
    dp95 = prev_cp.p95_pt - tel_cp.p95_pt

    if dp50 >= p50_tol and dp95 >= -p95_tol:
        return 1, "position_p50_improved"
    if dp50 <= -p50_tol and dp95 <= p95_tol:
        return -1, "position_p50_regressed"
    if abs(dp50) < p50_tol:
        if dp95 >= p95_tol:
            return 1, "position_p95_improved"
        if dp95 <= -p95_tol:
            return -1, "position_p95_regressed"
        return 0, "position_tied_or_within_noise"
    return 0, "position_tradeoff_keep_incumbent"


def _prefer_candidate_with_reason(
    tel: RelationalPageTelemetry,
    prev: RelationalPageTelemetry | None,
) -> tuple[bool, str]:
    """Select whether `tel` should replace `prev`, returning `(selected, safe_reason)`."""
    if not tel.compiled:
        return False, "uncompiled_candidate"
    if prev is None:
        return True, "initial_candidate"
    if not prev.compiled:
        return True, "compiled_over_uncompiled"
    # Geometry must not buy missing content. A QA complaint about the old
    # render alone is not evidence that the new render fixed it.
    if _content_regressed(tel, prev):
        return False, "content_regressed"
    # The same partial order applies in either arrival order. A spill is
    # diagnostic, but dropping recovered material is never a layout fix.
    if _content_regressed(prev, tel) and (
        (tel.page_count != prev.page_count and _content_regressed(
            prev.model_copy(update={"fragment_issues": []}), tel
        ))
        or tel.missing_figures != prev.missing_figures
        or tel.missing_lines != prev.missing_lines or tel.text_deficits != prev.text_deficits
        or (tel.fragment_issues != prev.fragment_issues and (
            not prev.fragment_coverage or any(
                row["state"] == "observed" and any(
                    old["ids"] == row["ids"] and old["state"] in {"missing", "duplicate"}
                    for old in prev.fragment_coverage
                ) for row in tel.fragment_coverage
            )
        ))
        or tel.missing_tables != prev.missing_tables or tel.missing_formulas != prev.missing_formulas
    ):
        return True, "content_restored"

    if tel.page_count > prev.page_count:
        return False, "overflow_regressed"
    if tel.page_count < prev.page_count:
        return True, "overflow_reduced"
    # Progressive overflow acceptance (V17.4): when both candidates overflow with the same
    # page_count > 1 and zero content regression, accept clear reductions in measured overflow_pt
    # so iterative feedback converges smoothly from e.g. 180pt -> 16pt -> 0pt instead of stalling.
    if tel.page_count > 1 and prev.overflow_pt > 0.0 and tel.overflow_pt > 0.0:
        ov_tol = max(6.0, 0.12 * prev.overflow_pt)
        if prev.overflow_pt - tel.overflow_pt >= ov_tol:
            return True, "overflow_pt_reduced"
        if tel.overflow_pt - prev.overflow_pt >= ov_tol:
            return False, "overflow_pt_regressed"
    base_gain = _base_structural_score(tel) - _base_structural_score(prev)
    # V17.6: NEVER trade structural or visual quality just to lower image_xobjects count!
    # Only prefer fewer image_xobjects when structural/content score did NOT regress.
    if tel.image_xobjects < prev.image_xobjects and base_gain >= -1e-6:
        return True, "raster_xobjects_eliminated_without_regression"
    if base_gain > 1e-6:
        return True, "structural_score_improved"
    if base_gain < -1e-6:
        return False, "structural_score_regressed"
    pos_cmp, pos_reason = _compare_char_positions(tel, prev)
    return pos_cmp > 0, pos_reason


def _prefer_candidate(tel: RelationalPageTelemetry, prev: RelationalPageTelemetry | None) -> bool:
    return _prefer_candidate_with_reason(tel, prev)[0]


def _build_layout_hint(layout: LayoutDelta | None) -> dict[str, Any] | None:
    if layout is None:
        return None
    hint = layout.model_dump(exclude={"source", "render"})
    if isinstance(hint.get("char_pos"), dict):
        hint["char_pos"].pop("matched_source_spans", None)
    return hint


def _scoped_page(number: int, setup: str, body: str) -> str:
    # Each setup may install par and equation show rules. Keep their scope
    # identical to the independent page probes, including after micro-fit.
    return f"// --- PDF Page {number} ---\n#[\n{setup}\n{body}\n]\n"


def _calibrate_global_hierarchy_across_pages(
    spec: BookHierarchySpec,
    page_panels: list[tuple[int, np.ndarray]],
    vlm_config: VLMConfig,
    trace_file: Path,
    *,
    rule_geom: dict[str, Any] | None = None,
    trim_w_bp: float = 455.0,
    trim_h_bp: float = 650.0,
) -> BookHierarchySpec:
    """Tier A Global Calibration: inspect clean `[Scan | Render]` across pages -> tune ONLY book-wide `BookHierarchySpec`!"""
    if not page_panels or not vlm_is_configured(vlm_config):
        return spec

    # Stack up to 3 clean `[Scan | Render]` comparisons vertically (compact width)
    strips: list[np.ndarray] = []
    target_w = 1100
    for pnum, panel in page_panels[:3]:
        ph_i, pw_i = panel.shape[:2]
        sc = target_w / max(pw_i, 1)
        rs = cv2.resize(panel, (target_w, max(200, round(ph_i * sc))), interpolation=cv2.INTER_AREA)
        bar = np.full((24, target_w, 3), 220, dtype=np.uint8)
        cv2.putText(bar, f"BOOK GLOBAL AUDIT — PDF Page {pnum}", (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 140), 1, cv2.LINE_AA)
        strips.extend([bar, rs])
    sheet = np.vstack(strips)

    prompt = build_stage3a_global_calibration_prompt(spec.model_dump_json(indent=2))
    raw = call_mllm_vision(prompt, [sheet], vlm_config, max_tokens=1000, temperature=0.0)
    if not raw:
        return spec
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return spec
    try:
        patch = json.loads(m.group(0))
        if not isinstance(patch, dict) or not patch:
            return spec
        cur = spec.model_dump()
        allowed = {
            "body_leading_scale",
            "page_geometry",
            "header",
            "footer",
            "example_block",
            "h1",
            "h2",
            "h3",
            "theorem_inline",
            "exercise_block",
        }
        changed: dict[str, Any] = {}
        for k, v in patch.items():
            if k not in allowed or v is None:
                continue
            if k == "body_leading_scale":
                fv = max(0.90, min(1.06, float(v)))
                cur[k] = fv
                changed[k] = fv
            elif isinstance(v, dict) and isinstance(cur.get(k), dict):
                v_clean = {sk: sv for sk, sv in v.items() if sv is not None}
                # Never overwrite high-confidence pixel-verified header/footer geometry on downscaled sheets!
                if k == "header" and rule_geom is not None:
                    v_clean.pop("font_role", None)
                    v_clean.pop("weight", None)
                    v_clean.pop("odd_logo", None)
                    v_clean.pop("even_logo", None)
                    if float(rule_geom.get("header_rule_confidence", 0.0)) >= 0.80:
                        v_clean.pop("rule_style", None)
                    if rule_geom.get("header_odd_align") and rule_geom.get("header_even_align"):
                        v_clean.pop("odd_align", None)
                        v_clean.pop("even_align", None)
                if k == "footer" and rule_geom is not None:
                    if rule_geom.get("source") == "whole_book_census":
                        v_clean.pop("present", None)
                    if rule_geom.get("footer_odd_align") and rule_geom.get("footer_even_align"):
                        v_clean.pop("odd_align", None)
                        v_clean.pop("even_align", None)
                    if rule_geom.get("footer_decoration") in ("dots", "dashes", "brackets"):
                        v_clean.pop("decoration", None)
                if v_clean:
                    cur[k].update(v_clean)
                    changed[k] = v_clean
        if not changed:
            return spec
        new_spec = BookHierarchySpec.model_validate(cur)
        new_spec = new_spec.model_copy(
            update={"page_geometry": _clamp_page_geometry(new_spec.page_geometry, trim_w_bp, trim_h_bp)}
        )
        _append_trace(trace_file, {"stage": "global_theme_calibrated", "changes": changed})
        return new_spec
    except Exception as exc:  # noqa: BLE001
        _append_trace(trace_file, {"stage": "global_theme_calibration_skip", "error": str(exc)[:250]})
        return spec


def _visual_blockers(tel: RelationalPageTelemetry, figures: dict[str, Any], figure_policy: str) -> list[str]:
    """Preliminary structural blockers. Final geometry, font and graphic audits remain independent."""
    hard_issues: list[str] = []
    if not tel.compiled or not tel.compiled_via_ir:
        hard_issues.append("missing semantic compilation")
    if figure_policy == "strict-vector" and tel.image_xobjects:
        hard_issues.append(f"raster objects: {tel.image_xobjects}. Preserve all figure assets.")
    if tel.fragment_issues:
        hard_issues.append(f"check source multiplicity: {tel.fragment_issues}")
    if tel.lost_dark_region:
        hard_issues.append("unaccounted_dark_region")
    if tel.missing_blockquote:
        hard_issues.append("possible missing blockquote")
    if tel.page_count > 1:
        hard_issues.append(f"overflow: {tel.page_count} pages")
    if tel.missing_figures:
        missing = [k for k, f in figures.items() if f.path in tel.missing_figures]
        if missing:
            hard_issues.append(f"missing figure IDs: {missing}")
        else:
            hard_issues.append(f"missing figure assets: {len(tel.missing_figures)}")
    elif tel.figure_recall < 1:
        hard_issues.append(f"figure recall: {tel.figure_recall}")
    if tel.unverified_figures:
        unbound = [ref for ref in tel.unverified_figures if re.fullmatch(r"B[1-9]\d*", ref)]
        hard_issues.append(f"unverified figures: {len(tel.unverified_figures)}, unbound blocks: {unbound}")
    if tel.missing_tables:
        hard_issues.append(f"missing tables: {tel.missing_tables}")
    if tel.char_overlap_collisions > 0:
        hard_issues.append(f"possible overlaps: {tel.char_overlap_collisions}")
    if tel.bare_math_leaks or tel.literal_dollar_leaks:
        hard_issues.append("possible unrendered math")
    if tel.missing_formulas or tel.formula_recall < 1.0:
        hard_issues.append(f"formula candidates: {tel.missing_formulas}")
    if tel.missing_lines or tel.cjk_recall < 0.96 or tel.bigram_recall < 0.93:
        hard_issues.append(f"possible omissions: {tel.missing_lines}")
    if tel.num_token_recall < 1:
        hard_issues.append(f"numeric token recall: {tel.num_token_recall}")
    return hard_issues


def _classify_page_status(tel: RelationalPageTelemetry) -> PageReconstructionStatus:
    """Classify the selected semantic candidate before the final dimension audit."""
    if not tel.compiled:
        return "failed"
    if (
        tel.page_count != 1
        or tel.missing_figures
        or tel.figure_recall < 1.0
        or tel.missing_tables
        or tel.image_xobjects > 0
    ):
        return "diagnostic"
    if (tel.lost_dark_region or tel.fragment_issues or tel.num_token_recall < 1
            or tel.char_overlap_collisions or tel.unverified_figures):
        return "review_required"
    if tel.is_blank_page:
        return "verified" if tel.visual_verified else "reconstructed"
    geom_trig, _ = has_reliable_geometry_trigger(tel)
    has_review = bool(
        tel.missing_lines
        or tel.cjk_recall < 0.96
        or tel.bigram_recall < 0.93
        or tel.missing_formulas
        or tel.bare_math_leaks
        or tel.literal_dollar_leaks
        or tel.formula_recall < 1.0
        or tel.missing_blockquote
        or geom_trig
        or (tel.layout and tel.layout.review())
    )
    if tel.visual_verified and not has_review:
        return "verified"
    if has_review:
        return "review_required"
    return "reconstructed"


def _assemble_selected_pages(
    page_states: list[dict[str, Any]], theme_typ: str, palette: BookTypstPalette, out: Path, ppi: float,
) -> tuple[Path, TypstCompileResult, list[RelationalPageTelemetry]]:
    """Compile the selected candidates together and check pagination before measuring them."""
    book_parts: list[str] = [theme_typ, "\n// === Constrained Semantic Pages ===\n"]
    page_tels: list[RelationalPageTelemetry] = []

    for idx, st in enumerate(page_states):
        if st["best_body"] is None or st["best_setup"] is None or st["best_tel"] is None:
            raise RuntimeError(f"No compilable candidate from the VLM for page {st['pnum']}")
        if idx > 0:
            book_parts.append("\n#pagebreak(weak: true)\n")
        _hdr, _ftr, clean_b = _split_page_slots(st["best_body"])
        book_parts.append(_scoped_page(st["pnum"], st["best_setup"], clean_b))
        page_tels.append(st["best_tel"])

    if not page_tels:
        raise ValueError("No source pages to assemble")
    book_typ_path = out / "book.typ"
    source = "\n".join(book_parts)
    book_typ_path.write_text(source, encoding="utf-8")
    final_compile = compile_book_typst(source, palette, out, ppi=ppi)

    expected_pages = sum(t.page_count for t in page_tels)
    if final_compile.page_count != expected_pages or len(final_compile.page_images) != expected_pages:
        raise RuntimeError(f"Assembly changed pagination: expected {expected_pages}, got {final_compile.page_count}")
    return book_typ_path, final_compile, page_tels


def run_hierarchical_vlm_harness(
    program: BookProgram,
    template: BookTemplate,
    scan_grays: dict[int, np.ndarray],
    output_dir: str | Path,
    *,
    vlm_config: VLMConfig,
    max_rounds: int = 3,
    ppi: float = 144.0,
    source_pdf: str | Path | None = None,
    calibration_excluded: Sequence[int] = (),
    whole_book_census: WholeBookCensus | None = None,
    book_spec_cache: str | Path | None = None,
    frozen_manifest: str | None = None,
    enable_table_subinspector: bool = True,
    book_design_spec: BookDesignSpec | None = None,
    figure_policy: str = "strict-vector",
    s4_rankings: list[str] | None = None,
) -> HierarchicalVLMResult:
    """Execute the BookRecon V17 Hierarchical Multi-Template IR + Real-Typst Solver + FeedbackRouter Engine.

      BookEvidenceStore -> Stage 1 Page-Type Discovery -> Stage 2 BookDesignSpec -> Template Matching
      -> Stage 3 PageIR & compile_page_ir() -> Stage 4 Real Typst Constraint Solver
      -> Stage 5 Physical Char Metrology -> Stage 6 Multi-Scale Error Attribution & FeedbackRouter.
    """
    if not vlm_is_configured(vlm_config):
        raise RuntimeError("Reconstruction requires a configured multimodal VLM, even with a frozen theme")
    if max_rounds < 1:
        raise ValueError("At least one VLM composition round is required")
    t_harness_start = time.monotonic()
    stage_timings: dict[str, float] = {}
    t_stage_mark = t_harness_start

    def _mark_timing(stage_name: str) -> None:
        nonlocal t_stage_mark
        now = time.monotonic()
        stage_timings[stage_name] = round(now - t_stage_mark, 3)
        t_stage_mark = now

    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    asset_dir = out / "assets"
    asset_dir.mkdir(exist_ok=True)
    trace_file = out / "trace.jsonl"
    if trace_file.exists():
        trace_file.unlink()
    solver_trace_file = out / "solver_trace.jsonl"
    feedback_trace_file = out / "feedback_trace.jsonl"
    for tf in (solver_trace_file, feedback_trace_file):
        if tf.exists():
            tf.unlink()

    use_mitex = mitex_available()
    blocked = sorted(set(calibration_excluded))
    cache_dir = (theme_directory(Path(book_spec_cache).resolve(), program.source_sha256, vlm_config.model,
                                 use_mitex, excluded=blocked) if book_spec_cache is not None else None)
    if frozen_manifest is not None:
        require_manifest(cache_dir, program.source_sha256, frozen_manifest)
    trusted = cache_dir is not None and valid_theme(cache_dir, program.source_sha256)
    pages = program.content.get("pages", [])
    decoded = [int(pg["page_number"]) for pg in pages]
    withheld = set(blocked).intersection(set(decoded) | set(scan_grays))
    if withheld and not trusted:
        raise ValueError("Excluded pages require a valid frozen theme before reconstruction")
    cache_files = (
        json.loads((cache_dir / "manifest.json").read_text())["files"]
        if trusted and cache_dir is not None else {}
    )
    spec_cache_hit = False
    style_dict: StyleDictionary | None = None
    style_dictionary_path: Path | None = None

    # Stage 0 (V17): Initialize unified BookEvidenceStore and detect physical watermark artifacts
    discovery: BookDiscoveryResult | None = None
    discovery_path: Path | None = None
    book_design_path: Path | None = None
    template_assignments_path: Path | None = None
    evidence_store = BookEvidenceStore(
        out,
        source_pdf=source_pdf,
        source_sha256=program.source_sha256,
        total_pages=len(program.content.get("pages", [])),
    )
    wm_counts = {}
    for batch in ([[pg] for pg in pages] if trusted else [pages]):
        wm_counts.update(mark_watermark_artifact_lines(batch, scan_grays))
    if wm_counts:
        _append_trace(trace_file, {"stage": "watermark_artifacts_marked", "counts": wm_counts})
    _mark_timing("stage0_evidence_init")

    # Stage 0A: Whole-Book Layout Census (scans entire book PDF in ~2-4s -> eliminates single-page blindness!)
    census = whole_book_census
    census_path: Path | None = None
    if census is None and cache_dir is not None and "whole_book_census.json" in cache_files:
        try:
            census = WholeBookCensus.model_validate_json(
                (cache_dir / "whole_book_census.json").read_text(encoding="utf-8")
            )
        except Exception:  # noqa: BLE001
            census = None
    if census is None and source_pdf is not None and Path(source_pdf).is_file():
        census = scan_whole_book_census(source_pdf, excluded=blocked)
    if census is not None:
        sampled = set(census.sampled_pages) | set(census.exemplar_pages) | {p.page_number for p in census.profiles}
        if blocked and (census.excluded_pages != blocked or not census.sampled_pages or sampled.intersection(blocked)):
            raise ValueError("Whole-book census does not match the calibration scope")
        census_path = out / "whole_book_census.json"
        census_path.write_text(census.model_dump_json(indent=2), encoding="utf-8")
        _append_trace(
            trace_file,
            {
                "stage": "whole_book_census",
                "total_pages": census.total_pages,
                "pages_scanned": census.pages_scanned,
                "scan_seconds": census.scan_seconds,
                "parity_flip": census.printed_parity_flip,
                "header_rule_style": census.header_rule_style,
                "footer_decoration": census.footer_decoration,
                "footnote_marker_style": census.footnote_marker_style,
                "exemplar_roles": {str(k): v for k, v in census.exemplar_roles.items()},
            },
        )

    # Check if a locked Book Design System already exists in `book_spec_cache` (zero-drift cross-chapter reuse!)
    cached_spec: BookHierarchySpec | None = None
    cached_fonts: InferredFontPalette | None = None
    if (
        trusted and cache_dir is not None
        and (cache_dir / "hierarchy_spec.json").is_file()
        and (cache_dir / "font_palette.json").is_file()
    ):
        try:
            cached_spec = BookHierarchySpec.model_validate_json(
                (cache_dir / "hierarchy_spec.json").read_text(encoding="utf-8")
            )
            cached_fonts = InferredFontPalette.model_validate_json(
                (cache_dir / "font_palette.json").read_text(encoding="utf-8")
            )
            spec_cache_hit = True
            _append_trace(trace_file, {"stage": "book_spec_cache_hit", "cache_dir": str(cache_dir)})
        except Exception:  # noqa: BLE001
            cached_spec = None
            cached_fonts = None

    if (frozen_manifest is not None or withheld) and not spec_cache_hit:
        raise ValueError("Cannot load frozen book specification and font palette")

    if spec_cache_hit and cache_dir is not None and "template.json" in cache_files:
        template = BookTemplate.model_validate_json((cache_dir / "template.json").read_text())
    write_json(out / "template.json", template.model_dump())
    _append_trace(trace_file, {
        "stage": "calibration_scope", "excluded": blocked, "cache_hit": spec_cache_hit,
        "calibration_pages": [] if spec_cache_hit else sorted(set(decoded) | set(scan_grays)),
    })

    # Render 6 whole-book exemplar pages ONLY when we need to infer the design system (not on cache hit)
    exemplar_grays: dict[int, np.ndarray] = {}
    if not spec_cache_hit and census is not None and source_pdf is not None and Path(source_pdf).is_file():
        exemplar_grays = render_whole_book_exemplars(source_pdf, census, dpi=240.0)

    # Curvature-gated UVDoc ONNX dewarping (0ms skip on flat flatbed scans; rectifies curved spine pages!)
    from ..measure.dewarp import dewarp_page_if_curved

    dewarped_pages: list[dict[str, Any]] = []
    scan_grays = dict(scan_grays)
    for pnum_dw, sg_dw in list(scan_grays.items()):
        if sg_dw is None or sg_dw.size == 0:
            continue
        dw_g, dw_res = dewarp_page_if_curved(sg_dw)
        if dw_res.applied:
            scan_grays[pnum_dw] = dw_g
            dewarped_pages.append({"page": pnum_dw, **dw_res.model_dump()})
    for ex_pnum_dw, ex_dw in list(exemplar_grays.items()):
        if ex_dw is None or ex_dw.size == 0:
            continue
        dw_g, dw_res = dewarp_page_if_curved(ex_dw)
        if dw_res.applied:
            exemplar_grays[ex_pnum_dw] = dw_g
            dewarped_pages.append({"page": ex_pnum_dw, "exemplar": True, **dw_res.model_dump()})
    if dewarped_pages:
        _append_trace(trace_file, {"stage": "uvdoc_dewarped", "pages": dewarped_pages})

    pw_def = float(template.trim_width_bp)
    ph_def = float(template.trim_height_bp)

    # Stage 0A.5: Run 25-class PP-DocLayoutV3 once per target page AND whole-book exemplars (0.28s/page CPU)
    # so font-role voting, master vector logo discovery, unsupervised visual heading clustering, and Stage 2
    # manifests all share whole-book visual layout coverage!
    layout_boxes_by_page: dict[int, list[dict[str, Any]]] = {}
    for prog_page in program.content.get("pages", []):
        pnum_l = int(prog_page["page_number"])
        sg_l = scan_grays.get(pnum_l)
        if sg_l is None:
            continue
        pw_l = float(prog_page.get("width_bp", pw_def))
        ph_l = float(prog_page.get("height_bp", ph_def))
        layout_boxes_by_page[pnum_l] = run_doclayout_bp(sg_l, pw_l, ph_l, min_score=0.35)
    for ex_pnum, ex_g in exemplar_grays.items():
        if ex_pnum not in layout_boxes_by_page and ex_g is not None and ex_g.size > 0:
            layout_boxes_by_page[ex_pnum] = run_doclayout_bp(ex_g, pw_def, ph_def, min_score=0.35)

    # Stage 0B: Multi-Script Font Catalog + S4/Visual/ONNX Font Arbitration (grounded across whole-book exemplars!)
    base_palette = build_typst_palette(template)
    font_scan_pool = {**exemplar_grays, **scan_grays} if exemplar_grays else scan_grays
    if cached_fonts is not None:
        inferred_fonts = cached_fonts
        catalog = discover_multiscript_catalog()
    else:
        s4_hint: dict[str, Any] = {
            "family": base_palette.songti_family,
            "tracking_em": float(program.spec.styles["body"].tracking_em) if "body" in program.spec.styles else 0.0,
        }
        inferred_fonts, catalog = infer_book_font_palette_mllm(
            program,
            font_scan_pool,
            out,
            vlm_config=vlm_config,
            s4_hint=s4_hint,
            layout_boxes_by_page=layout_boxes_by_page or None,
        )
    palette = _merge_inferred_fonts_into_palette(base_palette, inferred_fonts, catalog)
    (out / "font_palette.json").write_text(inferred_fonts.model_dump_json(indent=2), encoding="utf-8")

    # Objective book-wide printed parity & header/footer/divider geometry metrology!
    if census is not None:
        all_known_pnums = (
            set(font_scan_pool.keys())
            | {int(pg["page_number"]) for pg in program.content.get("pages", [])}
        )
        printed_parities = {pnum: census.is_printed_odd(pnum) for pnum in all_known_pnums}
    elif spec_cache_hit:
        printed_parities = {num: num % 2 == 1 for num in decoded}
    else:
        printed_parities = _infer_book_printed_parities(program, ph_def)

    if spec_cache_hit:
        # Only the local header flags are relevant. Never pool targets across pages.
        rule_geom = {"page_has_header": {}, "page_has_header_rule": {}}
        for pg in pages:
            num = int(pg["page_number"])
            if num not in scan_grays:
                continue
            local = program.model_copy(update={"content": {"pages": [pg]}})
            flags = _analyze_book_rule_geometry(local, {num: scan_grays[num]}, printed_parities)
            for field, values in rule_geom.items():
                values.update(flags.get(field, {}))
    else:
        local_rule_geom = _analyze_book_rule_geometry(program, scan_grays, printed_parities)
    if not spec_cache_hit and census is not None:
        rule_geom = census.to_rule_geom_dict()
        # Preserve exact pixel-verified per-target-page `page_has_header` (catches target-page openers!)
        merged_hdr_presence = dict(rule_geom.get("page_has_header", {}))
        merged_hdr_presence.update(local_rule_geom.get("page_has_header", {}))
        rule_geom["page_has_header"] = merged_hdr_presence
    elif not spec_cache_hit:
        rule_geom = local_rule_geom

    # Cached themes are immutable. Targets supply only page-local evidence.
    if cached_spec is not None:
        spec = cached_spec
        header_assets = HeaderMasterAssets()
    else:
        # Stage 0A.7: Discover recurring master header logos (pure-vector SVG) & cross-page running-header consensus
        # across BOTH whole-book exemplars and target pages (so small target slices always retain full parity coverage!)
        header_assets: HeaderMasterAssets = extract_book_header_master_assets(
            program,
            font_scan_pool,
            layout_boxes_by_page,
            printed_parities,
            asset_dir,
            default_pw_bp=pw_def,
            default_ph_bp=ph_def,
        )
        if header_assets.odd_logo or header_assets.even_logo or header_assets.per_page_clean_header:
            _append_trace(
                trace_file,
                {
                    "stage": "master_header_assets_extracted",
                    "odd_logo": header_assets.odd_logo.model_dump() if header_assets.odd_logo else None,
                    "even_logo": header_assets.even_logo.model_dump() if header_assets.even_logo else None,
                    "logo_inliers": header_assets.logo_inlier_counts,
                    "odd_consensus_title": header_assets.odd_consensus_title,
                    "even_consensus_title": header_assets.even_consensus_title,
                },
            )

        # Stage 0A.8: Unsupervised cross-page visual heading tier clustering (relevel_titles-inspired)
        heading_tiers = cluster_book_heading_tiers(
            layout_boxes_by_page,
            font_scan_pool,
            default_pw_bp=pw_def,
            default_ph_bp=ph_def,
            body_size_pt=float(template.body_size_pt),
        )
        if heading_tiers:
            _append_trace(trace_file, {"stage": "visual_heading_tiers", "tiers": heading_tiers})

        spec = infer_book_hierarchy_spec(
            program,
            scan_grays,
            template,
            inferred_fonts,
            vlm_config,
            trace_file,
            printed_parity=printed_parities,
            rule_geom=rule_geom,
            whole_book_census=census,
            exemplar_grays=exemplar_grays or None,
            boards_output_dir=out,
            heading_tiers=heading_tiers or None,
        )
        # Bind discovered cross-page master vector header logos & pixel-measured quote line-grid onto locked `spec`!
        q_font_fam = (
            palette.fangsong_family
            if spec.indent_quote.font_role == "fangsong"
            else (palette.songti_family if spec.indent_quote.font_role == "body" else palette.kaiti_family)
        )
        q_lb_ratio = measure_typst_linebox_ratio(
            q_font_fam, tuple(getattr(palette, "font_dirs", ()) or ()), is_cjk=(_detect_book_language(program) == "zh")
        )
        q_lead_meas, q_track_meas = _measure_indent_quote_line_grid(
            program, float(template.body_size_pt), quote_linebox_ratio=q_lb_ratio
        )
        spec_updates: dict[str, Any] = {}
        if header_assets.odd_logo is not None or header_assets.even_logo is not None:
            spec_updates["header"] = spec.header.model_copy(
                update={
                    "odd_logo": header_assets.odd_logo or spec.header.odd_logo,
                    "even_logo": header_assets.even_logo or spec.header.even_logo,
                }
            )
        if q_lead_meas is not None or q_track_meas is not None:
            spec_updates["indent_quote"] = spec.indent_quote.model_copy(
                update={
                    "leading_pt": q_lead_meas if q_lead_meas is not None else spec.indent_quote.leading_pt,
                    "tracking_em": q_track_meas if q_track_meas is not None else spec.indent_quote.tracking_em,
                }
            )
        if spec_updates:
            spec = spec.model_copy(update=spec_updates)

    frozen_theme = (
        (cache_dir / "book_theme.typ").read_text(encoding="utf-8")
        if cache_dir is not None and spec_cache_hit else None
    )
    # Validate any open Stage 1 VLM-authored `custom_theme_typst` extensions against Typst before locking!
    if (spec.custom_theme_typst or "").strip():
        base_only_theme = frozen_theme.removesuffix(spec.custom_theme_typst.strip() + "\n") if frozen_theme else compile_book_theme_typst(
            spec.model_copy(update={"custom_theme_typst": ""}),
            palette,
            template,
            program,
            inferred_fonts=inferred_fonts,
            use_mitex=use_mitex,
        )
        valid_custom, rej_reason = _sanitize_and_validate_custom_theme(
            base_only_theme, spec.custom_theme_typst, palette, out
        )
        if rej_reason and spec_cache_hit:
            raise ValueError("Cached custom theme failed validation")
        if rej_reason:
            _append_trace(trace_file, {"stage": "custom_theme_rejected", "reason": rej_reason})
            spec = spec.model_copy(update={"custom_theme_typst": "", "custom_api_summary": ""})
        else:
            spec = spec.model_copy(update={"custom_theme_typst": valid_custom})
            _append_trace(trace_file, {"stage": "custom_theme_locked", "chars": len(valid_custom)})

    spec_path = out / "hierarchy_spec.json"
    spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    theme_typ = frozen_theme if frozen_theme is not None else compile_book_theme_typst(
        spec, palette, template, program, inferred_fonts=inferred_fonts, use_mitex=use_mitex
    )
    theme_path = out / "book_theme.typ"
    theme_path.write_text(theme_typ, encoding="utf-8")

    if cache_dir is not None and spec_cache_hit:
        for name in cache_files:
            if name.startswith("assets/master_header_logo_") and name.endswith(".svg"):
                shutil.copy2(cache_dir / name, asset_dir / Path(name).name)

    # The theme compiler encodes the calibrated body language in the locked text rule.
    language = "en" if re.search(r'^#set text\(font: FONT_BODY, .*lang: "en"', theme_typ, re.MULTILINE) else "zh"
    period_char = spec.period_char if language == "zh" else None
    bold_vec_hint, period_hint = notation_hints(spec.bold_vector_style, period_char, use_mitex)

    # Prepare per-page state using V17 Multi-Template BookDesignSpec
    design_spec: BookDesignSpec | None = book_design_spec
    if spec_cache_hit and cache_dir is not None:
        if "book_design.json" in cache_files:
            design_spec = BookDesignSpec.model_validate_json((cache_dir / "book_design.json").read_text())
        if "style_dictionary.json" in cache_files:
            style_dict = StyleDictionary.model_validate_json((cache_dir / "style_dictionary.json").read_text())
        if "discovery.json" in cache_files:
            discovery = BookDiscoveryResult.model_validate_json((cache_dir / "discovery.json").read_text())
    clustering_version = "17.1" if not blocked else "17.1-" + stable_hash(blocked)
    # Stage 1 (V17): Real unsupervised whole-book page-type discovery
    cached_disc = evidence_store.load_json_artifact("clustering", expected_version=clustering_version)
    if discovery is None and cached_disc is not None:
        try:
            discovery = BookDiscoveryResult.model_validate(cached_disc)
        except Exception:  # noqa: BLE001
            discovery = None
    if discovery is None:
        if source_pdf is not None and Path(source_pdf).is_file():
            discovery = discover_book_page_types(
                source_pdf, max_pages=120, max_clusters=8, dpi=96.0, excluded=blocked
            )
        else:
            # Synthetic or in-memory run: extract layout features directly from `scan_grays`
            in_mem_feats = []
            for prog_pg in program.content.get("pages", []):
                p_i = int(prog_pg["page_number"])
                sg_i = scan_grays.get(p_i)
                if p_i in blocked or sg_i is None or sg_i.size == 0:
                    continue
                in_mem_feats.append(
                    extract_page_layout_features(
                        sg_i,
                        page_number=p_i,
                        width_bp=float(prog_pg.get("width_bp", pw_def)),
                        height_bp=float(prog_pg.get("height_bp", ph_def)),
                    )
                )
            discovery = cluster_book_pages(
                in_mem_feats,
                max_clusters=8,
                min_cluster_size=2,
                source_pdf=str(source_pdf or ""),
                total_pages=len(in_mem_feats),
            )
    if discovery is not None:
        if set(blocked).intersection(p.page_number for p in discovery.features):
            raise ValueError("Excluded page used by layout discovery")
        evidence_store.save_json_artifact("clustering", discovery.model_dump(), module_version=clustering_version)
        discovery_path = evidence_store.save_run_artifact("discovery.json", discovery.model_dump())
        _append_trace(
            trace_file,
            {
                "stage": "v17_page_type_discovery",
                "pages_analyzed": discovery.pages_analyzed,
                "clusters": len(discovery.clusters),
                "outliers": len(discovery.outlier_pages),
                "silhouette": discovery.silhouette_score,
            },
        )
    _mark_timing("stage1_discovery")
    # Measure actual Typst linebox ratio for the book's active body font (zero hardcoded 8.4pt / 0.80!)
    m_lb_match = re.search(r"#let BODY_LINEBOX_RATIO = ([\d.]+)", theme_typ)
    measured_linebox_ratio = float(m_lb_match.group(1)) if m_lb_match else 0.80
    # Stage 1B (V17.5): Real VLM visual calibration of unsupervised cluster semantic roles
    if (
        discovery is not None
        and len([c for c in discovery.clusters if c.hint != "blank"]) >= 2
        and not spec_cache_hit
        and source_pdf is not None
        and Path(source_pdf).is_file()
    ):
        try:
            import pypdfium2 as _pdfium
            _doc = _pdfium.PdfDocument(str(source_pdf))
            try:
                c_strips: list[np.ndarray] = []
                c_desc: list[str] = []
                for cl in discovery.clusters:
                    if cl.hint == "blank" or cl.centroid_page is None:
                        continue
                    pidx = max(0, min(len(_doc) - 1, cl.centroid_page - 1))
                    bm = _doc[pidx].render(scale=96.0 / 72.0)
                    arr = bm.to_numpy()
                    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if arr.ndim == 3 else cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
                    rs = cv2.resize(bgr, (260, 360), interpolation=cv2.INTER_AREA)
                    cv2.rectangle(rs, (0, 0), (259, 26), (25, 25, 25), -1)
                    cv2.putText(
                        rs,
                        f"{cl.cluster_id} (n={cl.page_count}, p{cl.centroid_page})",
                        (6, 19),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    c_strips.append(rs)
                    c_desc.append(
                        f"  - {cl.cluster_id}: pages={cl.page_count}, geom_hint={cl.hint}, summary={cl.summary}"
                    )
                if len(c_strips) >= 2:
                    # Arrange in rows of up to 4 thumbnails
                    cols = min(4, len(c_strips))
                    rows_img: list[np.ndarray] = []
                    for r0 in range(0, len(c_strips), cols):
                        row_cells = c_strips[r0 : r0 + cols]
                        while len(row_cells) < cols:
                            row_cells.append(np.full_like(c_strips[0], 245))
                        rows_img.append(np.hstack(row_cells))
                    board_cl = np.vstack(rows_img)
                    cl_prompt = build_cluster_semantic_calibration_prompt(cluster_summaries="\n".join(c_desc))
                    cl_reply = call_mllm_vision(cl_prompt, [board_cl], vlm_config, max_tokens=400, temperature=0.0)
                    m_json = re.search(r"\{[^{}]+\}", cl_reply or "", re.DOTALL)
                    if m_json:
                        role_map = json.loads(m_json.group(0))
                        hint_by_role = {
                            "body": "dense_body",
                            "illustrated_body": "figure_heavy",
                            "toc": "toc_like",
                            "title_or_frontmatter": "sparse_anchored",
                            "chapter_opener": "chapter_opener_like",
                            "tabular": "table_or_grid",
                            "blank": "blank",
                        }
                        updated_clusters = []
                        for cl in discovery.clusters:
                            v_role = str(role_map.get(cl.cluster_id, "")).strip().lower()
                            new_hint = hint_by_role.get(v_role)
                            if new_hint:
                                updated_clusters.append(cl.model_copy(update={"hint": new_hint}))
                            else:
                                updated_clusters.append(cl)
                        discovery = discovery.model_copy(update={"clusters": updated_clusters})
                        discovery_path = evidence_store.save_run_artifact("discovery.json", discovery.model_dump())
                        _append_trace(
                            trace_file,
                            {"stage": "v17_5_vlm_cluster_calibration", "role_map": role_map},
                        )
            finally:
                _doc.close()
        except Exception as exc:  # noqa: BLE001
            _append_trace(trace_file, {"stage": "v17_5_vlm_cluster_calibration_skipped", "error": type(exc).__name__})
    # Stage 2 (V17): Construct multi-template BookDesignSpec layered over objective GlobalDesign
    if design_spec is None and discovery is not None:
        pg_base = _clamp_page_geometry(spec.page_geometry, pw_def, ph_def)
        n_book_sup = max(1, discovery.pages_analyzed)
        base_body_lead_pt = max(
            2.0, float(template.body_leading_pt) - float(template.body_size_pt) * measured_linebox_ratio
        )
        design_spec = build_design_spec_from_discovery(
            discovery,
            trim_width_pt=pw_def,
            trim_height_pt=ph_def,
            source_sha256=program.source_sha256,
            body_linebox_ratio=measured_linebox_ratio,
            body_size_pt=EvidenceValue(
                value=float(template.body_size_pt),
                unit="pt",
                source="s2_s3_metrology",
                provenance_kind="statistical",
                confidence=0.90,
                support_count=n_book_sup,
                locked=True,
            ),
            body_leading_pt=EvidenceValue(
                value=round(base_body_lead_pt, 2),
                unit="pt",
                source="s2_s3_metrology",
                provenance_kind="statistical",
                confidence=0.82,
                support_count=n_book_sup,
                locked=False,
            ),
            margin_inner_pt=EvidenceValue(
                value=pg_base.margin_inner_pt,
                unit="pt",
                source="book_geometry_consensus",
                provenance_kind="statistical",
                confidence=0.84,
                support_count=n_book_sup,
                locked=False,
            ),
            margin_outer_pt=EvidenceValue(
                value=pg_base.margin_outer_pt,
                unit="pt",
                source="book_geometry_consensus",
                provenance_kind="statistical",
                confidence=0.84,
                support_count=n_book_sup,
                locked=False,
            ),
            margin_top_pt=EvidenceValue(
                value=pg_base.margin_top_pt,
                unit="pt",
                source="book_geometry_consensus",
                provenance_kind="statistical",
                confidence=0.84,
                support_count=n_book_sup,
                locked=False,
            ),
            margin_bottom_pt=EvidenceValue(
                value=pg_base.margin_bottom_pt,
                unit="pt",
                source="book_geometry_consensus",
                provenance_kind="statistical",
                confidence=0.84,
                support_count=n_book_sup,
                locked=False,
            ),
        )
        design_spec.global_design.language = language
        design_spec.global_design.period_char = spec.period_char
        design_spec.global_design.body_font = palette.songti_family
        design_spec.global_design.heading_font = palette.heiti_family
        design_spec.global_design.secondary_font = palette.kaiti_family
    # Stage 2B (V18.0): Whole-Book Visual Style Discovery + Multi-source paired role-level font verification
    # + 1-shot Typst preflight font resolution eliminating silent fallback!
    role_font_matches: dict[str, Any] = {}
    font_preflight_report: dict[str, Any] = {}
    _active_cjk_font_path: str | None = None
    _active_cjk_font_face_index: int = 0
    if spec_cache_hit and cache_dir is not None and "role_font_matches.json" in cache_files:
        role_font_matches = json.loads((cache_dir / "role_font_matches.json").read_text())
        font_preflight_report = role_font_matches.get("_preflight", {})
        evidence_store.save_run_artifact("role_font_matches.json", role_font_matches)
    if not spec_cache_hit:
        try:
            _cat = discover_multiscript_catalog()
            body_samples: list[RoleFontSample] = []
            heading_samples: list[RoleFontSample] = []
            # Pass 1: collect up to 2 clean body lines per page (up to 8 total) for train + held-out split
            for _pg in program.content.get("pages", []):
                _pno = int(_pg["page_number"])
                _sg = scan_grays.get(_pno)
                if _sg is None or _sg.size == 0:
                    continue
                _pw = float(_pg.get("width_bp", pw_def))
                _ph = float(_pg.get("height_bp", ph_def))
                _sh, _sw = _sg.shape[:2]
                _pg_body_cnt = 0
                for _li, _ln in enumerate(_pg.get("lines") or []):
                    if _ln.get("is_watermark_artifact") or _ln.get("is_formula"):
                        continue
                    _sid = str(_ln.get("style_id") or "body")
                    _txt = str(_ln.get("text") or "").strip()
                    _bb = _ln.get("source_bbox_bp")
                    if not _bb or len(_bb) != 4:
                        continue
                    _x0, _y0, _x1, _y1 = (float(v) for v in _bb)
                    if _y0 < 0.10 * _ph or _y1 > 0.90 * _ph:
                        continue
                    px0 = max(0, int(_x0 * _sw / max(_pw, 1.0)) - 2)
                    py0 = max(0, int(_y0 * _sh / max(_ph, 1.0)) - 2)
                    px1 = min(_sw, int(_x1 * _sw / max(_pw, 1.0)) + 2)
                    py1 = min(_sh, int(_y1 * _sh / max(_ph, 1.0)) + 2)
                    if px1 <= px0 + 18 or py1 <= py0 + 6:
                        continue
                    if _sid == "body" and len(_txt) >= 10 and (_x1 - _x0) >= 0.45 * _pw and _pg_body_cnt < 2 and len(body_samples) < 8:
                        body_samples.append(
                            RoleFontSample(
                                page_number=_pno,
                                line_id=str(_ln.get("line_id") or f"L{_li + 1}"),
                                text=_txt,
                                crop_gray=_sg[py0:py1, px0:px1].copy(),
                                width_bp=_x1 - _x0,
                                height_bp=_y1 - _y0,
                            )
                        )
                        _pg_body_cnt += 1
                    elif (
                        ("head" in _sid.lower() or "title" in _sid.lower() or (_y1 - _y0) >= float(template.body_size_pt) * 1.18)
                        and 3 <= len(_txt) <= 28
                        and len(heading_samples) < 6
                    ):
                        heading_samples.append(
                            RoleFontSample(
                                page_number=_pno,
                                line_id=str(_ln.get("line_id") or f"L{_li + 1}"),
                                text=_txt,
                                crop_gray=_sg[py0:py1, px0:px1].copy(),
                                width_bp=_x1 - _x0,
                                height_bp=_y1 - _y0,
                            )
                        )
            theme_dirty = False
            if body_samples:
                _body_cat = (
                    "cjk_heiti"
                    if inferred_fonts.body_script_class == "heiti"
                    else (
                        "cjk_kaiti"
                        if inferred_fonts.body_script_class == "kaiti"
                        else (
                            "cjk_fangsong"
                            if inferred_fonts.body_script_class == "fangsong"
                            else "cjk_songti"
                        )
                    )
                )
                # Multi-source candidate pool: Incumbent + S4 Top-6 + ONNX mapped + catalog (NO blind [:5] truncation!)
                _base_body = (inferred_fonts.body_cjk_family, inferred_fonts.body_cjk_weight)
                _cands: list[tuple[str, str]] = [_base_body]
                for _s4_fam in (s4_rankings or [])[:6]:
                    if _s4_fam and _cat.has_family(_s4_fam):
                        _cands.append((_s4_fam, "regular"))
                for _fe in _cat.by_category(_body_cat):  # type: ignore[arg-type]
                    _cands.append((_fe.family, "regular"))
                    if "medium" in [w.lower() for w in _fe.weights] and len(_cands) < 12:
                        _cands.append((_fe.family, "medium"))
                _bm = match_role_font_with_real_typst(
                    "body",
                    body_samples,
                    _cands[:10],
                    font_size_pt=float(template.body_size_pt),
                    latin_family=inferred_fonts.latin_serif_family,
                    catalog=_cat,
                    ppi=144.0,
                    vlm_config=vlm_config,
                    enable_vlm_tiebreak=True,
                    baseline_candidate=_base_body,
                )
                role_font_matches["body"] = _bm.model_dump()
                if _bm.should_replace_incumbent:
                    inferred_fonts = inferred_fonts.model_copy(
                        update={"body_cjk_family": _bm.cjk_family, "body_cjk_weight": _bm.font_weight}
                    )
                    theme_dirty = True
                    if design_spec is not None:
                        design_spec.global_design.body_font = _bm.cjk_family
            if heading_samples:
                # Keep height-coherent heading cluster (do not mix 31pt cover titles with 11pt subheadings!)
                _h_med = float(np.median([s.height_bp for s in heading_samples]))
                _coh_h = [s for s in heading_samples if 0.72 * _h_med <= s.height_bp <= 1.32 * _h_med]
                if _coh_h:
                    heading_samples = _coh_h
                _base_head = (inferred_fonts.heading_cjk_family, inferred_fonts.heading_cjk_weight)
                _h_cands: list[tuple[str, str]] = [_base_head, (inferred_fonts.heading_cjk_family, "regular")]
                for _fe in _cat.by_category("cjk_heiti")[:4]:
                    _h_cands.append((_fe.family, "bold"))
                    _h_cands.append((_fe.family, "regular"))
                for _fe in _cat.by_category("cjk_songti")[:2]:
                    _h_cands.append((_fe.family, "bold"))
                _h_sz = float(np.median([s.height_bp for s in heading_samples]))
                _h_sz = max(float(template.body_size_pt) * 1.05, min(28.0, _h_sz))
                _hm = match_role_font_with_real_typst(
                    "heading",
                    heading_samples,
                    _h_cands[:8],
                    font_size_pt=_h_sz,
                    latin_family=inferred_fonts.latin_sans_family,
                    catalog=_cat,
                    ppi=144.0,
                    vlm_config=None,
                    enable_vlm_tiebreak=False,
                    baseline_candidate=_base_head,
                )
                role_font_matches["heading"] = _hm.model_dump()
                if _hm.should_replace_incumbent:
                    inferred_fonts = inferred_fonts.model_copy(
                        update={"heading_cjk_family": _hm.cjk_family, "heading_cjk_weight": _hm.font_weight}
                    )
                    theme_dirty = True
                    if design_spec is not None:
                        design_spec.global_design.heading_font = _hm.cjk_family
            # 1-shot Typst preflight verification across all 6 roles (fixes silent fallbacks like
            # `Source Han Sans` -> `Source Han Sans CN` and `TeX Gyre Cursor` -> verified mono face!)
            palette = _merge_inferred_fonts_into_palette(palette, inferred_fonts, _cat)
            _req_fams = {
                "body": inferred_fonts.body_cjk_family,
                "heading": inferred_fonts.heading_cjk_family,
                "secondary": inferred_fonts.secondary_cjk_family,
                "latin_serif": inferred_fonts.latin_serif_family,
                "latin_sans": inferred_fonts.latin_sans_family,
                "mono": inferred_fonts.latin_mono_family,
            }
            _res_fams, _pf_dirs, font_preflight_report = preflight_resolve_typst_fonts(
                _req_fams,
                palette=palette,
                catalog=_cat,
            )
            _pf_updates: dict[str, str] = {}
            if _res_fams.get("body") and _res_fams["body"] != inferred_fonts.body_cjk_family:
                _pf_updates["body_cjk_family"] = _res_fams["body"]
            if _res_fams.get("heading") and _res_fams["heading"] != inferred_fonts.heading_cjk_family:
                _pf_updates["heading_cjk_family"] = _res_fams["heading"]
            if _res_fams.get("secondary") and _res_fams["secondary"] != inferred_fonts.secondary_cjk_family:
                _pf_updates["secondary_cjk_family"] = _res_fams["secondary"]
            if _res_fams.get("latin_serif") and _res_fams["latin_serif"] != inferred_fonts.latin_serif_family:
                _pf_updates["latin_serif_family"] = _res_fams["latin_serif"]
            if _res_fams.get("latin_sans") and _res_fams["latin_sans"] != inferred_fonts.latin_sans_family:
                _pf_updates["latin_sans_family"] = _res_fams["latin_sans"]
            if _res_fams.get("mono") and _res_fams["mono"] != inferred_fonts.latin_mono_family:
                _pf_updates["latin_mono_family"] = _res_fams["mono"]
            if _pf_updates or set(_pf_dirs) != set(palette.font_dirs):
                if _pf_updates:
                    inferred_fonts = inferred_fonts.model_copy(update=_pf_updates)
                palette = _merge_inferred_fonts_into_palette(palette, inferred_fonts, _cat)
                palette = palette.model_copy(update={"font_dirs": _pf_dirs})
                theme_dirty = True
            if program.content.get("pages"):
                style_dict, _style_crops = discover_book_visual_styles(
                    program.content.get("pages", []),
                    scan_grays,
                    body_size_pt=float(template.body_size_pt),
                    body_leading_pt=float(template.body_leading_pt),
                    body_family=inferred_fonts.body_cjk_family,
                    heading_family=inferred_fonts.heading_cjk_family,
                    secondary_family=inferred_fonts.secondary_cjk_family,
                    latin_serif_family=inferred_fonts.latin_serif_family,
                    latin_sans_family=inferred_fonts.latin_sans_family,
                    mono_family=inferred_fonts.latin_mono_family,
                )
                if len(style_dict.styles) >= 2:
                    style_dict = interpret_visual_styles_vlm(
                        style_dict,
                        _style_crops,
                        vlm_config=vlm_config,
                        call_vlm_fn=call_mllm_vision,
                        body_family=inferred_fonts.body_cjk_family,
                        heading_family=inferred_fonts.heading_cjk_family,
                        secondary_family=inferred_fonts.secondary_cjk_family,
                        latin_serif_family=inferred_fonts.latin_serif_family,
                        latin_sans_family=inferred_fonts.latin_sans_family,
                        mono_family=inferred_fonts.latin_mono_family,
                    )
                style_dict = match_style_dictionary_fonts(
                    style_dict,
                    program.content.get("pages", []),
                    scan_grays,
                    catalog=_cat,
                    s4_rankings=s4_rankings,
                    ppi=144.0,
                    vlm_config=vlm_config,
                )
                theme_dirty = True
            if theme_dirty:
                theme_typ = compile_book_theme_typst(
                    spec,
                    palette,
                    template,
                    program,
                    inferred_fonts=inferred_fonts,
                    use_mitex=use_mitex,
                    style_dict=style_dict,
                )
                theme_path.write_text(theme_typ, encoding="utf-8")
            if style_dict is not None:
                style_dictionary_path = evidence_store.save_run_artifact(
                    "style_dictionary.json", style_dict.model_dump()
                )
            # Resolve concrete CJK font file path for `separate_text=True` inside diagram revectorization
            for _fe in _cat.families:
                if (
                    (_fe.family.lower() == palette.songti_family.lower() or _fe.typst_family.lower() == palette.songti_family.lower())
                    and _fe.sample_path
                    and Path(_fe.sample_path).is_file()
                ):
                    _active_cjk_font_path = _fe.sample_path
                    break
            role_font_matches["_preflight"] = font_preflight_report
            evidence_store.save_run_artifact("role_font_matches.json", role_font_matches)
        except Exception as exc:  # noqa: BLE001
            _append_trace(trace_file, {"stage": "v17_6_role_font_match_skipped", "error": type(exc).__name__})
    _mark_timing("stage2_book_design")

    m_lb_final = re.search(r"#let BODY_LINEBOX_RATIO = ([\d.]+)", theme_typ)
    active_linebox_ratio = float(m_lb_final.group(1)) if m_lb_final else 0.80
    base_body_lead_pt = max(2.0, float(template.body_leading_pt) - float(template.body_size_pt) * active_linebox_ratio)
    base_linebox_pt = max(5.0, float(template.body_size_pt) * active_linebox_ratio)

    # V18.0: Keep auto-discovered `toc_row_gap_pt` synchronized with the post-Stage-2B active font's
    # true Typst linebox ratio (do NOT override explicit caller-supplied `book_design_spec`!).
    if not spec_cache_hit and design_spec is not None and book_design_spec is None and abs(active_linebox_ratio - 0.80) > 0.02:
        for _tmpl in design_spec.templates.values():
            if _tmpl.semantic_role == "toc" and _tmpl.toc_row_gap_pt is not None:
                _toc_sz = float(_tmpl.toc_font_size_pt or template.body_size_pt)
                _delta_lb = (0.80 - active_linebox_ratio) * _toc_sz
                _tmpl.toc_row_gap_pt = round(max(1.0, min(18.0, float(_tmpl.toc_row_gap_pt) + _delta_lb)), 2)

    # Prepare per-page state using ONE locked book-wide `spec.page_geometry` (mirrored for ODD vs EVEN — zero per-page margin jitter!)
    def _apply_book_master_margins(
        st_dict: dict[str, Any],
        pg_spec: PageGeometrySpec,
        *,
        global_override: Any | None = None,
    ) -> None:
        is_o = bool(st_dict["is_odd"])
        base_ml = pg_spec.margin_inner_pt if is_o else pg_spec.margin_outer_pt
        base_mr = pg_spec.margin_outer_pt if is_o else pg_spec.margin_inner_pt
        base_mt = pg_spec.margin_top_pt
        base_mb = pg_spec.margin_bottom_pt
        g_des = global_override if global_override is not None else (design_spec.global_design if design_spec else None)
        vlm_ptype = st_dict["plan"].page_type if st_dict.get("plan") is not None else None
        if st_dict.get("template") is not None and g_des is not None:
            eff_g = resolve_effective_page_geometry(
                st_dict["template"],
                g_des,
                is_odd=is_o,
                fallback_m_l=base_ml,
                fallback_m_r=base_mr,
                fallback_m_top=base_mt,
                fallback_m_bot=base_mb,
                base_body_leading_pt=base_body_lead_pt,
                semantic_page_type=vlm_ptype,
            )
            st_dict["m_l"] = eff_g["m_l"]
            st_dict["m_r"] = eff_g["m_r"]
            st_dict["m_top"] = eff_g["m_top"]
            st_dict["m_bot"] = eff_g["m_bot"]
        else:
            st_dict["m_l"] = base_ml
            st_dict["m_r"] = base_mr
            st_dict["m_top"] = base_mt
            st_dict["m_bot"] = base_mb
        st_dict["hdr_asc"] = pg_spec.header_ascent_pt
        st_dict["ftr_desc"] = pg_spec.footer_descent_pt
        # Synchronize all dependent local TextRegion offsets against the new active frame (zero stale offsets!)
        if st_dict.get("text_regions"):
            st_dict["text_regions"] = reproject_text_regions_to_frame(
                st_dict["text_regions"],
                page_width_pt=float(st_dict.get("pw", pw_def)),
                frame_left_pt=float(st_dict["m_l"]),
                frame_right_pt=float(st_dict.get("pw", pw_def)) - float(st_dict["m_r"]),
                body_size_pt=float(template.body_size_pt),
                body_pitch_pt=float(template.body_leading_pt),
            )

    template_assignments: dict[str, Any] = {
        "page_to_cluster": {},
        "page_to_template": {},
        "template_match_confidence": {},
        "unknown_pages": [],
        "resolutions": {},
        "frame_estimates": {},
    }
    tables_subinspected = 0
    page_states: list[dict[str, Any]] = []
    for prog_page in program.content.get("pages", []):
        pnum = int(prog_page["page_number"])
        scan_g = scan_grays.get(pnum)
        if scan_g is None:
            raise ValueError(f"Missing scan for source page {pnum}")
        pw = float(prog_page.get("width_bp", pw_def))
        ph = float(prog_page.get("height_bp", ph_def))
        is_odd = printed_parities.get(pnum, (pnum % 2) == 1)
        pg_locked = _clamp_page_geometry(spec.page_geometry, pw, ph)
        m_l = pg_locked.margin_inner_pt if is_odd else pg_locked.margin_outer_pt
        m_r = pg_locked.margin_outer_pt if is_odd else pg_locked.margin_inner_pt
        m_top = pg_locked.margin_top_pt
        m_bot = pg_locked.margin_bottom_pt
        hdr_asc = pg_locked.header_ascent_pt
        ftr_desc = pg_locked.footer_descent_pt

        # V17 Per-Page Template Matching & Causal Geometry Resolution
        page_tmpl: PageTemplate | None = None
        tmpl_match = None
        init_solver_params = TypographyParams()
        page_feat = None
        # Matching and semantic reconciliation can register new templates. On a
        # cache hit an exceptional page must never teach the next target page.
        page_design = design_spec.model_copy(deep=True) if spec_cache_hit and design_spec else design_spec
        if discovery is not None and page_design is not None:
            page_feat = extract_page_layout_features(scan_g, page_number=pnum, width_bp=pw, height_bp=ph)
            page_tmpl, tmpl_match = match_or_register_page_template(page_feat, discovery, page_design)
            eff_g = resolve_effective_page_geometry(
                page_tmpl,
                design_spec.global_design,
                is_odd=is_odd,
                fallback_m_l=m_l,
                fallback_m_r=m_r,
                fallback_m_top=m_top,
                fallback_m_bot=m_bot,
                base_body_leading_pt=base_body_lead_pt,
            )
            m_l, m_r, m_top, m_bot = eff_g["m_l"], eff_g["m_r"], eff_g["m_top"], eff_g["m_bot"]
            init_solver_params = TypographyParams(
                leading_scale=eff_g["leading_scale"],
                tracking_em=eff_g["tracking_em"],
                block_gap_scale=eff_g["block_gap_scale"],
                margin_width_delta_pt=0.0,
            )
            template_assignments["page_to_cluster"][str(pnum)] = tmpl_match.matched_cluster_id
            template_assignments["page_to_template"][str(pnum)] = page_tmpl.template_id
            template_assignments["template_match_confidence"][str(pnum)] = tmpl_match.confidence
            if tmpl_match.is_unknown:
                template_assignments["unknown_pages"].append(pnum)

        body_h = max(120.0, ph - m_top - m_bot)

        # Stage 1.5: Dedicated 300-DPI Complex Table Sub-Inspector (triggers on empty or >=8-column tables!)
        prebuilt_tables: dict[int, tuple[str, list[str]]] = {}
        nt_blocks = prog_page.get("nontext_blocks", []) or []
        n_tbls_on_page = sum(1 for nt in nt_blocks if nt.get("kind") == "table")
        if enable_table_subinspector and n_tbls_on_page > 0:
            for nt_idx, nt in enumerate(nt_blocks):
                if nt.get("kind") != "table":
                    continue
                t_rows = nt.get("table_rows") or []
                max_cols = max((sum(int(c.get("colspan", 1) or 1) for c in r) for r in t_rows), default=0)
                if not t_rows or max_cols >= 8:
                    bx0, by0, bx1, by1 = (float(v) for v in nt["bbox_bp"])
                    tbl_spec = extract_complex_table_from_scan(
                        scan_g,
                        (bx0, by0, bx1, by1),
                        pw,
                        ph,
                        vlm_config,
                        caption_hint=str(nt.get("caption", "") or ""),
                        note_hint=str(nt.get("note", "") or ""),
                    )
                    if tbl_spec is not None and tbl_spec.rows:
                        snippet, plain_txts = emit_complex_table_typst(
                            tbl_spec,
                            n_tables_on_page=n_tbls_on_page,
                            box_height_bp=max(0.0, by1 - by0),
                            box_width_bp=max(0.0, bx1 - bx0),
                            use_mitex=use_mitex,
                        )
                        prebuilt_tables[nt_idx] = (snippet, plain_txts)
                        tables_subinspected += 1
                        _append_trace(
                            trace_file,
                            {
                                "stage": "complex_table_subinspected",
                                "page": pnum,
                                "table_index": nt_idx,
                                "n_cols": tbl_spec.n_cols,
                                "n_rows": len(tbl_spec.rows),
                                "n_header_rows": tbl_spec.n_header_rows,
                                "style": tbl_spec.table_style,
                                "caption": tbl_spec.caption[:60],
                            },
                        )

        page_layout_boxes = layout_boxes_by_page.get(pnum) or []
        formula_refs = recognize_page_display_formulas_onnx(scan_g, page_layout_boxes, pw, ph)
        if page_layout_boxes or formula_refs:
            _append_trace(
                trace_file,
                {
                    "stage": "page_layout_and_formulas",
                    "page": pnum,
                    "layout_boxes": len(page_layout_boxes),
                    "onnx_display_formulas": len(formula_refs),
                },
            )
        clean_hdr = header_assets.per_page_clean_header.get(pnum)
        parity_consensus = header_assets.odd_consensus_title if is_odd else header_assets.even_consensus_title
        top_header_hint = analyze_page_top_header_hint(
            prog_page,
            body_size_pt=float(template.body_size_pt),
            body_pitch_pt=float(template.body_leading_pt),
            layout_boxes=page_layout_boxes or None,
            has_header_rule=bool(rule_geom.get("page_has_header_rule", {}).get(pnum, False)),
            clean_header_title=clean_hdr,
            parity_consensus_title=parity_consensus,
            pixel_has_header=rule_geom.get("page_has_header", {}).get(pnum),
        )
        # Never lock or suppress a top paragraph heading as a running header before manifest/forced rewrite!
        if top_header_hint.get("assessment") == "likely_top_heading":
            clean_hdr = None
        text_regions = extract_text_regions(
            prog_page,
            body_x0=m_l,
            body_width=max(100.0, pw - m_l - m_r),
            body_size_pt=float(template.body_size_pt),
            body_pitch_pt=float(template.body_leading_pt),
            layout_boxes=page_layout_boxes or None,
        )
        # V17.5 Robust Joint Body Frame Estimation (Common-Frame-First + Region Reprojection!)
        frame_est = None
        if page_tmpl is None or page_tmpl.layout_mode != "blank":
            g_ml_p = pg_locked.margin_inner_pt if is_odd else pg_locked.margin_outer_pt
            g_mr_p = pg_locked.margin_outer_pt if is_odd else pg_locked.margin_inner_pt
            tmpl_locked_frame = bool(
                page_tmpl is not None
                and (
                    (page_tmpl.frame.margin_inner_pt and page_tmpl.frame.margin_inner_pt.locked)
                    or (page_tmpl.frame.margin_outer_pt and page_tmpl.frame.margin_outer_pt.locked)
                    or abs(float(page_tmpl.body_width_delta_pt or 0.0)) > 1e-3
                )
            )
            frame_est = estimate_page_body_frame(
                page_width_pt=pw,
                global_m_l=g_ml_p,
                global_m_r=g_mr_p,
                template_m_l=m_l,
                template_m_r=m_r,
                template_role=page_tmpl.semantic_role if page_tmpl else "body",
                template_locked=tmpl_locked_frame,
                regions=text_regions,
                source_lines=prog_page.get("lines") or [],
                body_size_pt=float(template.body_size_pt),
            )
            if page_tmpl is None or page_tmpl.semantic_role not in {"toc", "title_or_frontmatter", "blank"}:
                m_l = frame_est.margin_left_pt
                m_r = frame_est.margin_right_pt
                text_regions = reproject_text_regions_to_frame(
                    text_regions,
                    page_width_pt=pw,
                    frame_left_pt=m_l,
                    frame_right_pt=pw - m_r,
                    body_size_pt=float(template.body_size_pt),
                    body_pitch_pt=float(template.body_leading_pt),
                )
            template_assignments["frame_estimates"][str(pnum)] = frame_est.model_dump()
        line_fonts = classify_page_lines_onnx(prog_page, scan_g)
        ref_to_source: dict[int, int] = {}
        manifest_txt, ref_cjk, ref_lines = _build_page_reference_manifest(
            prog_page,
            palette,
            asset_dir,
            body_h,
            prebuilt_tables=prebuilt_tables or None,
            expected_body_x0=m_l,
            line_fonts=line_fonts or None,
            body_script=inferred_fonts.body_script_class,
            layout_boxes=page_layout_boxes or None,
            formula_refs=formula_refs or None,
            clean_header_title=clean_hdr,
            text_regions=text_regions or None,
            top_header_hint=top_header_hint,
            ref_to_source=ref_to_source,
        )
        par_indent_truth, has_quote_blocks = parse_manifest_paragraph_truth(manifest_txt)
        ref_formulas = [
            str(ln.get("text", "")).strip()
            for ln in (prog_page.get("lines", []) or [])
            if _has_formula_evidence(ln)
        ]
        if len(formula_refs) > len(ref_formulas):
            ref_formulas = [item.latex for item in formula_refs]
        fragments = collect_fragments(prog_page, page_layout_boxes or [])
        manifest_txt += source_fragment_prompt(fragments)
        manifest_txt += margin_strip_prompt(measure_strips(prog_page, m_l, m_r))
        figures = figure_catalog(prog_page, asset_dir)
        if figures:
            manifest_txt += "\n" + compound_side_prompt() + "\n" + spatial_hints(prog_page, figures)
        expected_figs = collect_expected_figures(prog_page, asset_dir)
        expected_tables = len(re.findall(r"\[TABLE #\d+\]", manifest_txt))

        p_work = out / f"_work_p{pnum:04d}"
        p_work.mkdir(exist_ok=True)
        if (p_work / "assets").exists():
            shutil.rmtree(p_work / "assets")
        if any(asset_dir.iterdir()):
            shutil.copytree(asset_dir, p_work / "assets")

        # Clean high-res scan (NO noisy coordinate ruler!)
        sh_i, sw_i = scan_g.shape[:2]
        sc_img = min(1.0, 1480.0 / max(sh_i, 1))
        scan_clean_bgr = cv2.cvtColor(
            cv2.resize(scan_g, (max(200, round(sw_i * sc_img)), max(280, round(sh_i * sc_img))), interpolation=cv2.INTER_AREA),
            cv2.COLOR_GRAY2BGR,
        )
        pe = PageEvidence(
            page_number=pnum,
            width_bp=pw,
            height_bp=ph,
            dpi=float(ppi),
            ink_ratio=float(page_feat.ink_ratio) if page_feat is not None else 0.0,
            is_blank_candidate=bool(page_feat.is_blank) if page_feat is not None else False,
            ocr_line_count=len([ln for ln in (prog_page.get("lines") or []) if not ln.get("is_watermark_artifact")]),
            layout_box_count=len(page_layout_boxes),
            formula_count=len(ref_formulas),
            table_count=expected_tables,
            figure_count=len(figures),
            char_boxes_measured=True,
            measurements={
                "margin_left": EvidenceValue(
                    value=m_l, unit="pt", source="template_geometry", provenance_kind="statistical",
                    confidence=0.84, page_id=pnum, applicable_scope="page",
                ),
                "margin_right": EvidenceValue(
                    value=m_r, unit="pt", source="template_geometry", provenance_kind="statistical",
                    confidence=0.84, page_id=pnum, applicable_scope="page",
                ),
                "body_width": EvidenceValue(
                    value=round(max(80.0, pw - m_l - m_r), 2), unit="pt", source="template_geometry",
                    provenance_kind="statistical", confidence=0.78, page_id=pnum, applicable_scope="page",
                    locked=False,
                ),
            },
        )
        evidence_store.save_page_evidence(pe, module_version="17.0")

        page_states.append(
            {
                "pnum": pnum,
                "scan_g": scan_g,
                "source_layout": measure_layout(scan_g),
                "source_page": prog_page,
                "scan_clean_bgr": scan_clean_bgr,
                "pw": pw,
                "ph": ph,
                "m_l": m_l,
                "m_r": m_r,
                "m_top": m_top,
                "m_bot": m_bot,
                "hdr_asc": hdr_asc,
                "ftr_desc": ftr_desc,
                "is_odd": is_odd,
                "template": page_tmpl,
                "template_id": page_tmpl.template_id if page_tmpl is not None else None,
                "template_match": tmpl_match,
                "page_feat": page_feat,
                "page_design": page_design,
                "frame_estimate": frame_est,
                "global_m_l": pg_locked.margin_inner_pt if is_odd else pg_locked.margin_outer_pt,
                "global_m_r": pg_locked.margin_outer_pt if is_odd else pg_locked.margin_inner_pt,
                "page_ir": None,
                "trial_page_ir": None,
                "solver_params": init_solver_params,
                "solver_evaluations": 0,
                "solver_improved": False,
                "feedback_actions_count": 0,
                "clean_header_title": clean_hdr,
                "top_header_hint": top_header_hint,
                "text_regions": text_regions,
                "manifest_txt": manifest_txt,
                "par_indent_truth": par_indent_truth,
                "has_quote_blocks": has_quote_blocks,
                "ref_cjk": ref_cjk,
                "ref_lines": ref_lines,
                "ref_to_source": ref_to_source,
                "fragments": fragments,
                "ref_formulas": ref_formulas,
                "expected_figs": expected_figs,
                "figures": figures,
                "plan": None,
                "last_plan_failure": None,
                "compose_prompt_kwargs": None,
                "expected_tables": expected_tables,
                "p_work": p_work,
                "best_body": None,
                "best_setup": None,
                "best_tel": None,
                "cur_body": None,
                "cur_tel": None,
                "cur_panel": None,
                "render_revision": 0,
                "render_sha256": "",
                "last_qa_render_sha256": "",
                "had_visual_approval": False,
                "done": False,
            }
        )

    if design_spec is not None:
        evidence_store.save_json_artifact("verified_book_design", design_spec.model_dump(), module_version="17.1")
        book_design_path = evidence_store.save_run_artifact("book_design.json", design_spec.model_dump())
    template_assignments_path = evidence_store.save_run_artifact(
        "template_assignments.json", template_assignments
    )

    def _plan_to_grounded_ir(st: dict[str, Any], plan: PagePlan) -> PageIR:
        """Lift `PagePlan` into a template-reconciled, frame-consistent, scan-grounded `PageIR`."""
        # V17.5: Reconcile visual cluster template against real VLM semantic `plan.page_type`!
        if design_spec is not None and st.get("template") is not None and st.get("template_match") is not None:
            resolved_t, res_rec = reconcile_page_template_with_vlm_semantics(
                page_number=st["pnum"],
                current_template=st["template"],
                match=st["template_match"],
                design_spec=st["page_design"],
                vlm_page_type=plan.page_type,
                page_feat=st.get("page_feat"),
            )
            changed_tmpl = resolved_t.template_id != st.get("template_id")
            st["template"] = resolved_t
            st["template_id"] = resolved_t.template_id
            template_assignments["page_to_template"][str(st["pnum"])] = resolved_t.template_id
            if changed_tmpl or res_rec.semantic_conflict:
                eff_g = resolve_effective_page_geometry(
                    resolved_t,
                    design_spec.global_design,
                    is_odd=st["is_odd"],
                    fallback_m_l=st.get("global_m_l", st["m_l"]),
                    fallback_m_r=st.get("global_m_r", st["m_r"]),
                    fallback_m_top=st["m_top"],
                    fallback_m_bot=st["m_bot"],
                    base_body_leading_pt=base_body_lead_pt,
                    semantic_page_type=plan.page_type,
                )
                new_ml, new_mr = eff_g["m_l"], eff_g["m_r"]
                geom_src = "template_reconciled_global"
                # Re-run Robust Body Frame Estimation when reconciled to a body-like flow template
                if resolved_t.semantic_role in {"body", "illustrated_body", "code_or_listing", "chapter_opener"}:
                    tmpl_locked_f = bool(
                        (resolved_t.frame.margin_inner_pt and resolved_t.frame.margin_inner_pt.locked)
                        or (resolved_t.frame.margin_outer_pt and resolved_t.frame.margin_outer_pt.locked)
                        or abs(float(resolved_t.body_width_delta_pt or 0.0)) > 1e-3
                    )
                    fest = estimate_page_body_frame(
                        page_width_pt=st["pw"],
                        global_m_l=st.get("global_m_l", new_ml),
                        global_m_r=st.get("global_m_r", new_mr),
                        template_m_l=new_ml,
                        template_m_r=new_mr,
                        template_role=resolved_t.semantic_role,
                        template_locked=tmpl_locked_f,
                        regions=st.get("text_regions"),
                        source_lines=(st.get("source_page") or {}).get("lines") or [],
                        body_size_pt=float(template.body_size_pt),
                    )
                    new_ml, new_mr = fest.margin_left_pt, fest.margin_right_pt
                    geom_src = fest.source
                    st["frame_estimate"] = fest
                    template_assignments["frame_estimates"][str(st["pnum"])] = fest.model_dump()
                st["m_l"], st["m_r"], st["m_top"], st["m_bot"] = (
                    new_ml,
                    new_mr,
                    eff_g["m_top"],
                    eff_g["m_bot"],
                )
                # Synchronize all local TextRegion relative offsets against the reconciled shared frame!
                if st.get("text_regions"):
                    st["text_regions"] = reproject_text_regions_to_frame(
                        st["text_regions"],
                        page_width_pt=st["pw"],
                        frame_left_pt=st["m_l"],
                        frame_right_pt=st["pw"] - st["m_r"],
                        body_size_pt=float(template.body_size_pt),
                        body_pitch_pt=float(template.body_leading_pt),
                    )
                st["solver_params"] = TypographyParams(
                    leading_scale=eff_g["leading_scale"],
                    tracking_em=eff_g["tracking_em"],
                    block_gap_scale=eff_g["block_gap_scale"],
                    margin_width_delta_pt=0.0,
                )
                res_rec = res_rec.model_copy(
                    update={
                        "geometry_source": geom_src,
                        "effective_frame_pt": {
                            "m_l": st["m_l"],
                            "m_r": st["m_r"],
                            "m_top": st["m_top"],
                            "m_bot": st["m_bot"],
                        },
                    }
                )
            else:
                res_rec = res_rec.model_copy(
                    update={
                        "effective_frame_pt": {
                            "m_l": st["m_l"],
                            "m_r": st["m_r"],
                            "m_top": st["m_top"],
                            "m_bot": st["m_bot"],
                        },
                    }
                )
            st["template_resolution"] = res_rec
            template_assignments["resolutions"][str(st["pnum"])] = res_rec.model_dump()

        pir = page_plan_to_ir(
            plan,
            page_number=st["pnum"],
            template_id=st.get("template_id"),
            template=st.get("template"),
            source_page=st.get("source_page"),
            margin_left_pt=st["m_l"],
            margin_right_pt=st["m_r"],
            margin_top_pt=st["m_top"],
            margin_bottom_pt=st["m_bot"],
            body_size_pt=float(template.body_size_pt),
            linebox_ratio=active_linebox_ratio,
            style_dict=style_dict,
        )
        if st.get("source_page"):
            from ..design.code_size import calibrate_code_size
            from ..ir.nodes import CodeBlockNode

            for node in pir.iter_nodes():
                if isinstance(node, CodeBlockNode):
                    style = style_dict.resolve_effective(node.style_ref) if style_dict and node.style_ref else None
                    mono = (style.mono_family if style else "") or inferred_fonts.latin_mono_family
                    family = catalog.typst_name(mono) if catalog.has_family(mono) else mono
                    calibrate_code_size(node, st["source_page"], family, tuple(palette.font_dirs))
        return pir

    def _page_call(st: dict[str, Any], prompt: str, images: list[np.ndarray], rnd: int, budget: int | None = None) -> str | None:
        """Discard token-limited replies before a valid-looking prefix can become a candidate."""
        status: dict[str, Any] = {}
        retry = st.pop("truncated", False)
        if retry:
            prompt += "\n" + truncated_plan_prompt()
        if budget is None:
            budget = st.get("plan_token_limit", 4096)
        limit = min(budget, vlm_config.max_tokens)
        raw = call_mllm_vision(prompt, images, vlm_config, max_tokens=limit,
                               temperature=0.2 if retry else 0.0, diagnostics=status)
        outcome = status.get("outcome")
        if outcome == "truncated":
            st["truncated"] = True
            st["plan_token_limit"] = min(2 * limit, vlm_config.max_tokens)
            _append_trace(trace_file, {"stage": "vlm_truncated", "page": st["pnum"],
                                       "round": rnd, "limit": limit})
            return None
        if outcome and outcome not in {"received", "empty_response"}:
            _append_trace(trace_file, {"stage": "vlm_unavailable", "page": st["pnum"],
                                       "round": rnd, "outcome": outcome})
            raise RuntimeError(f"VLM unavailable for page {st['pnum']} in round {rnd} ({outcome})")
        return raw

    def _compile_page_candidate(
        st: dict[str, Any],
        cand_raw: PagePlan | PageIR,
        cur_theme_typ: str,
        rnd: int,
        allow_micro_fit: bool = False,
        solver_bounds_override: SolverParameterBounds | None = None,
    ) -> tuple[str | None, str | None, TypstCompileResult | None, int]:
        if isinstance(cand_raw, PageIR):
            page_ir = cand_raw
            plan = st.get("plan")
        else:
            plan = cand_raw
            page_ir = _plan_to_grounded_ir(st, plan)
        st["trial_plan"] = plan
        st["trial_page_ir"] = page_ir
        cur_params: TypographyParams = st.get("solver_params") or TypographyParams()

        eff_ml_c = max(18.0, st["m_l"] - 0.5 * cur_params.margin_width_delta_pt + cur_params.margin_left_delta_pt)
        eff_mr_c = max(18.0, st["m_r"] - 0.5 * cur_params.margin_width_delta_pt + cur_params.margin_right_delta_pt)
        active_regs = (
            reproject_text_regions_to_frame(
                st.get("text_regions"),
                page_width_pt=st["pw"],
                frame_left_pt=eff_ml_c,
                frame_right_pt=st["pw"] - eff_mr_c,
                body_size_pt=float(template.body_size_pt),
                body_pitch_pt=float(template.body_leading_pt),
            )
            if st.get("text_regions")
            else st.get("text_regions")
        )
        st["trial_regions"] = active_regs
        raw_compiled = compile_page_ir(
            page_ir,
            figures=st["figures"],
            regions=active_regs,
            use_mitex=use_mitex,
            template=st.get("template"),
            solver_params=cur_params,
            default_body_style_id=style_dict.body_style_id if style_dict is not None else "S01",
        )
        eff_page_type = page_ir.semantic_role if page_ir.semantic_role != "body" else (plan.page_type if plan else None)

        cand_body, violations, s_err = enforce_page_hierarchy_constraints(
            fix_spacing_call(raw_compiled),
            period_char=period_char,
            slanted_ineq=(spec.ineq_style == "slanted"),
            allow_blockquote=bool(st.get("has_quote_blocks", True)),
            par_indent_truth=st.get("par_indent_truth"),
            page_type=eff_page_type,
        )
        if s_err or not cand_body:
            _append_trace(trace_file, {"stage": "page_rejected", "page": st["pnum"], "round": rnd, "error": s_err})
            return None, None, None, violations

        for c_try in range(3):
            # Deterministic zero-token loop for Typst `unknown variable: px/ax/xOy` math adjacency errors
            for _det_try in range(6):
                hdr_c, ftr_c, clean_body = _split_page_slots(cand_body)
                # Enforce cross-page running-header consensus on matching/polluted headers (eliminates logo-prefix typos!)
                c_hdr_target = st.get("clean_header_title")
                if hdr_c and c_hdr_target:
                    m_ph = re.match(r"^(#page-header\(\[)([^\]]+)(\].*)$", hdr_c.strip())
                    if m_ph:
                        emitted_hdr = m_ph.group(2).strip()
                        ed_lim = max(3, int(0.30 * max(len(emitted_hdr), len(c_hdr_target))))
                        if emitted_hdr != c_hdr_target and (
                            c_hdr_target in emitted_hdr or _edit_distance(emitted_hdr, c_hdr_target) <= ed_lim
                        ):
                            hdr_c = f"{m_ph.group(1)}{c_hdr_target}{m_ph.group(3)}"
                setup = _page_setup_block(
                    st["pw"],
                    st["ph"],
                    st["m_l"],
                    st["m_r"],
                    st["m_top"],
                    st["m_bot"],
                    is_odd=st["is_odd"],
                    header_content=hdr_c,
                    footer_content=ftr_c,
                    header_ascent=st["hdr_asc"],
                    footer_descent=st["ftr_desc"],
                    micro_scale=cur_params.leading_scale,
                    tracking_em=cur_params.tracking_em,
                    block_gap_scale=cur_params.block_gap_scale,
                    margin_width_delta_pt=cur_params.margin_width_delta_pt,
                    margin_left_delta_pt=cur_params.margin_left_delta_pt,
                    margin_right_delta_pt=cur_params.margin_right_delta_pt,
                    first_line_indent_em=cur_params.first_line_indent_em,
                    font_family_override=cur_params.font_family_override,
                    font_weight_override=cur_params.font_weight_override,
                )
                full_doc = cur_theme_typ + "\n" + setup + "\n" + clean_body + "\n"
                try:
                    res = compile_book_typst(full_doc, palette, st["p_work"], ppi=ppi)
                    if (
                        res.page_count == 1
                        and plan is not None
                        and plan.page_type in STANDALONE_PAGE_TYPES
                        and page_ir.layout_mode != "anchored"
                    ):
                        sp_body, sp_setup, sp_res, sp_outcome = try_standalone_spacing_variant(
                            plan=plan,
                            clean_body=clean_body,
                            hdr_c=hdr_c,
                            ftr_c=ftr_c,
                            base_setup=setup,
                            base_res=res,
                            cur_theme_typ=cur_theme_typ,
                            palette=palette,
                            p_work=st["p_work"],
                            ppi=ppi,
                            pw=st["pw"],
                            ph=st["ph"],
                            m_l=st["m_l"],
                            m_r=st["m_r"],
                            m_top=st["m_top"],
                            m_bot=st["m_bot"],
                            hdr_asc=st["hdr_asc"],
                            ftr_desc=st["ftr_desc"],
                            is_odd=st["is_odd"],
                            source_layout=st["source_layout"],
                            source_page=st["source_page"],
                            text_regions=st.get("text_regions") or {},
                            expected_figs=st["expected_figs"],
                            expected_tables=st["expected_tables"],
                            ref_formulas=st["ref_formulas"],
                            body_pitch_pt=float(template.body_leading_pt),
                            make_page_setup=_page_setup_block,
                            verify_structural=lambda pdf_p, body_txt, actual_pages, img_xobjs, v=violations: _verify_page_structural(
                                pdf_p,
                                st["pnum"],
                                st["ref_cjk"],
                                st["ref_lines"],
                                st["ref_formulas"],
                                st["expected_figs"],
                                body_txt,
                                actual_pages,
                                img_xobjs,
                                v,
                                require_blockquote=bool(st.get("has_quote_blocks", False)),
                                fragments=st["fragments"], expected_tables=st["expected_tables"],
                                template_id=st.get("template_id"),
                            ),
                            content_regressed=_content_regressed,
                            compare_char_positions=_compare_char_positions,
                        )
                        _append_trace(
                            trace_file,
                            {
                                "stage": "standalone_spacing_trial",
                                "page": st["pnum"],
                                "round": rnd,
                                **sp_outcome.model_dump(),
                            },
                        )
                        if sp_body is not None and sp_setup is not None and sp_res is not None:
                            cand_body = sp_body
                            setup = sp_setup
                            res = sp_res

                    # V17 Stage 4: Real Typst-in-the-loop constraint solver (replaces crude hardcoded fit_schedule!)
                    run_solver = bool(
                        page_ir.layout_mode != "blank"
                        and (
                            res.page_count > 1
                            or solver_bounds_override is not None
                            or page_ir.layout_mode == "grid"
                            or allow_micro_fit
                        )
                    )
                    if run_solver:
                        s_bounds = solver_bounds_override or SolverParameterBounds.from_evidence(
                            leading_evidence=design_spec.global_design.base_leading_pt if design_spec else None,
                        )
                        if res.page_count > 1 or page_ir.layout_mode == "grid":
                            s_bounds = s_bounds.model_copy(
                                update={
                                    "leading_scale": (min(0.86, s_bounds.leading_scale[0]), max(1.10, s_bounds.leading_scale[1])),
                                    "block_gap_scale": (0.72, 1.25),
                                }
                            )

                        def _enforce_for_solver(raw_b: str) -> str:
                            eb, _v, _e = enforce_page_hierarchy_constraints(
                                fix_spacing_call(raw_b),
                                period_char=period_char,
                                slanted_ineq=(spec.ineq_style == "slanted"),
                                allow_blockquote=bool(st.get("has_quote_blocks", True)),
                                par_indent_truth=st.get("par_indent_truth"),
                                page_type=eff_page_type,
                            )
                            return eb or raw_b

                        solver_base = _verify_page_structural(
                            Path(res.pdf_path), st["pnum"], st["ref_cjk"], st["ref_lines"], st["ref_formulas"],
                            st["expected_figs"], cand_body, res.page_count, res.total_image_xobjects, violations,
                            fragments=st["fragments"], expected_tables=st["expected_tables"],
                        )

                        def _solver_recall(path: Path, body: str, base=solver_base) -> tuple[float, float, bool]:
                            check = _verify_page_structural(
                                path, st["pnum"], st["ref_cjk"], st["ref_lines"], st["ref_formulas"],
                                st["expected_figs"], body, len(PdfReader(str(path)).pages), 0, 0,
                                fragments=st["fragments"], expected_tables=st["expected_tables"],
                            )
                            return check.cjk_recall, check.figure_recall, not _content_regressed(check, base)

                        solve_out = solve_page_ir_with_real_typst(
                            page_ir,
                            theme_typ=cur_theme_typ,
                            palette=palette,
                            work_dir=st["p_work"],
                            pw=st["pw"],
                            ph=st["ph"],
                            m_l=st["m_l"],
                            m_r=st["m_r"],
                            m_top=st["m_top"],
                            m_bot=st["m_bot"],
                            hdr_asc=st["hdr_asc"],
                            ftr_desc=st["ftr_desc"],
                            is_odd=st["is_odd"],
                            header_content=hdr_c,
                            footer_content=ftr_c,
                            figures=st["figures"],
                            regions=st.get("text_regions"),
                            template=st.get("template"),
                            source_page=st["source_page"],
                            source_layout=st["source_layout"],
                            scan_gray=st["scan_g"],
                            bounds=s_bounds,
                            initial_params=cur_params,
                            base_leading_pt=base_body_lead_pt,
                            body_linebox_pt=base_linebox_pt,
                            use_mitex=use_mitex,
                            ppi=ppi,
                            max_evals=7 if (res.page_count > 1 or solver_bounds_override is not None) else 4,
                            recall_eval_fn=_solver_recall,
                            enforce_body_fn=_enforce_for_solver,
                            split_slots_fn=_split_page_slots,
                        )
                        st["solver_evaluations"] = int(st.get("solver_evaluations", 0)) + solve_out.evaluations
                        for tr in solve_out.trace_records:
                            evidence_store.append_trace_line("solver_trace.jsonl", tr)
                        _append_trace(
                            trace_file,
                            {
                                "stage": "v17_typst_solver",
                                "page": st["pnum"],
                                "round": rnd,
                                "improved": solve_out.improved,
                                "evaluations": solve_out.evaluations,
                                "initial_params": solve_out.initial_params.model_dump(),
                                "winning_params": solve_out.winning_params.model_dump(),
                                "grid_feasible": solve_out.grid_solution.feasible if solve_out.grid_solution else None,
                                "budget_feasible": solve_out.vertical_budget.feasible if solve_out.vertical_budget else None,
                            },
                        )
                        if (solve_out.winning_compile_res is not None
                                and solve_out.solve_result is not None
                                and solve_out.solve_result.best.content_preserved
                                and (solve_out.improved or solve_out.winning_compile_res.page_count < res.page_count)):

                            cand_body = solve_out.winning_body
                            setup = solve_out.winning_setup
                            res = solve_out.winning_compile_res
                            st["solver_params"] = solve_out.winning_params
                            st["solver_improved"] = True
                        else:
                            # Restore original base compile in work dir if solver kept baseline
                            res = compile_book_typst(full_doc, palette, st["p_work"], ppi=ppi)
                    return cand_body, setup, res, violations
                except Exception as exc:  # noqa: BLE001
                    err_msg = typst_error(exc)
                    det_fixed = _auto_fix_unknown_math_var(cand_body, err_msg)
                    if det_fixed is not None and det_fixed != cand_body:
                        _append_trace(
                            trace_file,
                            {"stage": "auto_fixed_math_var", "page": st["pnum"], "error": err_msg[:120]},
                        )
                        cand_body = det_fixed
                        continue
                    _append_trace(
                        trace_file,
                        {"stage": "compile_error", "page": st["pnum"], "round": rnd, "try": c_try + 1, "error": err_msg},
                    )
                    if c_try == 2:
                        return None, None, None, violations
                    hdr_offset = len((cur_theme_typ + "\n" + setup + "\n").splitlines())
                    detailed_err = _format_typst_compile_error(err_msg, clean_body, hdr_offset)
                    if plan is None:
                        return None, None, None, violations
                    fix_p = repair_plan_prompt(plan.numbered(), detailed_err, use_mitex=use_mitex)
                    reply = _page_call(st, fix_p, [], rnd)
                    try:
                        revised = plan.patch(unwrap_plan_response(reply))
                        revised = expand_references(revised, st["fragments"]).separate_figure_text()
                        page_ir = st["trial_page_ir"] = _plan_to_grounded_ir(st, revised)
                        fixed = fix_spacing_call(
                            compile_page_ir(
                                page_ir,
                                figures=st["figures"],
                                regions=st.get("text_regions"),
                                use_mitex=use_mitex,
                                template=st.get("template"),
                                solver_params=cur_params,
                            )
                        )
                    except ValueError:
                        return None, None, None, violations
                    if fixed == cand_body:
                        return None, None, None, violations
                    plan = st["trial_plan"] = revised
                    cand_body, v_fix, s_err = enforce_page_hierarchy_constraints(
                        fixed,
                        period_char=period_char,
                        slanted_ineq=(spec.ineq_style == "slanted"),
                        allow_blockquote=bool(st.get("has_quote_blocks", True)),
                        par_indent_truth=st.get("par_indent_truth"),
                        page_type=plan.page_type if plan else None,
                    )
                    violations += v_fix
                    if s_err or not cand_body:
                        return None, None, None, violations
                    break
        return None, None, None, violations

    def _evaluate_and_update_state(
        st: dict[str, Any],
        cand_body: str,
        setup: str,
        comp_res: TypstCompileResult,
        violations: int,
        rnd: int,
        qa_defects: int = 0,
        retry_recovered: bool = False,
        probing: bool = False,
    ) -> None:
        with pdfium.PdfDocument(comp_res.pdf_path) as trial_pdf:
            renders = _render_pdf_range(trial_pdf, 0, comp_res.page_count, ppi)
        ren_g = renders[0]
        trial_ir: PageIR | None = st.get("trial_page_ir")
        is_blank = bool(
            (trial_ir is not None and trial_ir.layout_mode == "blank")
            or "#blank-page()" in cand_body
        )
        tel = _verify_page_structural(
            Path(comp_res.pdf_path),
            st["pnum"],
            st["ref_cjk"],
            st["ref_lines"],
            st["ref_formulas"],
            st["expected_figs"],
            cand_body,
            comp_res.page_count,
            comp_res.total_image_xobjects,
            violations,
            require_blockquote=bool(st.get("has_quote_blocks", False)),
            fragments=st["fragments"], expected_tables=st["expected_tables"],
            is_blank_page=is_blank,
            template_id=st.get("template_id"),
        )
        if st.get("trial_plan"):
            tel.unverified_figures.extend(st["trial_plan"].unbound_assets())
        tel.lost_dark_region = lost_dominant_dark_region(st["scan_g"], ren_g)
        # Compute layout & physical character-alignment metrology (V17.4 scan_gray char_metrology!)
        # For verified blank pages whose scan ink was exclusively low-contrast watermark artifacts
        # (`ref_lines == []`), use a clean blank source layout so watermark pixels never trigger false `ink_presence`.
        eff_src_layout = (
            LayoutIR(extent=None, grid=None, bands=0)
            if (is_blank and not st["ref_lines"])
            else st["source_layout"]
        )
        glyphs = []
        with pdfplumber.open(comp_res.pdf_path) as pdf:
            if pdf.pages:
                glyphs = [(c["text"], (c["top"] + c["bottom"]) / 2) for c in pdf.pages[0].chars]
                tel.layout = compare_layout(
                    eff_src_layout,
                    measure_layout(ren_g),
                    st["source_page"],
                    pdf.pages[0].extract_text_lines(return_chars=True),
                    pdf.pages[0].chars,
                    page_count=tel.page_count,
                    regions=st.get("text_regions"),
                    scan_gray=st["scan_g"],
                )
        if st.get("trial_plan") is not None:
            tel.region_feedback = associate_regions_to_blocks(
                st["trial_plan"].blocks,
                st.get("text_regions") or {},
                st["source_page"],
                local_metrics=tel.layout.local_regions if tel.layout else None,
                page_count=tel.page_count,
                overflow_comparable_only=bool(tel.layout and tel.layout.overflow_comparable_only),
            )
        tel.compiled_via_ir = trial_ir is not None
        tel.rounds_executed = rnd
        tel.qa_defects_found = qa_defects
        tel.template_id = st.get("template_id")
        if st.get("template_match") is not None:
            tel.template_match_confidence = st["template_match"].confidence
            tel.template_match_is_unknown = st["template_match"].is_unknown
        if trial_ir is not None:
            tel.layout_mode = trial_ir.layout_mode
        elif is_blank:
            tel.layout_mode = "blank"
        tel.solver_evaluations = int(st.get("solver_evaluations", 0))
        tel.solver_improved = bool(st.get("solver_improved", False))
        if st.get("solver_params") is not None:
            tel.solver_params = st["solver_params"].model_dump()
        tel.feedback_actions_count = int(st.get("feedback_actions_count", 0))

        # Run full post-layout & char-signature error attribution
        char_sig = (
            tel.layout.char_pos.error_signature
            if (tel.layout is not None and tel.layout.char_pos is not None)
            else None
        )
        tel.attributed_errors = [
            err.model_dump()
            for err in attribute_page_errors(
                tel.model_dump(),
                template_id=tel.template_id,
                char_signature=char_sig,
            )
        ]
        tel.page_status = _classify_page_status(tel)

        sc = _structural_score(tel)
        selected, selection_reason = _prefer_candidate_with_reason(tel, st["best_tel"])
        _append_trace(
            trace_file,
            {
                "stage": "flow_measured" if probing else "page_verified",
                "selected": selected and not probing,
                "selection_reason": selection_reason,
                "missing_line_count": len(tel.missing_lines),
                "fragment_issues": tel.fragment_issues,
                "missing_token_count": sum(tel.text_deficits.values()),
                "bigram_recall": tel.bigram_recall,
                "compiled_via_ir": tel.compiled_via_ir,
                "template_id": tel.template_id,
                "page_status": tel.page_status,
                "retry_recovered": retry_recovered,
                "page": st["pnum"],
                "round": rnd,
                "pages": tel.page_count,
                "cjk_recall": tel.cjk_recall,
                "formula_recall": tel.formula_recall,
                "figure_recall": tel.figure_recall,
                "missing_figures": tel.missing_figures,
                "unverified_figures": tel.unverified_figures,
                "collisions": tel.char_overlap_collisions,
                "bare_math": tel.bare_math_leaks,
                "violations_stripped": tel.style_violations_stripped,
                "score": round(sc, 2),
                "layout": tel.layout.model_dump() if tel.layout else None,
            },
        )
        if selected:
            prev_sha = str(st.get("render_sha256") or "")
            new_sha = _render_digest(renders)
            if new_sha != prev_sha:
                st["render_revision"] = int(st.get("render_revision", 0)) + 1
                st["render_sha256"] = new_sha
                if prev_sha and st.get("had_visual_approval"):
                    tel.visual_verified = False
                    tel.verified_render_sha256 = ""
                    tel.visual_verify_blocker = "invalidated_by_render_change"
                    st["done"] = False
            tel.render_revision = int(st.get("render_revision", 0))
            st["cur_body"] = cand_body
            st["cur_tel"] = tel
            st["cur_panel"] = _build_clean_side_by_side(st["scan_g"], ren_g)
            st["spills"] = renders[1:]
            st["plan"] = st.get("trial_plan")
            if trial_ir is not None:
                st["page_ir"] = trial_ir
                st["selected_regions"] = st.get("trial_regions")
            st["best_body"] = cand_body
            st["flow_glyphs"] = glyphs
            st["best_setup"] = setup
            st["best_tel"] = tel

    def compose(st, raw, rnd, *, patch=False):
        mode: Literal["compose", "patch"] = "patch" if patch else "compose"
        had_prior_failure = st.get("last_plan_failure") is not None
        avail_figs = list(st["figures"])
        avail_regs = list(st.get("text_regions") or {})
        valid_targets = (
            [f"B{i}" for i in range(1, len(st["plan"].blocks) + 1)]
            if (patch and st.get("plan") is not None)
            else []
        )
        if not (raw or "").strip():
            fb_empty = classify_plan_error(
                None,
                stage=mode,
                round_num=rnd,
                raw_empty=True,
                truncated=st.get("truncated", False),
                available_figures=avail_figs,
                available_regions=avail_regs,
                valid_block_targets=valid_targets,
            )
            st["last_plan_failure"] = fb_empty
            _append_trace(
                trace_file,
                {
                    "stage": "invalid_plan",
                    "page": st["pnum"],
                    "round": rnd,
                    "mode": mode,
                    "category": fb_empty.category,
                    "code": fb_empty.code,
                    "retry_after_failure": had_prior_failure,
                    "outcome": fb_empty.category,
                },
            )
            return
        try:
            records = unwrap_plan_response(raw)
            plan = (
                st["plan"].patch(records)
                if patch
                else PagePlan.compose(records, st["figures"], st.get("text_regions"))
            )
            # Invalid source IDs must not enter figure/region recovery as literal text.
            plan = expand_references(plan, st["fragments"])
            try:
                separated = plan.separate_figure_text()
                if separated is not plan:
                    _append_trace(trace_file, {
                        "stage": "figure_text_separated", "page": st["pnum"], "round": rnd,
                        "blocks": len(separated.blocks) - len(plan.blocks),
                    })
                    plan = separated
                _pir_check = _plan_to_grounded_ir(st, plan)
                compile_page_ir(
                    _pir_check,
                    figures=st["figures"],
                    regions=st.get("text_regions"),
                    use_mitex=use_mitex,
                    template=st.get("template"),
                    solver_params=st.get("solver_params"),
                )
            except ValueError as ref_err:
                err_s = str(ref_err)
                is_fig_ref_err = "figure" in err_s.lower()
                should_recover_locally = bool(
                    not patch
                    and (
                        rnd >= max_rounds
                        or (had_prior_failure and is_fig_ref_err)
                    )
                )
                if not should_recover_locally:
                    raise
                repaired_plan, rep_notes = recover_plan_references(plan)
                if not rep_notes:
                    raise
                _pir_rep = _plan_to_grounded_ir(st, repaired_plan)
                compile_page_ir(
                    _pir_rep,
                    figures=st["figures"],
                    regions=st.get("text_regions"),
                    use_mitex=use_mitex,
                    template=st.get("template"),
                    solver_params=st.get("solver_params"),
                )
                plan = repaired_plan
                _append_trace(
                    trace_file,
                    {
                        "stage": "local_reference_recovered",
                        "page": st["pnum"],
                        "round": rnd,
                        "original_error": err_s[:160],
                        "repairs": rep_notes,
                    },
                )
        except (ValueError, ValidationError) as error:
            fb = classify_plan_error(
                error,
                stage=mode,
                round_num=rnd,
                available_figures=avail_figs,
                available_regions=avail_regs,
                valid_block_targets=valid_targets,
            )
            st["last_plan_failure"] = fb
            _append_trace(
                trace_file,
                {
                    "stage": "invalid_plan",
                    "page": st["pnum"],
                    "round": rnd,
                    "mode": mode,
                    "type": type(error).__name__,
                    "category": fb.category,
                    "code": fb.code,
                    "retry_after_failure": had_prior_failure,
                    "outcome": "rejected",
                },
            )
            return
        cb, setup, cres, viol = _compile_page_candidate(st, plan, theme_typ, rnd, allow_micro_fit=rnd >= max_rounds)
        if cb and setup and cres and cres.page_images:
            st["last_plan_failure"] = None
            _evaluate_and_update_state(
                st,
                cb,
                setup,
                cres,
                viol,
                rnd,
                qa_defects=int(patch),
                retry_recovered=had_prior_failure,
            )
        else:
            fb_comp = classify_plan_error(
                None,
                stage="compile",
                round_num=rnd,
                available_figures=avail_figs,
                available_regions=avail_regs,
                valid_block_targets=valid_targets,
            )
            st["last_plan_failure"] = fb_comp
            _append_trace(
                trace_file,
                {
                    "stage": "invalid_plan",
                    "page": st["pnum"],
                    "round": rnd,
                    "mode": mode,
                    "category": fb_comp.category,
                    "code": fb_comp.code,
                    "retry_after_failure": had_prior_failure,
                    "outcome": "compile_failed",
                },
            )

    # === ROUND 1: VLM selects block roles, order and figure groups. ===
    for st in page_states:
        compose_kwargs = {
            "pnum": st["pnum"],
            "is_odd": st["is_odd"],
            "bold_vec_hint": bold_vec_hint,
            "period_hint": period_hint,
            "header_absent": rule_geom.get("page_has_header", {}).get(st["pnum"]) is False,
            "expected_tables": st["expected_tables"],
            "include_blockquote": bool(st.get("has_quote_blocks", False)),
            "manifest_txt": st["manifest_txt"],
            "use_mitex": use_mitex,
            "custom_api_summary": spec.custom_api_summary,
            "header_hint": st.get("top_header_hint"),
        }
        st["compose_prompt_kwargs"] = compose_kwargs
        prompt_r1 = build_stage2_compose_prompt(**compose_kwargs, spec_summary=page_theme_summary(spec))
        raw = _page_call(st, prompt_r1, [st["scan_clean_bgr"]], 1)
        compose(st, raw, 1)
    _mark_timing("stage3_round1_compose")

    # === V17 STAGE 6A: Multi-Scale Error Attribution & Executable FeedbackRouter ===
    feedback_router = FeedbackRouter(max_attempts_per_key=2)

    def _log_feedback_records(recs: list[Any]) -> None:
        for r in recs:
            evidence_store.append_trace_line("feedback_trace.jsonl", r.model_dump())

    def _router_recompile_ir(st_p: dict[str, Any], new_ir: PageIR) -> tuple[bool, Any]:
        prev_best = st_p.get("best_tel")
        plan = st_p.get("plan")
        if plan is not None:
            try:
                plan = plan.with_recovered_figures(new_ir.root_nodes)
            except ValueError:
                return False, prev_best
        candidates: list[PageIR | PagePlan] = [new_ir]
        if plan is not None and plan is not st_p.get("plan"):
            recovered = {fid for node in new_ir.root_nodes if node.id.startswith("B_rec_")
                         for fid in node.asset_refs}
            parallel = parallel_recovery_candidate(plan, st_p.get("source_page"), recovered)
            candidates = [plan] if parallel is None else [parallel, plan]
        rnd = max(1, prev_best.rounds_executed if prev_best else 1)
        for candidate in candidates:
            prior = st_p.get("best_tel")
            cb_r, setup_r, cres_r, viol_r = _compile_page_candidate(
                st_p, candidate, theme_typ, rnd=rnd, allow_micro_fit=False
            )
            if cb_r and setup_r and cres_r and cres_r.page_images:
                _evaluate_and_update_state(st_p, cb_r, setup_r, cres_r, viol_r, rnd=rnd)
            if len(candidates) > 1:
                _append_trace(trace_file, {
                    "stage": "figure_binding_trial", "page": st_p["pnum"],
                    "placement": "standalone" if candidate is plan else "parallel",
                    "selected": prior is not st_p.get("best_tel"),
                })
        accepted = prev_best is not st_p.get("best_tel")
        if accepted:
            st_p["feedback_actions_count"] = int(st_p.get("feedback_actions_count", 0)) + 1

        return accepted, st_p.get("best_tel")

    def _router_solve_page(st_p: dict[str, Any], bounds_ov: SolverParameterBounds | None) -> Any:
        pir = st_p.get("page_ir")
        if pir is None:
            return None
        prev_best = st_p.get("best_tel")
        old_params = st_p.get("solver_params") or TypographyParams()
        cb_s, setup_s, cres_s, viol_s = _compile_page_candidate(
            st_p,
            pir,
            theme_typ,
            rnd=max(1, prev_best.rounds_executed if prev_best else 1),
            allow_micro_fit=True,
            solver_bounds_override=bounds_ov,
        )
        if not (cb_s and setup_s and cres_s and cres_s.page_images):
            st_p["solver_params"] = old_params
            return None
        old_best_id = id(st_p.get("best_tel"))
        _evaluate_and_update_state(
            st_p, cb_s, setup_s, cres_s, viol_s, rnd=max(1, prev_best.rounds_executed if prev_best else 1)
        )
        improved = id(st_p.get("best_tel")) != old_best_id
        if not improved:
            st_p["solver_params"] = old_params
        else:
            st_p["feedback_actions_count"] = int(st_p.get("feedback_actions_count", 0)) + 1
        from ..solver.typst_loop import TypstSolveOutcome

        return TypstSolveOutcome(
            page_number=st_p["pnum"],
            template_id=st_p.get("template_id"),
            initial_params=old_params,
            winning_params=st_p.get("solver_params") or old_params,
            improved=improved,
            evaluations=int(st_p.get("solver_evaluations", 0)),
        )

    def _router_apply_template_update(tid: str, proposed_tmpl: PageTemplate) -> tuple[bool, dict[str, Any], dict[str, Any]]:
        target_states = [s for s in page_states if s.get("template_id") == tid and s.get("page_ir") is not None]
        if not target_states or design_spec is None:
            return False, {}, {}
        before_ov = sum(max(0, s["best_tel"].page_count - 1) for s in target_states if s.get("best_tel"))
        before_score = sum(_structural_score(s["best_tel"]) for s in target_states if s.get("best_tel"))
        trials: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for old_s in target_states:
            tr_s = dict(old_s, best_tel=None, cur_tel=None, template=proposed_tmpl)
            eff_g = resolve_effective_page_geometry(
                proposed_tmpl,
                design_spec.global_design,
                is_odd=tr_s["is_odd"],
                fallback_m_l=tr_s["m_l"],
                fallback_m_r=tr_s["m_r"],
                fallback_m_top=tr_s["m_top"],
                fallback_m_bot=tr_s["m_bot"],
                base_body_leading_pt=base_body_lead_pt,
            )
            tr_s["m_l"], tr_s["m_r"], tr_s["m_top"], tr_s["m_bot"] = (
                eff_g["m_l"], eff_g["m_r"], eff_g["m_top"], eff_g["m_bot"],
            )
            if tr_s.get("text_regions"):
                tr_s["text_regions"] = reproject_text_regions_to_frame(
                    tr_s["text_regions"],
                    page_width_pt=tr_s["pw"],
                    frame_left_pt=tr_s["m_l"],
                    frame_right_pt=tr_s["pw"] - tr_s["m_r"],
                    body_size_pt=float(template.body_size_pt),
                    body_pitch_pt=float(template.body_leading_pt),
                )
            tr_s["solver_params"] = TypographyParams(
                leading_scale=eff_g["leading_scale"],
                tracking_em=eff_g["tracking_em"],
                block_gap_scale=eff_g["block_gap_scale"],
                margin_width_delta_pt=0.0,
            )
            cb_t, setup_t, cres_t, viol_t = _compile_page_candidate(
                tr_s, tr_s["page_ir"], theme_typ, rnd=1, allow_micro_fit=False
            )
            if not (cb_t and setup_t and cres_t and cres_t.page_images):
                return False, {"overflow_pages": before_ov}, {"error": "compile_failed"}
            _evaluate_and_update_state(tr_s, cb_t, setup_t, cres_t, viol_t, rnd=1)
            if _content_regressed(tr_s["best_tel"], old_s["best_tel"]):
                return False, {"overflow_pages": before_ov}, {"error": "content_regressed"}
            trials.append((old_s, tr_s))
        after_ov = sum(max(0, t["best_tel"].page_count - 1) for _, t in trials)
        after_score = sum(_structural_score(t["best_tel"]) for _, t in trials)
        accepted = (after_ov < before_ov) or (after_ov == before_ov and after_score > before_score + 0.25)
        if accepted:
            for old_s, tr_s in trials:
                tr_s["feedback_actions_count"] = int(old_s.get("feedback_actions_count", 0)) + 1
                old_s.update(tr_s)
        return (
            accepted,
            {"overflow_pages": before_ov, "score": round(before_score, 2)},
            {"overflow_pages": after_ov, "score": round(after_score, 2)},
        )

    def _router_apply_book_update(err: AttributedError) -> tuple[bool, dict[str, Any], dict[str, Any]]:
        nonlocal spec, theme_typ
        if spec_cache_hit:
            return False, {}, {"skipped": "spec_cache_hit"}
        valid_states = [s for s in page_states if s.get("best_tel")]
        if len(valid_states) < 2:
            return False, {}, {"skipped": "insufficient_pages"}
        cand_spec = spec
        if err.error_type == "systematic_book_pitch_drift":
            med_p = float(err.evidence.get("median_pitch_delta_pt", 0.0) or 0.0)
            if abs(med_p) < 0.30 or base_body_lead_pt <= 0.5:
                return False, {}, {"skipped": "below_threshold"}
            new_ls = round(max(0.90, min(1.08, spec.body_leading_scale * (1.0 - med_p / base_body_lead_pt))), 3)
            cand_spec = spec.model_copy(update={"body_leading_scale": new_ls})
        elif err.error_type in {"systematic_book_margin_shift", "frame_origin_shift"}:
            med_dx = float(err.evidence.get("median_dx_pt") or err.evidence.get("uniform_dx_pt") or 0.0)
            if abs(med_dx) < 3.0:
                return False, {}, {"skipped": "below_threshold"}
            shift = round(max(-12.0, min(12.0, -0.5 * med_dx)), 2)
            pg = spec.page_geometry
            cand_pg = _clamp_page_geometry(
                pg.model_copy(
                    update={
                        "margin_inner_pt": pg.margin_inner_pt + shift,
                        "margin_outer_pt": max(26.0, pg.margin_outer_pt - shift),
                    }
                ),
                pw_def,
                ph_def,
            )
            cand_spec = spec.model_copy(update={"page_geometry": cand_pg})
        else:
            return False, {}, {"skipped": "unsupported_book_error"}

        if cand_spec == spec:
            return False, {}, {"skipped": "unchanged"}
        trial_theme = compile_book_theme_typst(
            cand_spec,
            palette,
            template,
            program,
            inferred_fonts=inferred_fonts,
            use_mitex=use_mitex,
            style_dict=style_dict,
        )
        # Propagate trial book-level margins into a candidate `GlobalDesign` so `_apply_book_master_margins`
        # actually applies the shifted margins (instead of reading stale `design_spec.global_design`!)
        cand_global = None
        if design_spec is not None:
            cand_global = design_spec.global_design.model_copy(deep=True)
            if cand_global.base_margin_inner_pt is not None:
                cand_global.base_margin_inner_pt = cand_global.base_margin_inner_pt.model_copy(
                    update={"value": cand_spec.page_geometry.margin_inner_pt}
                )
            if cand_global.base_margin_outer_pt is not None:
                cand_global.base_margin_outer_pt = cand_global.base_margin_outer_pt.model_copy(
                    update={"value": cand_spec.page_geometry.margin_outer_pt}
                )
        before_score = sum(_structural_score(s["best_tel"]) for s in valid_states)
        trials: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for old_s in valid_states:
            tr_s = dict(old_s, best_tel=None, cur_tel=None)
            _apply_book_master_margins(
                tr_s,
                _clamp_page_geometry(cand_spec.page_geometry, tr_s["pw"], tr_s["ph"]),
                global_override=cand_global,
            )
            target_obj = tr_s["page_ir"]
            cb_b, setup_b, cres_b, viol_b = _compile_page_candidate(tr_s, target_obj, trial_theme, rnd=1)
            if not (cb_b and setup_b and cres_b and cres_b.page_images):
                return False, {"score": round(before_score, 2)}, {"error": "compile_failed"}
            _evaluate_and_update_state(tr_s, cb_b, setup_b, cres_b, viol_b, rnd=1)
            if (
                tr_s["best_tel"].page_count > old_s["best_tel"].page_count
                or _content_regressed(tr_s["best_tel"], old_s["best_tel"])
            ):
                return False, {"score": round(before_score, 2)}, {"error": "regressed"}
            trials.append((old_s, tr_s))
        after_score = sum(_structural_score(t["best_tel"]) for _, t in trials)
        accepted = after_score > before_score + 0.25
        if accepted:
            for old_s, tr_s in trials:
                tr_s["feedback_actions_count"] = int(old_s.get("feedback_actions_count", 0)) + 1
                old_s.update(tr_s)
            spec, theme_typ = cand_spec, trial_theme
            if design_spec is not None and cand_global is not None:
                design_spec.global_design = cand_global
            spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
            theme_path.write_text(theme_typ, encoding="utf-8")
        return accepted, {"score": round(before_score, 2)}, {"score": round(after_score, 2)}

    def _run_feedback_pass() -> None:
        if design_spec is None:
            return
        if not spec_cache_hit:
            tels_dump = [s["best_tel"].model_dump() for s in page_states if s.get("best_tel") is not None]
            p2t = {int(s["pnum"]): str(s["template_id"]) for s in page_states if s.get("template_id")}
            sigs = {
                int(s["pnum"]): s["best_tel"].layout.char_pos.error_signature
                for s in page_states
                if s.get("best_tel") and s["best_tel"].layout and s["best_tel"].layout.char_pos
                and s["best_tel"].layout.char_pos.error_signature is not None
            }
            book_rep = attribute_book_errors(tels_dump, page_to_template=p2t, char_signatures_by_page=sigs)
            bt_recs = feedback_router.route_book_and_template_errors(
                book_rep,
                design_spec=design_spec,
                apply_template_update_fn=_router_apply_template_update,
                apply_book_update_fn=_router_apply_book_update,
                base_leading_pt=base_body_lead_pt,
            )
            _log_feedback_records(bt_recs)
        for st_p in page_states:
            if st_p.get("best_tel") is None:
                continue
            p_errs = [AttributedError.model_validate(e) for e in (st_p["best_tel"].attributed_errors or [])]
            if not p_errs:
                continue
            p_recs = feedback_router.route_page_errors(
                p_errs,
                page_state=st_p,
                design_spec=st_p["page_design"],
                discovery=discovery,
                run_solver_fn=_router_solve_page,
                recompile_ir_fn=_router_recompile_ir,
                asset_dir=asset_dir,
                cjk_font_path=_active_cjk_font_path,
                cjk_font_face_index=_active_cjk_font_face_index,
                figure_policy=figure_policy,  # type: ignore[arg-type]
            )
            _log_feedback_records(p_recs)

    _run_feedback_pass()
    _mark_timing("stage6a_feedback_router")

    # === TIER A: Cross-Page Global Book Theme Calibration (ONCE for entire book — skipped when locked cache hit!) ===
    r1_panels = [
        (st["pnum"], st["cur_panel"]) for st in page_states
        if st["cur_tel"] and st["cur_tel"].page_count == 1
    ]
    if max_rounds >= 2 and len(r1_panels) >= 2 and not spec_cache_hit:
        new_spec = _calibrate_global_hierarchy_across_pages(
            spec,
            r1_panels,
            vlm_config,
            trace_file,
            rule_geom=rule_geom,
            trim_w_bp=pw_def,
            trim_h_bp=ph_def,
        )
        evidence = [
            st["cur_tel"].layout
            for st in page_states
            if st["cur_tel"] and st["cur_tel"].layout
            and st["cur_tel"].page_count == 1
            and "#LEAD_SCALE_STATE.update(1.000)" in st["best_setup"]
        ]
        solved = solve_book_leading(evidence, spec.body_leading_scale, theme_typ)
        if solved is not None:
            new_spec = new_spec.model_copy(update={"body_leading_scale": solved})
        if new_spec != spec:
            # Stage the entire trial before committing a new theme to the book or cache.
            trial_theme = compile_book_theme_typst(
                new_spec,
                palette,
                template,
                program,
                inferred_fonts=inferred_fonts,
                use_mitex=use_mitex,
                style_dict=style_dict,
            )
            trial_states = []
            for old in page_states:
                if not old["cur_body"]:
                    break
                st = dict(old, best_tel=None, cur_tel=None)
                _apply_book_master_margins(st, _clamp_page_geometry(new_spec.page_geometry, st["pw"], st["ph"]))
                cb, setup, cres, viol = _compile_page_candidate(st, st["plan"], trial_theme, rnd=1)
                if not (cb and setup and cres and cres.page_images):
                    break
                _evaluate_and_update_state(st, cb, setup, cres, viol, rnd=1)
                tel = st["best_tel"]
                prev = old["best_tel"]
                if (
                    tel.page_count > prev.page_count
                    or tel.char_overlap_collisions > prev.char_overlap_collisions
                    or _content_regressed(tel, prev)
                ):
                    break
                trial_states.append(st)
            accepted = len(trial_states) == len(page_states) and sum(
                _structural_score(t["best_tel"]) - _structural_score(o["best_tel"])
                for t, o in zip(trial_states, page_states, strict=True)
            ) >= 0
            _append_trace(trace_file, {"stage": "theme_trial", "accepted": accepted, "leading": solved})
            if accepted:
                page_states = trial_states
                spec, theme_typ = new_spec, trial_theme
                spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
                theme_path.write_text(theme_typ, encoding="utf-8")

    def _flow_source(st, ir):
        raw = compile_page_ir(
            ir, figures=st["figures"], regions=st.get("selected_regions"),
            use_mitex=use_mitex, template=st.get("template"), solver_params=st.get("solver_params"),
            default_body_style_id=style_dict.body_style_id if style_dict else "S01",
        )
        return enforce_page_hierarchy_constraints(
            fix_spacing_call(raw), period_char=period_char, slanted_ineq=spec.ineq_style == "slanted",
            allow_blockquote=bool(st.get("has_quote_blocks", False)),
            par_indent_truth=st.get("par_indent_truth"), page_type=ir.semantic_role,
        )

    def _probe_flow(st, candidate, event):
        prev = st["best_tel"]
        try:
            body, violations, error = _flow_source(st, candidate)
            if error or not body:
                _append_trace(trace_file, dict(event, reason="invalid_body"))
                return None
            _, _, clean = _split_page_slots(body)
            result = compile_book_typst(
                theme_typ + "\n" + _scoped_page(st["pnum"], st["best_setup"], clean),
                palette, st["p_work"], ppi=ppi,
            )
        except (RuntimeError, ValueError, OSError) as exc:
            _append_trace(trace_file, dict(event, reason=typst_error(exc)))
            return None
        if result.page_count != 1:
            _append_trace(trace_file, dict(event, reason="spill", pages=result.page_count))
            return False
        trial = dict(st, best_tel=None, trial_plan=st["plan"], trial_page_ir=candidate,
                     trial_regions=st.get("selected_regions"))
        _evaluate_and_update_state(trial, body, st["best_setup"], result, violations,
                                   prev.rounds_executed, probing=True)
        tel = trial["best_tel"]
        cmp, reason = _compare_char_positions(tel, prev)
        br = tel.layout.preserved_breaks - prev.layout.preserved_breaks
        gain = cmp > 0 or (reason == "position_tied_or_within_noise" and br > 0)
        accepted = (gain and not _content_regressed(tel, prev)
                    and tel.char_overlap_collisions <= prev.char_overlap_collisions
                    and tel.image_xobjects <= prev.image_xobjects and br >= 0
                    and tel.cjk_recall >= prev.cjk_recall and tel.bigram_recall >= prev.bigram_recall
                    and not (tel.lost_dark_region and not prev.lost_dark_region))
        _append_trace(trace_file, dict(event, reason=reason, accepted=accepted,
                                       preserved_breaks=tel.layout.preserved_breaks,
                                       p50=tel.layout.char_pos.p50_pt if tel.layout.char_pos else None,
                                       p95=tel.layout.char_pos.p95_pt if tel.layout.char_pos else None))
        if accepted:
            st.update(trial)
        return True

    def _fit_flow(st):
        prev, ir = st.get("best_tel"), st.get("page_ir")
        if (not prev or not ir or prev.page_count != 1 or ir.layout_mode != "flow"
                or ir.flow_gaps or prev.visual_verified or not prev.layout or not prev.layout.char_pos):
            return
        seen = st.setdefault("flow_probes", set())
        digest = st.get("render_sha256")
        if not digest or digest in seen:
            return
        seen.add(digest)
        # Only probe an IR that reproduces the selected editable source exactly.
        # A previous syntax repair or spacing edit must never be silently undone.
        try:
            original, _, error = _flow_source(st, ir)
        except (RuntimeError, ValueError) as exc:
            _append_trace(trace_file, {"stage": "flow_skipped", "page": st["pnum"], "reason": typst_error(exc)})
            return
        if error or original != st["best_body"]:
            _append_trace(trace_file, {"stage": "flow_skipped", "page": st["pnum"], "reason": "body_changed"})
            return
        if (not st.get("stream_searched") and prev.layout.eligible_breaks >= 3
                and (prev.layout.line_break_error_rate or 0) >= 0.25):
            for stream in stream_trials(ir, st.get("selected_regions") or {}, SolverParameterBounds(),
                                        body_style_id=style_dict.body_style_id if style_dict else "S01"):
                st["stream_searched"] = True
                _probe_flow(st, ir.model_copy(update={"prose_streams": [stream]}),
                            {"stage": "stream_trial", "page": st["pnum"], "accepted": False,
                             "stream": stream.model_dump()})
        ir = st["page_ir"]
        anchors = measure_anchors(ir, st["source_page"].get("source_fragments") or [], st["flow_glyphs"])
        # Adding an early gap shifts the rest of the stream too. Bound
        # cumulative displacement by the largest budget Typst actually fits.
        gaps = fit_gaps(ir, anchors)
        lower, upper = 0.0, sum(g.space_pt for g in gaps)
        budget = upper
        tested = set()
        for _ in range(6):
            gaps = fit_gaps(ir, anchors, budget)
            key = tuple((g.before_id, g.space_pt) for g in gaps)
            if key in tested or not gaps:
                break
            tested.add(key)
            fits = _probe_flow(st, ir.model_copy(update={"flow_gaps": gaps}),
                               {"stage": "flow_trial", "page": st["pnum"], "capacity_pt": budget,
                                "gaps": [g.model_dump() for g in gaps], "accepted": False})
            if fits is None:
                break
            if fits:
                lower = budget
            else:
                upper = budget
            if upper - lower < 1.0:
                break
            budget = (lower + upper) / 2

    # === TIER B (Rounds 2..N): Per-Page Relational & Spatial Visual QA (ZERO Red/Blue Diff!) ===
    for rnd in range(2, max(1, max_rounds) + 1):
        for st in page_states:
            if st["done"]:
                continue
            _fit_flow(st)
            tel: RelationalPageTelemetry | None = st["cur_tel"]

            crops, bands = omission_crops(
                st["scan_g"], st["source_page"], st["ref_to_source"], tel.missing_ref_indices,
                fragments=st["fragments"], fragment_issues=tel.fragment_issues,
            ) if tel is not None else ([], [])
            if bands:
                _append_trace(trace_file, {
                    "stage": "omission_crops", "page": st["pnum"], "round": rnd, "bands": bands,
                })
            if tel is None or _needs_fresh_composition(tel, st["ref_lines"]):
                _append_trace(trace_file, {
                    "stage": "fresh_composition", "page": st["pnum"], "round": rnd,
                    "reason": "no_valid_plan" if tel is None else "majority_text_missing",
                })
                # Retry from the original scan within the existing round budget.
                retry_prompt = build_stage2_compose_prompt(
                    **st["compose_prompt_kwargs"],
                    spec_summary=page_theme_summary(spec),
                    prior_failure=st.get("last_plan_failure"),
                )
                if tel is not None:
                    retry_prompt += incomplete_plan_retry_prompt()
                    retry_prompt += source_fragment_prompt(st["fragments"], tel.fragment_issues)
                retry_prompt += omission_evidence_prompt(bands)
                raw = _page_call(st, retry_prompt, [st["scan_clean_bgr"], *crops], rnd)
                compose(st, raw, rnd)
                continue
            hard_issues = _visual_blockers(tel, st["figures"], figure_policy)
            qa_prompt = build_stage3b_relational_qa_prompt(
                rnd=rnd,
                pnum=st["pnum"],
                hard_issues=hard_issues,
                layout_hint=_build_layout_hint(tel.layout),
                cur_body=st["plan"].numbered(),
                figure_ids=spatial_hints(st["source_page"], st["figures"]),
                region_ids=", ".join(st.get("text_regions") or {}),
                include_blockquote=bool(st.get("has_quote_blocks", False)),
                use_mitex=use_mitex,
                custom_api_summary=spec.custom_api_summary,
                prior_failure=st.get("last_plan_failure"),
                region_feedback=tel.region_feedback,
                spec_summary=page_theme_summary(spec, st["plan"]),
            )
            if (
                st.get("render_sha256")
                and st["render_sha256"] == st.get("last_qa_render_sha256")
                and tel.visual_verified
            ):
                continue
            if st["figures"]:
                qa_prompt += "\n" + compound_side_prompt()
            qa_prompt += margin_strip_prompt(measure_strips(st["source_page"], st["m_l"], st["m_r"]))
            qa_prompt += source_fragment_prompt(st["fragments"], tel.fragment_issues)
            qa_prompt += omission_evidence_prompt(bands)
            raw_qa = _page_call(st, qa_prompt, [st["cur_panel"], *st["spills"], *crops], rnd)
            st["last_qa_render_sha256"] = str(st.get("render_sha256") or "")
            if not (raw_qa or "").strip():
                compose(st, raw_qa, rnd, patch=True)
                continue
            if raw_qa.strip().upper() == "NO DEFECTS" and not hard_issues:
                st["last_plan_failure"] = None
                tel.visual_verified = True
                tel.verified_render_sha256 = str(st.get("render_sha256") or "")
                st["had_visual_approval"] = True
                geom_trig, geom_reasons = has_reliable_geometry_trigger(tel)
                if not geom_trig:
                    tel.visual_verify_blocker = ""
                    tel.page_status = _classify_page_status(tel)
                    st["done"] = True
                    _append_trace(
                        trace_file,
                        {
                            "stage": "qa_early_stop",
                            "page": st["pnum"],
                            "round": rnd,
                            "render_revision": st.get("render_revision", 0),
                        },
                    )
                else:
                    # V18.0: Visual opinion `NO DEFECTS` MUST NOT skip solver when reliable geometry triggers!
                    tel.visual_verify_blocker = f"geometry_trigger_pending:{','.join(geom_reasons)}"
                    tel.page_status = _classify_page_status(tel)
                    _append_trace(
                        trace_file,
                        {
                            "stage": "qa_visual_ok_geometry_trigger_retained",
                            "page": st["pnum"],
                            "round": rnd,
                            "reasons": geom_reasons,
                            "render_revision": st.get("render_revision", 0),
                        },
                    )
                continue
            tel.visual_verify_blocker = (
                f"hard_issues:{hard_issues}" if hard_issues else "vlm_proposed_patch_awaiting_reverify"
            )
            if raw_qa.strip().upper() == "NO DEFECTS":
                _append_trace(trace_file, {"stage": "qa_blocked", "page": st["pnum"], "round": rnd,
                                           "issue_count": len(hard_issues)})
                continue
            compose(st, raw_qa, rnd, patch=True)
        _run_feedback_pass()

    missing = [s for s in page_states if s["best_tel"] is None]
    if missing:
        failures = []
        for state in missing:
            failure = state["last_plan_failure"]
            code = failure.code if failure else "no_compilable_plan"
            failures.append(FailureRecord(
                page_number=state["pnum"], stage="compose", scope="page", code=code,
                category={"empty_response": "empty_response", "truncated": "truncated",
                          "invalid_reference": "invalid_reference",
                          "compile_failed": "compile_error"}.get(failure.category, "protocol_error")
                if failure else "protocol_error",
                metrics={"rounds": max_rounds},
            ))
            _append_trace(trace_file, {"stage": "composition_failed", "page": state["pnum"],
                                       "rounds": max_rounds, "code": code})
        evidence_store.save_failures(failures)
        reasons = ", ".join(f"{f.page_number} ({f.code})" for f in failures)
        raise RuntimeError(f"No compilable VLM plan after {max_rounds} rounds for pages {reasons}")

    # Trial on the selected body only. Never rewrite cells or call the VLM for a spacing proposal.
    for st in page_states:
        _fit_flow(st)
        prev = st["best_tel"]
        if not prev or not prev.layout or st["expected_tables"] != 1:
            continue
        for fraction in (1.0, 0.5, 0.25):
            trial_body = propose_table_inset(st["best_body"], prev.layout, st["ph"], fraction)
            if trial_body is None:
                break
            _, _, clean = _split_page_slots(trial_body)
            try:
                trial_res = compile_book_typst(
                    theme_typ + "\n" + st["best_setup"] + "\n" + clean + "\n", palette, st["p_work"], ppi=ppi
                )
            except (RuntimeError, ValueError, OSError):
                _append_trace(trace_file, {"stage": "table_trial_failed", "page": st["pnum"]})
                break
            trial = dict(st, best_tel=None, trial_plan=st["plan"], trial_page_ir=st["page_ir"],
                         trial_regions=st.get("selected_regions"))
            _evaluate_and_update_state(
                trial, trial_body, st["best_setup"], trial_res, prev.style_violations_stripped, prev.rounds_executed
            )
            tel = trial["best_tel"]
            accepted = bool(
                tel.layout and tel.layout.grid_height_pp is not None
                and tel.layout.render.grid_rows == prev.layout.source.grid_rows
                and abs(tel.layout.grid_height_pp) < abs(prev.layout.grid_height_pp)
                and tel.char_overlap_collisions <= prev.char_overlap_collisions
                and tel.bigram_recall >= prev.bigram_recall and _prefer_candidate(tel, prev)
            )
            _append_trace(trace_file, {
                "stage": "table_trial", "page": st["pnum"], "fraction": fraction, "accepted": accepted,
            })
            if accepted:
                st.update(trial)
                break

    _mark_timing("stage3b_qa_and_feedback")

    # === FINAL ASSEMBLY: Single Book PDF under ONE Locked `book_theme.typ` ===
    book_typ_path, final_compile, page_tels = _assemble_selected_pages(page_states, theme_typ, palette, out, ppi)
    compare_images: list[str] = []
    # Always inspect the assembled result. A preview is not proof of final geometry.
    offset = 0
    has_pdf_figs = any(
        any(str(f).lower().endswith(".pdf") for f in st["expected_figs"])
        for st in page_states
    )
    book_pdf_reader = PdfReader(str(final_compile.pdf_path)) if has_pdf_figs else None
    asset_sha_cache: dict[Path, tuple[str | None, str | None]] = {}
    with pdfplumber.open(final_compile.pdf_path) as pdf, pdfium.PdfDocument(final_compile.pdf_path) as assembled:
        for st, tel in zip(page_states, page_tels, strict=True):
            tel.output_page_start = offset + 1
            tel.image_xobjects = sum(len(pg.images) for pg in pdf.pages[offset:offset + tel.page_count])
            renders = _render_pdf_range(assembled, offset, tel.page_count, ppi)
            digest = _render_digest(renders)
            if digest != st["render_sha256"]:
                st["render_revision"] += 1
                st["render_sha256"] = digest
                tel.render_revision = st["render_revision"]
                _append_trace(trace_file, {"stage": "assembled_render_changed", "page": st["pnum"]})
            _check_assembled_render(tel, digest)
            final_check = _verify_page_structural(
                Path(final_compile.pdf_path), st["pnum"], st["ref_cjk"], st["ref_lines"],
                st["ref_formulas"], st["expected_figs"], st["best_body"], tel.page_count,
                tel.image_xobjects, tel.style_violations_stripped,
                output_page_indices=range(offset, offset + tel.page_count),
                require_blockquote=bool(st.get("has_quote_blocks", False)),
                fragments=st["fragments"], expected_tables=st["expected_tables"], is_blank_page=tel.is_blank_page,
                pdf_reader=book_pdf_reader, asset_sha_cache=asset_sha_cache,
            )
            for field in ("cjk_recall", "bigram_recall", "num_token_recall", "missing_lines",
                          "missing_ref_indices", "fragment_coverage", "fragment_issues", "text_deficits", "char_overlap_collisions", "figure_recall", "missing_figures",
                          "unverified_figures", "figure_verifications", "bare_math_leaks", "literal_dollar_leaks"):
                setattr(tel, field, getattr(final_check, field))
            tel.formula_recall = final_check.formula_recall
            tel.missing_formulas = final_check.missing_formulas
            tel.missing_tables = final_check.missing_tables
            tel.missing_blockquote = final_check.missing_blockquote
            tel.unverified_figures.extend(st["plan"].unbound_assets())
            ren = renders[0]
            if offset < len(pdf.pages):
                tel.lost_dark_region = lost_dominant_dark_region(st["scan_g"], ren)
                if style_dict is not None and st.get("page_ir") is not None:
                    st["style_run_audits"] = audit_page_style_runs(
                        style_dict, st["page_ir"].iter_nodes(),
                        [ch for pg in pdf.pages[offset:offset + tel.page_count] for ch in pg.chars], catalog,
                        regions=st.get("selected_regions"),
                    )
                eff_final_src_layout = (
                    LayoutIR(extent=None, grid=None, bands=0)
                    if (tel.layout_mode == "blank" and not st["ref_lines"])
                    else st["source_layout"]
                )
                tel.layout = compare_layout(
                    eff_final_src_layout,
                    measure_layout(ren),
                    st["source_page"],
                    pdf.pages[offset].extract_text_lines(return_chars=True),
                    pdf.pages[offset].chars,
                    page_count=tel.page_count,
                    regions=st.get("text_regions"),
                    scan_gray=st["scan_g"],
                )
            tel.template_id = st.get("template_id")
            if st.get("template_match") is not None:
                tel.template_match_confidence = st["template_match"].confidence
                tel.template_match_is_unknown = st["template_match"].is_unknown
            tel.solver_evaluations = int(st.get("solver_evaluations", 0))
            tel.solver_improved = bool(st.get("solver_improved", False))
            if st.get("solver_params") is not None:
                tel.solver_params = st["solver_params"].model_dump()
            tel.feedback_actions_count = int(st.get("feedback_actions_count", 0))
            final_char_sig = (
                tel.layout.char_pos.error_signature
                if (tel.layout is not None and tel.layout.char_pos is not None)
                else None
            )
            tel.attributed_errors = [
                err.model_dump()
                for err in attribute_page_errors(
                    tel.model_dump(),
                    template_id=tel.template_id,
                    char_signature=final_char_sig,
                )
            ]
            tel.page_status = _classify_page_status(tel)
            if st.get("page_ir") is not None:
                evidence_store.save_page_ir(st["pnum"], st["page_ir"].model_dump())
            if st["plan"] is not None:
                tel.region_feedback = associate_regions_to_blocks(
                    st["plan"].blocks,
                    st.get("text_regions") or {},
                    st["source_page"],
                    local_metrics=tel.layout.local_regions if tel.layout else None,
                    page_count=tel.page_count,
                    overflow_comparable_only=bool(tel.layout and tel.layout.overflow_comparable_only),
                )
                write_json(
                    out / f"plan-p{st['pnum']:04d}.json",
                    {
                        **st["plan"].evidence(),
                        "template_id": tel.template_id,
                        "compiled_via_ir": tel.compiled_via_ir,
                        "region_feedback": [rf.model_dump() for rf in tel.region_feedback],
                        "compiled_body": st["best_body"],
                    },
                )
            if st["fragments"]:
                write_json(out / f"source-p{st['pnum']:04d}.json", {
                    "page_number": st["pnum"], "output_start": offset+1, "output_count": tel.page_count,
                    "fragments": [{"id": f.id, "bbox_bp": f.box, "role": f.role, "region": f.region,
                                   "confidence": f.confidence} for f in st["fragments"]],
                    "coverage": tel.fragment_coverage, "issues": tel.fragment_issues,
                })
            for output_page in pdf.pages[offset:offset + tel.page_count]:
                output_page.close()
            compare_images.extend(_write_comparisons(out, st["pnum"], st["scan_g"], renders))
            offset += tel.page_count

    # Retain only selected semantic pages. Never infer chain ownership from proximity.
    if page_states and all(st.get("page_ir") is not None for st in page_states):
        from ..ir.book import BookIR

        selected_book = BookIR(pages=[st["page_ir"] for st in page_states])
        write_json(out / "book_ir.json", selected_book.model_dump())

    # One read-only review for the final PDF if its exact render has never been
    # reviewed. This covers one-round runs, final repairs and assembly changes.
    for st, tel in zip(page_states, page_tels, strict=True):
        digest = st["render_sha256"]
        if st["last_qa_render_sha256"] == digest:
            continue
        first = tel.output_page_start - 1
        panels = [cv2.imread(path) for path in compare_images[first:first + tel.page_count]]
        if any(panel is None for panel in panels):
            raise RuntimeError(f"Missing final visual evidence for page {tel.page_number}")
        reply = _page_call(st, final_review_prompt(tel.page_number), panels, max_rounds + 1, 512)
        blockers = _visual_blockers(tel, st["figures"], figure_policy)
        verdict = (reply or "").strip().upper()
        tel.visual_verified = verdict == "NO DEFECTS" and not blockers
        if tel.visual_verified:
            tel.verified_render_sha256 = digest
            tel.visual_verify_blocker = ""
        elif blockers:
            tel.visual_verify_blocker = f"hard_issues:{blockers}"
        else:
            tel.visual_verify_blocker = "vlm_reported_defects" if verdict else "empty_final_review"
        tel.page_status = _classify_page_status(tel)
        _append_trace(trace_file, {
            "stage": "assembled_visual_review", "page": tel.page_number, "outputs": tel.page_count,
            "render_sha256": digest, "verified": tel.visual_verified, "issue_count": len(blockers),
        })

    # Final multi-scale book attribution & auditable verification artifacts (V17)
    final_book_attr = attribute_book_errors(
        [t.model_dump() for t in page_tels],
        page_to_template={t.page_number: t.template_id for t in page_tels if t.template_id},
        char_signatures_by_page={
            t.page_number: t.layout.char_pos.error_signature
            for t in page_tels
            if t.layout and t.layout.char_pos and t.layout.char_pos.error_signature is not None
        },
    )
    verification_path: Path | None = None
    if design_spec is not None:
        book_design_path = evidence_store.save_run_artifact("book_design.json", design_spec.model_dump())
    template_assignments_path = evidence_store.save_run_artifact(
        "template_assignments.json", template_assignments
    )
    embedded_font_audit = verify_pdf_embedded_fonts(
        final_compile.pdf_path,
        requested_families={
            "body": palette.songti_family,
            "heading": palette.heiti_family,
            "secondary": palette.kaiti_family,
            "latin_serif": palette.latin_family,
            "latin_sans": palette.latin_sans_family,
            "mono": palette.latin_mono_family,
        },
        resolved_families={
            k: str(v.get("resolved") or "") for k, v in font_preflight_report.items() if isinstance(v, dict)
        }
        or None,
        requested_weights={
            "body": inferred_fonts.body_cjk_weight if inferred_fonts is not None else "regular",
            "heading": inferred_fonts.heading_cjk_weight if inferred_fonts is not None else "bold",
        },
        role_matches={
            k: v for k, v in role_font_matches.items() if not k.startswith("_") and isinstance(v, dict)
        },
    )
    for st_f in page_states:
        bt_f = st_f.get("best_tel")
        if bt_f is not None and st_f.get("figure_fidelity_verdicts"):
            bt_f.figure_fidelity_verdicts = list(st_f["figure_fidelity_verdicts"])
    # V18.0: Audit discovered `StyleDictionary` directly against embedded faces & sizes in final `book.pdf`
    used_style_ids: set[str] = set()
    for st_f in page_states:
        pir_f = st_f.get("page_ir")
        if pir_f is not None:
            for nd_f in pir_f.iter_nodes():
                if getattr(nd_f, "style_ref", None):
                    used_style_ids.add(str(nd_f.style_ref))
    if style_dict is not None:
        if any(st_f.get("page_ir") is not None for st_f in page_states):
            used_style_ids.add(style_dict.body_style_id)
        style_dict = audit_style_dictionary_in_pdf(
            style_dict,
            final_compile.pdf_path,
            used_style_ids=used_style_ids,
            catalog=catalog,
        )
        style_dictionary_path = evidence_store.save_run_artifact(
            "style_dictionary.json", style_dict.model_dump()
        )
    # V18.0: Build explicit 5-dimension per-page verdicts (content/geometry/typography/graphics/visual)
    # so overall pass NEVER masks a failing dimension, plus by-page-type summary!
    eff_style_ids = (
        {s.style_id for s in style_dict.styles if s.effective_in_pdf}
        if style_dict is not None
        else set()
    )
    page_dims_list = []
    page_dims_map: dict[str, dict[str, Any]] = {}
    for st_f in page_states:
        bt_f = st_f.get("best_tel")
        if bt_f is None:
            continue
        p_type = (
            st_f["plan"].page_type
            if (st_f.get("plan") is not None and getattr(st_f["plan"], "page_type", None))
            else (
                st_f["template"].semantic_role
                if st_f.get("template") is not None
                else ("blank" if bt_f.is_blank_page else "body")
            )
        )
        page_sids: list[str] = []
        pir_f = st_f.get("page_ir")
        if pir_f is not None:
            page_sids = sorted({str(nd.style_ref) for nd in pir_f.iter_nodes() if getattr(nd, "style_ref", None)})
        dim_rec = build_page_verification_dimensions(
            bt_f,
            semantic_role=str(p_type),
            figure_policy=figure_policy,
            embedded_font_audit=embedded_font_audit.model_dump(),
            style_ids_on_page=page_sids,
            effective_style_ids=eff_style_ids,
            style_run_audits=st_f.get("style_run_audits"),
            lost_dark_region=bt_f.lost_dark_region,
            render_revision=int(st_f.get("render_revision", 0)),
            current_render_sha256=str(st_f.get("render_sha256") or ""),
            verified_render_sha256=str(bt_f.verified_render_sha256 or ""),
        )
        bt_f.verification_dimensions = dim_rec.model_dump()
        if not dim_rec.overall_passed and bt_f.page_status == "verified":
            bt_f.page_status = "review_required"
        page_dims_list.append(dim_rec)
        page_dims_map[str(bt_f.page_number)] = dim_rec.model_dump()
    by_page_type_summary = summarize_verification_by_page_type(
        page_dims_list,
        page_tels,
        feedback_history=[r.model_dump() for r in feedback_router.history],
    )
    verification_path = evidence_store.save_run_artifact(
        "verification.json",
        {
            # Preserve the historical key for readers that use it to decode this file.
            "engine_version": _VERIFICATION_SCHEMA_VERSION,
            "verification_schema_version": _VERIFICATION_SCHEMA_VERSION,
            "reconstruction_engine_version": _IR_ENGINE_VERSION,
            "figure_policy": figure_policy,
            "book_attribution": final_book_attr.model_dump(),
            "feedback_actions": [r.model_dump() for r in feedback_router.history],
            "page_statuses": {str(t.page_number): t.page_status for t in page_tels},
            "page_dimensions": page_dims_map,
            "assembled_pdf_sha256": final_compile.pdf_sha256,
            "overall_passed": (
                len(page_dims_map) == len(page_tels)
                and all(record.overall_passed for record in page_dims_list)
                and all(t.page_status == "verified" for t in page_tels)
            ),
            "by_page_type_summary": by_page_type_summary,
            "style_dictionary_summary": (
                {
                    "total_styles": len(style_dict.styles),
                    "effective_styles": sum(1 for s in style_dict.styles if s.effective_in_pdf),
                    "styles": [
                        {
                            "style_id": s.style_id,
                            "semantic_role": s.semantic_role,
                            "status": s.status,
                            "cjk_family": s.cjk_family,
                            "font_weight": s.font_weight,
                            "font_size_pt": s.font_size_pt,
                            "effective_in_pdf": s.effective_in_pdf,
                            "ineffective_reason": s.ineffective_reason,
                        }
                        for s in style_dict.styles
                    ],
                }
                if style_dict is not None
                else None
            ),
            "visual_verify_blockers": {
                str(t.page_number): (t.visual_verify_blocker or ("verified" if t.visual_verified else "unverified"))
                for t in page_tels
            },
            "figure_fidelity_summary": {
                str(t.page_number): t.figure_fidelity_verdicts
                for t in page_tels
                if t.figure_fidelity_verdicts
            },
            "font_preflight": font_preflight_report,
            "embedded_font_audit": embedded_font_audit.model_dump(),
            "char_metrology_summary": {
                str(t.page_number): {
                    "kind": t.layout.char_pos.source_char_position_kind,
                    "measured_chars": t.layout.char_pos.measured_chars,
                    "estimated_chars": t.layout.char_pos.estimated_chars,
                    "measured_char_ratio": t.layout.char_pos.measured_char_ratio,
                    "unmatched_char_rate": t.layout.char_pos.unmatched_char_rate,
                    "cross_row_mismatch_count": t.layout.char_pos.cross_row_mismatch_count,
                    "p50_pt": t.layout.char_pos.p50_pt,
                    "p90_pt": t.layout.char_pos.p90_pt,
                    "p95_pt": t.layout.char_pos.p95_pt,
                }
                for t in page_tels
                if t.layout and t.layout.char_pos
            },
        },
    )
    fail_records: list[FailureRecord] = []
    for t in page_tels:
        if t.page_count > 1:
            fail_records.append(
                FailureRecord(
                    page_number=t.page_number,
                    stage="solver",
                    scope="page",
                    category="overflow",
                    code=f"pages_{t.page_count}",
                    blocking=True,
                    metrics={"overflow_pt": t.overflow_pt},
                )
            )
        if t.missing_figures:
            fail_records.append(
                FailureRecord(
                    page_number=t.page_number,
                    stage="verify",
                    scope="page",
                    category="figure_missing",
                    code="missing_figure_assets",
                    blocking=True,
                    metrics={"missing_figures": t.missing_figures},
                )
            )
    evidence_store.save_failures(fail_records)
    _mark_timing("stage7_final_assembly_and_verify")
    evidence_store.save_run_artifact("stage_timings.json", stage_timings)
    evidence_store.save_run_artifact(
        "execution_manifest.json",
        {
            "engine_version": _IR_ENGINE_VERSION,
            "source_sha256": program.source_sha256,
            "physical_pages": [t.page_number for t in page_tels],
            "model_id": vlm_config.model or None,
            "use_mitex": use_mitex,
            "max_rounds": max_rounds,
            "ppi": ppi,
            "spec_cache_hit": spec_cache_hit,
            "total_duration_seconds": round(time.monotonic() - t_harness_start, 3),
            "feedback_actions_total": len(feedback_router.history),
        },
    )

    n_ok = len(page_tels)
    result = HierarchicalVLMResult(
        figure_policy=figure_policy,
        book_typ_path=str(book_typ_path),
        book_pdf_path=str(final_compile.pdf_path),
        hierarchy_spec_path=str(spec_path),
        theme_typ_path=str(theme_path),
        trace_path=str(trace_file),
        report_path=str(out / "hierarchy_report.json"),
        discovery_path=str(discovery_path) if discovery_path is not None else None,
        book_design_path=str(book_design_path) if book_design_path is not None else None,
        style_dictionary_path=str(style_dictionary_path) if style_dictionary_path is not None else None,
        template_assignments_path=str(template_assignments_path) if template_assignments_path is not None else None,
        verification_path=str(verification_path) if verification_path is not None else None,
        solver_trace_path=str(solver_trace_file) if solver_trace_file.is_file() else None,
        feedback_trace_path=str(feedback_trace_file) if feedback_trace_file.is_file() else None,
        book_attribution=final_book_attr.model_dump(),
        pages=final_compile.page_count,
        overflow_pages=sum(1 for t in page_tels if t.page_count > 1),
        total_image_xobjects=final_compile.total_image_xobjects,
        total_collisions=sum(t.char_overlap_collisions for t in page_tels),
        mean_cjk_recall=round(sum(t.cjk_recall for t in page_tels) / n_ok, 4),
        total_style_violations_stripped=sum(t.style_violations_stripped for t in page_tels),
        compare_images=compare_images,
        page_telemetry=page_tels,
        whole_book_census_path=str(census_path) if census_path is not None else None,
        whole_book_pages_scanned=census.pages_scanned if census is not None else 0,
        whole_book_total_pages=census.total_pages if census is not None else 0,
        spec_cache_hit=spec_cache_hit,
        tables_subinspected=tables_subinspected,
        layout_review_pages=[t.page_number for t in page_tels if not t.layout or t.layout.review()],
    )
    quality = assess_report(result.model_dump())
    write_json(out / "quality.json", quality)
    # A withheld target can be decoded and verified, but never used to seed its own cache.
    can_publish = not withheld and not quality["diagnostic"]
    if cache_dir is not None and (spec_cache_hit or can_publish):
        if not spec_cache_hit:
            publish_theme(out, cache_dir, program.source_sha256)
        if frozen_manifest is not None:
            require_manifest(cache_dir, program.source_sha256, frozen_manifest)
        result.theme_manifest_sha256 = file_hash(cache_dir / "manifest.json")
    (out / "hierarchy_report.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    _append_trace(
        trace_file,
        {
            "stage": "done",
            "pages": result.pages,
            "overflow_pages": result.overflow_pages,
            "mean_cjk_recall": result.mean_cjk_recall,
            "total_collisions": result.total_collisions,
            "violations_stripped": result.total_style_violations_stripped,
            "ts": round(time.time(), 3),
        },
    )
    return result
