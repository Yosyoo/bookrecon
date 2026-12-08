"""BookRecon v2 core data models: Observation, BookProgram, Geometry, Degradation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class V2Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Discrete publisher size codes (Chinese 号数制, 点数制, 级数制)
# ---------------------------------------------------------------------------

class SizeCode(V2Model):
    """A discrete publisher font size hypothesis."""

    name: str
    size_pt: float = Field(gt=0)
    system: Literal["hao", "point", "q"] = "hao"
    prior_bits: float = Field(default=4.0, ge=0)


class LeadingRule(V2Model):
    """A discrete publisher leading (baseline-to-baseline) rule."""

    name: str
    leading_pt: float = Field(gt=0)
    kind: Literal["ratio_eighth", "half_pt", "q_quarter_mm"] = "half_pt"
    prior_bits: float = Field(default=4.0, ge=0)


class TrimSpec(V2Model):
    """Standard or custom book trim size in millimeters."""

    name: str
    width_mm: float = Field(gt=0)
    height_mm: float = Field(gt=0)
    prior_bits: float = Field(default=3.0, ge=0)


# ---------------------------------------------------------------------------
# S2: Subpixel book-level measurement layer (purely in scan pixel coordinates)
# ---------------------------------------------------------------------------

class ScalarEstimate(V2Model):
    """Robust scalar measurement with uncertainty from bootstrap/MAD."""

    mean: float
    median: float
    std_err: float = Field(ge=0)
    mad: float = Field(default=0.0, ge=0)
    n_samples: int = Field(ge=0)


class MarginParityObs(V2Model):
    """Observed full-line text boundaries for odd or even pages in pixels."""

    left_px: ScalarEstimate
    right_px: ScalarEstimate
    width_px: ScalarEstimate
    n_pages: int = Field(ge=0)


class StyleClusterObs(V2Model):
    """A recurring typographic style cluster observed across the book in pixels."""

    cluster_id: str
    role_hint: Literal["body", "secondary", "footnote", "heading"] = "body"
    char_pitch_px: ScalarEstimate
    leading_px: ScalarEstimate | None = None
    ink_height_px: ScalarEstimate
    n_lines: int = Field(ge=0)
    n_pages: int = Field(ge=0)
    sample_pages: list[int] = Field(default_factory=list)


class PageMeasureObs(V2Model):
    """Per-page summary of subpixel measurements (in raw scan pixels)."""

    page_number: int = Field(ge=1)
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    pdf_width_pt: float | None = None
    pdf_height_pt: float | None = None
    skew_deg: float = 0.0
    n_lines: int = 0
    body_pitch_px: float | None = None
    body_leading_px: float | None = None
    body_ink_height_px: float | None = None
    full_left_px: float | None = None
    full_right_px: float | None = None
    estimated_lines_per_page: int | None = None


class BookMeasurement(V2Model):
    """Complete output of S2 subpixel measurement across a scanned book."""

    schema_version: str = "2.0"
    source_path: str
    source_sha256: str
    page_count: int = Field(ge=1)
    measured_pages: int = Field(ge=0)
    excluded_pages: list[int] = Field(default_factory=list)
    page_width_px: ScalarEstimate
    page_height_px: ScalarEstimate
    pdf_scale_hint_pt_per_px: float | None = None
    body_cluster: StyleClusterObs | None = None
    secondary_clusters: list[StyleClusterObs] = Field(default_factory=list)
    margins_odd: MarginParityObs | None = None
    margins_even: MarginParityObs | None = None
    lines_per_page: ScalarEstimate | None = None
    pages: list[PageMeasureObs] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# S3: Discrete publisher specification (M1)
# ---------------------------------------------------------------------------

class GridSpec(V2Model):
    body_style: str = "body"
    n_chars: int = Field(ge=1)
    m_lines: int | None = Field(default=None, ge=1)
    leading_rule: LeadingRule


class StyleV2(V2Model):
    role: str
    font_ref: str = "unassigned"
    size: SizeCode
    tracking_em: float = 0.0
    leading_rule: LeadingRule | None = None
    indent_em: float = 2.0
    align: Literal["justify", "left", "center", "right"] = "justify"


class BookSpecV2(V2Model):
    """Book-wide discrete typographic specification."""

    schema_version: str = "2.0"
    scale_pt_per_px: float = Field(gt=0)
    estimated_dpi: float = Field(gt=0)
    trim: TrimSpec | None = None
    grid: GridSpec
    margins_odd_pt: tuple[float, float] | None = None  # (left_pt, right_pt)
    margins_even_pt: tuple[float, float] | None = None
    punctuation_profile: Literal["founder-default", "indesign-cjk", "ctex"] = "founder-default"
    styles: dict[str, StyleV2] = Field(default_factory=dict)


class SpecScoreBreakdown(V2Model):
    """Component-wise negative log-likelihood + MDL bits for a spec hypothesis."""

    leading_nll: float = 0.0
    secondary_nll: float = 0.0
    grid_width_nll: float = 0.0
    trim_nll: float = 0.0
    scale_hint_nll: float = 0.0
    ink_ratio_nll: float = 0.0
    mdl_bits: float = 0.0
    total_cost: float = 0.0


class SpecHypothesis(V2Model):
    rank: int = Field(ge=1)
    spec: BookSpecV2
    breakdown: SpecScoreBreakdown
    implied_pitch_pt: float
    implied_leading_pt: float | None = None
    implied_width_chars: float | None = None
    implied_trim_mm: tuple[float, float]
    secondary_matches: list[dict[str, Any]] = Field(default_factory=list)


class SpecInversionResult(V2Model):
    """Output of S3 discrete specification inversion."""

    schema_version: str = "2.0"
    source_sha256: str
    identified: bool
    log_bayes_factor: float
    bf_threshold: float = 5.0
    best: SpecHypothesis
    top_candidates: list[SpecHypothesis] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# S7 & S8: Geometry field & Degradation model
# ---------------------------------------------------------------------------

class SimilarityTransform(V2Model):
    """Ideal page coordinates (bp) -> scan pixel coordinates (px)."""

    scale_px_per_pt: float = Field(gt=0)
    angle_deg: float = 0.0
    tx_px: float = 0.0
    ty_px: float = 0.0


class BSplineField(V2Model):
    """Low-frequency 2D cubic B-spline displacement field in scan pixels."""

    grid_nx: int = Field(default=5, ge=3)
    grid_ny: int = Field(default=7, ge=3)
    dx_px: list[list[float]]  # shape (grid_ny, grid_nx)
    dy_px: list[list[float]]  # shape (grid_ny, grid_nx)
    max_amplitude_px: float = Field(default=8.0, gt=0)


class GeometryField(V2Model):
    page_width_bp: float = Field(gt=0)
    page_height_bp: float = Field(gt=0)
    scan_width_px: int = Field(gt=0)
    scan_height_px: int = Field(gt=0)
    similarity: SimilarityTransform
    bspline: BSplineField | None = None


class DegradationParams(V2Model):
    """Forward print-scan degradation parameters (S8)."""

    sigma_px: float = Field(default=0.8, ge=0.0, le=6.0)
    delta_px: float = Field(default=0.0, ge=-2.0, le=3.0)
    ink_level: float = Field(default=25.0, ge=0.0, le=200.0)
    paper_level: float = Field(default=245.0, ge=100.0, le=255.0)
    noise_sigma: float = Field(default=3.0, ge=0.0, le=40.0)
    jpeg_quality: int | None = Field(default=None, ge=30, le=100)
    edge_samples: int = Field(default=0, ge=0)


# ---------------------------------------------------------------------------
# Deliverable: BookProgram (recompilable source)
# ---------------------------------------------------------------------------

class FontRef(V2Model):
    font_id: str
    kind: Literal["library", "reconstructed"] = "library"
    path: str | None = None
    sha256: str | None = None
    base_font_id: str | None = None
    coverage_count: int = 0


class BookException(V2Model):
    exception_id: str
    kind: str
    scope: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    dl_bits: float = Field(default=16.0, ge=0)
    evidence: dict[str, Any] = Field(default_factory=dict)


class BookProgram(V2Model):
    """Recompilable inverse-typesetting deliverable (L4)."""

    schema_version: str = "2.0"
    source_sha256: str
    spec: BookSpecV2
    degradation: DegradationParams | None = None
    fonts: list[FontRef] = Field(default_factory=list)
    content: dict[str, Any] = Field(default_factory=dict)
    layout: dict[str, Any] = Field(default_factory=dict)
    exceptions: list[BookException] = Field(default_factory=list)
