"""Typed objective evidence models with provenance, confidence, and uncertainty bounds."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field

ExperimentMode = Literal[
    "real_e2e",
    "frozen_theme_retest",
    "historical_replay",
    "manual_structure_replay",
    "synthetic_protocol",
    "diagnostic_only",
]

FailureScope = Literal["book", "template", "page", "region", "solver", "compiler", "vlm"]
FailureCategory = Literal[
    "empty_response",
    "truncated",
    "protocol_error",
    "invalid_reference",
    "compile_error",
    "overflow",
    "content_loss",
    "figure_missing",
    "table_missing",
    "formula_missing",
    "geometry_drift",
    "font_mismatch",
    "template_mismatch",
    "raster_leak",
    "diagnostic_fallback",
]


class CandidateValue(BaseModel):
    """One ranked candidate for a discrete or continuous property backed by objective evidence."""

    value: Any
    confidence: float = Field(ge=0.0, le=1.0)
    source: str
    support_count: int = Field(default=1, ge=0)


EvidenceProvenanceKind = Literal[
    "measured",
    "statistical",
    "model_inferred",
    "default",
    "fallback",
]

PageReconstructionStatus = Literal[
    "verified",
    "reconstructed",
    "review_required",
    "diagnostic",
    "failed",
]


class EvidenceValue(BaseModel):
    """Measured or estimated scalar/categorical parameter carrying provenance and allowable bounds.

    Early-stage measurements stay unlocked with explicit bounds until supported by sufficient
    independent evidence (`should_lock`), preventing premature mis-locking of page width or pitch.
    """

    value: Any
    unit: str = ""
    source: str
    provenance_kind: EvidenceProvenanceKind = "measured"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    lower_bound: float | None = None
    upper_bound: float | None = None
    candidates: list[CandidateValue] = Field(default_factory=list)
    support_count: int = Field(default=1, ge=0)
    page_id: int | None = None
    region_id: str | None = None
    extractor_version: str = "17.0"
    applicable_scope: Literal["book", "template", "page", "region"] = "book"
    locked: bool = False

    def should_lock(self, *, min_confidence: float = 0.82, min_support: int = 3) -> bool:
        """Return True only when independent support and confidence justify locking this value."""
        return self.confidence >= min_confidence and self.support_count >= min_support

    def allowable_range(self, *, fallback_rel: float = 0.06) -> tuple[float, float] | None:
        """Return `(lo, hi)` numeric search bounds for solver optimization."""
        if not isinstance(self.value, (int, float)) or not math.isfinite(float(self.value)):
            return None
        val = float(self.value)
        if self.lower_bound is not None and self.upper_bound is not None:
            lo = min(self.lower_bound, self.upper_bound)
            hi = max(self.lower_bound, self.upper_bound)
            return (lo, hi)
        if self.locked:
            return (val, val)
        # Wider uncertainty interval when confidence is lower.
        scale = fallback_rel * (1.0 + max(0.0, 1.0 - self.confidence))
        delta = abs(val) * scale if val != 0.0 else fallback_rel
        lo = self.lower_bound if self.lower_bound is not None else val - delta
        hi = self.upper_bound if self.upper_bound is not None else val + delta
        return (min(lo, hi), max(lo, hi))

    def clamp(self, proposal: float) -> float:
        """Clamp a numeric proposal inside this evidence value's allowable range."""
        bounds = self.allowable_range()
        if bounds is None:
            return proposal
        return max(bounds[0], min(bounds[1], proposal))


class RegionEvidence(BaseModel):
    """Objective physical and visual evidence for one candidate region on a scanned page."""

    region_id: str
    bbox_frac: tuple[float, float, float, float]
    bbox_bp: tuple[float, float, float, float]
    text_lines: int = 0
    geometry: dict[str, EvidenceValue] = Field(default_factory=dict)
    role_candidates: list[CandidateValue] = Field(default_factory=list)
    font_candidates: list[CandidateValue] = Field(default_factory=list)
    sample_text: str = ""
    asset_ref: str | None = None

    def top_role(self) -> tuple[str, float]:
        if not self.role_candidates:
            return ("unknown", 0.0)
        best = max(self.role_candidates, key=lambda c: c.confidence)
        return (str(best.value), float(best.confidence))


class PageEvidence(BaseModel):
    """Unified Stage 0 objective evidence snapshot for a single physical PDF page."""

    page_number: int
    width_bp: float
    height_bp: float
    dpi: float = 144.0
    ink_ratio: float = 0.0
    is_blank_candidate: bool = False
    regions: list[RegionEvidence] = Field(default_factory=list)
    measurements: dict[str, EvidenceValue] = Field(default_factory=dict)
    ocr_line_count: int = 0
    layout_box_count: int = 0
    formula_count: int = 0
    table_count: int = 0
    figure_count: int = 0
    char_boxes_measured: bool = False


class FailureRecord(BaseModel):
    """Structured per-page failure record isolating diagnostic fallbacks from real reconstructions."""

    page_number: int | None = None
    stage: str
    scope: FailureScope
    category: FailureCategory
    code: str
    blocking: bool = True
    is_diagnostic_fallback: bool = False
    detail: str = ""
    metrics: dict[str, Any] = Field(default_factory=dict)


class BookProjectManifest(BaseModel):
    """Versioned book-level project manifest controlling selective evidence reuse and invalidation."""

    schema_version: str = "17.0"
    source_pdf: str
    source_sha256: str
    total_pages: int = 0
    experiment_mode: ExperimentMode = "real_e2e"
    module_versions: dict[str, str] = Field(default_factory=dict)
    design_version: str | None = None
    created_at_utc: str = ""
    updated_at_utc: str = ""
