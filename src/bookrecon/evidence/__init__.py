"""Unified objective evidence layer (V17.0) with uncertainty bounds and reusable book-level caching."""

from .models import (
    BookProjectManifest,
    CandidateValue,
    EvidenceProvenanceKind,
    EvidenceValue,
    ExperimentMode,
    FailureCategory,
    FailureRecord,
    FailureScope,
    PageEvidence,
    PageReconstructionStatus,
    RegionEvidence,
)
from .store import BookEvidenceStore, CacheArtifactKind

__all__ = [
    "BookEvidenceStore",
    "BookProjectManifest",
    "CacheArtifactKind",
    "CandidateValue",
    "EvidenceProvenanceKind",
    "EvidenceValue",
    "ExperimentMode",
    "FailureCategory",
    "FailureRecord",
    "FailureScope",
    "PageEvidence",
    "PageReconstructionStatus",
    "RegionEvidence",
]
