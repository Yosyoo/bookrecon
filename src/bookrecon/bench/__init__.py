"""P0: BookRecon Bench (BRB v0) — third-party ground-truth benchmark & metrics."""

from .generator import (
    BRB_V0_SPECS,
    BenchmarkBookSpec,
    build_benchmark_book,
    build_brb_v0,
    extract_native_truth,
)
from .metrics import (
    evaluate_brb_p1,
    evaluate_degradation_recovery,
    evaluate_registration_roundtrip,
    evaluate_spec_inversion,
)
from .strict_eval import (
    StrictL4Report,
    StrictPageMetrics,
    evaluate_l4_strict,
)

__all__ = [
    "BRB_V0_SPECS",
    "BenchmarkBookSpec",
    "StrictL4Report",
    "StrictPageMetrics",
    "build_benchmark_book",
    "build_brb_v0",
    "evaluate_brb_p1",
    "evaluate_degradation_recovery",
    "evaluate_l4_strict",
    "evaluate_registration_roundtrip",
    "evaluate_spec_inversion",
    "extract_native_truth",
]
