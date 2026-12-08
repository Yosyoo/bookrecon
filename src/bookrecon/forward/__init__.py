"""Forward print-scan optical & ink-spread degradation model (S8)."""

from .degrade import apply_degradation, estimate_degradation

__all__ = [
    "apply_degradation",
    "estimate_degradation",
]
