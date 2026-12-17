"""Stage 4: Deterministic typesetting constraint solver & Typst-verified parameter optimization (V17.3)."""

from .constraints import CandidateGuardResult, SolverParameterBounds, check_hard_constraints
from .grid_solver import GridFitSolution, solve_toc_or_grid_layout
from .typography_fit import (
    NormalizedEvalMetrics,
    TypesetCandidateEval,
    TypographyParams,
    TypographySolveResult,
    solve_page_typography_fit,
)
from .typst_loop import TypstSolveOutcome, solve_page_ir_with_real_typst
from .vertical_budget import (
    OverflowMeasurement,
    VerticalBudgetSolution,
    measure_pdf_overflow_pt,
    solve_vertical_budget,
)

__all__ = [
    "CandidateGuardResult",
    "GridFitSolution",
    "NormalizedEvalMetrics",
    "OverflowMeasurement",
    "SolverParameterBounds",
    "TypesetCandidateEval",
    "TypographyParams",
    "TypographySolveResult",
    "TypstSolveOutcome",
    "VerticalBudgetSolution",
    "check_hard_constraints",
    "measure_pdf_overflow_pt",
    "solve_page_ir_with_real_typst",
    "solve_page_typography_fit",
    "solve_toc_or_grid_layout",
    "solve_vertical_budget",
]
