"""BookRecon v6 Agent Harness Engineering layer.

Provides:
  1. `design_system`: Immutable book-wide `BookDesignSystem` & named `StyleToken` binding.
  2. `verifiers`: Fast deterministic mechanical linters (pdfplumber collisions, style-token purity,
     numbered-sequence completeness, math/OCR hygiene, red/blue ink diff analysis).
  3. `critic`: Independent Visual QA Critic (Generator != Judge) producing structured DefectReports.
  4. `agent`: Bounded Tool-Driven Repair Agent Loop (Zoom -> Patch -> Compile -> Verify) with `trace.jsonl`.
"""

from .agent import HarnessResult, run_harness_reconstruction_loop
from .critic import CriticVerdict, VisualDefect, run_visual_qa_critic
from .design_system import (
    BookDesignSystem,
    StyleToken,
    apply_design_system_to_book,
    bind_frame_to_token,
    build_book_design_system,
)
from .open_composer import (
    BandDriftMetric,
    BookDesignBlueprint,
    OpenHarnessResult,
    OpenPageTelemetry,
    infer_book_design_blueprint,
    run_open_ai_typst_harness,
)
from .verifiers import LintViolation, PageLintReport, build_red_blue_diff, verify_page

__all__ = [
    "BandDriftMetric",
    "BookDesignBlueprint",
    "BookDesignSystem",
    "CriticVerdict",
    "HarnessResult",
    "LintViolation",
    "OpenHarnessResult",
    "OpenPageTelemetry",
    "PageLintReport",
    "StyleToken",
    "VisualDefect",
    "apply_design_system_to_book",
    "bind_frame_to_token",
    "build_book_design_system",
    "build_red_blue_diff",
    "infer_book_design_blueprint",
    "run_harness_reconstruction_loop",
    "run_open_ai_typst_harness",
    "run_visual_qa_critic",
    "verify_page",
]
