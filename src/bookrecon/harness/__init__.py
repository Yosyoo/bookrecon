"""BookRecon v15 Whole-Book Hierarchy Constrained VLM Reconstruction Engine (`--engine hierarchy`)."""

from .hierarchical_vlm import (
    BookHierarchySpec,
    HierarchicalVLMResult,
    PageGeometrySpec,
    RelationalPageTelemetry,
    compile_book_theme_typst,
    enforce_page_hierarchy_constraints,
    infer_book_hierarchy_spec,
    run_hierarchical_vlm_harness,
)
from .table_builder import (
    StructuredTableSpec,
    TableCellSpec,
    emit_complex_table_typst,
    extract_complex_table_from_scan,
    repair_table_grid_deterministic,
    validate_table_grid,
)

__all__ = [
    "BookHierarchySpec",
    "HierarchicalVLMResult",
    "PageGeometrySpec",
    "RelationalPageTelemetry",
    "StructuredTableSpec",
    "TableCellSpec",
    "compile_book_theme_typst",
    "emit_complex_table_typst",
    "enforce_page_hierarchy_constraints",
    "extract_complex_table_from_scan",
    "infer_book_hierarchy_spec",
    "repair_table_grid_deterministic",
    "run_hierarchical_vlm_harness",
    "validate_table_grid",
]
