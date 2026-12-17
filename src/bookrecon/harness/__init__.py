"""Whole-book VLM reconstruction with lazy imports for the engine entry points."""

from typing import TYPE_CHECKING

from .table_builder import (
    StructuredTableSpec,
    TableCellSpec,
    emit_complex_table_typst,
    extract_complex_table_from_scan,
    repair_table_grid_deterministic,
    validate_table_grid,
)

if TYPE_CHECKING:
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


def __getattr__(name: str):
    # Layout analysis imports text_regions before the engine's layout metrics exist.
    if name not in __all__:
        raise AttributeError(name)
    from . import hierarchical_vlm

    value = getattr(hierarchical_vlm, name)
    globals()[name] = value
    return value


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
