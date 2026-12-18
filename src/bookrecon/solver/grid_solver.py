"""Grid and TOC row-pitch / column-width constraint solver (V17.3)."""

from __future__ import annotations

from pydantic import BaseModel

from .constraints import SolverParameterBounds
from .vertical_budget import solve_vertical_budget


class GridFitSolution(BaseModel):
    """Solved row spacing and column budget for TOC, index, or structured multi-column pages."""

    feasible: bool
    row_pitch_pt: float
    row_leading_pt: float
    row_gap_pt: float
    column_widths_pt: list[float]
    residual_overflow_pt: float = 0.0
    reason: str = ""


def solve_toc_or_grid_layout(
    *,
    available_width_pt: float,
    available_height_pt: float,
    row_count: int,
    linebox_pt: float,
    base_leading_pt: float,
    base_row_gap_pt: float = 2.0,
    columns: int = 1,
    column_gutter_pt: float = 14.0,
    column_ratios: list[float] | None = None,
    bounds: SolverParameterBounds | None = None,
    single_line_rows: bool = True,
) -> GridFitSolution:
    """Solve exact column widths and vertical row pitch for a TOC or grid-mode page.

    When `single_line_rows=True` (each TOC entry is a single-line `#block(below: row_gap)`),
    Typst does NOT add `base_leading_pt` between blocks — row height is strictly
    `linebox_pt + row_gap_pt`, eliminating double-counting that previously crushed TOC spacing!
    """
    cols = max(1, int(columns))
    net_w = max(40.0, float(available_width_pt) - (cols - 1) * max(0.0, float(column_gutter_pt)))
    if column_ratios and len(column_ratios) == cols and sum(column_ratios) > 0:
        s = float(sum(column_ratios))
        col_widths = [round(net_w * float(r) / s, 2) for r in column_ratios]
    else:
        col_widths = [round(net_w / cols, 2)] * cols

    rows_per_col = max(1, (max(1, int(row_count)) + cols - 1) // cols)
    total_gaps = max(0, rows_per_col - 1) * max(0.0, float(base_row_gap_pt))
    eff_lead = 0.0 if single_line_rows else max(0.0, float(base_leading_pt))

    vb = solve_vertical_budget(
        available_height_pt=available_height_pt,
        line_count=rows_per_col,
        linebox_pt=linebox_pt,
        base_leading_pt=eff_lead,
        base_block_gaps_pt=total_gaps,
        bounds=bounds,
    )
    solved_lead = round(base_leading_pt * vb.leading_scale, 3)
    solved_gap = round(base_row_gap_pt * vb.block_gap_scale, 3)
    row_pitch = round(linebox_pt + (0.0 if single_line_rows else solved_lead) + solved_gap, 3)

    return GridFitSolution(
        feasible=vb.feasible,
        row_pitch_pt=row_pitch,
        row_leading_pt=solved_lead,
        row_gap_pt=solved_gap,
        column_widths_pt=col_widths,
        residual_overflow_pt=vb.residual_overflow_pt,
        reason=vb.reason,
    )
