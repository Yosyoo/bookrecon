"""Exact PDF overflow measurement and linear-programming vertical budget solver (V17.3)."""

from __future__ import annotations

from pathlib import Path

import pdfplumber
from pydantic import BaseModel
from scipy.optimize import linprog

from .constraints import SolverParameterBounds


class OverflowMeasurement(BaseModel):
    """Quantified page-height usage and overflow span extracted directly from a compiled PDF."""

    page_count: int = 1
    overflow_pt: float = 0.0
    overflow_chars: int = 0
    first_page_height_pt: float = 0.0
    first_page_used_bottom_pt: float = 0.0
    first_page_slack_pt: float = 0.0


class VerticalBudgetSolution(BaseModel):
    """Result of solving a page's vertical height budget within allowable typography bounds."""

    feasible: bool
    leading_scale: float = 1.0
    block_gap_scale: float = 1.0
    predicted_height_pt: float = 0.0
    available_height_pt: float = 0.0
    residual_overflow_pt: float = 0.0
    reason: str = ""


def _page_ink_vertical_span(page: pdfplumber.page.Page) -> tuple[float, float, int]:
    """Return `(top_y, bottom_y, n_chars)` across chars, lines, rects, and curves on one PDF page."""
    tops: list[float] = []
    bots: list[float] = []
    chars = page.chars or []
    for ch in chars:
        if not str(ch.get("text", "")).strip():
            continue
        tops.append(float(ch["top"]))
        bots.append(float(ch["bottom"]))
    for coll in (page.lines, page.rects, page.curves):
        for obj in coll or []:
            t = float(obj.get("top", 0.0))
            b = float(obj.get("bottom", 0.0))
            if b > t:
                tops.append(t)
                bots.append(b)
    if not tops or not bots:
        return 0.0, 0.0, len(chars)
    return min(tops), max(bots), len(chars)


def measure_pdf_overflow_pt(
    pdf_path: str | Path,
    *,
    margin_top_pt: float = 0.0,
    margin_bottom_pt: float = 0.0,
) -> OverflowMeasurement:
    """Measure exact overflow height (in pt) on pages 2..N of a compiled single-page probe PDF.

    Enables progressive acceptance: reducing a 2-page overflow from 180pt down to 14pt is
    quantitatively measurable even before `page_count` drops from 2 to 1.
    """
    path = Path(pdf_path)
    if not path.is_file():
        return OverflowMeasurement(page_count=0, overflow_pt=0.0)

    with pdfplumber.open(str(path)) as pdf:
        n_pages = len(pdf.pages)
        if n_pages == 0:
            return OverflowMeasurement(page_count=0, overflow_pt=0.0)

        p0 = pdf.pages[0]
        p0_h = float(p0.height)
        _, p0_bot, _ = _page_ink_vertical_span(p0)
        usable_bot = max(0.0, p0_h - margin_bottom_pt)
        slack = max(0.0, usable_bot - p0_bot)

        if n_pages == 1:
            return OverflowMeasurement(
                page_count=1,
                overflow_pt=0.0,
                overflow_chars=0,
                first_page_height_pt=round(p0_h, 2),
                first_page_used_bottom_pt=round(p0_bot, 2),
                first_page_slack_pt=round(slack, 2),
            )

        overflow_pt = 0.0
        overflow_chars = 0
        for idx in range(1, n_pages):
            pg = pdf.pages[idx]
            pg_h = float(pg.height)
            top_y, bot_y, n_ch = _page_ink_vertical_span(pg)
            overflow_chars += n_ch
            if idx < n_pages - 1:
                # Full intermediate overflow page
                overflow_pt += max(0.0, pg_h - margin_top_pt - margin_bottom_pt)
            else:
                # Final overflow page: measure actual content vertical extent
                if bot_y > top_y:
                    # Include displacement below top margin so single spilled line measures >= ~12pt
                    span = max(bot_y - top_y, bot_y - margin_top_pt)
                    overflow_pt += max(0.0, span)
                elif n_ch > 0:
                    overflow_pt += 12.0

        return OverflowMeasurement(
            page_count=n_pages,
            overflow_pt=round(overflow_pt, 2),
            overflow_chars=overflow_chars,
            first_page_height_pt=round(p0_h, 2),
            first_page_used_bottom_pt=round(p0_bot, 2),
            first_page_slack_pt=round(slack, 2),
        )


def solve_vertical_budget(
    *,
    available_height_pt: float,
    line_count: int,
    linebox_pt: float,
    base_leading_pt: float,
    base_block_gaps_pt: float = 0.0,
    fixed_height_pt: float = 0.0,
    bounds: SolverParameterBounds | None = None,
) -> VerticalBudgetSolution:
    """Solve minimum-perturbation `(leading_scale, block_gap_scale)` to fit `available_height_pt`.

    Uses exact SciPy linear programming (`linprog`) minimizing `|a - 1| + 0.6 * |b - 1|` subject to:
      `fixed_height + line_count * (linebox + a * base_leading) + b * base_block_gaps <= available_height`
      with `a in leading_scale_bounds`, `b in block_gap_scale_bounds`.
    """
    b = bounds or SolverParameterBounds()
    avail = max(1.0, float(available_height_pt))
    n = max(0, int(line_count))
    l_coeff = n * max(0.0, float(base_leading_pt))
    g_coeff = max(0.0, float(base_block_gaps_pt))
    base_fixed = max(0.0, float(fixed_height_pt)) + n * max(0.0, float(linebox_pt))
    current_h = base_fixed + l_coeff + g_coeff

    if current_h <= avail:
        return VerticalBudgetSolution(
            feasible=True,
            leading_scale=1.0,
            block_gap_scale=1.0,
            predicted_height_pt=round(current_h, 2),
            available_height_pt=round(avail, 2),
            residual_overflow_pt=0.0,
            reason="already_within_budget",
        )

    lo_a, hi_a = b.leading_scale
    lo_g, hi_g = b.block_gap_scale
    min_h = base_fixed + lo_a * l_coeff + lo_g * g_coeff
    if min_h > avail + 1e-6:
        return VerticalBudgetSolution(
            feasible=False,
            leading_scale=round(lo_a, 4),
            block_gap_scale=round(lo_g, 4),
            predicted_height_pt=round(min_h, 2),
            available_height_pt=round(avail, 2),
            residual_overflow_pt=round(min_h - avail, 2),
            reason="exceeds_bounded_vertical_capacity",
        )

    # Variables: [a, b, dev_a, dev_b] where dev_a >= |a - 1|, dev_b >= |b - 1|
    # Minimize 1.0 * dev_a + 0.6 * dev_b
    c = [0.0, 0.0, 1.0, 0.6]
    A_ub = [
        [l_coeff, g_coeff, 0.0, 0.0],  # height <= avail - base_fixed
        [1.0, 0.0, -1.0, 0.0],  # a - dev_a <= 1
        [-1.0, 0.0, -1.0, 0.0],  # -a - dev_a <= -1
        [0.0, 1.0, 0.0, -1.0],  # b - dev_b <= 1
        [0.0, -1.0, 0.0, -1.0],  # -b - dev_b <= -1
    ]
    b_ub = [avail - base_fixed, 1.0, -1.0, 1.0, -1.0]
    var_bounds = [(lo_a, hi_a), (lo_g, hi_g), (0.0, None), (0.0, None)]

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=var_bounds, method="highs")
    if not res.success or res.x is None:
        return VerticalBudgetSolution(
            feasible=False,
            leading_scale=round(lo_a, 4),
            block_gap_scale=round(lo_g, 4),
            predicted_height_pt=round(min_h, 2),
            available_height_pt=round(avail, 2),
            residual_overflow_pt=round(max(0.0, min_h - avail), 2),
            reason="lp_solver_failed",
        )

    a_opt = round(float(res.x[0]), 4)
    g_opt = round(float(res.x[1]), 4)
    pred_h = base_fixed + a_opt * l_coeff + g_opt * g_coeff
    return VerticalBudgetSolution(
        feasible=True,
        leading_scale=a_opt,
        block_gap_scale=g_opt,
        predicted_height_pt=round(pred_h, 2),
        available_height_pt=round(avail, 2),
        residual_overflow_pt=round(max(0.0, pred_h - avail), 2),
        reason="lp_feasible_fit",
    )
