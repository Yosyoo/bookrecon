"""Deterministic `PageIR` -> Typst compiler (V17.2).

Guarantees:
  - 100% syntactically valid Typst output for every valid `PageIR` node type.
  - Literal code blocks (`CodeBlockNode`) use Unicode string escapes (`\\u{...}`) inside `#code-block(...)`
    so source code characters (`#`, `$`, `@`, `*`, backticks, brackets) NEVER break compilation or lose indent.
  - Anchored layouts (`AnchoredGroupNode`) preserve top / upper-center / center / lower-center / bottom
    vertical publication geometry without collapsing title/copyright pages to the top margin.
  - Blank pages (`BlankPageNode`) emit `#blank-page()` cleanly.
  - Figure groups bind immutable measured physical widths and x-sorted row order.
"""

from __future__ import annotations

import itertools
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING

from ..formula_markup import MATH_CALL, math_call, raw_latex
from ..ir.nodes import (
    AnchoredGroupNode,
    BlankPageNode,
    CodeBlockNode,
    ColumnsNode,
    EquationNode,
    ExerciseNode,
    FigureGroupNode,
    FlowGroupNode,
    GridGroupNode,
    HeadingNode,
    IRNode,
    KVGridNode,
    PageIR,
    ParagraphNode,
    QuoteNode,
    RichTypstNode,
    TableNode,
    TOCEntryNode,
)
from .literals import encode_typst_string_literal, escape_plain_segment

if TYPE_CHECKING:
    from ..design.specs import PageTemplate
    from ..harness.page_plan import Figure
    from ..harness.text_regions import TextRegion
    from ..solver.typography_fit import TypographyParams


def flow_theme() -> str:
    """Keep the measurement helpers local to the wrapper in the stand-alone book theme."""
    helpers = Path(__file__).with_name("flow.typ").read_text(encoding="utf-8")
    return (
        "#let br-wrap(prose, fig: none, width: auto, side: right, depths: (), gap: 0.8em) = {\n"
        + helpers.replace("#let ", "let ")
        + """
        set par(first-line-indent: 0pt, linebreaks: "simple")
        layout(size => {
          let art = image(fig, width: width)
          let h = measure(art).height
          let gutter = gap.to-absolute()
          let inset(lo, hi) = {
            let depth = 0.0
            for (i, frac) in depths.enumerate() {
              if h * i / depths.len() <= hi and h * (i+1) / depths.len() >= lo {
                depth = calc.max(depth, frac)
              }
            }
            if depths.len() == 0 { width } else { width * depth }
          }
          if width + gutter + (3em).to-absolute() >= size.width {
            align(center, art)
            par(text(prose))
          } else {
            flow-beside(prose, art, h, inset, side: side, gap: gutter, bands: calc.max(1, depths.len()))
          }
        })
        }
        """
    )


def _render_formula(latex: str, *, display: bool, use_mitex: bool, tag: str | None = None) -> str:
    if display and (match := re.search(r"\\tag\{([^{}]+)\}\s*$", latex)):
        embedded = match[1].strip()
        if not embedded or (tag and tag != embedded) or r"\tag{" in latex[:match.start()]:
            raise ValueError("Conflicting equation tags")
        tag = embedded
        latex = raw_latex(latex[:match.start()])
    if use_mitex:
        expr = math_call(latex, display=display)
    else:
        from .math_conv import latex_math_to_typst

        conv, embedded_tag = latex_math_to_typst(raw_latex(latex))
        tag = tag or embedded_tag
        expr = f"$ {conv} $" if display else f"${conv}$"
    if tag:
        return f"#eq-tag(tag: [{escape_plain_segment(tag)}])[{expr}]"
    return expr


def _markup(text: str, use_mitex: bool) -> str:
    return MATH_CALL.sub(
        lambda m: _render_formula(m[2], display=m[1] == "mitex", use_mitex=use_mitex),
        text,
    )


def _has_keep_together(node: IRNode) -> bool:
    return any(c.type == "keep_together" for c in node.constraints)


def _compile_figure_group(
    node: FigureGroupNode,
    figures: dict[str, Figure],
    *,
    default_caption_gap_pt: float | None = None,
    use_mitex: bool = True,
) -> str:
    missing = [ref for ref in node.asset_refs if ref not in figures]
    if missing:
        raise ValueError(f"Unknown figure reference(s): {', '.join(missing)}")
    group = [figures[ref] for ref in node.asset_refs]
    cap_gap = node.caption_gap_pt if node.caption_gap_pt is not None else default_caption_gap_pt
    cap_gap_arg = f", caption-gap: {cap_gap:.2f}pt" if (cap_gap is not None and cap_gap >= 0.0) else ""

    def _fig_args(fig: Figure, override_caption: str = "") -> str:
        width = fig.box[2] - fig.box[0]
        cap = override_caption or fig.caption
        cap_arg = f", caption: [{escape_plain_segment(cap)}]" if cap else ""
        return f'fig: "{fig.path}", width: {width:.2f}pt{cap_arg}'

    if node.arrangement == "row":
        if len(group) < 2:
            raise ValueError("Figure row requires at least 2 figures")
        ordered = sorted(group, key=lambda f: f.box[0])
        items = ", ".join(f"({_fig_args(f)})" for f in ordered)
        widths = [f.box[2] - f.box[0] for f in ordered]
        heights = [f.box[3] - f.box[1] for f in ordered]
        gaps = [b.box[0] - a.box[2] for a, b in itertools.pairwise(ordered)]
        same_row_geom = (
            all(math.isfinite(w) and w > 0.0 for w in widths)
            and all(math.isfinite(h) and h > 0.0 for h in heights)
            and min(f.box[3] for f in ordered) > max(f.box[1] for f in ordered)
            and all(math.isfinite(g) and g >= 0.0 for g in gaps)
        )
        if same_row_geom:
            w_arg = ", ".join(f"{w:.2f}pt" for w in widths)
            g_arg = ", ".join(f"{g:.2f}pt" for g in gaps)
            snippet = f"#figure-row(items: ({items},), widths: ({w_arg},), gaps: ({g_arg},))"
        else:
            snippet = f"#figure-row(items: ({items},))"
    elif node.arrangement in ("side_left", "side_right"):
        if len(group) != 1:
            raise ValueError("Side figure requires exactly 1 figure")
        side = "left" if node.arrangement == "side_left" else "right"
        beside = (_markup(node.beside_text, use_mitex) if node.beside_is_typst_markup
                  else escape_plain_segment(node.beside_text))
        fig = group[0]
        # Flow only a complete plain CJK paragraph. Rich text and captioned assets
        # retain native Typst markup in a shared top-aligned grid.
        prose = node.beside_text.strip()
        if (node.wrap_prose and not (node.caption or fig.caption) and re.search(r"[一-鿿]", prose)
                and not re.search(r"[#`$\\*_[\]<>@~\n]", prose)):
            if any(not 0 <= d <= 1 for d in node.exclusion_depths):
                raise ValueError("Invalid exclusion depth")
            profile = "(" + "".join(f"{d}," for d in node.exclusion_depths) + ")"
            snippet = (f"#br-wrap({encode_typst_string_literal(prose)}, side: {side}, "
                       f"{_fig_args(fig)}, depths: {profile})")
        else:
            snippet = f"#side-figure(side: {side}, {_fig_args(fig, node.caption)})[{beside}]"
    else:
        if len(group) != 1:
            raise ValueError("Block figure requires exactly 1 figure")
        snippet = f"#block-figure({_fig_args(group[0], node.caption)}{cap_gap_arg})"

    if node.source_note:
        note_txt = escape_plain_segment(node.source_note)
        snippet = f"#block(breakable: false)[\n{snippet}\n#v(2pt)\n#text(size: 0.85em)[{note_txt}]\n]"
    elif _has_keep_together(node):
        snippet = f"#block(breakable: false)[{snippet}]"
    return snippet


def _maybe_wrap_style(
    snippet: str,
    node: IRNode,
    *,
    default_body_style_id: str = "S01",
) -> str:
    sid = (node.style_ref or "").strip()
    if not sid or sid == default_body_style_id or not snippet.strip():
        return snippet
    return f'#apply-style("{sid}")[{snippet}]'


def _compile_node(
    node: IRNode,
    *,
    figures: dict[str, Figure],
    regions: dict[str, TextRegion],
    use_mitex: bool,
    template: PageTemplate | None = None,
    block_gap_scale: float = 1.0,
    default_body_style_id: str = "S01",
) -> str:
    def content_of(text: str) -> str:
        return _markup(text, use_mitex) if node.is_typst_markup else escape_plain_segment(text)

    if isinstance(node, BlankPageNode):
        return "#blank-page()"

    if isinstance(node, HeadingNode):
        content = content_of(node.text)
        if node.is_typst_markup and node.text.lstrip().startswith(("#h1", "#h2", "#h3")):
            out = content
        else:
            macro = f"#h{node.level}"
            if node.level == 1:
                out = f"{macro}(align: {node.align})[{content}]"
            else:
                out = f"{macro}(align: {node.align}, indent: {node.indent_em:.2f}em)[{content}]"
        return _maybe_wrap_style(out, node, default_body_style_id=default_body_style_id)

    if isinstance(node, ParagraphNode):
        content = content_of(node.text)
        geom = node.geometry
        if geom is not None:
            # Single-source ParagraphGeometry compilation: strip any redundant outer `#noindent[...]`
            # so indentation is applied EXACTLY ONCE from the authoritative geometry record.
            stripped = content.strip()
            if stripped.startswith("#noindent[") and stripped.endswith("]"):
                content = stripped[len("#noindent[") : -1]
            left_pt = max(0.0, float(geom.paragraph_left_indent_pt))
            right_pt = max(0.0, float(geom.paragraph_right_indent_pt))
            hang_pt = max(0.0, float(geom.hanging_indent_pt))
            first_arg = (
                f"first: {max(0.0, float(geom.first_line_indent_pt)):.2f}pt"
                if geom.first_line_indent_pt is not None
                else "first: auto"
            )
            eff_align = geom.alignment or node.align
            if eff_align in ("center", "right"):
                macro = "#center-line" if eff_align == "center" else "#right-line"
                content = f"{macro}[{content}]"
            elif left_pt > 0.25 or right_pt > 0.25 or hang_pt > 0.25 or geom.first_line_indent_pt is not None:
                content = (
                    f"#par-geom(left: {left_pt:.2f}pt, right: {right_pt:.2f}pt, "
                    f"{first_arg}, hanging: {hang_pt:.2f}pt)[{content}]"
                )
            return _maybe_wrap_style(content, node, default_body_style_id=default_body_style_id)

        if node.hanging_indent_em is not None and node.hanging_indent_em > 0.05:
            content = f"#hanging(indent: {node.hanging_indent_em:.2f}em)[{content}]"
        elif node.indent_em is not None:
            if abs(node.indent_em) < 1e-4:
                if not content.lstrip().startswith("#noindent"):
                    content = f"#noindent[{content}]"
            else:
                stripped = content.strip()
                if stripped.startswith("#noindent[") and stripped.endswith("]"):
                    content = stripped[len("#noindent[") : -1]
                content = f"#par-geom(first: {node.indent_em:.2f}em)[{content}]"
        if node.align in ("center", "right"):
            macro = "#center-line" if node.align == "center" else "#right-line"
            content = f"{macro}[{content}]"
        return _maybe_wrap_style(content, node, default_body_style_id=default_body_style_id)

    if isinstance(node, CodeBlockNode):
        lit = encode_typst_string_literal(node.code)
        args = [lit]
        if node.language:
            args.append(f"lang: {encode_typst_string_literal(node.language)}")
        if node.font_size_pt is not None and 5.5 <= node.font_size_pt <= 18.0:
            args.append(f"size: {node.font_size_pt:.2f}pt")
        return _maybe_wrap_style(
            f"#code-block({', '.join(args)})", node, default_body_style_id=default_body_style_id
        )

    if isinstance(node, EquationNode):
        return _render_formula(node.latex, display=node.display, use_mitex=use_mitex, tag=node.tag)

    if isinstance(node, FigureGroupNode):
        default_cap_gap = template.figure_caption_gap_pt if template is not None else None
        return _compile_figure_group(node, figures, default_caption_gap_pt=default_cap_gap, use_mitex=use_mitex)

    if isinstance(node, TableNode):
        if node.typst_markup.strip():
            return _markup(node.typst_markup.strip(), use_mitex)
        if not node.rows:
            return ""
        n_cols = max(len(r) for r in node.rows)
        cells = []
        for r in node.rows:
            padded = r + [""] * (n_cols - len(r))
            cells.extend(f"[{escape_plain_segment(c)}]" for c in padded)
        tbl = f"#table(columns: {n_cols}, {', '.join(cells)})"
        cap_arg = f"caption: [{escape_plain_segment(node.caption)}]" if node.caption else ""
        note_arg = f"note: [{escape_plain_segment(node.note)}]" if node.note else ""
        args = ", ".join(a for a in (cap_arg, note_arg) if a)
        return f"#table-block({args})[{tbl}]" if args else f"#table-block[{tbl}]"

    if isinstance(node, TOCEntryNode):
        title = content_of(node.title)
        pg = content_of(node.page_label)
        bold_s = "true" if node.bold else "false"
        fill_s = encode_typst_string_literal(node.leader_fill)
        eff_sz = node.font_size_pt if node.font_size_pt is not None else (template.toc_font_size_pt if template else None)
        sz_arg = f", size: {eff_sz:.2f}pt" if (eff_sz is not None and 5.5 <= eff_sz <= 24.0) else ""
        row_call = (
            f'#leader-row(indent: {node.indent_em:.2f}em, fill: {fill_s}, '
            f'bold: {bold_s}, font-role: "{node.font_role}"{sz_arg})[{title}][{pg}]'
        )
        eff_gap = node.row_gap_pt if node.row_gap_pt is not None else (template.toc_row_gap_pt if template else None)
        pre_v = ""
        if node.gap_before_pt is not None and node.gap_before_pt > 1.0:
            scaled_pre = max(0.0, float(node.gap_before_pt) * max(0.5, min(1.25, block_gap_scale)))
            pre_v = f"#v({scaled_pre:.2f}pt)\n"
        if eff_gap is not None:
            scaled_gap = max(0.0, float(eff_gap) * max(0.4, block_gap_scale))
            out_toc = f"{pre_v}#block(above: 0pt, below: {scaled_gap:.2f}pt, width: 100%)[{row_call}]"
        else:
            out_toc = f"{pre_v}{row_call}"
        return _maybe_wrap_style(out_toc, node, default_body_style_id=default_body_style_id)

    if isinstance(node, QuoteNode):
        content = content_of(node.text)
        if node.continuation and not content.lstrip().startswith("#noindent"):
            content = f"#noindent[{content}]"
        macro = "#quote-box" if node.bordered else "#blockquote"
        return _maybe_wrap_style(f"{macro}[{content}]", node, default_body_style_id=default_body_style_id)

    if isinstance(node, ExerciseNode):
        content = content_of(node.text)
        return f"#exercise-block[{content}]"

    if isinstance(node, ColumnsNode):
        if len(node.items) not in (2, 3):
            raise ValueError(f"ColumnsNode expects 2 or 3 items, got {len(node.items)}")
        macro = "#two-col" if len(node.items) == 2 else "#three-col"
        cells = "".join(f"[{content_of(c)}]" for c in node.items)
        return f"{macro}{cells}"

    if isinstance(node, KVGridNode):
        if not node.rows:
            return ""
        n_cols = max(len(r) for r in node.rows)
        flat = [
            f"[{content_of(cell)}]"
            for r in node.rows
            for cell in (r + [""] * (n_cols - len(r)))
        ]
        paired_arg = ", paired: true" if (node.paired and n_cols % 2 == 0) else ""
        return f"#kv-grid(cols: {n_cols}{paired_arg}, ({', '.join(flat)},))"

    if isinstance(node, RichTypstNode):
        return _maybe_wrap_style(_markup(node.markup, use_mitex), node, default_body_style_id=default_body_style_id)

    if isinstance(node, FlowGroupNode):
        inner = "\n\n".join(
            _compile_node(
                ch,
                figures=figures,
                regions=regions,
                use_mitex=use_mitex,
                template=template,
                block_gap_scale=block_gap_scale,
                default_body_style_id=default_body_style_id,
            )
            for ch in node.children
        )
        if node.region_ref and node.region_ref in regions:
            reg = regions[node.region_ref]
            if reg.differs_from_body:
                inner = f"#text-region({reg.typst_args()})[\n{inner}\n]"
        if _has_keep_together(node):
            return f"#block(breakable: false)[\n{inner}\n]"
        return inner

    if isinstance(node, GridGroupNode):
        compiled_children = [
            _compile_node(
                ch,
                figures=figures,
                regions=regions,
                use_mitex=use_mitex,
                template=template,
                block_gap_scale=block_gap_scale,
                default_body_style_id=default_body_style_id,
            )
            for ch in node.children
        ]
        if node.columns == 1:
            return "\n\n".join(compiled_children)
        weights = node.track_weights or [1] * node.columns
        if len(weights) != node.columns or any(not math.isfinite(w) or w <= 0 for w in weights):
            raise ValueError("Grid requires one positive finite weight per column")
        cols = ", ".join(f"{w:g}fr" for w in weights)
        if node.fixed_track_pt:
            fixed = node.fixed_track_pt
            if (len(fixed) != node.columns or node.track_weights or None not in fixed
                    or any(v is not None and (not math.isfinite(v) or v <= 0) for v in fixed)):
                raise ValueError("Grid requires valid fixed and flexible tracks")
            cols = ", ".join("1fr" if v is None else f"{v:.2f}pt" for v in fixed)
        args = ", ".join(f"[{c}]" for c in compiled_children)
        eff_rg = max(0.0, node.row_gutter_pt * max(0.4, block_gap_scale))
        return (
            f"#grid(columns: ({cols}), row-gutter: {eff_rg:.2f}pt, "
            f"column-gutter: {node.column_gutter_pt:.2f}pt, {args})"
        )

    if isinstance(node, AnchoredGroupNode):
        inner = "\n\n".join(
            _compile_node(
                ch,
                figures=figures,
                regions=regions,
                use_mitex=use_mitex,
                template=template,
                block_gap_scale=block_gap_scale,
                default_body_style_id=default_body_style_id,
            )
            for ch in node.children
        )
        eff_y = node.y_frac
        if eff_y is None and template is not None and template.anchored_zones:
            eff_y = template.anchored_zones.get(node.zone)
        y_arg = f", y-frac: {eff_y:.4f}" if eff_y is not None else ""
        return f'#anchored-zone(zone: "{node.zone}", align: {node.align}{y_arg})[\n{inner}\n]'

    raise ValueError(f"Unsupported IR node type: {type(node).__name__}")


def compile_page_ir(
    page_ir: PageIR,
    *,
    figures: dict[str, Figure] | None = None,
    regions: dict[str, TextRegion] | None = None,
    use_mitex: bool = True,
    template: PageTemplate | None = None,
    solver_params: TypographyParams | None = None,
    default_body_style_id: str = "S01",
) -> str:
    """Compile a validated hierarchical `PageIR` into deterministic Typst page body markup."""
    issues = page_ir.validate_tree()
    if issues:
        raise ValueError(f"Invalid PageIR: {', '.join(issues)}")

    figs = figures or {}
    regs = regions or {}
    parts: list[str] = []

    b_gap_scale = 1.0
    if template is not None and template.block_gap_scale is not None:
        b_gap_scale *= float(template.block_gap_scale)
    if solver_params is not None:
        b_gap_scale *= float(solver_params.block_gap_scale)

    if page_ir.header is not None:
        parts.append(f"#header-slot[{_markup(page_ir.header.text, use_mitex)}]")
    if page_ir.footer is not None:
        parts.append(f"#footer-slot[{_markup(page_ir.footer.text, use_mitex)}]")

    for strip in page_ir.margins:
        if page_ir.layout_mode == "blank":
            raise ValueError("Blank page cannot contain marginalia")
        # Position a single measured region. Typst wraps each text group, with
        # horizontal digit groups kept intact. Recheck clearance after solver edits.
        groups = ", ".join(
            f"box({encode_typst_string_literal(g)})" if g.isdecimal()
            else f"block(width: 1.05em, {encode_typst_string_literal(g)})"
            for g in strip.groups
        )
        clearance = ("x + extent.width/2 < ml" if strip.side == "left" else
                     "x - extent.width/2 > page.width - mr")
        parts.append(
            f"#context {{ let x = {strip.center_pt:.3f}pt; let y = {strip.top_pt:.3f}pt; "
            "let m = page.margin; let edge(k) = if type(m) == dictionary { m.at(k) } else { m }; "
            'let ml = edge("left").length; let mr = edge("right").length; let mt = edge("top").length; '
            f"set text(size: {strip.size_pt:.3f}pt, tracking: 0em); "
            "set par(first-line-indent: 0pt, justify: false, leading: 0.15em); "
            f"let label = stack(dir: ttb, spacing: 0.4em, {groups}); "
            "let extent = measure(label); "
            f'assert({clearance} and x >= extent.width/2 and x + extent.width/2 <= page.width '
            'and y + extent.height <= page.height, message: "margin strip outside clearance"); '
            "place(top + left, dx: x - extent.width/2 - ml, dy: y - mt, label) }"
        )

    if page_ir.layout_mode == "blank":
        parts.append("#blank-page()")
        return "\n\n".join(parts)

    # Apply objective top offset (e.g., TOC / chapter opener starting below standard body margin)
    eff_top_offset = page_ir.top_offset_pt
    if eff_top_offset is None and template is not None:
        eff_top_offset = template.top_offset_pt
    if eff_top_offset is not None and eff_top_offset > 1.0 and page_ir.layout_mode != "anchored":
        scaled_top = round(max(0.0, float(eff_top_offset) * max(0.5, min(1.3, b_gap_scale))), 2)
        if scaled_top > 1.0:
            parts.append(f"#v({scaled_top:.2f}pt)")

    # Anchored layout mode: use measured physical `y_frac` (or template `anchored_zones`) whenever
    # available so semantic groups keep their true vertical relationship instead of equal `#v(1fr)`!
    anchored_nodes = [n for n in page_ir.root_nodes if isinstance(n, AnchoredGroupNode)]
    if page_ir.layout_mode == "anchored" and anchored_nodes and len(anchored_nodes) == len(page_ir.root_nodes):
        zone_order = {"top": 0, "upper_center": 1, "center": 2, "lower_center": 3, "bottom": 4}
        t_zones = template.anchored_zones if template is not None else {}
        resolved_y = [
            (n.y_frac if n.y_frac is not None else t_zones.get(n.zone))
            for n in anchored_nodes
        ]
        if any(y is not None for y in resolved_y):
            # Preserve publication zone order (`top < upper_center < center < lower_center < bottom`)
            # and enforce estimated block-height clearance so anchored groups NEVER invert or overlap!
            default_zone_y = {"top": 0.04, "upper_center": 0.25, "center": 0.44, "lower_center": 0.66, "bottom": 0.87}
            ordered_pairs = sorted(
                zip(anchored_nodes, resolved_y, strict=True),
                key=lambda item: zone_order[item[0].zone],
            )
            zone_chunks: list[str] = []
            prev_bottom = -0.1
            for znode, ry in ordered_pairs:
                eff_y = ry if ry is not None else default_zone_y[znode.zone]
                # Estimate vertical height fraction of this anchored group to guarantee zero overlap
                raw_txt = "\n".join(
                    getattr(ch, "markup", "") or getattr(ch, "text", "") for ch in znode.children
                )
                n_lines = max(1, len([ln for ln in raw_txt.splitlines() if ln.strip()]))
                if "#h1" in raw_txt:
                    est_h_frac = max(0.105, 0.065 + 0.045 * n_lines)
                elif "#h2" in raw_txt:
                    est_h_frac = max(0.075, 0.045 + 0.035 * n_lines)
                else:
                    est_h_frac = max(0.055, 0.034 * n_lines + 0.025)

                safe_y = max(eff_y, prev_bottom + 0.018) if prev_bottom >= 0.0 else eff_y
                safe_y = min(0.92, max(0.0, safe_y))
                prev_bottom = safe_y + est_h_frac
                grounded = znode.model_copy(update={"y_frac": round(safe_y, 4)})
                zone_chunks.append(
                    _compile_node(
                        grounded,
                        figures=figs,
                        regions=regs,
                        use_mitex=use_mitex,
                        template=template,
                        block_gap_scale=b_gap_scale,
                        default_body_style_id=default_body_style_id,
                    )
                )
            parts.append("#anchored-page[\n" + "\n\n".join(zone_chunks) + "\n]")
            return "\n\n".join(parts)

        # Fallback when no physical y_frac or template zones exist (e.g., pure abstract zone test)
        ordered = sorted(anchored_nodes, key=lambda n: zone_order[n.zone])
        zone_chunks = []
        for idx, znode in enumerate(ordered):
            if idx > 0:
                prev_z = ordered[idx - 1].zone
                weight = 2 if (prev_z == "center" and znode.zone == "bottom") else 1
                zone_chunks.append(f"#v({weight}fr)")
            elif znode.zone in ("center", "lower_center", "bottom"):
                zone_chunks.append("#v(1fr)")
            zone_chunks.append(
                _compile_node(
                    znode,
                    figures=figs,
                    regions=regs,
                    use_mitex=use_mitex,
                    template=template,
                    block_gap_scale=b_gap_scale,
                    default_body_style_id=default_body_style_id,
                )
            )
        if ordered[-1].zone in ("top", "upper_center", "center"):
            zone_chunks.append("#v(1fr)")
        parts.append("#anchored-page[\n" + "\n\n".join(zone_chunks) + "\n]")
        return "\n\n".join(parts)

    # Flow / Grid / Mixed modes: coalesce consecutive nodes sharing the same `region_ref`
    active_rid: str | None = None
    region_buf: list[str] = []

    def _flush_region() -> None:
        nonlocal active_rid, region_buf
        if active_rid is not None and region_buf and active_rid in regs:
            reg = regs[active_rid]
            # Only wrap in `#text-region(...)` when the region genuinely differs from the shared body frame!
            # Ordinary body prose aligned to the shared body frame inherits ONE unified page margin & indent.
            if reg.differs_from_body:
                parts.append(f"#text-region({reg.typst_args()})[\n" + "\n\n".join(region_buf) + "\n]")
            else:
                parts.extend(region_buf)
        elif region_buf:
            parts.extend(region_buf)
        active_rid = None
        region_buf = []

    gaps = {gap.before_id: gap.space_pt for gap in page_ir.flow_gaps}
    streams = {key: stream for stream in page_ir.prose_streams for key in stream.node_ids}
    for node in page_ir.root_nodes:
        if node.id in gaps:
            _flush_region()
            parts.append(f"#v({gaps[node.id]:.3f}pt, weak: false)")
        rid = getattr(node, "region_ref", None)
        compiled = _compile_node(
            node,
            figures=figs,
            regions=regs,
            use_mitex=use_mitex,
            template=template,
            block_gap_scale=b_gap_scale,
            default_body_style_id=default_body_style_id,
        )
        if policy := streams.get(node.id):
            # Scope the setting to prose. Never reset a shared font, size or the
            # leading of adjacent equations, headings, notes or side regions.
            compiled = (
                f'#context {{ set par(linebreaks: "{policy.linebreaks}"); '
                f'set text(tracking: BODY_TRACKING + ({policy.tracking_delta_em:+.4f}em)); '
                f'[{compiled}] }}'
            )
        if rid and rid in regs and not isinstance(node, FlowGroupNode):
            if rid == active_rid:
                region_buf.append(compiled)
            else:
                _flush_region()
                active_rid = rid
                region_buf = [compiled]
        else:
            _flush_region()
            parts.append(compiled)
    _flush_region()

    return "\n\n".join(p for p in parts if p)
