"""Adapters converting model-selected `PagePlan` records into hierarchical `PageIR` trees
with objective scan-geometry grounding for anchored groups and structured TOC rows."""

from __future__ import annotations

import itertools
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Any, Literal

from .nodes import (
    AnchoredGroupNode,
    AnchorZone,
    BlankPageNode,
    CodeBlockNode,
    ColumnsNode,
    EquationNode,
    ExerciseNode,
    FigureGroupNode,
    FlowGroupNode,
    FooterSlotNode,
    GridGroupNode,
    HeaderSlotNode,
    HeadingNode,
    IRNode,
    KVGridNode,
    PageIR,
    ParagraphNode,
    RichTypstNode,
    TableNode,
    TOCEntryNode,
)
from .spatial import fragment_tracks, measured_tracks
from .spatial import norm_tokens as _norm_tokens

if TYPE_CHECKING:
    from ..design.specs import PageTemplate
    from ..design.style_discovery import StyleDictionary
    from ..harness.page_plan import PagePlan

_ANCHOR_ROLE_MAP: dict[str, AnchorZone] = {
    "anchored-top": "top",
    "anchored-upper": "upper_center",
    "anchored-center": "center",
    "anchored-lower": "lower_center",
    "anchored-bottom": "bottom",
}

_RE_LEADER_ROW = re.compile(
    r"^#leader-row(?:\(([^)]*)\))?\[([^\]]*)\]\[([^\]]*)\]\s*$"
)


def _ground_anchored_geometry(
    block_text: str,
    zone: AnchorZone,
    *,
    source_page: dict[str, Any] | None,
    margin_left_pt: float,
    margin_right_pt: float,
    margin_top_pt: float,
    margin_bottom_pt: float,
    template: PageTemplate | None = None,
) -> tuple[float | None, Literal["left", "center", "right"], list[str], dict[str, Any]]:
    """Recover physical `(y_frac, align, evidence_refs, geometry_hints)` from scan line boxes."""
    default_align: Literal["left", "center", "right"] = "center"
    if "#noindent" in block_text and "#center-line" not in block_text and "align: center" not in block_text:
        default_align = "left"
    elif "#right-line" in block_text:
        default_align = "right"

    if source_page is None:
        t_y = template.anchored_zones.get(zone) if template and template.anchored_zones else None
        return t_y, default_align, [], {}

    pw = float(source_page.get("width_bp") or 500.0)
    ph = float(source_page.get("height_bp") or 700.0)
    body_h = max(60.0, ph - margin_top_pt - margin_bottom_pt)
    body_w = max(60.0, pw - margin_left_pt - margin_right_pt)
    body_cx = margin_left_pt + 0.5 * body_w

    target_norm = _norm_tokens(block_text)
    if len(target_norm) < 2:
        t_y = template.anchored_zones.get(zone) if template and template.anchored_zones else None
        return t_y, default_align, [], {}

    _ZONE_PRIOR_Y: dict[AnchorZone, float] = {
        "top": 0.08,
        "upper_center": 0.28,
        "center": 0.48,
        "lower_center": 0.68,
        "bottom": 0.88,
    }

    matched_boxes: list[tuple[float, float, float, float, str]] = []
    for idx, ln in enumerate(source_page.get("lines") or []):
        if ln.get("is_watermark_artifact"):
            continue
        box = ln.get("source_bbox_bp")
        if not box or len(box) != 4:
            continue
        bx0, by0, bx1, by1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        bw_ln = max(1.0, bx1 - bx0)
        bh_ln = max(1.0, by1 - by0)
        ln_norm = _norm_tokens(str(ln.get("text") or ""))
        if len(ln_norm) < 2:
            continue
        # Skip severely rotated/diagonal overlay boxes (e.g., slanted watermarks surviving contrast checks)
        if len(ln_norm) >= 4 and bh_ln > 48.0 and (bh_ln / bw_ln) > 0.42:
            continue
        if ln_norm in target_norm or target_norm in ln_norm:
            lid = str(ln.get("line_id") or ln.get("id") or f"L{idx + 1}")
            matched_boxes.append((bx0, by0, bx1, by1, lid))
        else:
            # Overlap fallback for partial OCR noise or watermark-merged title lines
            common = sum(min(ln_norm.count(ch), target_norm.count(ch)) for ch in set(ln_norm))
            min_len = min(len(ln_norm), len(target_norm))
            if common >= max(3, int(0.65 * len(ln_norm))) or (
                min_len >= 4 and common >= max(4, int(0.60 * min_len))
            ):
                lid = str(ln.get("line_id") or ln.get("id") or f"L{idx + 1}")
                matched_boxes.append((bx0, by0, bx1, by1, lid))

    if not matched_boxes:
        t_y = template.anchored_zones.get(zone) if template and template.anchored_zones else None
        return t_y, default_align, [], {}

    # Cluster matched lines vertically (<= 55pt gap) and pick the cluster closest to the semantic zone prior
    # so duplicate strings elsewhere on the page (e.g. publisher watermark vs bottom imprint) never merge!
    matched_boxes.sort(key=lambda b: b[1])
    clusters: list[list[tuple[float, float, float, float, str]]] = []
    for mb in matched_boxes:
        if not clusters or (mb[1] - clusters[-1][-1][3]) > 55.0:
            clusters.append([mb])
        else:
            clusters[-1].append(mb)
    if len(clusters) > 1:
        prior_y = margin_top_pt + _ZONE_PRIOR_Y.get(zone, 0.48) * body_h
        matched_boxes = min(
            clusters,
            key=lambda cl: abs(0.5 * (min(b[1] for b in cl) + max(b[3] for b in cl)) - prior_y)
            - 4.0 * len(cl),
        )

    x0 = min(b[0] for b in matched_boxes)
    y0 = min(b[1] for b in matched_boxes)
    x1 = max(b[2] for b in matched_boxes)
    y1 = max(b[3] for b in matched_boxes)
    ev_refs = [b[4] for b in matched_boxes]

    # Compute physical y_frac relative to body frame
    y_frac = round(max(0.0, min(0.94, (y0 - margin_top_pt) / body_h)), 4)

    # Infer horizontal alignment from physical box position relative to page/body frame
    box_cx = 0.5 * (x0 + x1)
    box_w = max(1.0, x1 - x0)
    align: Literal["left", "center", "right"] = default_align
    if box_w < 0.72 * body_w:
        left_dist = abs(x0 - margin_left_pt)
        right_dist = abs((pw - margin_right_pt) - x1)
        center_dist = abs(box_cx - body_cx)
        page_center_dist = abs(box_cx - 0.5 * pw)
        if left_dist < 28.0 and x1 < 0.60 * pw and min(center_dist, page_center_dist) > 35.0:
            align = "left"
        elif right_dist < 28.0 and x0 > 0.40 * pw and min(center_dist, page_center_dist) > 35.0:
            align = "right"
        else:
            align = "center"

    hints = {
        "measured_bbox_bp": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
        "measured_y_frac": y_frac,
    }
    return y_frac, align, ev_refs, hints


def _parse_leader_row_line(line: str, nid: str) -> TOCEntryNode | None:
    """Parse a `#leader-row(...)[title][page]` call into a structured `TOCEntryNode`."""
    m = _RE_LEADER_ROW.match(line.strip())
    if not m:
        return None
    arg_str, title, page_label = m.group(1) or "", m.group(2).strip(), m.group(3).strip()
    indent_em = 0.0
    m_ind = re.search(r"indent\s*:\s*([\d.]+)\s*em", arg_str)
    if m_ind:
        indent_em = float(m_ind.group(1))
    fill = "."
    m_fill = re.search(r'fill\s*:\s*"([^"]*)"', arg_str)
    if m_fill:
        fill = m_fill.group(1)
    bold = bool(re.search(r"bold\s*:\s*true", arg_str))
    font_role: Literal["body", "heading", "kaiti", "fangsong"] = "body"
    m_fr = re.search(r'font-role\s*:\s*"(body|heading|kaiti|fangsong|secondary)"', arg_str)
    if m_fr:
        fr = m_fr.group(1)
        font_role = "kaiti" if fr == "secondary" else fr  # type: ignore[assignment]
    font_size_pt: float | None = None
    m_sz = re.search(r"size\s*:\s*([\d.]+)\s*pt", arg_str)
    if m_sz:
        font_size_pt = float(m_sz.group(1))
    level = 1 if indent_em < 0.5 else (2 if indent_em < 1.6 else (3 if indent_em < 2.6 else 4))
    return TOCEntryNode(
        id=nid,
        semantic_role="toc_entry",
        title=title,
        page_label=page_label,
        level=level,
        indent_em=indent_em,
        leader_fill=fill,
        bold=bold,
        font_role=font_role,
        font_size_pt=font_size_pt,
        is_typst_markup=True,
    )


def _main_text(text: str) -> str:
    """Nested note bodies have their own typography and never vote for the enclosing prose."""
    start = 0
    parts = []
    for m in re.finditer(r"(?<!\\)#(?:fn|footnote)\s*\[", text):
        if m.start() < start:
            continue
        parts.append(text[start:m.start()])
        depth = 1
        start = m.end()
        for token in re.finditer(r"\\.|[\[\]]", text[start:]):
            depth += {"[": 1, "]": -1}.get(token.group(), 0)
            if not depth:
                start += token.end()
                break
        else:
            return "".join(parts)
    return "".join(parts) + text[start:]


def _resolve_block_style_ref(
    block_text: str,
    semantic_role: str,
    *,
    page_number: int,
    source_page: dict[str, Any] | None,
    style_dict: StyleDictionary | None,
    evidence_refs: list[str] | None = None,
    source_line_ids: set[str] | None = None,
) -> str | None:
    """Vote by ordered, non-overlapping source characters, never by a bag of shared glyphs."""
    if style_dict is None or not style_dict.styles:
        return None
    prose = semantic_role == "paragraph"
    if prose:
        # Dedicated quote macros own their padding, leading and typeface.
        if re.match(r"\s*#(?:blockquote|indent-quote|quote-box)\b", block_text):
            return None
        semantic_role = "body"
        block_text = _main_text(block_text)
    allowed = {
        "heading": {"heading_l1", "heading_l2", "heading_l3", "heading", "title"},
        "toc_entry": {"toc_l1", "toc_l2", "toc_l3", "toc_entry"},
        "title": {"title", "heading_l1", "heading_l2", "heading_l3", "aside", "body"},
    }.get(semantic_role, {semantic_role})
    target = _norm_tokens(block_text)
    votes: Counter[str] = Counter()
    refs: dict[str, list[str]] = {}
    offset = 0
    seen_spans: dict[tuple[int, int], str] = {}
    for idx, ln in enumerate((source_page or {}).get("lines") or [], 1):
        if ln.get("is_watermark_artifact") or ln.get("is_formula"):
            continue
        if prose and ln.get("layout_label") in {"footnote", "vision_footnote", "header", "footer", "number"}:
            continue
        lid = str(ln.get("line_id") or ln.get("id") or f"L{idx}")
        if source_line_ids and lid not in source_line_ids:
            continue
        sid = style_dict.style_for_line(page_number, lid)
        st = style_dict.get(sid)
        if not sid or not st or st.status == "unknown" or st.semantic_role not in allowed:
            continue
        line = _norm_tokens(str(ln.get("ocr_raw_text") or ln.get("text") or ""))
        n = min(len(line), len(target))
        if n < 2:
            continue
        # A short shared prefix cannot anchor a whole paragraph. Allow OCR errors only
        # where an ordered, contiguous majority of the shorter string is preserved.
        match = SequenceMatcher(None, target, line, autojunk=False).find_longest_match()
        if match.size * 2 <= n or (match.size < n and match.size < 3):
            continue
        if prose:
            span = (match.a, match.size)
            if span in seen_spans and seen_spans[span] != sid:
                return None  # conflicting identical fragments lack a unique source
            seen_spans[span] = sid
            if match.a < offset:
                continue
            offset = match.a + match.size
        votes[sid] += match.size
        refs.setdefault(sid, []).append(lid)
    if votes:
        sid, weight = votes.most_common(1)[0]
        if weight * 2 > sum(votes.values()) and (not prose or weight * 2 > len(target)):
            if evidence_refs is not None:
                evidence_refs.extend(refs[sid])
            return sid
        return None
    # A single observed heading style does not establish the appearance of
    # other tiers. Without corresponding evidence retain the locked macro.
    if prose or semantic_role in {"code", "heading"}:
        return None
    cands = [st for st in style_dict.styles if st.status != "unknown" and st.semantic_role in allowed]
    return cands[0].style_id if len(cands) == 1 else None


def _parallel_regions(cells, regions):
    """Bind only unambiguous text fingerprints in side-by-side measured frames."""
    matches = []
    normalized = [_norm_tokens(c) for c in cells]
    for cell in normalized:
        found = [
            reg for reg in regions.values()
            if reg.reliable and reg.line_count >= 2 and reg.width_bp > 0
            and (key := _norm_tokens(reg.sample_text)) and len(key) >= 4 and key in cell
            and sum(key in other for other in normalized) == 1
        ]
        if len(found) != 1:
            return []
        matches.append(found[0])
    if max(m.bbox_bp[1] for m in matches) >= min(m.bbox_bp[3] for m in matches):
        return []
    if any(a.bbox_bp[2] >= b.bbox_bp[0] for a, b in itertools.pairwise(matches)):
        return []
    return matches


_COLUMN_FIGURE = re.compile(r"(?m)^[ \t]*\{\{figure (F[1-9]\d*)\}\}[ \t]*$")


def _column_stack(cell, node_id, figures, caption_gap, refs):
    """Keep asset identities and model-selected reading order inside one grid track."""
    children = []
    parts = _COLUMN_FIGURE.split(cell)
    for index, part in enumerate(parts):
        child_id = f"{node_id}.{index}"
        if index % 2:
            if part not in figures:
                raise ValueError("Unknown figure reference in column")
            children.append(FigureGroupNode(id=child_id, asset_refs=[part],
                                            caption_gap_pt=caption_gap, evidence_refs=[part]))
        elif part.strip():
            if "{{figure" in part:
                raise ValueError("Malformed column figure")
            children.append(RichTypstNode(id=child_id, markup=part.strip(), semantic_role="column",
                                          evidence_refs=refs))
    return FlowGroupNode(id=node_id, semantic_role="column", children=children, evidence_refs=refs)


def page_plan_to_ir(
    plan: PagePlan,
    *,
    page_number: int = 1,
    template_id: str | None = None,
    template: PageTemplate | None = None,
    source_page: dict[str, Any] | None = None,
    margin_left_pt: float = 60.0,
    margin_right_pt: float = 60.0,
    margin_top_pt: float = 60.0,
    margin_bottom_pt: float = 60.0,
    body_size_pt: float = 10.5,
    linebox_ratio: float = 0.80,
    style_dict: StyleDictionary | None = None,
) -> PageIR:
    """Lift a flat `PagePlan` into a typed hierarchical `PageIR` without losing any metadata."""
    from .marginalia import measure_strips

    margins = []
    strips = measure_strips(source_page or {}, margin_left_pt, margin_right_pt)
    header: HeaderSlotNode | None = None
    footer: FooterSlotNode | None = None
    root_nodes: list[IRNode] = []
    has_anchored = False
    has_toc_entries = False
    is_blank = False
    eff_tid = template_id or (template.template_id if template is not None else None)
    cap_gap = template.figure_caption_gap_pt if template is not None else None

    if any(sum(b.role == role for b in plan.blocks) > 1 for role in ("header", "footer")):
        raise ValueError("Duplicate page slot")
    if all(b.role in ("header", "footer", "margin-left", "margin-right") for b in plan.blocks):
        raise ValueError("Missing page content")
    for idx, block in enumerate(plan.blocks, 1):
        if block.role != "code" and re.search(
            r"#(?:image|block-figure|side-figure|figure-row|header-slot|footer-slot|text-region)\s*[(\[]",
            block.text,
        ):
            raise ValueError("Use structural references")
        if block.role not in {"blank", "row", "figure"} and not block.text.strip():
            raise ValueError("Invalid text block")
        if block.role not in {"columns", "code", "side-left", "side-right"} and "{{figure" in block.text:
            raise ValueError("Malformed column figure")
        nid = f"B{idx}"
        rid = block.region_ref(plan.regions)
        ev_refs = ([rid] if rid else []) + block.source_ids
        source_ids = set(plan.regions[rid].evidence_line_ids) if rid else None

        if block.role in {"margin-left", "margin-right"}:
            side = block.role.removeprefix("margin-")
            groups = [g.strip() for g in block.text.split("||")]
            if (side not in strips or any(not group for group in groups)
                    or re.search(r"[#@|`$\\]", "".join(groups))):
                raise ValueError("Missing or invalid independent margin strip")
            margins.append(strips.pop(side).model_copy(update={"groups": groups}))
            continue
        if block.role == "header":
            header = HeaderSlotNode(id=nid, text=block.text)
            continue
        if block.role == "footer":
            footer = FooterSlotNode(id=nid, text=block.text)
            continue
        if block.role == "blank":
            is_blank = True
            root_nodes.append(BlankPageNode(id=nid, semantic_role="blank", reason=block.text or "intentional_blank"))
            continue
        if block.role == "code":
            sref = _resolve_block_style_ref(
                block.text, "code", page_number=page_number, source_page=source_page,
                style_dict=style_dict, evidence_refs=ev_refs, source_line_ids=source_ids,
            )
            root_nodes.append(
                CodeBlockNode(
                    id=nid,
                    semantic_role="code",
                    code=block.text,
                    region_ref=rid,
                    style_ref=sref,
                    evidence_refs=ev_refs,
                )
            )
            continue
        if block.role in _ANCHOR_ROLE_MAP:
            has_anchored = True
            zone = _ANCHOR_ROLE_MAP[block.role]
            y_frac, align, g_refs, hints = _ground_anchored_geometry(
                block.text,
                zone,
                source_page=source_page,
                margin_left_pt=margin_left_pt,
                margin_right_pt=margin_right_pt,
                margin_top_pt=margin_top_pt,
                margin_bottom_pt=margin_bottom_pt,
                template=template,
            )
            sref = _resolve_block_style_ref(
                block.text, "title", page_number=page_number, source_page=source_page,
                style_dict=style_dict, evidence_refs=ev_refs, source_line_ids=source_ids,
            )
            child = RichTypstNode(
                id=f"{nid}.1",
                markup=block.text,
                region_ref=rid,
                style_ref=sref,
                evidence_refs=ev_refs,
            )
            root_nodes.append(
                AnchoredGroupNode(
                    id=nid,
                    semantic_role=block.role,
                    zone=zone,
                    y_frac=y_frac,
                    align=align,
                    evidence_refs=ev_refs + g_refs,
                    geometry_hints=hints,
                    children=[child],
                )
            )
            continue
        if block.role == "heading":
            tier = re.match(r"\s*#h([123])\b", block.text)
            level = int(tier[1]) if tier else 2
            sref = _resolve_block_style_ref(
                block.text, "heading", page_number=page_number, source_page=source_page,
                style_dict=style_dict, evidence_refs=ev_refs, source_line_ids=source_ids,
            )
            root_nodes.append(
                HeadingNode(
                    id=nid,
                    semantic_role="heading",
                    level=level,
                    text=block.text,
                    is_typst_markup=True,
                    region_ref=rid,
                    style_ref=sref,
                    evidence_refs=ev_refs,
                )
            )
            continue

        # Lift blocks composed purely of `#leader-row(...)` lines into structured `TOCEntryNode`s
        if block.role in {"paragraph", "rich"} and "#leader-row" in block.text:
            raw_lines = [ln.strip() for ln in block.text.splitlines() if ln.strip()]
            parsed_toc = [
                _parse_leader_row_line(ln, f"{nid}.{sub_i}")
                for sub_i, ln in enumerate(raw_lines, 1)
            ]
            if parsed_toc and all(item is not None for item in parsed_toc):
                has_toc_entries = True
                for toc_node in parsed_toc:
                    assert toc_node is not None
                    if template is not None and template.toc_row_gap_pt is not None:
                        toc_node.row_gap_pt = template.toc_row_gap_pt
                    if template is not None and template.toc_font_size_pt is not None and toc_node.font_size_pt is None:
                        toc_node.font_size_pt = template.toc_font_size_pt
                    toc_node.style_ref = _resolve_block_style_ref(
                        toc_node.title,
                        "toc_entry",
                        page_number=page_number,
                        source_page=source_page,
                        style_dict=style_dict,
                    )
                    toc_node.evidence_refs = list(ev_refs)
                    root_nodes.append(toc_node)
                continue

        if block.role == "paragraph":
            sref = _resolve_block_style_ref(
                block.text, "paragraph", page_number=page_number, source_page=source_page,
                style_dict=style_dict, evidence_refs=ev_refs, source_line_ids=source_ids,
            )
            root_nodes.append(
                ParagraphNode(
                    id=nid,
                    semantic_role="paragraph",
                    text=block.text,
                    is_typst_markup=True,
                    region_ref=rid,
                    style_ref=sref,
                    evidence_refs=ev_refs,
                )
            )
            continue
        if block.role == "equation":
            root_nodes.append(EquationNode(id=nid, semantic_role="equation", latex=block.text, display=True))
            continue
        if block.role == "exercise":
            root_nodes.append(
                ExerciseNode(
                    id=nid,
                    semantic_role="exercise",
                    text=block.text,
                    is_typst_markup=True,
                    region_ref=rid,
                    evidence_refs=ev_refs,
                )
            )
            continue
        if block.role == "columns":
            cells = [c.strip() for c in re.split(r"(?m)^[ \t]*\|\|[ \t]*$", block.text)]
            if len(cells) not in (2, 3) or not all(cells):
                raise ValueError("Expected complete parallel columns")
            marked = any("{{figure" in c for c in cells)
            prose = [_COLUMN_FIGURE.sub("", c) for c in cells]
            tracks = _parallel_regions(prose, plan.regions) if not rid else []
            measurement = None
            if tracks:
                gaps = [b.bbox_bp[0] - a.bbox_bp[2] for a, b in itertools.pairwise(tracks)]
                measurement = [t.width_bp for t in tracks], min(gaps), [t.region_id for t in tracks]
            elif not rid or (source_ids and plan.regions[rid].reliable):
                # Only use lines that belong to the containing frame.
                measurement = measured_tracks(prose, source_page, body_size_pt, source_ids)
            if not measurement and not rid:
                measurement = fragment_tracks(source_page, prose, body_size_pt)
            if measurement or marked:
                weights, gutter, refs = measurement or ([], 12.0, [])
                children = []
                for i, cell in enumerate(cells):
                    evidence = [refs[i]] if tracks else refs
                    node_id = f"{nid}.{i}"
                    if marked:
                        children.append(_column_stack(cell, node_id, plan.figures, cap_gap, evidence))
                    else:
                        children.append(RichTypstNode(id=node_id, markup=cell, semantic_role="column",
                                                      evidence_refs=evidence))
                root_nodes.append(GridGroupNode(
                    id=nid, semantic_role="columns", columns=len(cells),
                    track_weights=weights, column_gutter_pt=gutter, region_ref=rid,
                    evidence_refs=[*ev_refs, *refs], children=children,
                ))
                continue
            root_nodes.append(
                ColumnsNode(
                    id=nid,
                    semantic_role="columns",
                    items=cells,
                    is_typst_markup=True,
                    region_ref=rid,
                    evidence_refs=ev_refs,
                )
            )
            continue
        if block.role == "kv":
            rows: list[list[str]] = []
            paired = False
            for raw_line in block.text.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                row_cells: list[str] = []
                for seg in line.split("||"):
                    seg_s = seg.strip()
                    if "::" in seg_s:
                        paired = True
                        k, v = seg_s.split("::", 1)
                        row_cells.extend([k.strip(), v.strip()])
                    else:
                        row_cells.append(seg_s)
                if len(row_cells) < 2:
                    raise ValueError("Expected key-value or multi-column rows")
                rows.append(row_cells)
            root_nodes.append(
                KVGridNode(
                    id=nid,
                    semantic_role="kv_grid",
                    rows=rows,
                    paired=paired,
                    is_typst_markup=True,
                    region_ref=rid,
                    evidence_refs=ev_refs,
                )
            )
            continue
        if block.role in {"figure", "row", "side-left", "side-right", "wrap-left", "wrap-right"}:
            if block.role in {"row", "figure"} and block.text.strip():
                raise ValueError("Unexpected figure text")
            arr_map = {
                "figure": "block",
                "row": "row",
                "side-left": "side_left",
                "side-right": "side_right",
                "wrap-left": "side_left",
                "wrap-right": "side_right",
            }
            wrap = block.role.startswith("wrap-")
            asset = plan.figures.get(block.refs[0]) if block.refs else None
            if block.role.startswith("side-") and (
                "{{figure}}" in block.text or re.search(r"(?m)^[ \t]*\|\|[ \t]*$", block.text)
            ):
                lanes = re.split(r"(?m)^[ \t]*\|\|[ \t]*$", block.text)
                if len(block.refs) != 1 or asset is None:
                    raise ValueError("Unknown figure reference")
                if len(lanes) != 2 or not lanes[0].strip() or block.text.count("{{figure}}") != 1:
                    raise ValueError("Expected one independent side track")
                primary, stack = lanes
                around = re.split(r"(?m)^[ \t]*\{\{figure\}\}[ \t]*$", stack)
                if len(around) != 2:
                    raise ValueError("Expected standalone figure marker in side track")
                side = block.role.split("-")[1]
                measurement = fragment_tracks(
                    source_page, [primary, " ".join(around)], body_size_pt, figure=asset, side=side,
                )
                width, gutter, track_refs = asset.box[2] - asset.box[0], 12.0, []
                if measurement:
                    widths, gutter, track_refs = measurement
                    width = widths[1]
                main = ParagraphNode(id=f"{nid}.main", text=primary.strip(),
                                     is_typst_markup=True, semantic_role="paragraph")
                items = []
                for k, group in enumerate(around):
                    if k:
                        items.append(FigureGroupNode(id=f"{nid}.fig", asset_refs=block.refs,
                                                     caption_gap_pt=cap_gap, evidence_refs=block.refs))
                    if group.strip():
                        items.append(RichTypstNode(id=f"{nid}.side{k}", markup=group.strip(),
                                                   semantic_role="side_text"))
                lane = FlowGroupNode(id=f"{nid}.stack", semantic_role="side_stack", children=items)
                root_nodes.append(GridGroupNode(
                    id=nid, columns=2, semantic_role="compound_side",
                    children=[main, lane] if side == "right" else [lane, main],
                    fixed_track_pt=[None, width] if side == "right" else [width, None],
                    column_gutter_pt=gutter,
                    evidence_refs=list(dict.fromkeys([*block.refs, *block.source_ids, *track_refs])),
                ))
                continue
            depths = []
            if wrap and asset is not None and not asset.caption:
                depths = asset.left_depths if block.role == "wrap-left" else asset.right_depths
            root_nodes.append(
                FigureGroupNode(
                    wrap_prose=wrap,
                    exclusion_depths=depths,
                    id=nid,
                    semantic_role="figure_group",
                    asset_refs=list(block.refs),
                    caption_gap_pt=cap_gap,
                    arrangement=arr_map[block.role],  # type: ignore[arg-type]
                    beside_text=block.text,
                    beside_is_typst_markup=True,
                    evidence_refs=[*block.refs, *block.source_ids],
                )
            )
            continue
        if block.role == "table":
            root_nodes.append(TableNode(id=nid, semantic_role="table", typst_markup=block.text))
            continue
        root_nodes.append(
            RichTypstNode(
                id=nid,
                semantic_role=block.role,
                markup=block.text,
                region_ref=rid,
                evidence_refs=ev_refs,
            )
        )

    if is_blank and all(isinstance(n, BlankPageNode) for n in root_nodes):
        mode = "blank"
    elif has_anchored:
        mode = "anchored"
    elif (
        plan.page_type in {"toc", "index"}
        or has_toc_entries
        or (template is not None and template.layout_mode == "grid")
    ):
        mode = "grid"
    else:
        mode = "flow"

    # Measure objective TOC/opener top offset and row pitch directly from physical scan lines when present
    top_offset = template.top_offset_pt if template is not None else None
    toc_row_gap = template.toc_row_gap_pt if template is not None else None

    if has_toc_entries and source_page is not None:
        toc_nodes = [n for n in root_nodes if isinstance(n, TOCEntryNode)]
        clean_lines = [
            ln
            for ln in (source_page.get("lines") or [])
            if not ln.get("is_watermark_artifact")
            and isinstance(ln.get("source_bbox_bp"), (list, tuple))
            and len(ln["source_bbox_bp"]) == 4
        ]
        # Match TOC entries against clean horizontal scan lines (exact match first, never double-binding)
        entry_ys: list[tuple[int, float, float, float]] = []
        used_line_idxs: set[int] = set()
        for ti, tn in enumerate(toc_nodes):
            t_norm = _norm_tokens(tn.title)
            if len(t_norm) < 2:
                continue
            best_idx: int | None = None
            best_box: tuple[float, float, float] | None = None
            # Pass 1: exact substring match
            for l_idx, ln in enumerate(clean_lines):
                if l_idx in used_line_idxs:
                    continue
                box = ln["source_bbox_bp"]
                bh = float(box[3]) - float(box[1])
                bw = max(1.0, float(box[2]) - float(box[0]))
                if bh > 45.0 and bh / bw > 0.42:
                    continue
                l_norm = _norm_tokens(str(ln.get("text") or ""))
                if len(l_norm) >= 2 and t_norm in l_norm:
                    best_idx = l_idx
                    best_box = (float(box[0]), float(box[1]), float(box[3]))
                    break
            # Pass 2: fuzzy overlap fallback only if no exact match exists
            if best_box is None and len(t_norm) >= 4:
                best_ov = 0
                for l_idx, ln in enumerate(clean_lines):
                    if l_idx in used_line_idxs:
                        continue
                    box = ln["source_bbox_bp"]
                    bh = float(box[3]) - float(box[1])
                    bw = max(1.0, float(box[2]) - float(box[0]))
                    if bh > 45.0 and bh / bw > 0.42:
                        continue
                    l_norm = _norm_tokens(str(ln.get("text") or ""))
                    if len(l_norm) < 2:
                        continue
                    ov = sum(min(l_norm.count(c), t_norm.count(c)) for c in set(t_norm))
                    if ov >= int(0.65 * len(t_norm)) and ov > best_ov:
                        best_ov = ov
                        best_idx = l_idx
                        best_box = (float(box[0]), float(box[1]), float(box[3]))
            if best_box is not None and best_idx is not None:
                used_line_idxs.add(best_idx)
                entry_ys.append((ti, best_box[1], best_box[2], best_box[0]))

        if len(entry_ys) >= 4:
            first_ti, first_y0, _, _ = entry_ys[0]
            last_ti, last_y0, _, _ = entry_ys[-1]
            span_rows = max(1, last_ti - first_ti)
            # Measure TOC row gap against the CURRENT active font's linebox height whenever
            # the template does not supply an explicit `toc_row_gap_pt` (preserving template causality!)
            if toc_row_gap is None and last_y0 > first_y0 + 30.0:
                measured_pitch = (last_y0 - first_y0) / span_rows
                if 10.0 <= measured_pitch <= 32.0:
                    eff_toc_sz = (
                        template.toc_font_size_pt
                        if (template is not None and template.toc_font_size_pt is not None)
                        else (toc_nodes[0].font_size_pt if toc_nodes[0].font_size_pt is not None else body_size_pt)
                    )
                    est_lb = max(4.5, float(eff_toc_sz) * max(0.55, min(1.15, float(linebox_ratio))))
                    measured_gap = round(max(1.0, min(18.0, measured_pitch - est_lb)), 2)
                    toc_row_gap = measured_gap
                    for tn in toc_nodes:
                        tn.row_gap_pt = measured_gap

            # Recover true per-level TOC horizontal indentation from measured scan x0 (universal, 0.5em steps)
            min_toc_x0 = min(x0 for _, _, _, x0 in entry_ys)
            level_indents: dict[int, list[float]] = {}
            for ti, _, _, x0 in entry_ys:
                lv = int(toc_nodes[ti].level)
                ind_em = max(0.0, min(6.0, (x0 - min_toc_x0) / max(float(body_size_pt), 6.0)))
                level_indents.setdefault(lv, []).append(ind_em)
            resolved_lv_indent: dict[int, float] = {}
            for lv, vals in level_indents.items():
                sv = sorted(vals)
                med = sv[len(sv) // 2]
                resolved_lv_indent[lv] = round(med * 2.0) / 2.0
            if len(resolved_lv_indent) >= 2:
                for tn in toc_nodes:
                    if int(tn.level) in resolved_lv_indent:
                        tn.indent_em = resolved_lv_indent[int(tn.level)]

            # Enforce per-level style consistency across TOC entries (same TOC level shares ONE style_ref!)
            if style_dict is not None:
                lv_style_votes: dict[int, dict[str, int]] = {}
                for tn in toc_nodes:
                    if tn.style_ref:
                        lv_bucket = lv_style_votes.setdefault(int(tn.level), {})
                        lv_bucket[tn.style_ref] = lv_bucket.get(tn.style_ref, 0) + 1
                lv_winner = {
                    lv: max(cnts.items(), key=lambda kv: (kv[1], kv[0]))[0]
                    for lv, cnts in lv_style_votes.items()
                    if cnts
                }
                for tn in toc_nodes:
                    if int(tn.level) in lv_winner:
                        tn.style_ref = lv_winner[int(tn.level)]

            # Measure vertical drop before the first TOC entry (either below a TOC heading or below top margin)
            has_leading_heading = bool(root_nodes and isinstance(root_nodes[0], HeadingNode))
            if has_leading_heading:
                h_norm = _norm_tokens(root_nodes[0].text)
                h_y1 = margin_top_pt + 26.0
                for ln in clean_lines:
                    box = ln["source_bbox_bp"]
                    l_norm = _norm_tokens(str(ln.get("text") or ""))
                    if h_norm and (h_norm in l_norm or l_norm in h_norm) and float(box[1]) < first_y0:
                        h_y0 = float(box[1])
                        h_y1 = float(box[3])
                        extra_h_top = h_y0 - margin_top_pt
                        if 8.0 <= extra_h_top <= 160.0 and top_offset is None:
                            top_offset = round(extra_h_top, 2)
                        break
                gap_after_h = first_y0 - h_y1 - 14.0  # subtract default #h1 below-spacing
                if 12.0 <= gap_after_h <= 220.0:
                    toc_nodes[0].gap_before_pt = round(gap_after_h, 2)
            else:
                extra_top = first_y0 - margin_top_pt
                if 12.0 <= extra_top <= 240.0 and top_offset is None:
                    top_offset = round(extra_top, 2)

    return PageIR(
        page_number=page_number,
        template_id=eff_tid,
        semantic_role=plan.page_type or (template.semantic_role if template else ("blank" if mode == "blank" else "body")),
        layout_mode=mode,  # type: ignore[arg-type]
        top_offset_pt=top_offset,
        toc_row_gap_pt=toc_row_gap,
        margins=margins,
        header=header,
        footer=footer,
        root_nodes=root_nodes,
    )
