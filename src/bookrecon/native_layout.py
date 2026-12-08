"""Our fixed-line compositor: shape spans, compose atoms, solve bounded glue.

There is no paragraph reflow, page layout delegation, glyph stretching, or
geometric correction here. Semantic partitioning never inserts a shaping break.
"""

from __future__ import annotations

import unicodedata
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import lsq_linear

from .native_models import NativeDocument, NativeLineSpec, NativeTextStyle, TextAtom
from .native_text import shape_text


@dataclass
class ComposedBox:
    width: float = 0
    top: float = 0
    bottom: float = 0
    items: list[dict] = field(default_factory=list)
    # Codepoint boundaries inside a ligature are deliberately not invented.
    boundaries: dict[int, float] = field(default_factory=dict)

    @property
    def ink_bounds(self):
        """Glyph/rule bounds; local PDFs contribute measured box bounds."""
        bounds = []
        for item in self.items:
            if item["type"] == "glyphs":
                bounds.extend(g["ink_bounds"] for g in item["glyphs"] if g.get("ink_bounds"))
            elif item["type"] == "path":
                points = [(c[i], c[i + 1]) for c in item["commands"] for i in range(1, len(c), 2)]
                if points:
                    pad = item.get("width", 0) / 2 if item.get("stroke") else 0
                    bounds.append(
                        (
                            min(p[0] for p in points) - pad,
                            min(p[1] for p in points) - pad,
                            max(p[0] for p in points) + pad,
                            max(p[1] for p in points) + pad,
                        )
                    )
            elif item["type"] in {"math_localasset", "image"}:
                bounds.append(item["bbox"])
        if not bounds:
            return None
        return (
            min(b[0] for b in bounds),
            min(b[1] for b in bounds),
            max(b[2] for b in bounds),
            max(b[3] for b in bounds),
        )


def translate_items(items, dx, dy):
    result = deepcopy(items)
    for item in result:
        if item["type"] == "glyphs":
            for glyph in item["glyphs"]:
                glyph["x"] += dx
                glyph["y"] += dy
                if glyph.get("ink_bounds"):
                    a, b, c, d = glyph["ink_bounds"]
                    glyph["ink_bounds"] = [a + dx, b + dy, c + dx, d + dy]
        elif item["type"] == "path":
            for command in item["commands"]:
                for index in range(1, len(command), 2):
                    command[index] += dx
                    command[index + 1] += dy
        else:
            item["bbox"] = [
                item["bbox"][0] + dx,
                item["bbox"][1] + dy,
                item["bbox"][2] + dx,
                item["bbox"][3] + dy,
            ]
    return result


def is_cjk(char):
    return bool(char) and (
        unicodedata.east_asian_width(char) in {"W", "F"} or 0x2460 <= ord(char) <= 0x24FF
    )


def _cjk_letter(char):
    return is_cjk(char) and unicodedata.category(char).startswith("L")


def _font_class_cjk(char, style):
    return is_cjk(char) or char in style.cjk_punctuation


def _cjk_latin_boundary(left, right):
    # Explicit whitespace and punctuation already occupy their own boxes.
    latin = lambda char: bool(char) and not is_cjk(char) and char.isalnum()
    return (_cjk_letter(left) and latin(right)) or (latin(left) and _cjk_letter(right))


def text_box(
    text: str, style: NativeTextStyle, document: NativeDocument, *, font_id: str | None = None
) -> ComposedBox:
    """Shape contiguous same-font text once, independent of semantic atom IDs."""
    box = ComposedBox(boundaries={0: 0})
    if not text:
        return box
    segments: list[tuple[str, str, int]] = []
    for index, char in enumerate(text):
        selected = font_id or (
            style.font_id
            if _font_class_cjk(char, style)
            else (style.latin_font_id or style.font_id)
        )
        if segments and segments[-1][0] == selected:
            previous = segments[-1]
            segments[-1] = (selected, previous[1] + char, previous[2])
        else:
            segments.append((selected, char, index))
    pen = 0.0
    for selected, source, offset in segments:
        span = shape_text(
            source,
            document.fonts[selected],
            style.size_bp,
            features=style.features,
            language=style.language,
            direction=style.direction,
        )
        glyphs = []
        for glyph_index, glyph in enumerate(span.glyphs):
            absolute_cluster = offset + glyph.cluster
            new_cluster = glyph_index == 0 or span.glyphs[glyph_index - 1].cluster != glyph.cluster
            if (
                new_cluster
                and absolute_cluster > 0
                and _cjk_latin_boundary(text[absolute_cluster - 1], text[absolute_cluster])
            ):
                pen += style.cjk_latin_gap_em * style.size_bp
            x = pen + glyph.x_offset
            y = -glyph.y_offset
            glyphs.append({"glyph_id": glyph.glyph_id, "unicode": glyph.unicode, "x": x, "y": y})
            glyphs[-1].update(
                source_start=offset + glyph.cluster, source_end=offset + glyph.cluster_end
            )
            box.boundaries[offset + glyph.cluster] = pen
            if glyph.ink_bounds:
                glyphs[-1]["ink_bounds"] = [
                    x + glyph.ink_bounds[0],
                    y - glyph.ink_bounds[3],
                    x + glyph.ink_bounds[2],
                    y - glyph.ink_bounds[1],
                ]
                box.top = min(box.top, y - glyph.ink_bounds[3])
                box.bottom = max(box.bottom, y - glyph.ink_bounds[1])
            pen += glyph.x_advance * (style.word_space if glyph.unicode == " " else 1.0)
            next_cluster = (
                glyph_index == len(span.glyphs) - 1
                or span.glyphs[glyph_index + 1].cluster != glyph.cluster
            )
            if next_cluster:
                if offset + glyph.cluster_end < len(text):
                    tracking = (
                        style.tracking_em
                        if _font_class_cjk(glyph.unicode[-1:], style)
                        else (
                            style.latin_tracking_em
                            if style.latin_tracking_em is not None
                            else style.tracking_em
                        )
                    )
                    pen += tracking * style.size_bp
                box.boundaries[offset + glyph.cluster_end] = pen
        box.items.append(
            {
                "type": "glyphs",
                "font_id": selected,
                "size": style.size_bp,
                "glyphs": glyphs,
                "color": style.color,
            }
        )
    box.width = pen
    box.boundaries[len(text)] = pen
    return box


def _implicit_gap(left, right, style):
    if left.kind == "text" and right.kind == "math":
        return style.math_gap_em * style.size_bp if _cjk_letter(left.text[-1:]) else 0.0
    if left.kind == "math" and right.kind == "text":
        return style.math_gap_em * style.size_bp if _cjk_letter(right.text[:1]) else 0.0
    return 0.0


def compose_line(line: NativeLineSpec, document: NativeDocument, *, asset_dir=None):
    """Return a real display list and line metrics, retaining fixed membership."""
    from .native_math import math_box

    explicit = {gap.after_atom_id: gap for gap in line.gaps}
    groups = []
    for atom in line.atoms:
        style = document.styles[atom.style_id or line.style_id]
        if line.cjk_tracking_adjust_em and atom.kind == "text":
            style = style.model_copy(
                update={"tracking_em": style.tracking_em + line.cjk_tracking_adjust_em}
            )
        if (
            groups
            and isinstance(atom, TextAtom)
            and groups[-1]["kind"] == "text"
            and groups[-1]["style"].model_dump(exclude={"id"}) == style.model_dump(exclude={"id"})
            and groups[-1]["raise"] == atom.raise_bp
            and groups[-1]["atoms"][-1].id not in explicit
        ):
            groups[-1]["atoms"].append(atom)
        else:
            groups.append(
                {"kind": atom.kind, "style": style, "raise": atom.raise_bp, "atoms": [atom]}
            )
    anchors, boxes, gaps = {}, [], []
    for index, group in enumerate(groups):
        atoms, style = group["atoms"], group["style"]
        if group["kind"] == "text":
            text = "".join(atom.text for atom in atoms)
            box = text_box(text, style, document)
            offset = 0
            for atom in atoms:
                anchors[atom.id] = (
                    index,
                    box.boundaries.get(offset),
                    box.boundaries.get(offset + len(atom.text)),
                )
                offset += len(atom.text)
        else:
            atom = atoms[0]
            box = math_box(
                atom.expression, style, document, atom.optical_style, asset_dir=asset_dir
            )
            anchors[atom.id] = (index, 0.0, box.width)
        boxes.append(box)
        if index < len(groups) - 1:
            gap = explicit.get(atoms[-1].id)
            natural = _implicit_gap(atoms[-1], groups[index + 1]["atoms"][0], style)
            gaps.append(
                (gap.min_bp, gap.natural_bp, gap.max_bp) if gap else (natural, natural, natural)
            )
    natural = np.array([gap[1] for gap in gaps], dtype=float)
    widths = np.array([box.width for box in boxes])
    ink_boxes = [(index, box.ink_bounds) for index, box in enumerate(boxes) if box.ink_bounds]
    rows, targets = [], []
    if line.target_width is not None:
        if line.target_width_kind == "ink":
            if not ink_boxes:
                raise ValueError("An ink width constraint requires visible ink")
            if any(item["type"] == "math_localasset" for box in boxes for item in box.items):
                raise ValueError("Local formula PDF provides box bounds, not native ink width")
            first, first_ink = ink_boxes[0]
            last, last_ink = ink_boxes[-1]
            rows.append(np.array([1.0 if first <= j < last else 0.0 for j in range(len(gaps))]))
            natural_ink = widths[first : last + 1].sum() - widths[last] + last_ink[2] - first_ink[0]
            targets.append(line.target_width - float(natural_ink))
        else:
            rows.append(np.ones(len(gaps)))
            targets.append(line.target_width - float(widths.sum()))
    for landmark in line.landmarks:
        index, start, end = anchors[landmark.atom_id]
        local = start if landmark.edge == "start" else end
        if local is None:
            raise ValueError(f"{landmark.atom_id}: anchor falls inside a shaped ligature")
        rows.append(np.array([1.0 if j < index else 0.0 for j in range(len(gaps))]))
        targets.append(landmark.x - line.origin[0] - widths[:index].sum() - local)
    solved = natural.copy()
    variable = np.array([hi > lo for lo, _, hi in gaps], dtype=bool)
    if rows and variable.any():
        matrix, target = np.array(rows), np.array(targets)
        rhs = target - matrix[:, ~variable] @ natural[~variable]
        # A weak regularizer retains natural spacing when the geometry is ambiguous.
        design = np.vstack([matrix[:, variable], np.eye(variable.sum()) * 0.01])
        rhs = np.concatenate([rhs, natural[variable] * 0.01])
        low = np.array([gap[0] for gap in gaps])[variable]
        high = np.array([gap[2] for gap in gaps])[variable]
        solved[variable] = lsq_linear(design, rhs, bounds=(low, high)).x
    positions = [0.0]
    for index in range(1, len(boxes)):
        positions.append(positions[-1] + boxes[index - 1].width + solved[index - 1])
    baseline = line.origin[1]
    if line.vertical_anchor == "bbox_center":
        if line.source_bbox is None:
            raise ValueError("bbox_center anchoring requires explicit source_bbox")
        natural_top = min(b.top - g["raise"] for b, g in zip(boxes, groups))
        natural_bottom = max(b.bottom - g["raise"] for b, g in zip(boxes, groups))
        baseline = (line.source_bbox[1] + line.source_bbox[3] - natural_top - natural_bottom) / 2
    items, atom_metrics = [], {}
    for index, (box, group) in enumerate(zip(boxes, groups)):
        shifted = translate_items(
            box.items, line.origin[0] + positions[index], baseline - group["raise"]
        )
        for item in shifted:
            item.update(layer=line.layer, owner_id=line.id)
        items.extend(shifted)
    for atom_id, (index, start, end) in anchors.items():
        atom_metrics[atom_id] = {
            "start": None if start is None else line.origin[0] + positions[index] + start,
            "end": None if end is None else line.origin[0] + positions[index] + end,
            "baseline": baseline - groups[index]["raise"],
            "shared_shaping_cluster": start is None or end is None,
        }
    actual_width = float(widths.sum() + solved.sum())
    actual_ink = None
    if ink_boxes:
        actual_ink = (
            line.origin[0] + min(positions[index] + bounds[0] for index, bounds in ink_boxes),
            baseline + min(bounds[1] - groups[index]["raise"] for index, bounds in ink_boxes),
            line.origin[0] + max(positions[index] + bounds[2] for index, bounds in ink_boxes),
            baseline + max(bounds[3] - groups[index]["raise"] for index, bounds in ink_boxes),
        )
    residuals = []
    if line.target_width is not None:
        compared_width = (
            actual_width if line.target_width_kind == "advance" else actual_ink[2] - actual_ink[0]
        )
        residuals.append(
            {
                "constraint": "line_width",
                "measurement_kind": line.target_width_kind,
                "error_bp": compared_width - line.target_width,
                "tolerance_bp": 1.0,
                "satisfied": abs(compared_width - line.target_width) <= 1,
            }
        )
    for landmark in line.landmarks:
        error = atom_metrics[landmark.atom_id][landmark.edge] - landmark.x
        residuals.append(
            {
                "constraint": f"{landmark.atom_id}.{landmark.edge}",
                "error_bp": error,
                "tolerance_bp": landmark.tolerance_bp,
                "satisfied": abs(error) <= landmark.tolerance_bp,
            }
        )
    return items, {
        "id": line.id,
        "origin": (line.origin[0], baseline),
        "width": actual_width,
        "width_measurement": "advance",
        "ink_bounds": actual_ink,
        "ink_width": actual_ink[2] - actual_ink[0] if actual_ink else None,
        "local_pdf_extents": "measured_box_not_ink"
        if any(i["type"] == "math_localasset" for i in items)
        else None,
        "top": baseline + min(b.top - g["raise"] for b, g in zip(boxes, groups)),
        "bottom": baseline + max(b.bottom - g["raise"] for b, g in zip(boxes, groups)),
        "atom_order": [a.id for a in line.atoms],
        "atoms": atom_metrics,
        "gaps_bp": solved.tolist(),
        "constraints": residuals,
        "reflow": False,
        "glyph_scale_x": 1.0,
        "glyph_scale_y": 1.0,
    }
