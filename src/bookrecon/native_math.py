"""Small native formula box tree, composed without a page-level TeX engine.

The tree and optical parameters are independent. Unsupported notation must be
reviewed or passed to a local formula adapter, never guessed by this module.
"""

from __future__ import annotations

from .native_layout import ComposedBox, text_box, translate_items


def _path(points, width, color):
    return {
        "type": "path",
        "commands": [[op, *coords] for op, coords in points],
        "stroke": color,
        "fill": None,
        "width": width,
        "fill_rule": "nonzero",
    }


def math_box(node, style, document, optical_style="text", *, asset_dir=None):
    size, p = style.size_bp, node.parameters
    if not 0.5 <= size <= 150:
        raise ValueError("Effective math size must be between .5 and 150 bp")
    font_id = style.math_font_id or style.latin_font_id or style.font_id
    if node.kind in {"text", "identifier", "operator"}:
        italic = node.math_variant == "italic" or (
            node.kind == "identifier" and node.math_variant == "literal"
        )

        def variant(char):
            if italic and "A" <= char <= "Z":
                return chr(0x1D434 + ord(char) - ord("A"))
            if italic and "a" <= char <= "z":
                return "ℎ" if char == "h" else chr(0x1D44E + ord(char) - ord("a"))
            return char

        source = "".join(variant(char) for char in node.text)
        box = text_box(source, style, document, font_id=font_id)
        for item in box.items:
            for glyph in item["glyphs"]:
                if glyph["unicode"]:
                    glyph["unicode"] = node.text[glyph["source_start"] : glyph["source_end"]]
        return box
    if node.kind == "latex":
        from .native_formula_adapter import compile_local_formula

        if asset_dir is None:
            raise ValueError("Optional LaTeX box requires an explicit asset directory")
        asset = compile_local_formula(
            node.text, document.fonts[font_id], size, asset_dir, optical_style
        )
        return ComposedBox(
            asset["width"],
            -asset["ascent"],
            asset["descent"],
            [
                {
                    "type": "math_localasset",
                    "path": asset["path"],
                    "bbox": [0.0, -asset["ascent"], asset["width"], asset["descent"]],
                }
            ],
        )
    if node.kind == "row":
        boxes = [
            math_box(child, style, document, optical_style, asset_dir=asset_dir)
            for child in node.children
        ]
        result = ComposedBox(top=min(b.top for b in boxes), bottom=max(b.bottom for b in boxes))
        gap = p.get("gap_bp", 0.0)
        for index, box in enumerate(boxes):
            result.items.extend(translate_items(box.items, result.width, 0))
            result.width += box.width + (gap if index < len(boxes) - 1 else 0)
        return result
    thickness = p.get("rule_bp", max(0.25, size * 0.04))
    axis = p.get("axis_bp", size * 0.25)
    if node.kind == "fraction":
        scale = p.get("child_scale", 1.0 if optical_style == "display" else 0.7)
        if not 0.3 <= scale <= 1.5:
            raise ValueError("Fraction child_scale outside optical bounds")
        child_style = style.model_copy(update={"size_bp": size * scale, "tracking_em": 0.0})
        numerator, denominator = [
            math_box(c, child_style, document, optical_style, asset_dir=asset_dir)
            for c in node.children
        ]
        pad = p.get("padding_bp", size * 0.12)
        width = max(numerator.width, denominator.width) + 2 * pad
        gap_above = p.get("gap_above_bp", size * 0.12)
        gap_below = p.get("gap_below_bp", size * 0.12)
        ny = -axis - thickness / 2 - gap_above - numerator.bottom
        dy = -axis + thickness / 2 + gap_below - denominator.top
        items = translate_items(numerator.items, (width - numerator.width) / 2, ny)
        items += translate_items(denominator.items, (width - denominator.width) / 2, dy)
        items.append(_path([("M", [0.0, -axis]), ("L", [width, -axis])], thickness, style.color))
        return ComposedBox(width, numerator.top + ny, denominator.bottom + dy, items)
    if node.kind == "sqrt":
        child = math_box(node.children[0], style, document, optical_style, asset_dir=asset_dir)
        lead = p.get("lead_bp", size * 0.65)
        gap = p.get("gap_bp", size * 0.12)
        top = p.get("bar_y_bp", child.top - gap)
        width = lead + child.width + size * 0.08
        points = [
            ("M", [0.0, -size * 0.25]),
            ("L", [lead * 0.22, -size * 0.32]),
            ("L", [lead * 0.48, child.bottom]),
            ("L", [lead * 0.85, top]),
            ("L", [width, top]),
        ]
        return ComposedBox(
            width,
            top - thickness / 2,
            max(child.bottom, thickness / 2),
            translate_items(child.items, lead, 0) + [_path(points, thickness, style.color)],
        )
    if node.kind == "scripts":
        base = math_box(node.children[0], style, document, optical_style, asset_dir=asset_dir)
        scale = p.get("scale", 0.7)
        if not 0.3 <= scale <= 1.5:
            raise ValueError("Script scale outside optical bounds")
        script_style = style.model_copy(update={"size_bp": size * scale})
        sup = math_box(node.children[1], script_style, document, "text", asset_dir=asset_dir)
        sx = base.width + p.get("gap_bp", size * 0.05)
        sy = p.get("sup_y_bp", -size * 0.55)
        items = base.items + translate_items(sup.items, sx, sy)
        bottom, top, width = base.bottom, min(base.top, sup.top + sy), sx + sup.width
        if len(node.children) == 3:
            sub = math_box(node.children[2], script_style, document, "text", asset_dir=asset_dir)
            suby = p.get("sub_y_bp", size * 0.3)
            items += translate_items(sub.items, sx, suby)
            width, bottom = max(width, sx + sub.width), max(bottom, suby + sub.bottom)
        return ComposedBox(width, top, bottom, items)
    if node.kind == "delimited":
        child = math_box(node.children[0], style, document, optical_style, asset_dir=asset_dir)
        gap = p.get("gap_bp", size * 0.12)
        hook = p.get("hook_bp", size * 0.16)
        top = p.get("top_bp", child.top - size * 0.1)
        bottom = p.get("bottom_bp", child.bottom + size * 0.1)
        if top >= bottom:
            raise ValueError("Delimiter has inverted bounds")
        inset = p.get("left_inset_bp", hook + gap)
        right_inset = p.get("right_inset_bp", hook + gap)
        width = child.width + inset + right_inset
        paths = [
            _path(
                [
                    ("M", [hook, top]),
                    ("L", [0.0, top]),
                    ("L", [0.0, bottom]),
                    ("L", [hook, bottom]),
                ],
                thickness,
                style.color,
            ),
            _path(
                [
                    ("M", [width - hook, top]),
                    ("L", [width, top]),
                    ("L", [width, bottom]),
                    ("L", [width - hook, bottom]),
                ],
                thickness,
                style.color,
            ),
        ]
        return ComposedBox(
            width,
            min(child.top, top - thickness / 2),
            max(child.bottom, bottom + thickness / 2),
            translate_items(child.items, inset, 0) + paths,
        )
    raise ValueError(f"Unsupported native math node: {node.kind}")
