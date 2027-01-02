"""Only measured paint and validated design choices cross the Typst boundary."""

import re


def background(graph):
    paint = []
    for surface in graph.surfaces.values():
        x, y, r, b = surface.box
        if not (0 <= x < r and 0 <= y < b):
            raise ValueError("degenerate decoration")
        paint.append(
            f'place(top+left,dx:{x}pt,dy:{y}pt,rect(width:{r - x}pt,height:{b - y}pt,fill:rgb("{surface.fill}"),stroke:none))'
        )
    return (
        "#set page(background: context if counter(page).get().first()==1 {"
        + "; ".join(paint)
        + "})\n"
        if paint
        else ""
    )


def style_for(graph, first, *, explicit_weight=False):
    item = next(s for s in graph.composition.streams if s.order[0] == first)
    style = item.style
    settings = []
    if item.role == "heading":
        settings.append("set text(size:1.6em)" if style == "display" else "set text(size:1.2em)")
    if style in ("strong", "display") and not explicit_weight:
        settings.append('set text(weight:"bold")')
    if style == "accent":
        color = graph.colors[first]
        if not re.fullmatch(r"#[0-9a-f]{6}", color):
            raise ValueError("invalid ink")
        settings.append(f'set text(fill:rgb("{color}"))')
    if style == "upright":
        settings += ["set par(leading:0.08em,spacing:0.15em,justify:false)", "set align(center)"]
    if style in ("center", "display") or any(
        e.kind == "caption_of" and e.source == f"R{first}" for e in graph.edges
    ):
        settings.append("set align(center)")
    for treatment in getattr(graph.composition, "treatments", ()):
        if treatment.first != first:
            continue
        if treatment.align != "start":
            settings.append(f"set align({treatment.align})")
        if treatment.emphasis and not explicit_weight:
            settings.append('set text(weight:"bold")')
        if treatment.accent:
            color = graph.colors[first]
            if not re.fullmatch(r"#[0-9a-f]{6}", color):
                raise ValueError("invalid ink")
            settings.append(f'set text(fill:rgb("{color}"))')
    return "; ".join([*settings, "it"])


def rich_opportunities(paragraphs, marks):
    from bookrecon.ir.publication import annotate

    from .literals import encode_typst_string_literal as quote

    effects = {
        None: "it",
        "italic": 'text(style:"italic",it)',
        "bold": 'text(weight:"bold",it)',
        "sup": "super(it)",
        "sub": "sub(it)",
        "bold-italic": 'text(weight:"bold",style:"italic",it)',
    }
    return [
        " + ".join(
            f"opportunities({quote(text)},it => {effects[effect]})" for text, effect in spans
        )
        for spans in annotate(paragraphs, marks)
    ]


def paired_fields(paragraphs, rows, leading):
    """Use one shared track ratio for semantic field pairs, with natural wrapping."""
    from statistics import median

    from bookrecon.ir.ocr_flow import join_fragments

    from .literals import encode_typst_string_literal as quote

    pairs = []
    for ids in paragraphs:
        if len(ids) != 2:
            continue
        a, b = (rows[i - 1] for i in ids)
        if a[2] <= b[0] and min(a[3], b[3]) > max(a[1], b[1]):
            pairs.append((a[0], b[0], b[2]))
    if len(pairs) < 2:
        raise ValueError(
            "paired style needs at least two aligned pairs of OCR fields inside ONE stream "
            "(group consecutive paired regions into one stream with each pair's left OCR ID in starts, or use style='plain')"
        )
    x, tab, right = map(median, zip(*pairs, strict=True))
    if max(abs(t - tab) for _, t, _ in pairs) > (right - x) * 0.1:
        raise ValueError(
            "inconsistent tab evidence across pairs (if horizontal gaps are uniform while left "
            "field widths vary, use style='spaced' instead of 'paired', or split streams)"
        )
    ratio = (tab - x) / (right - x)
    if not 0.1 < ratio < 0.9:
        raise ValueError("ambiguous field widths")
    cells = []
    for ids in paragraphs:
        texts = [rows[i - 1][4] for i in ids]
        if len(ids) == 2 and rows[ids[0] - 1][2] <= rows[ids[1] - 1][0]:
            cells.extend(f"text({quote(t)})" for t in texts)
        else:
            cells.append(f"grid.cell(colspan:2,text({quote(join_fragments(texts))}))")
    return f"(grid(columns:({ratio * 100}%,1fr),row-gutter:{leading}pt," + ",".join(cells) + "),)"


def spaced_fields(paragraphs, rows, em):
    """One relative separator across a stream, recomputed by Typst during reflow."""
    from statistics import median

    from bookrecon.ir.ocr_flow import join_fragments
    from bookrecon.measure.components import field_gap

    from .literals import encode_typst_string_literal as quote

    pairs = {}
    for ids in paragraphs:
        if len(ids) == 2:
            a, b = ids
            gap = field_gap(rows[a - 1], rows[b - 1])
            if gap:
                pairs[a] = gap / em
    if len(pairs) < 2:
        raise ValueError(
            "spaced requires at least two horizontal pairs inside ONE stream "
            "(group consecutive paired regions into one stream with each pair's left OCR ID in starts, or use style='plain')"
        )
    width = median(pairs.values())
    if width < 0.5 or max(abs(v - width) for v in pairs.values()) > 0.5:
        raise ValueError(
            "inconsistent gap evidence across pairs (use style='paired' if right fields share a "
            "tab stop, or split incompatible lines / use style='plain')"
        )
    chunks = []
    for ids in paragraphs:
        texts = [rows[i - 1][4] for i in ids]
        if ids[0] in pairs:
            content = f"text({quote(texts[0])})+h({width:.3f}em)+text({quote(texts[1])})"
        else:
            content = f"text({quote(join_fragments(texts))})"
        chunks.append(f"({content},)" if not chunks else f"(parbreak()+{content},)")
    return " + ".join(chunks)
