"""Experimental Typst lowering for explicitly bound, known-structure BookIR."""

import re
from pathlib import Path

from ..glyphs.font_catalog import typst_family_name
from ..ir.book import BookIR, ContentStream
from .literals import encode_typst_string_literal as quote


def _parts(stream: ContentStream, *, split=True, notes=None):
    """One source literal per editable inline run, including in threaded frames."""
    for i, para in enumerate(stream.paragraphs):
        for j, run in enumerate(para):
            if run.kind == "math":
                if not re.fullmatch(r"[a-zA-Z0-9]+(?: *[+=-] *[a-zA-Z0-9]+)*", run.text):
                    raise ValueError("unsupported inline expression")
                value = f"[${run.text}$]"
                if split:
                    value = f"({value},)"
            else:
                style = {"strong": "strong", "emphasis": "emph", "text": "(it => it)"}[run.kind]
                literal = quote(run.text)
                if split:
                    value = f"opportunities({literal}, {style})"
                else:
                    value = f"{style}(text({literal}))"
            if run.note_id is not None and not split:
                note = notes[run.note_id]
                content = " + ".join(_parts(note, split=False))
                value = f"{value} + footnote({content})"
            if i and j == 0:
                # Keep the paragraph boundary attached to the first fragment.
                value = f"paragraph-start({value})" if split else f"parbreak() + {value}"
            yield value


def _native_columns(book):
    """Keep native widow and orphan control when a whole master is one flow."""
    if len(book.sheets) != 1 or len(book.streams) != 1:
        return None
    sheet = book.sheets[0]
    bands = book.masters[sheet.master].bands
    stream = next(iter(book.streams.values()))
    if (
        stream.balance_last_band
        or sheet.heading
        or sheet.bottom_note
        or len(bands) != 1
        or any(t.kind != "flow" for t in bands[0].tracks)
        or stream.frames != sheet.frames
    ):
        return None
    tracks = bands[0].tracks
    if len({t.weight for t in tracks}) != 1:
        return None
    return len(tracks), stream


def _tree(bands, width, height, gap, keys, dims, book, checks, peers, scope):
    """Lower a slicing tree to local Typst grids. Heights remain expressions
    of the remaining room after live page-note measurement."""
    total = sum(b.weight for b in bands)
    items = []
    free = f"({height} - {(len(bands) - 1) * gap}pt)"
    for idx, band in enumerate(bands):
        h = f"({free} * {band.weight / total})"
        net = width - gap * (len(band.tracks) - 1)
        widths = []
        cells = []
        for pos, t in enumerate(band.tracks):
            local = net * t.weight / sum(x.weight for x in band.tracks)
            w = f"{local}pt"
            widths.append(w)
            if t.bands:
                obj = _tree(
                    t.bands, local, h, gap, keys, dims, book, checks, peers, (*scope, idx, pos)
                )
            else:
                key = next(keys)
                if t.kind == "figure":
                    obj = f'rect(width: {w}, height: {h}, fill: rgb("a2c9cd"))'
                elif t.kind == "table":
                    rows = book.tables[key]
                    data = ",".join(f"text({quote(x)})" for row in rows for x in row)
                    obj = f"table(columns: ({len(rows[0])} * (1fr,)), {data})"
                    checks.append(
                        f'assert(measure(block(width: {w}, {obj})).height <= {h}, message: "table overflow")'
                    )
                else:
                    peers[key] = (*scope, idx)
                    dims[key] = f"({quote(key)}, {w}, {h})"
                    obj = f"cells.at({quote(key)})"
            cells.append(f"block(width: {w}, height: {h}, breakable: false, {obj})")
        items.append(
            f"grid(columns: ({','.join(widths)},), column-gutter: {gap}pt, {','.join(cells)})"
        )
    return f"stack(dir: ttb,spacing: {gap}pt,{','.join(items)})"


def _graph(graph, width, height, gap, names, dims, peers, page):
    """Lower shared boundaries directly, including non-slicing floorplans."""
    net = width - gap * (len(graph.columns) - 1)
    cols = [net * v / sum(graph.columns) for v in graph.columns]
    rows = [
        f"(({height} - {(len(graph.rows) - 1) * gap}pt) * {v / sum(graph.rows)})"
        for v in graph.rows
    ]
    items = []
    for key, r in zip(names, graph.regions, strict=True):
        w = f"{sum(cols[r.x : r.x + r.cols]) + gap * (r.cols - 1)}pt"
        h = "(" + " + ".join(rows[r.y : r.y + r.rows]) + f" + {gap * (r.rows - 1)}pt)"
        if r.kind == "figure":
            obj = f'rect(width:{w},height:{h},fill:rgb("a2c9cd"))'
        else:
            dims[key] = f"({quote(key)}, {w}, {h})"
            peers[key] = (page, r.y, r.rows)
            obj = f"cells.at({quote(key)})"
        items.append(
            f"grid.cell(x:{r.x},y:{r.y},colspan:{r.cols},rowspan:{r.rows},block(width:{w},height:{h},breakable:false,{obj}))"
        )
    widths = ",".join(f"{c}pt" for c in cols)
    return f"grid(columns:({widths},),rows:({','.join(rows)},),gutter:{gap}pt,{','.join(items)})"


def _annotated(book, stream):
    # Keep an anchor with its preceding opportunity. No note appears until
    # the page actually contains that opportunity.
    spans = iter(_parts(stream))
    for para in stream.paragraphs:
        for i, run in enumerate(para):
            note = "()"
            if run.note_id is not None:
                note = " + ".join(_parts(book.footnotes[run.note_id]))
            end = "true" if i + 1 == len(para) else "false"
            yield f"({next(spans)}, {note}, {end})"


def compile_threads(book: BookIR) -> str:
    """Generate editable Typst. No implicit interpretation of unbound PageIRs."""
    book = BookIR.model_validate(book.model_dump())
    if not book.sheets:
        raise ValueError("explicit frame bindings required")
    d = book.design
    code = [
        Path(__file__).with_suffix(".typ").read_text(),
        f"#set page(width: {d.width}pt, height: {d.height}pt, margin: {d.margin}pt)",
        f'#set text(font: ({quote(typst_family_name(d.font))}, "Songti SC", "Source Han Serif"), size: {d.body_size}pt, hyphenate: false)',
        f'#set par(leading: {d.leading}pt, spacing: {d.leading}pt, linebreaks: "simple")',
    ]
    limit = book.page_limit if book.pagination == "repeat" else len(book.sheets)
    if native := _native_columns(book):
        n, stream = native
        code.extend(
            [
                f"#set page(columns: {n})",
                f"#set columns(gutter: {d.gutter}pt)",
                f'#context assert(counter(page).final().first() <= {limit}, message: "stream overflow")',
                "#(" + " + ".join(_parts(stream, split=False, notes=book.footnotes)) + ")",
            ]
        )
        return "\n".join(code[1:])
    dynamic = book.pagination == "repeat" or bool(book.footnotes)
    if dynamic:
        if not book.streams or book.tables or any(s.bottom_note for s in book.sheets):
            raise ValueError("dynamic frames need flows and no fixed table or bottom note")
        if len(book.sheets) > 2 or book.pagination != "repeat" and len(book.sheets) > 1:
            raise ValueError("expected an opener and optional repeat master")
        streams = sorted(
            book.streams.values(),
            key=lambda s: (not any(r.note_id for p in s.paragraphs for r in p), s.role != "body"),
        )
        if any(r.note_id for s in streams[1:] for p in s.paragraphs for r in p):
            raise ValueError("only one annotated flow can own the shared note area")
        if any(s.balance_last_band for s in streams):
            raise ValueError("dynamic balancing is not supported")
        code.append(Path(__file__).with_name("paginate.typ").read_text())
    code.extend(["#context {", "let cells = (:)"])
    pages = []
    dims = {}
    peers = {}
    for i, sheet in enumerate(book.sheets):
        bs = book.masters[sheet.master].bands
        width = d.width - 2 * d.margin
        height = d.height - 2 * d.margin
        header = f'text(size: 1.4em, weight: "bold", {quote(sheet.heading)})'
        note = f"text(size: 0.8em, {quote(sheet.bottom_note)})"
        styles = [x for x, y in [(header, sheet.heading), (note, sheet.bottom_note)] if y]
        count = len(styles)
        reserve = "".join(f" - measure(block(width: {width}pt, {x})).height" for x in styles)
        code += [
            f"let free{i} = {height - count * d.gutter}pt{reserve}",
            f'assert(free{i} > 0pt, message: "no body space")',
        ]
        items = [f"block(width: {width}pt, {header})"] if sheet.heading else []
        checks = []
        graph = book.masters[sheet.master].graph
        tree = (
            _graph(
                graph,
                width,
                "room" if dynamic else f"free{i}",
                d.gutter,
                sheet.frames,
                dims,
                peers,
                i,
            )
            if graph
            else _tree(
                bs,
                width,
                "room" if dynamic else f"free{i}",
                d.gutter,
                iter(sheet.frames),
                dims,
                book,
                checks,
                peers,
                (i,),
            )
        )
        if dynamic:
            chains = []
            for stream in streams:
                chain = ",".join(dims[k] for k in stream.frames if k in sheet.frames)
                if not chain:
                    raise ValueError("every live flow needs a frame on each template")
                chains.append(f"({chain},)")
            slots = chains[0]
            parallel = "(" + ",".join(chains[1:]) + ",)" if chains[1:] else "()"
            cap = f"free{i}" if sheet.heading else f"{height}pt"
            pages.append(
                f"(capacity: {cap}, slots: room => {slots}, parallel: room => {parallel}, draw: (room,cells) => {tree}, title: {items[0] if items else 'none'})"
            )
            if len(book.sheets) == 1 and sheet.heading and book.pagination == "repeat":
                pages.append(
                    f"(capacity: {height}pt, slots: room => {slots}, parallel: room => {parallel}, draw: (room,cells) => {tree}, title: none)"
                )
            continue
        code.extend(checks)
        items.append(tree)
        if sheet.bottom_note:
            items.append(f"block(width: {width}pt, {note})")
        pages.append(f"stack(dir: ttb,spacing: {d.gutter}pt,{','.join(items)})")
    if dynamic:
        chunks = ",\n".join(_annotated(book, streams[0]))
        others = ["(" + ",".join(_annotated(book, flow)) + ",)" for flow in streams[1:]]
        concurrent = "(" + ",".join(others) + ",)" if others else "()"
        code.extend(
            [
                f"paginate(({chunks},), {concurrent}, ({','.join(pages)},), {width}pt, {d.gutter}pt, {limit})",
                "}",
            ]
        )
        return "\n".join(code)
    for stream in book.streams.values():
        spans = " +\n".join(_parts(stream))
        frames = ",".join(dims[k] for k in stream.frames)
        balance = 0
        if stream.balance_last_band:
            for key in reversed(stream.frames):
                if peers[key] != peers[stream.frames[-1]]:
                    break
                balance += 1
        code.append(f"cells += thread(({spans}), ({frames},), balance: {balance})")
    code.extend(["\npagebreak()\n".join(pages), "}"])
    return "\n".join(code)
