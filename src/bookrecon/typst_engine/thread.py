"""Experimental Typst lowering for explicitly bound, known-structure BookIR."""

import re
from pathlib import Path

from ..ir.book import BookIR, ContentStream
from .literals import encode_typst_string_literal as quote


def _parts(stream: ContentStream, *, split=True):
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
        or stream.frames != sheet.frames
    ):
        return None
    tracks = bands[0].tracks
    if len({t.weight for t in tracks}) != 1:
        return None
    return len(tracks), stream


def compile_threads(book: BookIR) -> str:
    """Generate editable Typst. No implicit interpretation of unbound PageIRs."""
    book = BookIR.model_validate(book.model_dump())
    if not book.sheets:
        raise ValueError("explicit frame bindings required")
    d = book.design
    code = [
        Path(__file__).with_suffix(".typ").read_text(),
        f"#set page(width: {d.width}pt, height: {d.height}pt, margin: {d.margin}pt)",
        f'#set text(font: ({quote(d.font)}, "Songti SC", "Source Han Serif CN"), size: {d.body_size}pt, hyphenate: false)',
        f'#set par(leading: {d.leading}pt, spacing: {d.leading}pt, linebreaks: "simple")',
    ]
    if native := _native_columns(book):
        n, stream = native
        code.extend(
            [
                f"#set page(columns: {n})",
                f"#set columns(gutter: {d.gutter}pt)",
                '#context assert(counter(page).final().first() <= 1, message: "stream overflow")',
                "#(" + " + ".join(_parts(stream, split=False)) + ")",
            ]
        )
        return "\n".join(code[1:])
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
        count = len(styles) + len(bs) - 1
        reserve = "".join(f" - measure(block(width: {width}pt, {x})).height" for x in styles)
        code += [
            f"let free{i} = {height - count * d.gutter}pt{reserve}",
            f'assert(free{i} > 0pt, message: "no body space")',
        ]
        items = [f"block(width: {width}pt, {header})"] if sheet.heading else []
        keys = iter(sheet.frames)
        for band_idx, band in enumerate(bs):
            h = f"(free{i} * {band.weight / sum(a.weight for a in bs)})"
            net = width - d.gutter * (len(band.tracks) - 1)
            widths = []
            cells = []
            for t in band.tracks:
                key = next(keys)
                w = f"{net * t.weight / sum(a.weight for a in band.tracks)}pt"
                widths.append(w)
                if t.kind == "figure":
                    obj = f'rect(width: {w}, height: {h}, fill: rgb("a2c9cd"))'
                elif t.kind == "table":
                    rows = book.tables[key]
                    data = ",".join(f"text({quote(x)})" for row in rows for x in row)
                    obj = f"table(columns: ({len(rows[0])} * (1fr,)), {data})"
                    code.append(
                        f'assert(measure(block(width: {w}, {obj})).height <= {h}, message: "table overflow")'
                    )
                else:
                    peers[key] = (i, band_idx)
                    dims[key] = f"({quote(key)}, {w}, {h})"
                    obj = f"cells.at({quote(key)})"
                cells.append(f"block(width: {w}, height: {h}, breakable: false, {obj})")
            items.append(
                f"grid(columns: ({','.join(widths)},), column-gutter: {d.gutter}pt, {','.join(cells)})"
            )
        if sheet.bottom_note:
            items.append(f"block(width: {width}pt, {note})")
        pages.append(f"stack(dir: ttb,spacing: {d.gutter}pt,{','.join(items)})")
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
