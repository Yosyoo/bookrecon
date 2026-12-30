"""Ablation on interleaving. All recognized material flows, including display drafts."""

import sys
from pathlib import Path

import typst

from bookrecon.ir.ocr_flow import join_fragments, validate
from bookrecon.typst_engine.literals import encode_typst_string_literal as quote

from .render import norm, observe
from .scan import read, write


def blocks(pages, answers):
    validate(answers, [p["rows"] for p in pages])
    result = []
    for j, (page, a) in enumerate(zip(pages, answers, strict=True)):
        first = True
        for g in a["groups"]:
            role = g["role"]
            for index, i in enumerate(g["ids"]):
                link = (
                    index == 0
                    and role == "body"
                    and first
                    and a["continues"]
                    and result
                    and result[-1]["role"] == "body"
                    and result[-1]["columns"] == a["columns"]
                )
                if (not index and not link) or (index and i in g["starts"]):
                    result.append(
                        {"role": role, "columns": a["columns"] if role == "body" else 1, "rows": []}
                    )
                result[-1]["rows"].append((j, i, page["rows"][i - 1][4]))
                if role == "body":
                    first = False
    return result


def program(size, family, params, items, extras="", span=None):
    w, h = size
    width, pt, tracking, pitch, indent = params
    margin = (w - width) / 2
    if margin <= 0 or pitch <= pt:
        raise ValueError("invalid geometry")
    settings = f"""#set page(width:{w}pt,height:{h}pt,margin:(x:{margin}pt,y:10%))
#set text(font:{quote(family)},size:{pt}pt,tracking:{tracking}pt,top-edge:0.85em,bottom-edge:0.15em,hyphenate:false)
#set par(spacing:{pitch - pt}pt,leading:{pitch - pt}pt,justify:true)
"""
    parts = [extras]
    columns = 1
    for b in items:
        value = quote(join_fragments([t for _, _, t in b["rows"]]))
        role = b["role"]
        if b["columns"] != columns:
            if columns > 1:
                parts.append("]]]" if span else "]")
            columns = b["columns"]
            if columns > 1:
                parts.append(
                    (f"#align(center)[#block(width:{span}pt)[" if span else "")
                    + f"#columns({columns},gutter:1em)["
                )
        if role == "body":
            parts.append(
                f"#par(first-line-indent:(amount:{indent}em,all:true))[#text({value}){b.get('marks', '')}]"
            )
        elif role == "heading":
            parts.append(f"#block[#strong[#text({value})]]")
        elif role in ("formula", "verse", "caption"):
            parts.append(f"#align(center)[#text({value})]")
        else:
            parts.append(f"#block[#text({value})]")
    if columns > 1:
        parts.append("]]]" if span else "]")
    return settings + "\n\n".join(parts)


def proof(d, ns):
    pages = [read(d / str(n) / "ocr.json") for n in ns]
    params = read(d / "frozen.json")
    for version in ("target", "review"):
        dest = d / f"proof-{version}"
        dest.mkdir()
        items = blocks(pages, read(d / f"{version}.json"))
        write(dest / "items.json", items)
        src = program(pages[0]["size"], params["font"], params["active"]["diagnostic"], items)
        (dest / "flow.typ").write_text(src)
        (dest / "flow.pdf").write_bytes(typst.compile(src.encode(), font_paths=["fonts"]))
        expected = [(j, norm(t)) for b in items for j, _, t in b["rows"]]
        stats = observe(dest, ns, expected)
        write(dest / "metrics.json", stats)
        print(d.name, version, stats)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for k, m in read(root / "split.json").items():
        proof(root / k, m["target"])
