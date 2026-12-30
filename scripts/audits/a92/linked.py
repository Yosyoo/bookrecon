"""Lower reviewed attachments into Typst notes, page furniture and paragraph flow."""

import sys
from collections import defaultdict
from pathlib import Path

import typst

from bookrecon.ir.ocr_flow import check_links, join_fragments
from bookrecon.typst_engine.literals import encode_typst_string_literal as quote

from .proof import program
from .render import norm, observe
from .scan import read, write


def literal(b):
    return quote(join_fragments([t for _, _, t in b["rows"]]))


def resolve(items, a, count):
    check_links(a, items)
    notes = defaultdict(list)
    for child, parent in a["links"]:
        notes[parent].append(child)
    detached = {i for i, _ in a["links"]}
    joined = {tuple(pair) for pair in a["joins"]}
    used = set()
    furniture = {"running": [[] for _ in range(count)], "folio": [[] for _ in range(count)]}
    flow = []
    last = None
    for i in a["order"]:
        b = items[i]
        role = b["role"]
        if i in detached:
            continue
        if role in furniture:
            furniture[role][b["rows"][0][0]].append(literal(b))
            continue
        marks = ""
        for k in notes[i]:
            if k in used:
                marks += f"#footnote(<ref{k}>)"
            else:
                marks += f"#footnote[#text({literal(items[k])})]<ref{k}>"
                used.add(k)
        if (last, i) in joined or (i in a["inline"] and flow and flow[-1]["role"] == "body"):
            flow[-1]["rows"].extend(b["rows"])
            flow[-1]["marks"] += marks
        else:
            flow.append({**b, "rows": list(b["rows"]), "marks": marks})
        last = i
    if used != detached:
        raise ValueError("Unbound note")
    extras = []
    for role, slot in (("running", "header"), ("folio", "footer")):
        array = ",".join(
            "[" + " ".join(f"#text({s})" for s in page) + "]" for page in furniture[role]
        )
        extras.append(
            f"#set page({slot}: context ({array},).at(counter(page).get().first()-1,default:[]))"
        )
    return flow, "\n".join(extras)


def linked(d, ns):
    items = read(d / "proof-review/items.json")
    a = read(d / "links.json")
    pages = [read(d / str(n) / "ocr.json") for n in ns]
    frozen = read(d / "frozen.json")
    params = frozen["active"]["diagnostic"]
    flow, extras = resolve(items, a, len(ns))
    wide = [pages[j]["rows"][k - 1] for b in flow if b["columns"] > 1 for j, k, _ in b["rows"]]
    span = max(r[2] for r in wide) - min(r[0] for r in wide) if wide else None
    size = pages[0]["size"]
    src = program(size, frozen["font"], params, flow, extras, span)
    dest = d / "linked-flow"
    dest.mkdir()
    (dest / "flow.typ").write_text(src)
    (dest / "flow.pdf").write_bytes(typst.compile(src.encode(), font_paths=["fonts"]))
    expected = [(j, norm(t)) for i in a["order"] for j, _, t in items[i]["rows"]]
    stats = observe(dest, ns, expected)
    write(dest / "metrics.json", stats)
    print(d.name, stats)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for k, m in read(root / "split.json").items():
        linked(root / k, m["target"])
