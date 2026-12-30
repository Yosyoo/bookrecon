"""Private scorer. The inversion process cannot request scores while searching."""

import json
import sys
from pathlib import Path

import pypdfium2 as pdfium
import typst
from PIL import Image

from bookrecon.ir.book import BookIR
from bookrecon.typst_engine.thread import compile_threads

if __package__:
    from .a7 import compare, observe
    from .a8_source import press
else:
    from a7 import compare, observe
    from a8_source import press


def pairs(folder, a, b):
    equal = True
    with pdfium.PdfDocument(a) as left, pdfium.PdfDocument(b) as right:
        for i in range(max(len(left), len(right))):
            pics = [
                doc[i].render(scale=1.5).to_pil().convert("RGB") if i < len(doc) else None
                for doc in (left, right)
            ]
            w, h = next(p for p in pics if p).size
            out = Image.new("RGB", (2 * w + 6, h), "#aabccc")
            for j, p in enumerate(pics):
                if p:
                    out.paste(p, (j * (w + 6), 0))
            out.save(folder / f"compare-p{i + 1}.png")
            equal = equal and pics[0] == pics[1]
    return equal


def edit_text(role):
    return (
        " A second expedition followed the same route during the spring. Fresh observations changed the conclusions of the researchers."
        if role == "body"
        else " Check the printed schedule for additional hours. A map and a full guide can be obtained at the counter."
    ) * 7


def score(d, edit, mode=""):
    truth = json.loads((d / "truth.json").read_text())
    if mode:
        d = d / mode
    book = BookIR.model_validate_json((d / "recovered.json").read_text())
    graph = book.masters["page"].graph
    expected = sorted((s["role"], s["columns"], s["text"]) for s in truth["streams"])
    got = sorted(
        (s.role, list(map(int, s.frames)), s.paragraphs[0][0].text) for s in book.streams.values()
    )
    structure = expected == got
    params = {
        k: getattr(book.design, k) - truth[k] for k in ("margin", "leading", "body_size", "gutter")
    }
    params["widths"] = [a - b for a, b in zip(graph.columns, truth["columns"])]
    if edit in ("body", "aside"):
        for s in truth["streams"]:
            if s["role"] == edit:
                s["text"] += edit_text(edit)
        for flow in book.streams.values():
            if flow.role == edit:
                flow.paragraphs[0][0].text += edit_text(edit)
    if edit == "wider":
        truth["width"] += 48
        total = sum(truth["columns"])
        truth["columns"] = [w * (total + 48) / total for w in truth["columns"]]
        book.design.width += 48
    folder = d / edit
    folder.mkdir()
    ref = press(truth)
    src = compile_threads(book)
    (folder / "reference.typ").write_text(ref)
    (folder / "trial.typ").write_text(src)
    a = typst.compile(ref.encode())
    b = typst.compile(src.encode())
    (folder / "reference.pdf").write_bytes(a)
    (folder / "trial.pdf").write_bytes(b)
    return {
        "structure": structure,
        "errors": params,
        "pixels": pairs(folder, a, b),
        **compare(observe(a), observe(b)),
    }


def main(root, mode=""):
    with (root / (f"{mode}.jsonl" if mode else "scores.jsonl")).open("x") as output:
        for d in sorted(p.parent for p in root.glob("*/truth.json")):
            for edit in ("base", "body", "aside", "wider"):
                try:
                    result = score(d, edit, mode)
                except (FileNotFoundError, ValueError, typst.TypstError) as exc:
                    result = {"exact": False, "failure": type(exc).__name__}
                print(json.dumps({"case": d.name, "edit": edit, **result}), file=output, flush=True)


if __name__ == "__main__":
    main(
        Path(sys.argv[1]),
        "final"
        if "--final" in sys.argv
        else "dense"
        if "--dense" in sys.argv
        else "paired"
        if "--paired" in sys.argv
        else "",
    )
