"""Research-only flow diagnostics. Independent material remains in the stream manifest."""

import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import pdfplumber
import pypdfium2 as pdfium
import typst
from PIL import Image

from bookrecon.bench.strict_eval import _count_char_overlap_collisions
from bookrecon.ir.ocr_flow import recover
from bookrecon.typst_engine.literals import encode_typst_string_literal as quote

from .scan import read, write


def norm(t):
    return "".join(unicodedata.normalize("NFKC", t).split())


def source(size, family, params, stream, continued, columns):
    w, h = size
    width, pt, tracking, pitch, indent = params
    margin = (w - width * columns - (columns - 1) * pt) / 2
    if margin <= 0 or pitch <= pt:
        raise ValueError("invalid geometry")
    settings = f"""#set page(width:{w}pt,height:{h}pt,margin:(x:{margin}pt,y:10%),columns:{columns})
#set columns(gutter:{pt}pt)
#set text(font:{quote(family)},size:{pt}pt,tracking:{tracking}pt,top-edge:0.85em,bottom-edge:0.15em,hyphenate:false)
#set par(spacing:{pitch - pt}pt,leading:{pitch - pt}pt,justify:true,first-line-indent:(amount:{indent}em,all:true))
"""
    paras = [f"#text({quote(p[0].text)})" for p in stream.paragraphs]
    if continued:
        paras[0] = "#par(first-line-indent:0pt)[" + paras[0] + "]"
    return settings + "\n\n".join(paras)


def observe(dest, ns, expected):
    out = []
    collisions = images = 0
    with pdfplumber.open(dest / "flow.pdf") as doc, pdfium.PdfDocument(dest / "flow.pdf") as pdf:
        count = len(pdf)
        for i, page in enumerate(doc.pages):
            collisions += _count_char_overlap_collisions(page.chars)
            images += len(page.images)
            for line in page.extract_text_lines(x_tolerance=1, y_tolerance=2):
                out.append((i, norm(line["text"]), line["x0"], line["top"]))
        for i in range(max(len(ns), len(pdf))):
            left = Image.open(dest.parent / str(ns[i]) / "scan.png") if i < len(ns) else None
            right = pdf[i].render(scale=2.5).to_pil() if i < len(pdf) else None
            w, h = (left or right).size
            canvas = Image.new("RGB", (2 * w + 5, h), "#b6bec6")
            if left:
                canvas.paste(left)
            if right:
                canvas.paste(right, (w + 5, 0))
            canvas.save(dest / f"compare-p{i + 1}.png")

    def flatten(rows):
        return "".join(r[1] for r in rows), [(r[0], j) for j, r in enumerate(rows) for _ in r[1]]

    a, ia = flatten(expected)
    b, ib = flatten(out)
    pairs = [
        (i + k, j + k)
        for i, j, n in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
        for k in range(n)
    ]
    same = sum(ia[i][0] == ib[j][0] for i, j in pairs)
    exact = sum(ia[i] == ib[j] for i, j in pairs)
    write(dest / "lines.json", out)
    return {
        "pages": count,
        "chars": len(a),
        "recall": len(pairs) / len(a),
        "precision": len(pairs) / max(1, len(b)),
        "same_page": same / len(a),
        "same_line": exact / len(a),
        "collisions": collisions,
        "images": images,
    }


def render(d, ns):
    decisions = read(d / "target.json")
    pages = [read(d / str(n) / "ocr.json") for n in ns]
    body, other = recover([(n, p["rows"], a) for n, p, a in zip(ns, pages, decisions, strict=True)])
    frozen = read(d / "frozen.json")
    expected = [
        (j, norm(p["rows"][i - 1][4]))
        for j, (p, a) in enumerate(zip(pages, decisions, strict=True))
        for g in a["groups"]
        if g["role"] == "body"
        for i in g["ids"]
    ]
    write(
        d / "streams.json",
        {
            "body": body.model_dump(),
            "other": {k: [role, s.model_dump()] for k, (role, s) in other.items()},
        },
    )
    probes = read(d / "controls.json")
    variants = {
        "seed": frozen["seed"],
        **{n: v["diagnostic"] for n, v in probes.items() if "diagnostic" in v},
    }
    scores = {}
    for name, params in variants.items():
        dest = d / ("flow-" + name)
        dest.mkdir()
        src = source(
            pages[0]["size"],
            frozen["font"],
            params,
            body,
            decisions[0]["continues"],
            frozen["columns"],
        )
        (dest / "flow.typ").write_text(src)
        (dest / "flow.pdf").write_bytes(typst.compile(src.encode(), font_paths=["fonts"]))
        scores[name] = observe(dest, ns, expected)
        print(d.name, name, scores[name], flush=True)
    write(d / "metrics.json", scores)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for k, m in read(root / "split.json").items():
        render(root / k, m["target"])
