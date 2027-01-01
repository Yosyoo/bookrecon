"""Controlled typography inversion. No model response, OCR plan or scan-book output."""

import sys
from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path
from random import Random

import numpy as np
import pdfplumber
import pypdfium2 as pdfium
import typst
from PIL import Image

from bookrecon.bench.flow_truth import compare_truth
from bookrecon.solver.imprint import Impression
from bookrecon.typst_engine.literals import encode_typst_string_literal as quote

from ..a92.scan import write
from .inverse import Style
from .joint import search, topology


def article(seed, latin):
    rng = Random(seed)
    words = (
        [
            "village",
            "wind",
            "floor",
            "office",
            "valley",
            "leaves",
            "relative",
            "illumination",
            "fine",
            "affine",
            "width",
            "motion",
        ]
        if latin
        else list("青山微雨江河月光远近天空晴朗树叶飞鸟沙石道路春秋")
    )
    return (" " if latin else "").join(rng.choices(words, k=57 if latin else 172))


def reference(family, pt, tracking, pitch, indent, width, text):
    # Direct native paragraph, independent of Style.wrap and the search.
    return f"""#set page(width:320pt,height:440pt,margin:(left:37pt,top:31pt,rest:8pt))
#set text(font:{quote(family)},size:{pt}pt,weight:400,tracking:{tracking}pt,top-edge:0.85em,bottom-edge:-0.15em)
#set par(leading:{pitch - pt}pt,justify:true)
#block(width:{width}pt)[#h({indent}em)#text({quote(text)})]"""


def proposal(s, width, text):
    return f"""#set page(width:320pt,height:440pt,margin:(left:34pt,top:29pt,rest:8pt))
#set text(top-edge:0.85em,bottom-edge:-0.15em)
#set par(justify:true)
#let apply = {s.wrap("it => it")}
#block(width:{width + s.width}pt,apply(h({s.indent}em)+text({quote(text)})))"""


def raster(path):
    with pdfium.PdfDocument(path) as doc:
        return [page.render(scale=2).to_pil().convert("L") for page in doc]


def compile_pdf(compiler, folder, code):
    folder.mkdir()
    (folder / "program.typ").write_text(code, encoding="utf-8")
    blob, warnings = compiler.compile_with_warnings(code.encode())
    write(folder / "warnings.json", list(map(str, warnings)))
    if warnings:
        raise ValueError(str(warnings))
    path = folder / "trial.pdf"
    path.write_bytes(blob)
    return path


def fit(folder, compiler, image, initial, width, text):
    observation = Impression.observe(np.asarray(image), [(0, 0, *image.size)], 2 * initial.pt)
    log = []

    def evaluate(s):
        trial = compile_pdf(compiler, folder / f"fit-{len(log):03}", proposal(s, width, text))
        rendered = raster(trial)
        if len(rendered) != 1:
            log.append({"style": asdict(s), "error": "spill"})
            return [float("inf")], None, False
        with pdfplumber.open(BytesIO(trial.read_bytes())) as pdf:
            signature = topology(pdf.pages[0].chars)
        stats = observation.compare(np.asarray(rendered[0]))
        log.append(dict(style=asdict(s), breaks=signature, **stats))
        return [stats["loss"]], signature, True

    seeds = [
        replace(
            initial,
            weight=weight,
            pt=initial.pt * ratio,
            tracking=initial.tracking + (1 - ratio) * initial.pt,
        )
        for weight in (400, 700)
        for ratio in (1, 0.96, 1.04)
    ]
    pitch = observation.pitch(initial.pitch * 2)
    choice, stats = search(initial, seeds, evaluate, pitch=pitch / 2 if pitch else None)
    write(folder / "frozen.json", {"selected": asdict(choice), "search": stats, "log": log})
    return choice


def compare(folder, truth, target):
    metrics = compare_truth(truth, target)
    a, b = raster(truth), raster(target)
    for i in range(max(len(a), len(b))):
        pair = Image.new("L", (1284, 880), 160)
        if i < len(a):
            pair.paste(a[i])
        if i < len(b):
            pair.paste(b[i], (644, 0))
        pair.save(folder / f"compare-p{i + 1}.png")
    return metrics


def proof(root):
    """Assemble every frozen variant and validate imported page pixels, including spills."""
    out = root / "diagnostics"
    out.mkdir()
    path = out / "proof.pdf"
    records = []
    with pdfium.PdfDocument.new() as combined:
        for case in sorted(root.glob("[0-9]*")):
            for label in ("original", "append", "narrow"):
                for kind in ("initial", "fit"):
                    source = case / f"{label}-{kind}" / "trial.pdf"
                    with pdfium.PdfDocument(source) as doc:
                        if not len(doc):
                            raise ValueError("empty trial")
                        combined.import_pages(doc)
                        records.extend((source, j) for j in range(len(doc)))
        combined.save(path)
    with pdfium.PdfDocument(path) as combined:
        if len(combined) != len(records):
            raise ValueError("proof omitted pages")
        for i, (src, j) in enumerate(records):
            inspected = Image.open(src.parent / f"compare-p{j + 1}.png").convert("L")
            actual = combined[i].render(scale=2).to_pil().convert("L")
            if actual.size != (640, 880) or not np.array_equal(
                actual, inspected.crop((644, 0, 1284, 880))
            ):
                raise ValueError(f"panel or assembled page changed at {i + 1}")
    write(
        out / "audit.json",
        {
            "pages": [[str(p.relative_to(root)), j] for p, j in records],
            "accepted": False,
            "type": "controlled",
        },
    )


def run(root):
    root.mkdir(parents=True)
    cases = [
        ("Libertinus Serif", 10.8, 0.16, 15.7, 1.5, 231.6),
        ("Source Han Serif", 11.6, 0.12, 17.2, 2, 235.4),
    ]
    write(
        root / "protocol.json",
        {"cases": cases, "seed": 811, "perturbations": ["original", "append", "narrow"]},
    )
    compiler = typst.Compiler(font_paths=["fonts"])
    for i, (family, pt, tracking, pitch, indent, width) in enumerate(cases):
        folder = root / str(i)
        folder.mkdir()
        initial = Style(11, 16, 0, weight=700, family=family)
        text = article(811, i == 0)

        def source(name, w, content, folder=folder, design=(family, pt, tracking, pitch, indent)):
            return compile_pdf(compiler, folder / name, reference(*design, w, content))

        truth = source("source", width, text)
        choice = fit(folder, compiler, raster(truth)[0], initial, 232, text)
        # Counterfactuals are generated only after the choice is sealed.
        scores = {}
        for tag, delta, body in [
            ("original", 0, text),
            ("append", 0, text + " " + article(907, i == 0)[:68]),
            ("narrow", -27, text),
        ]:
            expected = truth if tag == "original" else source("source-" + tag, width + delta, body)
            for label, style in [("initial", initial), ("fit", choice)]:
                name = tag + "-" + label
                path = compile_pdf(compiler, folder / name, proposal(style, 232 + delta, body))
                scores[name] = compare(folder / name, expected, path)
        write(folder / "scores.json", scores)
        print(
            i,
            choice,
            [(k, v["distance_pt"], v["retained_ends"]) for k, v in scores.items()],
            flush=True,
        )

    proof(root)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
