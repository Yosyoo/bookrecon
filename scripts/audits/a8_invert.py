"""Frozen image-only semantic prediction + text inventory, no press imports."""

import itertools
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
import typst

from bookrecon.ir.book import (
    BookIR,
    ContentStream,
    Design,
    InlineRun,
    Master,
    Region,
    RegionGraph,
    Sheet,
)
from bookrecon.typst_engine.thread import compile_threads


def raster(pdf):
    with pdfium.PdfDocument(pdf) as doc:
        return cv2.cvtColor(doc[0].render(scale=3).to_numpy(), cv2.COLOR_BGR2GRAY)


def bind(proposal, texts):
    def tokens(t):
        return re.findall(r"\w+", t.casefold())[:3]

    streams = {}
    remaining = list(texts)
    for item in proposal["streams"]:
        matches = [t for t in remaining if tokens(t) == tokens(item["opening"])]
        if len(matches) != 1:
            raise ValueError("ambiguous opening")
        remaining.remove(matches[0])
        streams[str(len(streams))] = ContentStream(
            role=item["role"],
            frames=[str(k) for k in item["columns"]],
            paragraphs=[[InlineRun(text=matches[0])]],
        )
    if remaining:
        raise ValueError("unassigned content")
    return streams


def infer(image, proposal, texts, aux=None, dense=False):
    flows = bind(proposal, texts)
    n = sum(len(s.frames) for s in flows.values())
    auxflows = bind(proposal, aux[1]) if aux else None
    if n < 2:
        raise ValueError("expected parallel regions")
    evidence = np.minimum(image, aux[0]) if dense else image
    ink = np.flatnonzero((evidence < 170).any(axis=0))
    if len(ink) < n:
        raise ValueError("insufficient occupied columns")
    cuts = np.sort(np.argsort(np.diff(ink))[-(n - 1) :]) + 1
    spans = np.split(ink, cuts)
    start = [round(int(a[0]) / 3) for a in spans]
    margin = start[0]
    gap = max(1, min(round((int(b[0]) - int(a[-1]) - 1) / 3) for a, b in itertools.pairwise(spans)))
    width = image.shape[1] / 3
    height = image.shape[0] / 3
    keys = [str(i + 1) for i in range(n)]
    trace = []

    def trial(size, leading, g):
        widths = [b - a - g for a, b in itertools.pairwise(start)] + [width - margin - start[-1]]
        graph = RegionGraph(columns=widths, rows=[1], regions=[Region(x=i, y=0) for i in range(n)])
        book = BookIR(
            design=Design(
                width=width, height=height, margin=margin, body_size=size, leading=leading, gutter=g
            ),
            masters={"page": Master(graph=graph)},
            pagination="repeat",
            sheets=[Sheet(master="page", frames=keys)],
            streams=flows,
        )
        pdf = typst.compile(compile_threads(book).encode())

        def loss(scan, blob):
            r = raster(blob)
            overlap = cv2.min(255 - r, 255 - scan).sum()
            return 1 - 2 * float(overlap) / float((255 - r).sum() + (255 - scan).sum())

        error = loss(image, pdf)
        other = None
        if aux and error <= 0.5:
            extra = book.model_copy(update={"streams": auxflows})
            other = loss(aux[0], typst.compile(compile_threads(extra).encode()))
        trace.append([size, leading, g, error, other])
        return (error + (other if other is not None else error)) / 2, book, pdf

    # Estimate pitch by the first strong autocorrelation peak in horizontal ink.
    profile = (255 - image.astype(float)).sum(axis=1)
    profile -= profile.mean()
    corr = np.correlate(profile, profile, mode="full")[len(profile) - 1 :]
    peaks = np.flatnonzero((corr[1:-1] > corr[:-2]) & (corr[1:-1] >= corr[2:])) + 1
    pitch = next(int(x) / 3 for x in peaks if corr[x] > 0.35 * corr[0])
    # Obtain line box from the active font, independently of the hidden design.
    ratio = (
        float(
            json.loads(
                typst.query(
                    b'#set text(font:"Libertinus Serif",size:10pt)\n#context metadata(measure([Hg]).height.pt())<ratio>',
                    "metadata",
                    field="value",
                )
            )[0]
        )
        / 10
    )
    best = min(
        (trial(z, max(1, round(pitch - ratio * z)), gap) for z in range(7, 16)), key=lambda r: r[0]
    )
    d = best[1].design
    candidates = [best]
    for g in range(gap - 1, 0, -1):
        if not aux and best[0] == 0:
            break
        candidate = trial(d.body_size, d.leading, g)
        candidates.append(candidate)
        if candidate[0] < best[0]:
            best = candidate
        if aux and best[0] == 0 and candidate[0] > 0:
            break
    if aux:
        ties = [c for c in candidates if c[0] == best[0]]
        best = ties[len(ties) // 2]
    return *best, trace


def run(root, mode=""):
    name = "dense" if mode in {"dense", "final"} else "aux"
    for path in sorted(root.glob("*/prediction/proposal.json")):
        d = path.parents[1]
        if mode in {"dense", "final"} and (d / "revision").exists():
            path = d / "revision/proposal.json"
            if not path.exists():
                continue
        if mode == "final":
            for stage in ("measured", "repair"):
                if (d / stage).exists():
                    path = d / stage / "proposal.json"
            if not path.exists():
                continue
        proposal = json.loads(path.read_text())
        aux = (
            (cv2.imread(str(d / f"{name}.png"), 0), json.loads((d / f"{name}.json").read_text()))
            if mode
            else None
        )
        try:
            err, book, pdf, trace = infer(
                cv2.imread(str(d / "scan.png"), 0),
                proposal,
                json.loads((d / "texts.json").read_text()),
                aux,
                mode in {"dense", "final"},
            )
        except (
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            StopIteration,
            typst.TypstError,
        ) as exc:
            print(d.name, type(exc).__name__, str(exc)[:120])
            continue
        if mode:
            d = d / mode
            d.mkdir()
        (d / "origin.json").write_text(json.dumps({"evidence": path.parent.name}))
        (d / "search.json").write_text(json.dumps(trace))
        (d / "recovered.json").write_text(book.model_dump_json())
        (d / "trial.typ").write_text(compile_threads(book))
        (d / "trial.pdf").write_bytes(pdf)
        print(d.name, err, book.design.body_size, book.design.leading, book.design.gutter)


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        "final"
        if "--final" in sys.argv
        else "dense"
        if "--dense" in sys.argv
        else "paired"
        if "--paired" in sys.argv
        else "",
    )
