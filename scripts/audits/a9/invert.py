"""Do not import the press or access original parameters or edit targets here."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import typst

from bookrecon.ir.book import BookIR
from bookrecon.solver.identifiability import choose, feasible, gain
from bookrecon.typst_engine.thread import compile_threads

from ..a8_invert import bind, infer, raster


def scan(path):
    image = cv2.imread(str(path), 0)
    if image is None:
        raise ValueError("missing observation")
    return image


def render(book):
    return raster(typst.compile(compile_threads(book).encode()))


def fingerprint(image):
    return sha256(image.tobytes()).hexdigest()


def vary(book, gap):
    """Preserve inferred column origins as the shared clearance changes."""
    out = book.model_copy(deep=True)
    widths = out.masters["page"].graph.columns
    for i in range(len(widths) - 1):
        widths[i] += out.design.gutter - gap
    out.design.gutter = gap
    return BookIR.model_validate(out.model_dump())


def direct(book, proposal):
    out = book.model_copy(deep=True)
    for k in ("gutter", "margin", "body_size", "leading"):
        setattr(out.design, k, proposal[k])
    out.masters["page"].graph.columns = proposal["widths"]
    return BookIR.model_validate(out.model_dump())


def save(folder, book):
    folder.mkdir()
    (folder / "recovered.json").write_text(book.model_dump_json())


def median(support):
    return support[len(support) // 2] if support else None


def consensus(book, image):
    """Robust column origin, conditional on visible, flush-aligned text columns."""
    out = book.model_copy(deep=True)
    design = out.design
    graph = out.masters["page"].graph
    ink = image < 170
    occupied = np.flatnonzero(ink.any(axis=0))
    cuts = np.sort(np.argsort(np.diff(occupied))[-(len(graph.columns) - 1) :]) + 1
    starts = []
    for band in np.split(occupied, cuts):
        region = ink[:, band[0] : band[-1] + 1]
        ys = np.flatnonzero(region.any(axis=1))
        groups = np.split(ys, np.flatnonzero(np.diff(ys) > 1) + 1)
        origins = [band[0] + np.argmax(region[rows].any(axis=0)) for rows in groups]
        starts.append(round(float(np.median(origins)) / 3))
    design.margin = starts[0]
    graph.columns = [starts[i + 1] - x - design.gutter for i, x in enumerate(starts[:-1])] + [
        design.width - design.margin - starts[-1]
    ]
    return BookIR.model_validate(out.model_dump())


def process(d, revised=False):
    proposal = json.loads((d / "prediction/proposal.json").read_text())
    image = scan(d / "scan.png")
    texts = json.loads((d / "scan.json").read_text())
    original = d
    if revised:
        book = consensus(
            BookIR.model_validate_json((d / "single/recovered.json").read_text()), image
        )
        d = d / "consensus"
        d.mkdir()
    else:
        _, book, _, trace = infer(image, proposal, texts)
    save(d / "single", book)
    try:
        save(d / "direct", direct(book, proposal))
    except (ValueError, KeyError):
        (d / "direct-error.txt").write_text("Invalid design estimates")
    # Projection gives the largest plausible whitespace corridor. Include
    # one extra point to cover pixel rounding and evaluate every grid value.
    if revised:
        bound = max(map(int, json.loads((original / "plan.json").read_text())["loss"])) + 1
    else:
        bound = int(trace[0][2]) + 1
    upper = min(bound, int(min(book.masters["page"].graph.columns[:-1]) + book.design.gutter) - 1)
    losses = {}
    for g in range(1, upper + 1):
        trial = render(vary(book, g))
        losses[g] = float(cv2.absdiff(trial, image).mean() / 255)
    support = feasible(losses, 0)
    record = {"loss": losses, "support": support, "initial": median(support)}
    manifest = d / "plan.json"
    if len(support) < 2:
        manifest.write_text(json.dumps(record))
        return
    hypotheses = {g: vary(book, g) for g in support}
    predictions = {}
    lengths = {}
    for f in sorted(original.glob("aux*.json")):
        contents = json.loads(f.read_text())
        lengths[f.stem] = sum(map(len, contents))
        flows = bind(proposal, contents)
        predictions[f.stem] = {
            g: fingerprint(render(b.model_copy(update={"streams": flows})))
            for g, b in hypotheses.items()
        }
    active = choose(support, predictions)
    record.update(
        gain={k: gain(support, v) for k, v in predictions.items()},
        predictions=predictions,
        active=active,
        longest=max(lengths, key=lengths.get),
    )
    # Freeze the policy before reading any auxiliary pixels.
    manifest.write_text(json.dumps(record))
    sets = {}

    def reveal(page):
        if page is None:
            return support
        if page not in sets:
            actual = fingerprint(scan(original / (page + ".png")))
            sets[page] = tuple(g for g in support if predictions[page][g] == actual)
        return sets[page]

    first = reveal(active)
    second = choose(first, {k: v for k, v in predictions.items() if k != active}) if first else None
    after = tuple(g for g in first if g in reveal(second))
    (d / "selected.json").write_text(
        json.dumps({"first": active, "after_one": first, "second": second, "after_two": after})
    )
    # Exhaustive random control happens only after both decisions are frozen.
    for key in predictions:
        reveal(key)
    (d / "controls.json").write_text(json.dumps(sets))


def run(root, revised=False):
    for scan_path in sorted(root.glob("*/scan.png")):
        d = scan_path.parent
        try:
            process(d, revised)
        except (ValueError, KeyError, FileNotFoundError, typst.TypstError, StopIteration) as exc:
            (d / ("consensus-error.txt" if revised else "failure.txt")).write_text(
                type(exc).__name__
            )
        print(d, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--consensus" in sys.argv)
