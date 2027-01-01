"""Audit a private proof in split order including spills, never publish a book."""

import hashlib
import sys
from pathlib import Path

import pdfplumber
import pypdfium2 as pdfium
from PIL import Image, ImageChops

from ..a92.scan import read, write


def assemble(root, *, measured_only=False):
    out = root / ("mechanical" if measured_only else "diagnostics")
    out.mkdir(mode=0o700)
    target = out / "proof.pdf"
    pages = []
    trials = []
    with pdfium.PdfDocument.new() as proof:
        for i, _ in enumerate(read(root / "split.json")):
            folder = root / str(i)
            status = read(folder / "status.json")
            report = read(folder / ("measurement.json" if measured_only else "review.json"))
            choice = status["selected"]
            if (
                not status["completed"]
                or not choice
                or choice != report["selected"]
                or not choice.startswith("H")
                or not choice[1:].isdigit()
            ):
                raise ValueError(f"incomplete review for sample {i}")
            trial = folder / choice
            path = trial / "trial.pdf"
            if hashlib.sha256(path.read_bytes()).hexdigest() != report["digest"]:
                raise ValueError("changed PDF")
            with pdfium.PdfDocument(path) as pdf:
                checks = report["checks"]
                if not len(pdf) or len(pdf) != len(checks["pages"]):
                    raise ValueError("missing trial or spill")
                proof.import_pages(pdf)
                start = len(pages) + 1
                for j, audit in enumerate(checks["pages"]):
                    pages.append((trial / f"render-{j:03}.png", audit))
            trials.append(
                {
                    "sample": i,
                    "choice": choice,
                    "range": [start, len(pages)],
                    "anchors": checks["anchors"],
                    "found": checks["found"],
                    "within_5pt": checks["within_5pt"],
                    "median_pt": checks["median_pt"],
                    "missing": checks["missing"],
                    "extra": checks["extra"],
                    "visual": report.get("visual", {}).get("faithful"),
                    "reading_order": report.get("visual", {}).get("reading_order"),
                }
            )
        if not pages:
            raise ValueError("no pages")
        proof.save(target)
    with pdfium.PdfDocument(target) as pdf, pdfplumber.open(target) as text:
        if len(pdf) != len(pages) or len(text.pages) != len(pages):
            raise ValueError("proof page count changed")
        for j, (path, audit) in enumerate(pages):
            actual = pdf[j].render(scale=1.5).to_pil().convert("RGB")
            with Image.open(path) as inspected:
                if (
                    actual.size != inspected.size
                    or ImageChops.difference(actual, inspected.convert("RGB")).getbbox()
                ):
                    raise ValueError(f"proof visual mismatch on page {j + 1}")
            page = text.pages[j]
            if len(page.chars) != audit["chars"] or len(page.images) != audit["images"]:
                raise ValueError(f"proof object counts changed on page {j + 1}")
    result = {
        "digest": hashlib.sha256(target.read_bytes()).hexdigest(),
        "pages": len(pages),
        "trials": trials,
        "accepted": False,
        "measured_only": measured_only,
    }
    write(out / "audit.json", result)
    return result


if __name__ == "__main__":
    result = assemble(Path(sys.argv[1]))
    print(result["pages"], "verified proof pages", result["digest"])
