"""Measure OCR word boundaries on archived scans. The PDF text layer is for scoring only."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import cv2
import pypdfium2 as pdfium

from bookrecon.content.decoder import _extract_ocr_boxes
from bookrecon.util import file_hash


def words(text: str) -> Counter[str]:
    return Counter(re.findall("[a-z]{2,}", text.lower()))


def audit(run: Path, source: Path | None = None) -> dict:
    program = json.loads((run / "book.program.json").read_text(encoding="utf-8"))
    if source is None:
        manifest = json.loads((run / "hierarchy_typst/manifest.json").read_text(encoding="utf-8"))
        source = Path(manifest["source_pdf"])
    if file_hash(source) != program["source_sha256"]:
        raise ValueError("Source PDF does not match the run")
    results = []
    with pdfium.PdfDocument(source) as pdf:
        for pg in program["content"]["pages"]:
            n = pg["page_number"]
            path = run / f"scan-{n}.png"
            scan = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if scan is None:
                raise ValueError(f"Missing or unreadable scan for page {n}")
            transcript = "\n".join(line.text for line in _extract_ocr_boxes(scan))
            page = pdf[n - 1]
            ref = words(page.get_textpage().get_text_bounded())
            page.close()
            results.append({
                "page": n, "scan_sha256": file_hash(path), "spaces": transcript.count(" "),
                "reference_words": ref.total(),
                "matches_stripped": (words(transcript.replace(" ", "")) & ref).total() if ref else None,
                "matches_kept": (words(transcript) & ref).total() if ref else None,
            })
    total = sum(p["reference_words"] for p in results)
    report = {"pages": results, "reference_words": total, "source_sha256": program["source_sha256"]}
    for key in ("matches_stripped", "matches_kept"):
        hits = sum(p[key] or 0 for p in results)
        report[key] = hits if total else None
        report[key + "_recall"] = hits / total if total else None
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run directory with book.program.json and scan-*.png")
    parser.add_argument("--source", type=Path, help="Override the location of the identical source PDF")
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.source), indent=2))
