"""Evaluate a frozen detector on source-only page annotations. No reference enters fitting."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from bookrecon.models import BookSpec, LineSpec, PageSpec, RunSpec
from bookrecon.native_adapter import convert_book
from bookrecon.phrase_fit import fit_document
from bookrecon.phrase_observe import engine_identity, local_reader, observe_phrases
from bookrecon.util import file_hash, write_json


def diagnostic_book(base, page, obs):
    """Build searchable row trials from local page OCR; other page regions are omitted."""
    book = base.model_copy(deep=True)
    book.pages = [page]
    sx, sy = np.array([page.width, page.height]) / obs["size_px"]
    pitches = []
    for row in obs["rows"]:
        for a, b in zip(row["chars"], row["chars"][1:]):
            if all(len(c["text"]) == 1 and "\u3400" <= c["text"] <= "\u9fff" for c in (a, b)):
                dist = (np.mean(b["box"][::2]) - np.mean(a["box"][::2])) * sx
                if 4 <= dist <= 24:
                    pitches.append(dist)
    if not pitches:
        return book
    size = float(np.median(pitches))
    book.styles["body"].size = size
    # OCR math is plain Unicode in these row diagnostics; the math font covers operators.
    book.styles["body"].latin_font = book.styles["body"].math_font
    active = sorted({m["row"] for m in obs["marks"] if m["status"] == "associated"})
    for j in active:
        row = obs["rows"][j]
        x, y, r, b = np.array(row["box"]) * [sx, sy, sx, sy]
        page.lines.append(
            LineSpec(
                id=f"{page.id}:ocr{j}",
                page_id=page.id,
                order=j,
                style_id="body",
                bbox=(x, y, r, b),
                baseline=b - 0.17 * (b - y),
                runs=[RunSpec(text=row["text"])],
            )
        )
    return book


def save_comparison(dest, obs):
    mark = next((m for m in obs["marks"] if m.get("layout") == "accepted"), None)
    if mark is None:
        return
    left, _, right, bottom = mark["wave_px"]
    top = obs["rows"][mark["row"]]["box"][1]
    pad = round((bottom - top) / 2)
    box = (max(0, left - pad), max(0, int(top) - pad), right + pad, bottom + pad)
    width, height = box[2] - box[0], box[3] - box[1]
    sheet = Image.new("L", (width, height * 3 + 4), 180)
    for i, path in enumerate(
        [obs["source"], dest / "before/page-1.png", dest / "final/page-1.png"]
    ):
        with Image.open(path) as im:
            ratio = np.tile(np.array(im.size) / obs["size_px"], 2)
            cut = im.convert("L").crop(tuple(np.rint(np.array(box) * ratio).astype(int)))
            sheet.paste(cut.resize((width, height)), (0, (height + 2) * i))
    sheet.save(dest / "comparison.png")


def run():
    output = Path("results/layout/phrase-study")
    base = BookSpec.load("results/geometry/book-frame-study/registered.book.json")
    result = {}
    reader = local_reader()
    for n in (19, 40, 70):
        page = PageSpec.model_validate(
            json.loads(
                Path(f"results/geometry/book-frame-study/pages/page-{n:04}/prepared.json").read_text()
            )["page"]
        )
        dest = output / f"heldout-{n}"
        obs = observe_phrases(page.geometry.corrected_image, reader)
        write_json(dest / "detection.json", obs)
        book = diagnostic_book(base, page, obs)
        if page.lines:
            book.save(dest / "diagnostic.book.json")
            fit_document(book, convert_book(book, dest), {page.id: obs}, dest)
            save_comparison(dest, obs)
        result[n] = obs
    # An additional source-inspected negative control from another book.
    social = observe_phrases(Path("results/geometry/prepared/social/pages/page-0012/corrected.png"), reader)
    write_json(output / "social-12/detection.json", social)
    # Score only after every page has been inferred and trial-rendered.
    source = Path("tests/data/phrase_reference.json")
    refs = json.loads(source.read_text())
    summary = {}
    for n, obs in result.items():
        expected = list(refs[str(n)])
        count = Counter(expected=len(expected))
        for m in obs["marks"]:
            if m["status"] != "associated":
                continue
            normalized = np.array(m["wave_px"]) * 860 / obs["size_px"][0]
            j = next(
                (
                    i
                    for i, (t, l, y, r) in enumerate(expected)
                    if t == m["phrase"]
                    and max(abs(normalized[0] - l), abs(normalized[2] - r), abs(normalized[1] - y))
                    < 8
                ),
                None,
            )
            count["associated"] += 1
            if j is not None:
                expected.pop(j)
                count["correct"] += 1
                if m.get("layout") == "accepted":
                    count["correct_pdf"] += 1
            else:
                count["wrong"] += 1
        summary[n] = {
            "counts": dict(count),
            "missing": expected,
            "unresolved_candidates": sum(m["status"] == "review" for m in obs["marks"]),
        }
    write_json(
        output / "heldout.json",
        {
            "engine": engine_identity(),
            "reference_sha256": file_hash(source),
            "pages": summary,
            "social_12_negative_control": {
                "expected": 0,
                "candidates": len(social["marks"]),
                "associated": sum(m["status"] == "associated" for m in social["marks"]),
                "source_sha256": social["sha256"],
            },
        },
    )
    print(summary)


if __name__ == "__main__":
    run()
