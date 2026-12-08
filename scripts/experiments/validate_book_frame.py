"""Reproduce book registration and the mathematics page 20 underline comparison."""

import copy
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pdfplumber
from PIL import Image, ImageDraw
from replay_text_fonts import observation

from bookrecon.book_frame import observe_frame
from bookrecon.config import ReconstructionConfig
from bookrecon.geometry import prepare_pdf
from bookrecon.historical_ocr import normalize_hybrid_result
from bookrecon.models import BookSpec
from bookrecon.native_adapter import convert_book
from bookrecon.native_engine import render_native
from bookrecon.pipeline import prepare_book
from bookrecon.underline import bind_underline, measure_underline
from bookrecon.upright import reproject_page
from bookrecon.util import file_hash, write_json

OUT = Path("results/geometry/book-frame-study")
CACHE = Path("results/validation/probe-hybrid/cache")
LINE = "math:p0020:line:0031"
PHRASE = "整数部分"


def prepare_batch(args):
    pdf, numbers, samples = args
    cv2.setNumThreads(1)
    pages, _ = prepare_pdf(
        pdf,
        numbers,
        OUT / "pages",
        book_id="math",
        dpi=300,
        resume=True,
        frame_sample_pages=samples,
    )
    rows = []
    for p in pages:
        rec = dict(
            p.geometry.metrics.get("book_frame", {"status": "passthrough", "reason": "native page"})
        )
        rec.update(number=p.physical_page, corrected_image=p.geometry.corrected_image)
        if rec["status"] == "fitted":
            rec["post_fit_observation_bp"] = observe_frame(
                cv2.imread(p.geometry.corrected_image, 0), (p.width, p.height)
            )
        rows.append(rec)
    return rows


def audit(pdf, profile):
    nums = list(range(1, profile["page_count"] + 1))
    batches = [(pdf, nums[i : i + 12], profile["samples"]) for i in range(0, len(nums), 12)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [r for batch in pool.map(prepare_batch, batches) for r in batch]
    return {
        "dpi": 300,
        "counts": dict(Counter(r.get("reason", "fitted") for r in rows)),
        "pages": rows,
    }


def shifted_observations(base, registered):
    old = base.pages[0]
    p = registered.pages[0]
    g = p.geometry
    digest = file_hash(old.geometry.corrected_image)
    dx, dy = g.metrics["book_frame"]["translation_px"]
    if file_hash(old.geometry.source_image) != file_hash(g.source_image) or not np.allclose(
        np.array(g.source_to_corrected) @ np.array(old.geometry.corrected_to_source),
        [[1, 0, dx], [0, 1, dy], [0, 0, 1]],
    ):
        raise ValueError("Replay requires the same scan and an integer translation")
    rapid = copy.deepcopy(observation(CACHE, "rapidocr", digest))

    def translated(poly):
        return (np.array(poly) + [dx, dy]).tolist()

    rapid["detected_boxes"] = [translated(v) for v in rapid["detected_boxes"]]
    for item in rapid["lines"]:
        item["box"] = translated(item["box"])
    deep = copy.deepcopy(observation(CACHE, "deepseek-ocr", digest))

    def move_boxes(m):
        boxes = json.loads(m[1])
        delta = 1000 * np.array([dx, dy]) / g.corrected_size
        return (
            "<｜box｜>" + json.dumps((np.array(boxes) + np.tile(delta, 2)).tolist()) + "<｜/box｜>"
        )

    deep["pages"][0]["text"] = re.sub(
        r"<｜box｜>(.*?)<｜/box｜>", move_boxes, deep["pages"][0]["text"]
    )
    parsed = normalize_hybrid_result(deep, rapid, p, registered)
    moved = reproject_page(old, g)
    new = {l.id: l for l in parsed.lines}
    # Keep existing editorial/layout choices. Verify the freshly segmented rows
    # and take every fallback crop from normalization in the registered pixels.
    for line in moved.lines:
        if line.id not in new or line.active != new[line.id].active:
            raise ValueError(f"Changed line inventory or representation: {line.id}")
    moved.elements = [e for e in moved.elements if ":hybrid-crop:" not in e.id] + parsed.elements
    moved.lines[next(i for i, l in enumerate(moved.lines) if l.id == LINE)].runs = new[LINE].runs
    book = base.model_copy(deep=True)
    book.pages = [moved]
    book.metadata["book_frame"] = registered.metadata["book_frame"]
    return book


def signed_clearance(img, stroke, scale, x_bounds, bottom):
    x0, x1 = np.rint(np.array(x_bounds) * scale[0]).astype(int)
    top = round(stroke[1] * scale[1])
    lo = int(top - 10 * scale[1])
    rows = np.flatnonzero((img[lo:bottom, x0:x1] < 160).any(axis=1))
    if not len(rows):
        raise ValueError("No measured word ink")
    return (top - lo - int(rows[-1]) - 1) / scale[1]


def layer_image(doc, folder, items):
    isolated = doc.model_copy(deep=True)
    isolated.pages[0].items = items
    art = render_native(isolated, folder, dpi=300)
    return cv2.imread(art["page_images"][doc.pages[0].id], 0)


def run():
    pdf = next(Path("data/books").glob("高等数学*.pdf"))
    prepared = prepare_book(
        pdf, [20], ReconstructionConfig(dpi=300), OUT, book_id="math", resume=True
    )
    profile = prepared.metadata["book_frame"]
    write_json(OUT / "whole-book-fit.json", audit(pdf, profile))
    compare_page(prepared)


def compare_page(prepared):
    base = BookSpec.load("results/layout/text-font-review/math/trial.book.json")
    moved = shifted_observations(base, prepared)
    moved.save(OUT / "registered.book.json")
    result = {}
    details = []
    for label, book in (("before", base), ("frame", moved), ("anchored", moved)):
        folder = OUT / label
        p = book.pages[0]
        size = np.array([p.width, p.height])
        line = next(l for l in p.lines if l.id == LINE)
        gray = cv2.imread(p.geometry.corrected_image, 0)
        # Locate the separated source stroke below the specified known phrase.
        x, y, r, b = line.bbox
        window = (x, b - 0.7, r, b + 4)
        stroke = measure_underline(gray, size, window)
        doc = convert_book(book, folder)
        if label == "anchored":
            index = next(i for i, l in enumerate(doc.pages[0].items) if l.id == LINE)
            doc.pages[0].items[index] = bind_underline(
                doc.pages[0].items[index], PHRASE, stroke, "例8 ", 12, end_x=r, comma_slack_bp=4
            )
        items = doc.pages[0].items
        target = next(item for item in items if item.id == LINE)
        backing = layer_image(doc, folder / "backing", [item for item in items if item.id != LINE])
        actual = measure_underline(backing, size, window)
        scale = np.array(backing.shape[::-1]) / size
        source_gap = signed_clearance(
            gray,
            stroke,
            np.array(gray.shape[::-1]) / size,
            [stroke[0], stroke[2]],
            round(stroke[1] * gray.shape[0] / size[1]),
        )
        glyphs = layer_image(doc, folder / "line", [target])
        if label == "anchored":
            gap = signed_clearance(
                glyphs, actual, scale, [actual[0], actual[2]], round((actual[3] + 3) * scale[1])
            )
            dy = gap - source_gap
            if abs(dy) > 3:
                raise ValueError("Excessive baseline adjustment")
            doc.metadata["underline_reference"] = {
                "line_id": LINE,
                "given_phrase": PHRASE,
                "source_sha256": file_hash(p.geometry.corrected_image),
                "stroke_bp": stroke,
                "source_clearance_bp": source_gap,
                "adjustable_break": "例8 ",
                "max_extra_gap_bp": 12,
                "baseline_delta_bp": dy,
            }
            target.origin = (target.origin[0], target.origin[1] + dy)
            glyphs = layer_image(doc, folder / "line", [target])
        artifact = render_native(doc, folder, dpi=300)
        pdfpath = artifact["pdf_path"]
        canvas = np.asarray(Image.open(artifact["page_images"][p.id]).convert("L"))

        with pdfplumber.open(pdfpath) as f:
            chars = f.pages[0].crop((x - 2, y - 1, min(p.width, r + 15), b)).chars
            text = "".join(c["text"] for c in chars)
            if text.count(PHRASE) != 1:
                raise ValueError("Target phrase not uniquely extractable")
            i = text.index(PHRASE)
            bounds = [chars[i]["x0"], chars[i + len(PHRASE) - 1]["x1"]]
        scale = np.array(canvas.shape[::-1]) / size

        result[label] = {
            "word_box_x_bp": bounds,
            "row_end_delta_from_detector_bp": chars[-1]["x1"] - r,
            "actual_wave_bp": actual,
            "source_wave_bp": stroke,
            "endpoint_errors_bp": (np.array(bounds) - np.array(actual)[[0, 2]]).tolist(),
            "ink_clearance_bp": signed_clearance(
                glyphs, actual, scale, bounds, round((actual[3] + 3) * scale[1])
            ),
            "source_clearance_bp": source_gap,
            "text": text,
            "pdf_sha256": file_hash(pdfpath),
        }
        wl, wt, wr, wb = np.rint(np.array(actual) * np.tile(scale, 2)).astype(int)
        wave = backing[wt:wb, wl:wr] < 160
        visible = canvas[wt:wb, wl:wr] < 160
        result[label]["visible_wave_fraction"] = float((visible & wave).sum() / wave.sum())
        if label == "anchored":
            actual_composite = measure_underline(canvas, size, window)
            result[label]["composite_wave_bp"] = actual_composite
            if (
                max(abs(n) for n in result[label]["endpoint_errors_bp"]) > 1
                or abs(result[label]["ink_clearance_bp"] - source_gap) > 0.5
                or abs(result[label]["row_end_delta_from_detector_bp"]) > 1
                or result[label]["visible_wave_fraction"] < 0.99
            ):
                raise ValueError("Exported word/underline failed the local acceptance check")
        region = (x - 4, y - 4, r + 12, b + 7)
        box = np.rint(np.array(region) * np.tile(scale, 2)).astype(int)
        if label == "before":
            details.append(("Source", Image.fromarray(gray).crop(box)))
        details.append((label, Image.fromarray(canvas).crop(box)))
    panel = Image.new(
        "RGB", (details[0][1].width, sum(im.height + 29 for _, im in details)), "white"
    )
    y = 0
    for label, im in details:
        ImageDraw.Draw(panel).text((8, y + 4), label, fill="black")
        panel.paste(im, (0, y + 24))
        y += im.height + 29
    panel.save(OUT / "comparison.png")
    write_json(OUT / "word-check.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
