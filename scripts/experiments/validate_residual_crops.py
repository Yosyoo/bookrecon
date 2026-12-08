"""Compare residual crops on frozen Paddle OCR pages with exact source-pixel accounting."""

import argparse
import math
import subprocess
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader

from bookrecon.models import BookSpec
from bookrecon.paddle_lines import _INK_LINK_RADIUS_BP, _INK_THRESHOLD, retain_unread_ink
from bookrecon.render_backend import render
from bookrecon.util import executable, file_hash, write_json

_PAGES = {"math": 20, "social": 12}
_MATH_DETAIL_BP = (70, 265, 375, 410)
_RENDER_DPI = 180


def pixel_boxes(page, boxes):
    sx = page.geometry.corrected_size[0] / page.width
    sy = page.geometry.corrected_size[1] / page.height
    return [tuple(round(v * s) for v, s in zip(box, (sx, sy, sx, sy))) for box in boxes]


def old_strip_boxes(gray, occupied):
    """Replay the former one-bounding-box-per-free-strip algorithm."""
    height, width = gray.shape
    cuts = sorted({0, height, *(y for _, t, _, b in occupied for y in (t, b))})
    crops = []
    for top, bottom in pairwise(cuts):
        intervals = sorted((l, r) for l, t, r, b in occupied if t < bottom and b > top)
        cursor = 0
        for left, right in [*intervals, (width, width)]:
            if left > cursor:
                ys, xs = np.nonzero(gray[top:bottom, cursor:left] < _INK_THRESHOLD)
                if len(xs):
                    crops.append(
                        (
                            cursor + int(xs.min()),
                            top + int(ys.min()),
                            cursor + int(xs.max()) + 1,
                            top + int(ys.max()) + 1,
                        )
                    )
            cursor = max(cursor, right)
    return crops


def measure(crops, ink, excluded, area_bp_per_pixel):
    occupancy = np.zeros_like(ink, dtype=np.uint16)
    for left, top, right, bottom in crops:
        occupancy[top:bottom, left:right] += 1
    covered = occupancy > 0
    area = int(np.count_nonzero(covered))
    return {
        "crop_count": len(crops),
        "crop_area_pixels": area,
        "crop_area_bp2": area * area_bp_per_pixel,
        "page_fraction": area / ink.size,
        "residual_ink_pixels_covered": int(np.count_nonzero(ink & covered)),
        "residual_ink_pixels_missed": int(np.count_nonzero(ink & ~covered)),
        "occupied_pixels_covered": int(np.count_nonzero(excluded & covered)),
        "pixels_covered_twice": int(np.count_nonzero(occupancy > 1)),
    }


def extract(book, destination):
    artifact = render(book, destination, dpi=_RENDER_DPI)
    path = Path(artifact.pdf_path)
    return {
        "pypdf": PdfReader(path).pages[0].extract_text(),
        "poppler": subprocess.check_output([executable("pdftotext"), "-enc", "UTF-8", path, "-"]),
        "pdf_bytes": path.stat().st_size,
    }


def detail_panel(image, roi, baseline, candidate, destination):
    left, top, right, bottom = roi
    scan = image.crop(roi)
    detail_width = 450
    detail_height = round(scan.height * detail_width / scan.width)
    overview = image.copy()
    overview.thumbnail((160, max(detail_height, 200)))
    ov_x, ov_y = overview.width / image.width, overview.height / image.height
    ImageDraw.Draw(overview).rectangle(
        (left * ov_x, top * ov_y, right * ov_x, bottom * ov_y), outline="#237998", width=2
    )
    pad = 16
    panel = Image.new(
        "RGB",
        (overview.width + 3 * detail_width + 5 * pad, max(overview.height, detail_height) + 64),
        "#f5f6f6",
    )
    draw = ImageDraw.Draw(panel)
    title = ImageFont.load_default(size=15)
    draw.text((pad, 12), "Math textbook p. 20", fill="#20252a", font=title)
    panel.paste(overview, (pad, 42))
    variants = [
        ("Source detail", [], (0, 0, 0)),
        ("Horizontal-strip crops", baseline, (198, 75, 33)),
        ("Connected-component crops", candidate, (10, 111, 117)),
    ]
    for index, (label, boxes, color) in enumerate(variants):
        x = 2 * pad + overview.width + index * (detail_width + pad)
        target = scan.resize((detail_width, detail_height), Image.Resampling.LANCZOS)
        overlay = Image.new("RGBA", target.size)
        painter = ImageDraw.Draw(overlay)
        sx, sy = detail_width / scan.width, detail_height / scan.height
        for x0, y0, x1, y1 in boxes:
            x0, y0, x1, y1 = max(left, x0), max(top, y0), min(right, x1), min(bottom, y1)
            if x0 < x1 and y0 < y1:
                coords = ((x0 - left) * sx, (y0 - top) * sy, (x1 - left) * sx, (y1 - top) * sy)
                painter.rectangle(coords, fill=(*color, 36), outline=(*color, 230), width=1)
        target = Image.alpha_composite(target.convert("RGBA"), overlay)
        draw.text((x, 12), label, fill="#20252a", font=title)
        panel.paste(target.convert("RGB"), (x, 42))
    panel.save(destination)


def compare(name, physical_page, scratch, output):
    spec = Path("results/ocr/paddle-local") / name / "recognized.book.json"
    original = BookSpec.load(spec)
    (old_page,) = original.pages
    if old_page.physical_page != physical_page or old_page.geometry is None:
        raise ValueError(f"Expected frozen physical page {physical_page} in {spec}")
    candidate = original.model_copy(deep=True)
    page = candidate.pages[0]
    recorded = [e.bbox for e in page.elements if ":unread:" in e.id]
    page.elements = [e for e in page.elements if ":unread:" not in e.id]
    source = Path(page.geometry.corrected_image)
    with Image.open(source) as opened:
        image = opened.convert("RGB")
    gray = np.asarray(image.convert("L"))
    height, width = gray.shape
    sx, sy = width / page.width, height / page.height
    occupied = []
    excluded = np.zeros_like(gray, dtype=bool)
    for obj in [*page.lines, *page.elements]:
        x0, y0, x1, y1 = obj.bbox
        left, top = max(0, math.floor(x0 * sx)), max(0, math.floor(y0 * sy))
        right, bottom = min(width, math.ceil(x1 * sx)), min(height, math.ceil(y1 * sy))
        if left < right and top < bottom:
            occupied.append((left, top, right, bottom))
            excluded[top:bottom, left:right] = True
    baseline = old_strip_boxes(gray, occupied)
    if sorted(baseline) != sorted(pixel_boxes(page, recorded)):
        raise ValueError(f"Strip replay disagrees with recorded fallback boxes in {spec}")

    retain_unread_ink(page)
    if page.lines != old_page.lines or page.geometry != old_page.geometry:
        raise ValueError(f"Crop replacement changed the fixed OCR or geometry in {spec}")
    new_boxes = pixel_boxes(page, [e.bbox for e in page.elements if ":unread:" in e.id])
    ink = (gray < _INK_THRESHOLD) & ~excluded
    summaries = {
        arm: measure(crops, ink, excluded, 1 / (sx * sy))
        for arm, crops in [("horizontal_strip", baseline), ("connected_ink", new_boxes)]
    }
    for metrics in summaries.values():
        if any(
            metrics[key]
            for key in (
                "residual_ink_pixels_missed",
                "occupied_pixels_covered",
                "pixels_covered_twice",
            )
        ):
            raise ValueError(f"Crop coverage check failed for {spec}: {metrics}")
    before = extract(original, scratch / name / "before")
    after = extract(candidate, scratch / name / "after")
    text_matches = {
        engine: bool(before[engine]) and before[engine] == after[engine]
        for engine in ("pypdf", "poppler")
    }
    if not all(text_matches.values()):
        raise ValueError(f"PDF text extraction changed for {spec}: {text_matches}")

    detail = None
    if name == "math":
        roi = pixel_boxes(page, [_MATH_DETAIL_BP])[0]
        path = output / "math20-source-detail.png"
        detail_panel(image, roi, baseline, new_boxes, path)
        detail = {"path": path.name, "corrected_pixel_box": roi}
    return {
        "physical_page": physical_page,
        "page_id": page.id,
        "frozen_spec": str(spec),
        "frozen_spec_sha256": file_hash(spec),
        "corrected_image_sha256": file_hash(source),
        "corrected_size_px": [width, height],
        "fixed_content_fingerprint": original.content_fingerprint(),
        "residual_ink_pixels": int(np.count_nonzero(ink)),
        **summaries,
        "pdf_bytes": {"horizontal_strip": before["pdf_bytes"], "connected_ink": after["pdf_bytes"]},
        "pdf_text_identical": text_matches,
        "detail": detail,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/ocr/residual-study"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="bookrecon-residual-") as folder:
        pages = {
            name: compare(name, physical_page, Path(folder), args.output)
            for name, physical_page in _PAGES.items()
        }
    write_json(
        args.output / "comparison.json",
        {
            "scope": "two development pages, frozen OCR and geometry, source-pixel crop footprint",
            "ink_grayscale_threshold": _INK_THRESHOLD,
            "component_link_radius_bp": _INK_LINK_RADIUS_BP,
            "pdf_raster_dpi": _RENDER_DPI,
            "pages": pages,
        },
    )
    print(args.output / "comparison.json")


if __name__ == "__main__":
    main()
