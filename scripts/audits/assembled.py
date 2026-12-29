"""Audit every physical output, including spills, without supplying text to reconstruction.

Character counts and longest common subsequence (LCS) compare the same normalized
alphanumerics in PDF execution order against each available reference separately.
A gap between unordered and ordered recall can reveal permutations. Neither PDF
execution order nor OCR order establishes semantic reading order. Null means unknown.
Layout uses the program's inferred page frame on the first output. PNGs preserve
the original PDF trim sizes. Figure offsets compare unambiguous assets against
the inferred frame, with no occlusion or semantic placement judgment.
"""

import argparse
import itertools
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pdfplumber
import pypdfium2 as pdfium
from PIL import Image

from bookrecon.bench.layout import compare_layout, measure_layout
from bookrecon.bench.strict_eval import _count_char_overlap_collisions
from bookrecon.harness.figure_verify import verify_pdf_vector_figures
from bookrecon.util import file_hash, write_json


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _ranges(pages, telemetry, source_count, output_count):
    sources = [p["page_number"] for p in pages]
    if not sources or len(set(sources)) != len(sources) or any(
        type(i) is not int or not 1 <= i <= source_count for i in sources
    ):
        raise ValueError("Invalid or duplicate source page")
    if sources != [t["page_number"] for t in telemetry]:
        raise ValueError("Program and telemetry disagree on source pages")
    ranges = []
    offset = 0
    for t in telemetry:
        start, count = t["output_page_start"], t["page_count"]
        if type(start) is not int or type(count) is not int or start != offset + 1 or count < 1:
            raise ValueError("Invalid, overlapping or missing output range")
        ranges.append(range(offset, offset + count))
        offset += count
    if offset != output_count:
        raise ValueError("Output ranges do not cover the assembled PDF")
    return ranges


def _compact(text):
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum())


def _latin_breaks(page, pdf_lines):
    """Audit Latin prose wraps independently of the production CJK metric.

    The two sides must be adjacent in the source block and globally unique.
    Keep missing and ambiguous output in the denominator. Ignoring spaces
    here makes this a boundary measure only, separate from word recall.
    """
    lines = page.get("lines", [])
    source = [_compact(line.get("text") or "") for line in lines]
    reference = "".join(source)
    rendered = [_compact(line["text"]) for line in pdf_lines]
    stream = "".join(rendered)
    ends = set(itertools.accumulate(map(len, rendered)))
    eligible = matched = preserved = 0
    for i, (a, b) in enumerate(itertools.pairwise(lines)):
        if a.get("layout_block_id") is None or a["layout_block_id"] != b.get("layout_block_id"):
            continue
        if any(row.get("style_id") != "body" or row.get("layout_label") not in (None, "text")
               or not row.get("source_bbox_bp") for row in (a, b)):
            continue
        x, y = a["source_bbox_bp"], b["source_bbox_bp"]
        height = max(x[3] - x[1], y[3] - y[1])
        if not (x[1] < y[1] <= x[1] + 2 * height and x[0] < y[2] and y[0] < x[2]):
            continue
        left, right = source[i][-6:], source[i + 1][:6]
        key = left + right
        if not re.fullmatch("[a-z]{12}", key) or reference.find(key) != reference.rfind(key):
            continue
        eligible += 1
        start = stream.find(key)
        if start >= 0 and start == stream.rfind(key):
            matched += 1
            preserved += int(start + len(left) in ends)
    return {
        "eligible": eligible, "matched": matched, "preserved": preserved,
        "error_rate": 1 - preserved / eligible if eligible else None,
    }


def _alignment(reference: str, glyphs: str, extracted: str) -> dict | None:
    ref, actual = _compact(reference), _compact(glyphs)
    if not ref:
        return None
    # Bit i records whether the LCS of the reference prefix increases at i.
    masks = {}
    for i, ch in enumerate(ref):
        masks[ch] = masks.get(ch, 0) | (1 << i)
    row = 0
    for ch in actual:
        union = row | masks.get(ch, 0)
        row = union & ~(union - ((row << 1) | 1))

    def words(text):
        return Counter(re.findall(r"[a-z]{2,}", text.lower()))

    latin = words(reference)
    shared = (Counter(ref) & Counter(actual)).total()
    return {
        "reference_chars": len(ref),
        "output_chars": len(actual),
        "unordered_recall": shared / len(ref),
        "ordered_recall": row.bit_count() / len(ref),
        "excess_chars": len(actual) - shared,
        "reference_latin_words": latin.total(),
        "latin_word_recall": (latin & words(extracted)).total() / latin.total() if latin else None,
    }


def _render(doc, index, dpi):
    page = doc[index]
    try:
        return page.render(scale=dpi / 72).to_pil().convert("RGB")
    finally:
        page.close()


def _pair(source, render, path):
    # Equal physical scale, top aligned. No resizing to conceal different trim sizes.
    panel = Image.new("RGB", (source.width + render.width + 8, max(source.height, render.height)),
                      "#d0d0d0")
    panel.paste(source, (0, 0))
    panel.paste(render, (source.width + 8, 0))
    panel.save(path)


def _ink_projection(scan, render):
    """Marginal Wasserstein distances in fractions of each page axis, independent of trim.

    Integrate normalized cumulative darkness at 1024 midpoint samples. Uniform
    scaling and contrast changes should not look like displaced text. Artwork,
    paper tone and clipping also influence the profiles. Equal projections do
    not guarantee equal 2-D layout, text, or reading order.
    """
    def profile(gray):
        ink = 255.0 - gray.astype(np.float64)
        if not ink.any():
            return None
        result = {"darkness": float(ink.mean() / 255)}
        for axis, name in enumerate(("x", "y")):
            mass = ink.sum(axis=axis)
            edges = np.linspace(0, 1, len(mass) + 1)
            cdf = np.r_[0, mass.cumsum() / mass.sum()]
            result[name] = np.interp((np.arange(1024) + 0.5) / 1024, edges, cdf)
        return result

    a, b = profile(scan), profile(render)
    if a is None or b is None:
        return None
    return {
        "mean_darkness_ratio": b["darkness"] / a["darkness"],
        **{f"{axis}_w1": float(np.abs(a[axis] - b[axis]).mean()) for axis in ("x", "y")},
        **{f"{axis}_centroid_shift": float((a[axis] - b[axis]).mean()) for axis in ("x", "y")},
    }


def _figures(blocks, indices, pdf):
    refs = [b for b in blocks if b.get("asset_path") and b.get("kind") != "table"]
    expected = [f"assets/{Path(b['asset_path']).name}" for b in refs]
    if not expected:
        return None
    summary = verify_pdf_vector_figures(pdf, expected, page_indices=indices)
    counts = Counter(expected)
    results = []
    for block, check in zip(refs, summary.checks, strict=True):
        box = block.get("bbox_bp")
        delta = None
        if (check.status == "verified" and check.output_page == indices.start + 1
                and counts[check.asset_id] == 1 and check.bbox_bp and box and len(box) == 4):
            delta = [round(x - y, 3) for x, y in zip(check.bbox_bp, box, strict=True)]
        results.append({**check.model_dump(), "source_bbox_bp": box, "bbox_delta_bp": delta})
    return results


def _audit_page(page, tel, indices, source, target, text, pdf, folder, output, dpi):
    n = page["page_number"]
    scan = _render(source, n - 1, dpi)
    src = source[n - 1]
    try:
        layer = src.get_textpage().get_text_bounded()
    finally:
        src.close()
    physical, glyphs, extracted = [], [], []
    for idx in indices:
        pg = text.pages[idx]
        render = _render(target, idx, dpi)
        name = f"compare-p{n:04d}-out{idx + 1:04d}.png"
        _pair(scan, render, output / name)
        if idx == indices.start:
            gray = np.asarray(scan.convert("L"))
            target_gray = np.asarray(render.convert("L"))
            projection = _ink_projection(gray, target_gray)
            pdf_lines = pg.extract_text_lines(return_chars=True)
            latin_breaks = _latin_breaks(page, pdf_lines)
            layout = compare_layout(
                measure_layout(gray), measure_layout(target_gray),
                page, pdf_lines, pg.chars,
                page_count=len(indices), scan_gray=gray,
            )
        glyphs.extend(ch["text"] for ch in pg.chars)
        extracted.append(pg.extract_text() or "")
        physical.append({
            "output_page": idx + 1,
            "spill": idx > indices.start,
            "compare": name,
            "glyphs": len(pg.chars),
            "trim_bp": target.get_page_size(idx),
            "font_glyph_counts": dict(Counter(
                f"{ch['fontname']} {ch['size']:.2f}pt" for ch in pg.chars
            )),
            "raster_paints": len(pg.images),
            "collision_pairs": _count_char_overlap_collisions(pg.chars),
        })
        pg.close()

    blocks = page.get("nontext_blocks") or []
    plan = _read(folder / f"plan-p{n:04d}.json")
    ocr = "\n".join(line.get("ocr_raw_text") or "" for line in page.get("lines", [])
                    if not line.get("is_watermark_artifact"))
    return {
        "page_number": n,
        "source_trim_bp": source.get_page_size(n - 1),
        "program_trim_bp": [page.get("width_bp"), page.get("height_bp")],
        "outputs": physical,
        "overflow_pages": len(indices) - 1,
        "ocr": _alignment(ocr, "".join(glyphs), "\n".join(extracted)),
        "source_text_layer": _alignment(layer, "".join(glyphs), "\n".join(extracted)),
        "reading_order_verified": None,
        "first_output_layout": layout.model_dump(),
        "first_output_latin_breaks": latin_breaks,
        "first_output_ink_projection": projection,
        "figures": _figures(blocks, indices, pdf),
        "figure_placement_verified": None,
        "detected_table_count": sum(b["kind"] == "table" for b in blocks),
        "table_contents_verified": None,
        "formula_slots": len(plan["formulas"]) if "formulas" in plan else None,
        "formula_equivalence_verified": None,
        "reported": {key: tel.get(key) for key in (
            "page_status", "visual_verified", "rounds_executed", "missing_tables",
            "missing_formulas", "bare_math_leaks", "literal_dollar_leaks", "fragment_issues",
        )},
    }


def audit(run: Path, output: Path, source: Path | None = None, pdf: Path | None = None,
          dpi: int = 144) -> dict:
    if dpi <= 0:
        raise ValueError("DPI must be positive")
    folder = run / "hierarchy_typst"
    summary = _read(run / "summary.json")
    program = _read(run / "book.program.json")
    report = folder / "hierarchy_report.json"
    source = source or Path(summary.get("source_pdf") or _read(folder / "manifest.json")["source_pdf"])
    pdf = pdf or folder / "book.pdf"
    digest = file_hash(pdf)
    if file_hash(source) != program["source_sha256"]:
        raise ValueError("Source hash mismatch")
    expected = (summary.get("deliverables") or {}).get("book_pdf_sha256") or summary.get("assembled_sha256")
    pages = program["content"]["pages"]
    interrupted = not report.exists()
    if interrupted:
        # A failed final visual call can leave a compiled PDF and exact page ranges.
        # Only inspect those bytes. Do not create or infer any verification verdict.
        compilation = _read(folder / "typst-compile-verification.json")
        if summary or not compilation.get("pdf_sha256"):
            raise ValueError("Missing page telemetry or independent compiler digest")
        expected = compilation["pdf_sha256"]
        telemetry = []
        for page in pages:
            n = page["page_number"]
            record = _read(folder / f"source-p{n:04d}.json")
            if record.get("page_number") != n:
                raise ValueError(f"Missing or mismatched output map for source page {n}")
            telemetry.append({"page_number": n, "output_page_start": record["output_start"],
                              "page_count": record["output_count"]})
    else:
        telemetry = _read(report)["page_telemetry"]
    if expected and expected != digest:
        raise ValueError("Assembled PDF hash mismatch")
    with (pdfium.PdfDocument(source) as src, pdfium.PdfDocument(pdf) as dst,
          pdfplumber.open(pdf) as text):
        if interrupted and compilation.get("page_count") != len(dst):
            raise ValueError("Compiler output count mismatch")
        ranges = _ranges(pages, telemetry, len(src), len(dst))
        output.mkdir(parents=True, exist_ok=False)
        details = [_audit_page(page, tel, indices, src, dst, text, pdf, folder, output, dpi)
                   for page, tel, indices in zip(pages, telemetry, ranges, strict=True)]
        result = {
            "source_sha256": program["source_sha256"], "pdf_sha256": digest,
            "pdf_hash_confirmed": True if expected else None,
            "program_sha256": file_hash(run / "book.program.json"),
            "dpi": dpi, "source_pages": len(pages), "output_pages": len(dst),
            "range_source": "interrupted_source_maps" if interrupted else "page_telemetry",
            "reported_quality": None if interrupted else _read(run / "quality.json").get("state"),
            "notes": __doc__, "details": details,
        }
    write_json(output / "assembled.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New audit directory")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--dpi", type=int, default=144)
    args = parser.parse_args()
    result = audit(args.run, args.output, args.source, args.pdf, args.dpi)
    print(json.dumps({k: v for k, v in result.items() if k not in ("notes", "details")}))
