"""Synthetic-only capacity study. Never consumes scan plans or publishes a book."""

import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
import pdfplumber
import typst

from bookrecon.bench.strict_eval import _count_char_overlap_collisions
from bookrecon.ir.book import BookIR, InlineRun
from bookrecon.typst_engine.literals import encode_typst_string_literal as quote
from bookrecon.typst_engine.thread import compile_threads

if __package__:
    from .publications import FAMILIES, publication
else:
    from publications import FAMILIES, publication


def compact(s):
    return "".join(unicodedata.normalize("NFKC", s).split())


def word_gaps(text):
    """Offsets of inter-word spaces. Inline operators have their own spacing."""
    text = unicodedata.normalize("NFKC", text)
    return {
        len(compact(text[: m.start()]))
        for m in re.finditer(r"(?<=[a-zA-Z0-9]) +(?=[a-zA-Z0-9])", text)
    }


def audit(book, pdf):
    d = book.design
    boxes = {}
    results = Counter()
    texts = {}
    separated = set()
    for page, sheet in zip(pdf.pages, book.sheets, strict=True):
        chars = []
        prev = None
        for c in page.chars:
            if not c["text"].strip():
                prev = None
                continue
            if prev is None or abs(prev["top"] - c["top"]) > d.body_size / 2:
                separated.add(id(c))
            prev = c
            chars.append(c)
        results["collisions"] += _count_char_overlap_collisions(chars)
        results["raster"] += len(page.images)
        results["blank"] += not chars
        results["trim"] += abs(page.width - d.width) > 0.01 or abs(page.height - d.height) > 0.01
        # Header and page-note fixtures have a single body track. Check them
        # independently by content and execution order, outside the flow chain.
        for extra, last in [(sheet.heading, False), (sheet.bottom_note, True)]:
            if not extra:
                continue
            k = 0
            length = 0
            for c in reversed(chars) if last else chars:
                if length >= len(compact(extra)):
                    break
                k += 1
                length += len(compact(c["text"]))
            part = chars[-k:] if last else chars[:k]
            results["peripheral"] += compact("".join(c["text"] for c in part)) != compact(extra)
            chars = chars[:-k] if last else chars[k:]
        bands = book.masters[sheet.master].bands
        free = d.height - 2 * d.margin - d.gutter * (len(bands) - 1)
        y = d.margin
        keys = iter(sheet.frames)
        for band in bands:
            h = free * band.weight / sum(b.weight for b in bands)
            x = d.margin
            space = d.width - 2 * d.margin - d.gutter * (len(band.tracks) - 1)
            for track in band.tracks:
                w = space * track.weight / sum(t.weight for t in band.tracks)
                key = next(keys)
                boxes[key] = (x, y, x + w, y + h)
                texts[key] = ""
                if track.kind == "figure":
                    results["figure_missing"] += not any(
                        max(
                            abs(a - b)
                            for a, b in zip(
                                boxes[key], (r["x0"], r["top"], r["x1"], r["bottom"]), strict=True
                            )
                        )
                        < 0.1
                        for r in page.rects
                    )
                x += w + d.gutter
            y += h + d.gutter
        for c in chars:
            cx, cy = (c["x0"] + c["x1"]) / 2, (c["top"] + c["bottom"]) / 2
            for key in sheet.frames:
                l, t, r, b = boxes[key]
                if l <= cx <= r and t <= cy <= b:
                    texts[key] += (" " if id(c) in separated else "") + c["text"]
                    break
            else:
                results["outside"] += 1

    for stream in book.streams.values():
        source = " ".join("".join(r.text for r in p) for p in stream.paragraphs)
        expected = compact(source)
        active = sum(bool(texts[k]) for k in stream.frames)
        raw = " ".join(texts.pop(k) for k in stream.frames)
        actual = compact(raw)
        if actual == expected:
            results["joined_words"] += len(word_gaps(source) - word_gaps(raw))
        results["stream_error"] += actual != expected
        results["lost"] += sum((Counter(expected) - Counter(actual)).values())
        results["extra"] += sum((Counter(actual) - Counter(expected)).values())
        if len(stream.frames) > 1 and active < len(stream.frames):
            results["unused_chain"] += 1
    for k, rows in book.tables.items():
        results["table_error"] += compact(texts.pop(k)) != compact(
            "".join(x for row in rows for x in row)
        )
    results["intrusion"] += sum(len(compact(t)) for t in texts.values())
    return dict(results)


def native_control(case, book, pdf, columns):
    """Independent direct native paragraphs, no threading or segmenter."""
    d = book.design
    source = [
        f"#set page(width: {d.width}pt,height: {d.height}pt,margin: {d.margin}pt,columns: {columns})",
        f"#set columns(gutter: {d.gutter}pt)",
        f'#set text(font: ({quote(d.font)}, "Songti SC", "Source Han Serif CN"),size: {d.body_size}pt,hyphenate: false)',
        f'#set par(leading: {d.leading}pt, spacing: {d.leading}pt, linebreaks: "simple")',
    ]
    for para in book.streams["body"].paragraphs:
        line = ""
        for run in para:
            span = f"text({quote(run.text)})"
            if run.kind == "strong":
                span = f"strong({span})"
            else:
                assert run.kind == "text"
            line += "#" + span
        source.append(line)
    src = "\n\n".join(source)
    (case / "native.typ").write_text(src)
    blob = typst.compile(src.encode(), font_paths=["fonts"])
    (case / "native.pdf").write_bytes(blob)

    def points(doc):
        return [
            (a, float(c["x0"]), float(c["top"]))
            for page in doc.pages
            for c in page.chars
            for a in compact(c["text"])
        ]

    with pdfplumber.open(BytesIO(blob)) as native:
        a, b = points(native), points(pdf)
        if len(native.pages) != len(pdf.pages) or [x[0] for x in a] != [x[0] for x in b]:
            return {"native_incomparable": 1}
        errors = [math.hypot(x - u, y - v) for (_, x, y), (_, u, v) in zip(a, b, strict=True)]
        (case / "positions.json").write_text(
            json.dumps(
                {
                    "n": len(errors),
                    "max_pt": max(errors),
                    "p95_pt": float(np.percentile(errors, 95)),
                }
            )
        )
        return {"native_shift": int(max(errors) > 0.1)}


def run(output, seed, family, variant):
    case = output / f"{family}-{seed}-{variant}"
    case.mkdir()
    book = publication(seed, family, edit=variant == "edit")
    if variant == "longer":
        book.streams["body"].paragraphs[0].insert(
            0, InlineRun(text="Additional observations require a second reading. " * 8)
        )
    if variant in {"narrow", "wider"}:
        book.design.width *= 0.8 if variant == "narrow" else 1.2
    data = book.model_dump_json(indent=2)
    (case / "truth.json").write_text(data)
    restored = BookIR.model_validate_json(data)
    assert restored == book
    src = compile_threads(restored)
    (case / "trial.typ").write_text(src)
    try:
        blob = typst.compile(src.encode(), font_paths=["fonts"])
    except typst.TypstError as exc:
        (case / "failure.txt").write_text(str(exc.diagnostic))
        return {"error": str(exc)[:160]}
    (case / "trial.pdf").write_bytes(blob)
    with pdfplumber.open(BytesIO(blob)) as pdf:
        if len(pdf.pages) != len(book.sheets):
            return {"page_mismatch": len(pdf.pages)}
        report = audit(book, pdf)
        if family in ("prose", "columns"):
            report.update(native_control(case, book, pdf, 1 if family == "prose" else 2))
        return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument(
        "--stress", action="store_true", help="Perturb the same text area or content independently"
    )
    opts = parser.parse_args()
    families = ("nested", "continuation") if opts.stress else FAMILIES
    variants = ("longer", "narrow", "wider") if opts.stress else ("base", "edit")
    if opts.seeds < 1:
        parser.error("positive seed count required")
    opts.output.mkdir(parents=True)
    with (opts.output / "rows.jsonl").open("x") as out:
        for seed in range(opts.seeds):
            for family in families:
                for variant in variants:
                    metrics = run(opts.output, seed, family, variant)
                    print(
                        json.dumps(
                            {
                                "seed": seed,
                                "family": family,
                                "variant": variant,
                                "ok": not any(metrics.values()),
                                "metrics": metrics,
                            }
                        ),
                        file=out,
                        flush=True,
                    )


if __name__ == "__main__":
    main()
