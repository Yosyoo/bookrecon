"""Replay the two development pages with recorded OCR and identical layout parameters."""

import hashlib
import json
from pathlib import Path

import pdfplumber
from PIL import Image

from bookrecon.evaluate import foreground_metrics
from bookrecon.font_match import propose_cjk_faces
from bookrecon.historical_ocr import normalize_hybrid_result
from bookrecon.models import BookSpec
from bookrecon.render_backend import render


def observation(cache, provider, digest):
    for request in sorted((cache / provider).glob("*/request.json")):
        if json.loads(request.read_text())["image_sha256"] == digest:
            data = json.loads(request.with_name("response.json").read_text())
            if provider == "rapidocr" or data["pages"][0]["text"].strip():
                return data
    raise ValueError(f"Missing {provider} observation for {digest}")


def replay(name, root, out):
    folder = root / name
    old = BookSpec.load(folder / "book.json")
    prepared = BookSpec.load(folder / "prepared.book.json")
    page = prepared.pages[0]
    digest = hashlib.sha256(Path(page.geometry.corrected_image).read_bytes()).hexdigest()
    if old.pages[0].geometry != page.geometry:
        raise ValueError("Replay requires the historical OCR coordinate frame")
    fresh = normalize_hybrid_result(
        observation(root / "cache", "deepseek-ocr", digest),
        observation(root / "cache", "rapidocr", digest),
        page,
        prepared,
    )
    trial = old.model_copy(deep=True)
    target = trial.pages[0]
    by_id = {l.id: l for l in fresh.lines}
    for line in target.lines:
        new = by_id[line.id]
        if line.active != new.active:
            line.active, line.runs, line.bbox = new.active, new.runs, new.bbox
    target.elements = [e for e in target.elements if ":hybrid-crop:" not in e.id] + fresh.elements
    target.notes.extend(n for n in fresh.notes if n.startswith("hybrid_preserved_paragraph_edge:"))
    text_only = trial.model_copy(deep=True)
    propose_cjk_faces(trial, {page.id})
    out.mkdir(parents=True, exist_ok=True)
    trial.save(out / "trial.book.json")
    restored = [
        l
        for l, other in zip(target.lines, old.pages[0].lines, strict=True)
        if l.active and not other.active
    ]
    result = {
        "source_sha256": digest,
        "restored": [l.id for l in restored],
        "font_trials": trial.metadata["cjk_face_trials"],
    }
    for label, book in [("before", old), ("text_only", text_only), ("after", trial)]:
        artifact = render(book, out / label)
        with pdfplumber.open(artifact.pdf_path) as pdf:
            p = pdf.pages[0]
            local = {l.id: p.crop(l.bbox).extract_text() for l in restored}
            result[label] = {
                "foreground": foreground_metrics(
                    page.geometry.corrected_image,
                    artifact.page_images[page.id],
                    page.width,
                    page.height,
                ),
                "region_text": local,
                "image_objects": len(p.images),
                "visible_characters": len(p.chars),
                "font_names": sorted({c["fontname"] for c in p.chars}),
            }
    if restored:
        x0 = max(0, min(l.bbox[0] for l in restored) - 4)
        y0 = max(0, min(l.bbox[1] for l in restored) - 4)
        x1 = min(page.width, max(l.bbox[2] for l in restored) + 4)
        y1 = min(page.height, max(l.bbox[3] for l in restored) + 4)
        for label, path in [
            ("source", page.geometry.corrected_image),
            ("before", out / "before" / "page-1.png"),
            ("after", out / "after" / "page-1.png"),
        ]:
            with Image.open(path) as im:
                box = tuple(
                    round(v * s)
                    for v, s in zip(
                        [x0, y0, x1, y1], [im.width / page.width, im.height / page.height] * 2
                    )
                )
                im.crop(box).save(out / f"{label}-detail.png")
    return result


if __name__ == "__main__":
    root = Path("results/validation/probe-hybrid")
    out = Path("results/layout/text-font-review")
    report = {name: replay(name, root, out / name) for name in ("math", "social")}
    (out / "replay.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
