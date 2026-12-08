"""Compare frozen book rules on held-out pages. Both arms share text, fonts and raster fallback."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from bookrecon.fonts import validate_font
from bookrecon.geometry import prepare_pdf
from bookrecon.layout_plan import apply_book_layout
from bookrecon.layout_trial import compare_layout, layout_study
from bookrecon.models import BookSpec, ElementSpec, LineSpec, RunSpec
from bookrecon.native_adapter import native_style, render_legacy_book
from bookrecon.native_layout import _font_class_cjk
from bookrecon.phrase_observe import local_reader
from bookrecon.pipeline import SAMPLE_SPLITS
from bookrecon.util import write_json


def diagnostics(seed, pages, output, engine):
    book = seed.model_copy(deep=True)
    book.pages, _ = prepare_pdf(
        book.input_pdf,
        pages,
        output / "pages",
        book_id=book.id,
        dpi=220,
        resume=True,
        fit_book_frame=False,
    )
    body = book.styles["body:body"]
    style = native_style(body)
    cjk = validate_font(book.fonts[body.cjk_font])
    latin = validate_font(book.fonts[body.latin_font])
    for page in book.pages:
        page.split = "test"
        obs = engine(page.geometry.corrected_image, use_det=True, use_cls=False, use_rec=True)
        image = cv2.imread(page.geometry.corrected_image, 0)
        scale = np.array(image.shape[::-1]) / [page.width, page.height]
        for j, (text, quad, score) in enumerate(zip(obs.txts, obs.boxes, obs.scores, strict=True)):
            q = np.asarray(quad)
            rect = np.r_[q.min(axis=0), q.max(axis=0)]
            l, t, r, b = rect / np.tile(scale, 2)
            if (
                score < 0.9
                or sum("\u3400" <= c <= "\u9fff" for c in text) < 8
                or any(ord(c) not in (cjk if _font_class_cjk(c, style) else latin) for c in text)
                or not 0.09 * page.height < t < b < 0.91 * page.height
                or r - l < 0.48 * page.width
                or not 7 < b - t < 18
            ):
                continue
            page.lines.append(
                LineSpec(
                    id=f"{page.id}/row{j}",
                    page_id=page.id,
                    bbox=(l, t, r, b),
                    style_id=body.id,
                    order=j,
                    baseline=b - 0.15 * (b - t),
                    runs=[RunSpec(text=text)],
                )
            )
            x, y = np.floor(rect[:2]).astype(int)
            u, v = np.ceil(rect[2:]).astype(int)
            image[max(y, 0) : v, max(x, 0) : u] = 255
        path = output / f"{page.physical_page}-retained.png"
        Image.fromarray(image).save(path)
        page.elements = [
            ElementSpec(
                id=page.id + "/remaining",
                page_id=page.id,
                kind="image",
                bbox=(0, 0, page.width, page.height),
                asset_path=str(path.resolve()),
                reason="Validation backdrop: scan outside selected OCR rows",
            )
        ]
    book.save(output / "input.book.json")
    return book


def compare_local_control(book, folder):
    shared = BookSpec.load(folder / "trial.book.json")
    local = apply_book_layout(book, shared.metadata["book_layout"], local_control=True)
    local_pdf = render_legacy_book(local, folder / "local-only", dpi=180)
    # Compare exactly the same row IDs in both candidates.
    for pid, plan in shared.metadata["book_layout_pages"].items():
        plan["lines"] = {
            k: v
            for k, v in plan["lines"].items()
            if k in local.metadata["book_layout_pages"][pid]["lines"]
        }
    from bookrecon.models import RenderArtifact

    shared_pdf = RenderArtifact.model_validate_json((folder / "trial.artifact.json").read_text())
    score = compare_layout(local, shared, local_pdf, shared_pdf)
    write_json(folder / "local-vs-shared.json", score)


def main():
    output = Path("results/layout/layout-study")
    reader = local_reader()
    for key, path, pages in [
        ("math", "results/geometry/book-frame-study/registered.book.json", [19, 40, 70]),
        ("social", "results/geometry/upright-rebuild/social/book.json", [9, 50, 100]),
    ]:
        folder = output / key / "heldout"
        folder.mkdir(parents=True, exist_ok=True)
        book = diagnostics(BookSpec.load(path), pages, folder, reader)
        split = SAMPLE_SPLITS[key]
        report = layout_study(
            book,
            folder,
            split["development"] + split["test"] + ([465] if key == "social" else []),
            folder.parent / "profile.json",
        )
        compare_local_control(book, folder)
        print(key, report["summary"], flush=True)


if __name__ == "__main__":
    main()
