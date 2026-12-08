"""Native page composition and reproducible PDF/render artifacts.

HarfBuzz supplies shaping and the PDF writer supplies drawing primitives. All
line layout, math boxes, image fitting, scene composition and diagnostics belong
to this project. The legacy XeLaTeX whole-page renderer is not invoked here.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

from PIL import Image

from .native_layout import compose_line, text_box, translate_items
from .native_models import (
    AbsoluteTextSpec,
    ImageSpec,
    LocalFormulaSpec,
    LocalPDFSpec,
    NativeDocument,
    NativeLineSpec,
    PathSpec,
)
from .util import executable, write_json


def _commands(commands):
    return [
        [command.op, *[coordinate for point in command.points for coordinate in point]]
        for command in commands
    ]


def _clips(item):
    return [
        {
            "commands": _commands(clip.commands),
            "transform": list(clip.transform),
            "fill_rule": clip.fill_rule,
        }
        for clip in item.clips
    ]


def compose_document(
    document: NativeDocument, page_ids: list[str] | None = None, *, asset_dir=None
):
    """Compile the versioned scene into explicit, inspectable PDF primitives."""
    if page_ids and set(page_ids) - {page.id for page in document.pages}:
        raise ValueError("Unknown page selection")
    pages, measurements = [], {}
    for page in document.pages:
        if page_ids and page.id not in page_ids:
            continue
        items, metrics = [], {"lines": [], "elements": []}
        for item in page.items:
            if isinstance(item, NativeLineSpec):
                placed, line_metrics = compose_line(item, document, asset_dir=asset_dir)
                items.extend(placed)
                metrics["lines"].append(line_metrics)
            elif isinstance(item, AbsoluteTextSpec):
                style = document.styles[item.style_id]
                box = text_box(item.text, style, document)
                placed = translate_items(box.items, *item.origin)
                for command in placed:
                    command.update(
                        layer=item.layer,
                        transform=item.transform,
                        clips=_clips(item),
                        owner_id=item.id,
                    )
                items.extend(placed)
                metrics["elements"].append(
                    {"id": item.id, "kind": "text", "width": box.width, "origin": item.origin}
                )
            elif isinstance(item, PathSpec):
                items.append(
                    {
                        "type": "path",
                        "commands": _commands(item.commands),
                        "stroke": item.stroke,
                        "fill": item.fill,
                        "width": item.stroke_width,
                        "fill_rule": item.fill_rule,
                        "transform": item.transform,
                        "clips": _clips(item),
                        "layer": item.layer,
                        "owner_id": item.id,
                    }
                )
                metrics["elements"].append(
                    {"id": item.id, "kind": "path", "commands": len(item.commands)}
                )
            elif isinstance(item, ImageSpec):
                with Image.open(item.path) as source:
                    source_width, source_height = source.size
                x0, y0, x1, y1 = item.bbox
                if item.fit == "stretch":
                    placed_box = item.bbox
                else:
                    scale = (min if item.fit == "contain" else max)(
                        (x1 - x0) / source_width, (y1 - y0) / source_height
                    )
                    width, height = source_width * scale, source_height * scale
                    placed_box = [
                        (x0 + x1 - width) / 2,
                        (y0 + y1 - height) / 2,
                        (x0 + x1 + width) / 2,
                        (y0 + y1 + height) / 2,
                    ]
                command = {
                    "type": "image",
                    "path": str(Path(item.path).resolve()),
                    "bbox": placed_box,
                    "transform": item.transform,
                    "clips": _clips(item),
                    "layer": item.layer,
                    "owner_id": item.id,
                }
                if item.fit == "cover":
                    # Clip is local to the item transform, just like its bitmap rectangle.
                    command["clips"].append(
                        {
                            "commands": [
                                ["M", x0, y0],
                                ["L", x1, y0],
                                ["L", x1, y1],
                                ["L", x0, y1],
                                ["Z"],
                            ],
                            "transform": item.transform,
                            "fill_rule": "nonzero",
                        }
                    )
                items.append(command)
                metrics["elements"].append(
                    {
                        "id": item.id,
                        "kind": "image",
                        "bbox": placed_box,
                        "requested_bbox": item.bbox,
                        "fit": item.fit,
                        "reason": item.reason,
                        "replaces": item.replaces,
                    }
                )
            elif isinstance(item, LocalFormulaSpec):
                from .native_formula_adapter import compile_local_formula

                if asset_dir is None:
                    raise ValueError("Local formula requires an explicit asset output directory")
                style = document.styles[item.style_id]
                font = document.fonts[style.math_font_id or style.font_id]
                asset = compile_local_formula(
                    item.latex, font, style.size_bp, asset_dir, item.optical_style
                )
                x, y = item.origin
                bbox = [x, y - asset["ascent"], x + asset["width"], y + asset["descent"]]
                items.append(
                    {
                        "type": "math_localasset",
                        "path": asset["path"],
                        "bbox": bbox,
                        "layer": item.layer,
                        "owner_id": item.id,
                    }
                )
                metrics["elements"].append(
                    {
                        "id": item.id,
                        "kind": item.kind,
                        "bbox": bbox,
                        "asset": asset,
                        "reason": item.reason,
                    }
                )
            elif isinstance(item, LocalPDFSpec):
                items.append(
                    {
                        "type": "math_localasset",
                        "path": item.path,
                        "page_index": item.page_index,
                        "bbox": item.bbox,
                        "layer": item.layer,
                        "owner_id": item.id,
                    }
                )
                metrics["elements"].append(
                    {"id": item.id, "kind": "pdf", "bbox": item.bbox, "reason": item.reason}
                )
        # Python's stable sort preserves author order for equal paint layers.
        items.sort(key=lambda item: item.get("layer", 0))
        pages.append({"id": page.id, "width": page.width, "height": page.height, "items": items})
        measurements[page.id] = metrics
    return pages, measurements


def render_native(
    document: NativeDocument,
    output: str | Path,
    page_ids: list[str] | None = None,
    *,
    dpi: int = 144,
    pdf_name: str = "reconstruction.pdf",
):
    """render(v2 scene, selection) -> PDF + Poppler pages + actual box metrics."""
    from .native_pdf import emit_native_pdf

    if not 36 <= dpi <= 600:
        raise ValueError("Render DPI must be between 36 and 600")
    if Path(pdf_name).name != pdf_name or not pdf_name.endswith(".pdf"):
        raise ValueError("Output PDF name must be a local .pdf basename")
    started = time.monotonic()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    pages, measurements = compose_document(document, page_ids, asset_dir=output / "formula-assets")
    display_list = output / "display-list.json"
    write_json(display_list, {"schema_version": "2.0", "pages": pages})
    pdf = output / pdf_name
    emit_native_pdf(pages, document.fonts, pdf)
    command = [executable("pdftoppm"), "-png", "-r", str(dpi), str(pdf), str(output / "page")]
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
    images = {}
    for index, page in enumerate(pages, 1):
        candidates = list(output.glob(f"page-{index:0{len(str(len(pages)))}d}.png"))
        if len(candidates) != 1:
            raise RuntimeError(f"Poppler did not render page {index}")
        images[page["id"]] = str(candidates[0])
    constraints = [
        c for m in measurements.values() for line in m["lines"] for c in line["constraints"]
    ]
    result = {
        "backend": "native-v2",
        "pdf_path": str(pdf),
        "page_images": images,
        "metrics": measurements,
        "display_list_path": str(display_list),
        "duration_seconds": time.monotonic() - started,
        "layout_constraints_satisfied": all(c["satisfied"] for c in constraints),
        "quality_status": "unverified_content",
        "latex_page_layout_used": False,
    }
    write_json(output / "render.json", result)
    document.save(output / "document.json")
    return result
