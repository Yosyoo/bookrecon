"""Same content/font/10bp size: textstyle versus displaystyle fraction.

Run: .venv/bin/python scripts/audits/run_fraction_optical_experiment.py
Only diagnostic artifacts are written. No network calls or package changes.
"""

from __future__ import annotations

import json
import math
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pdfplumber
from PIL import Image

from bookrecon.fonts import default_styles, discover_fonts
from bookrecon.models import BookSpec, LineSpec, PageSpec, RunSpec
from bookrecon.renderer import find_executable, render

OUT = (
    Path(__file__).resolve().parents[2]
    / "results/audits/route-audit/g-contract/fraction-optical-styles"
)


def main():
    fonts = discover_fonts()
    styles = default_styles(fonts)
    styles["body"].size = 10
    source = r"\left[\frac{5}{7}\right]=0"
    pages = []
    for index, (name, display) in enumerate([("textstyle", False), ("displaystyle", True)]):
        pages.append(
            PageSpec(
                id=name,
                physical_page=index + 1,
                width=240,
                height=130,
                lines=[
                    LineSpec(
                        id=name + ":formula",
                        page_id=name,
                        bbox=(36, 25, 210, 105),
                        baseline=60,
                        style_id="body",
                        runs=[RunSpec(kind="math", text=source, display=display)],
                    )
                ],
            )
        )
    book = BookSpec(
        id="fraction-optical-diagnostic",
        title="同语义分数光学样式实验，不是原书恢复",
        input_pdf="",
        input_sha256="",
        input_page_count=2,
        fonts=fonts,
        styles=styles,
        pages=pages,
    )
    book.save(OUT / "fixture.book.json")
    artifact = render(book, OUT, dpi=600)
    result = {
        "command": ".venv/bin/python scripts/audits/run_fraction_optical_experiment.py",
        "scope": "Offline controlled native-math fixture, identical content, exact font and nominal10bp size. Only display flag differs. No stretch or glyph scaling added.",
        "latex": source,
        "nominal_size_bp": 10,
        "math_font": fonts[styles["body"].math_font].model_dump(),
        "source_observation_from_independent_audit": {
            "numerator5_ink_height_px": 28,
            "denominator7_ink_height_px": 27,
            "same_line_zero_ink_height_px": 27,
            "note": "Supplied by sample_audit to root; not treated as exact font metadata or used to derive PDF font sizes.",
        },
        "artifact": artifact.model_dump(),
        "candidates": [],
    }
    xml_path = OUT / "poppler-bbox.xhtml"
    subprocess.run(
        [find_executable("pdftotext"), "-bbox", artifact.pdf_path, str(xml_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    xml_pages = [element for element in ET.parse(xml_path).iter() if element.tag.endswith("}page")]
    with pdfplumber.open(artifact.pdf_path) as document:
        for index, page in enumerate(document.pages):
            name = artifact.page_order[index]
            digits = [c for c in page.chars if c["text"] in {"5", "7", "0"}]
            assert sorted(c["text"] for c in digits) == ["0", "5", "7"]
            measured = {}
            with Image.open(artifact.page_images[name]).convert("L") as image:
                sx, sy = image.width / page.width, image.height / page.height
                for char in digits:
                    box = (
                        math.floor(char["x0"] * sx),
                        math.floor(char["top"] * sy),
                        math.ceil(char["x1"] * sx),
                        math.ceil(char["bottom"] * sy),
                    )
                    crop = image.crop(box)
                    crop.save(OUT / f"{name}-digit-{char['text']}.png")
                    ink = np.asarray(crop) < 160
                    _count, labels, stats, _ = cv2.connectedComponentsWithStats(
                        ink.astype(np.uint8), connectivity=8
                    )
                    # Font descriptor rectangles can include a neighbouring
                    # fraction rule. The connected digit outline is selected,
                    # rather than treating that rule as part of the digit ink.
                    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                    ys, xs = np.nonzero(labels == component)
                    measured[char["text"]] = {
                        "actual_pdf_font_size_bp": char["size"],
                        "pdf_font_name": char["fontname"],
                        "matrix": char["matrix"],
                        "glyph_frame_bp": [char["x0"], char["top"], char["x1"], char["bottom"]],
                        "ink_measurement": "Largest connected glyph-outline component inside its actual PDF glyph frame; excludes disconnected neighbouring fraction bar",
                        "component_stats_xywh_area": stats[1:].tolist(),
                        "poppler600dpi_ink_height_px": int(ys.max() - ys.min() + 1),
                        "poppler600dpi_ink_width_px": int(xs.max() - xs.min() + 1),
                    }
            zero = measured["0"]
            for value in measured.values():
                value["actual_font_size_ratio_to_zero"] = (
                    value["actual_pdf_font_size_bp"] / zero["actual_pdf_font_size_bp"]
                )
                value["poppler_ink_height_ratio_to_zero"] = (
                    value["poppler600dpi_ink_height_px"] / zero["poppler600dpi_ink_height_px"]
                )
            words = [
                {"text": element.text, **element.attrib}
                for element in xml_pages[index].iter()
                if element.tag.endswith("}word")
            ]
            result["candidates"].append(
                {
                    "style": name,
                    "digits": measured,
                    "poppler_bbox_words": words,
                    "actual_tex_box": artifact.metrics[name + ":formula"],
                }
            )
    result["conclusion"] = (
        "The semantic AST and nominal font size do not uniquely determine optical math style. Textstyle selects smaller numerator/denominator glyphs; displaystyle keeps them at the main size. A source inline fraction can require displaystyle explicitly, rather than inferred from inline/block location. This selects native glyph sizes and spacing; no artificial glyph stretching is needed."
    )
    (OUT / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for candidate in result["candidates"]:
        print(
            candidate["style"],
            {
                digit: {
                    "pdf_size_bp": v["actual_pdf_font_size_bp"],
                    "size_ratio": v["actual_font_size_ratio_to_zero"],
                    "ink_height_px": v["poppler600dpi_ink_height_px"],
                    "ink_ratio": v["poppler_ink_height_ratio_to_zero"],
                }
                for digit, v in candidate["digits"].items()
            },
        )


if __name__ == "__main__":
    main()
