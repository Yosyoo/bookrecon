"""Offline g-contract probes; diagnostic fixtures, not reconstructed book pages.

Run from the repository root:
  .venv/bin/python scripts/audits/run_contract_experiment.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pdfplumber
from PIL import Image

from bookrecon.fonts import default_styles, discover_fonts, file_sha256
from bookrecon.models import BookSpec, LineSpec, PageSpec, RunSpec
from bookrecon.renderer import render

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/audits/route-audit/g-contract"


def line(identifier, runs, baseline, style="body"):
    return LineSpec(
        id=identifier,
        page_id="p",
        bbox=(36, baseline - 12, 390, baseline + 4),
        baseline=baseline,
        style_id=style,
        runs=runs,
        order=int(baseline),
    )


def main():
    fonts = discover_fonts()
    styles = default_styles(fonts)
    styles["cjk-tracked"] = styles["body"].model_copy(
        update={"id": "cjk-tracked", "cjk_tracking": 0.04}
    )
    # AV is a deliberately synthetic Latin kerning control. The Chinese phrase
    # is directly visible in math physical page20, first domain-definition row.
    # The merged row simulates compiling several semantic atoms as one shaping
    # span; it does not claim a new backend has already been implemented.
    source_chunks = ["的定", "义域"]
    page = PageSpec(
        id="p",
        physical_page=1,
        width=420,
        height=380,
        lines=[
            line(
                "math-boundary",
                [RunSpec(text="定义域"), RunSpec(kind="math", text="D"), RunSpec(text="结束")],
                50,
            ),
            line("latin-boundary", [RunSpec(text="定义域D结束")], 90),
            line("av-one-shaping-span", [RunSpec(text="AV")], 130),
            line("av-two-semantic-runs", [RunSpec(text="A"), RunSpec(text="V")], 170),
            line("source-cjk-one-span", [RunSpec(text="的定义域")], 220, "cjk-tracked"),
            line(
                "source-cjk-raw-split",
                [RunSpec(text=chunk) for chunk in source_chunks],
                260,
                "cjk-tracked",
            ),
            line(
                "source-cjk-merged-span-control",
                [RunSpec(text="".join(source_chunks))],
                300,
                "cjk-tracked",
            ),
        ],
    )
    book = BookSpec(
        id="g-contract-diagnostic",
        title="g接口离线诊断，不是原书恢复结果",
        input_pdf="",
        input_sha256="",
        input_page_count=1,
        fonts=fonts,
        styles=styles,
        pages=[page],
    )
    report = {
        "scope": "Offline native diagnostic fixtures; no network calls; no source/package modifications.",
        "command": ".venv/bin/python scripts/audits/run_contract_experiment.py",
        "font_inputs": {
            key: fonts[key].model_dump() for key in ["cjk-serif", "latin-serif", "math-serif"]
        },
        "source_phrase": "的定义域",
        "synthetic_controls": ["AV", "定义域D结束"],
        "experiments": [],
    }
    for spacing in [0, 0.5]:
        book.styles["body"].cjk_latin_space = spacing
        folder = OUT / f"spacing-{spacing}"
        book.save(folder / "fixture.book.json")
        artifact = render(book, folder, dpi=150)
        rows = {}
        with pdfplumber.open(artifact.pdf_path) as document:
            pdf_page = document.pages[0]
            for identifier, metric in artifact.metrics.items():
                chars = [
                    char
                    for char in pdf_page.chars
                    if abs(pdf_page.height - char["matrix"][5] - metric["baseline_bp"]) < 0.02
                ]
                rows[identifier] = {
                    "width_bp": metric["width"],
                    "glyphs": [
                        {
                            "text": c["text"],
                            "x0_bp": c["x0"],
                            "x1_bp": c["x1"],
                            "font": c["fontname"],
                            "matrix": c["matrix"],
                        }
                        for c in chars
                    ],
                }
        report["experiments"].append(
            {
                "cjk_latin_space_em": spacing,
                "rows": rows,
                "pdf": artifact.pdf_path,
                "png": artifact.page_images["p"],
                "pdf_sha256": file_sha256(artifact.pdf_path),
            }
        )
    # Preserve a small known-source ROI solely to establish the phrase and its
    # provenance. Coordinates refer to this saved before-snapshot geometry.
    source_spec = ROOT / "results/audits/upright-audit/before/math/book.json"
    if source_spec.exists():
        source_book = BookSpec.load(source_spec)
        source_page = source_book.pages[0]
        observed = next(line for line in source_page.lines if line.text.startswith("的定义域"))
        with Image.open(source_page.geometry.corrected_image) as image:
            x = observed.bbox[0] / source_page.width * image.width
            top = observed.bbox[1] / source_page.height * image.height
            bottom = observed.bbox[3] / source_page.height * image.height
            roi = (
                max(0, int(x) - 4),
                max(0, int(top) - 4),
                min(image.width, int(x + 205)),
                min(image.height, int(bottom) + 4),
            )
            image.crop(roi).save(OUT / "known-source-phrase.png")
        report["source_phrase_evidence"] = {
            "book_spec": str(source_spec),
            "physical_page": 20,
            "line_id": observed.id,
            "source_image": source_page.geometry.corrected_image,
            "source_image_sha256": file_sha256(source_page.geometry.corrected_image),
            "roi_corrected_pixels": roi,
            "roi_path": str(OUT / "known-source-phrase.png"),
            "note": "ROI includes the verified phrase and nearby start of D. This is source evidence, not a proposed restoration.",
        }
    a, b = report["experiments"]
    ar, br = a["rows"], b["rows"]
    report["results"] = {
        "math_boundary_spacing_change_bp": br["math-boundary"]["width_bp"]
        - ar["math-boundary"]["width_bp"],
        "latin_boundary_spacing_change_bp": br["latin-boundary"]["width_bp"]
        - ar["latin-boundary"]["width_bp"],
        "latin_kerning_lost_by_raw_semantic_split_bp": ar["av-two-semantic-runs"]["width_bp"]
        - ar["av-one-shaping-span"]["width_bp"],
        "known_source_cjk_tracking_lost_by_raw_split_bp": ar["source-cjk-raw-split"]["width_bp"]
        - ar["source-cjk-one-span"]["width_bp"],
        "known_source_coalesced_shape_span_width_difference_bp": ar[
            "source-cjk-merged-span-control"
        ]["width_bp"]
        - ar["source-cjk-one-span"]["width_bp"],
    }
    report["interpretation"] = [
        "The same spacing field changes CJK-to-Latin text but not CJK-to-math-run boundaries. It is not a complete inline-spacing contract.",
        "Same-style semantic segmentation changes visible positions and advance widths. A semantic boundary must not automatically be a shaping boundary.",
        "Coalescing equivalent semantic text atoms into one shaping span preserves this source phrase's measured geometry. Script/style changes and native math remain explicit layout boundaries with their own glue policy.",
    ]
    (OUT / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report["results"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
