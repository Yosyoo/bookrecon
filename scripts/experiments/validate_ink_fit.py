"""Measure known typographic parameters after fixed, synthetic scan degradation."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pdfplumber

from bookrecon.fonts import default_styles, discover_fonts
from bookrecon.line_fit import DPI, fit_lines
from bookrecon.models import BookSpec, GeometrySpec, LineSpec, PageSpec, RunSpec
from bookrecon.native_adapter import render_legacy_book
from bookrecon.util import file_hash, write_json

SEED = 1820
WIDTH, HEIGHT = 368, 230
CONDITIONS = {"clean": (0.0, 0.0), "mild": (0.64, 3.0), "blurred": (1.48, 9.0)}
EXAMPLES = (
    ("heading", "可验证的印刷版式反演", 14.6, 0.01),
    ("body", "扫描页中的同一行文字可以来自不同字号与字距组合。", 10.6, 0.045),
    ("body", "扫描页中的同一行文字可以来自不同字号与字距组合。", 11.1, 0.0),
    ("body", "通过源图内部笔画约束字形与字位，保留原有断行。", 10.9, -0.035),
    ("body", "排版保留原有断行，比较 PDF 2026 版本的可选文字。", 11.5, 0.04),
    ("body", "证据不足时保留原来的排版。", 10.2, 0.025),
    ("footnote", "注释使用较小字号，数字 23 与引文保持原来的位置。", 8.4, 0.025),
    ("footnote", "参考条目与脚注采用同一字体。", 8.3, -0.02),
)


def truth_book() -> BookSpec:
    fonts = discover_fonts()
    styles = default_styles(fonts)
    for index, (role, _, size, tracking) in enumerate(EXAMPLES):
        identifier = f"truth-{index}"
        styles[identifier] = styles[role].model_copy(
            update={"id": identifier, "size": size, "cjk_tracking": tracking}
        )
    pages = []
    for condition in CONDITIONS:
        page = PageSpec(
            id=f"synthetic-{condition}",
            physical_page=len(pages) + 1,
            width=WIDTH,
            height=HEIGHT,
            split="synthetic",
        )
        for index, (role, text, _, _) in enumerate(EXAMPLES):
            left = 27 + (index % 3) * 3.7
            baseline = 24 + index * 25
            page.lines.append(
                LineSpec(
                    id=f"{page.id}:line-{index}",
                    page_id=page.id,
                    bbox=(left, baseline - 20, WIDTH - 20, baseline + 5),
                    baseline=baseline,
                    style_id=f"truth-{index}",
                    order=index,
                    role=role,
                    status="confirmed",
                    verified_by="synthetic truth",
                    dx=0.4 * (index % 3),
                    dy=0.25 * (index % 2),
                    runs=[RunSpec(text=text)],
                )
            )
        pages.append(page)
    return BookSpec(
        id="synthetic-ink-fit",
        title="Ink fitting parameter control",
        input_pdf="",
        input_sha256="",
        input_page_count=len(pages),
        fonts=fonts,
        styles=styles,
        pages=pages,
    )


def degrade(gray: np.ndarray, sigma: float, noise: float, rng) -> np.ndarray:
    if sigma == 0:
        return gray.copy()
    blurred = cv2.GaussianBlur(gray.astype(float), (0, 0), sigma)
    rows = np.linspace(0, 1, gray.shape[0])[:, None]
    columns = np.linspace(0, 1, gray.shape[1])
    illumination = 7 + 10 * rows + 5 * np.sin(columns * np.pi)
    return np.clip(
        0.94 * blurred + 9 - illumination + rng.normal(0, noise, gray.shape), 0, 255
    ).astype("uint8")


def parameters(book, line):
    style = book.styles[line.style_id]
    return {
        "size_bp": style.size,
        "cjk_tracking_em": style.cjk_tracking + line.cjk_tracking_adjust_em,
        "origin_x_bp": line.bbox[0] + line.dx,
        "baseline_bp": line.baseline + line.dy,
    }


def make_input(truth, artifact, output):
    rng = np.random.default_rng(SEED)
    book = truth.model_copy(deep=True)
    book.input_pdf = artifact.pdf_path
    book.input_sha256 = file_hash(artifact.pdf_path)
    for condition, page in zip(CONDITIONS, book.pages, strict=True):
        truth_image = cv2.imread(artifact.page_images[page.id], cv2.IMREAD_GRAYSCALE)
        scan = degrade(truth_image, *CONDITIONS[condition], rng)
        path = output / f"scan-{condition}.png"
        if not cv2.imwrite(str(path), scan):
            raise OSError(f"Could not save {path}")
        matrix = np.eye(3).tolist()
        page.geometry = GeometrySpec(
            source_image=str(path.resolve()),
            corrected_image=str(path.resolve()),
            source_size=scan.shape[::-1],
            corrected_size=scan.shape[::-1],
            source_to_corrected=matrix,
            corrected_to_source=matrix,
        )
        page.notes = [f"Synthetic {condition} degradation, identity page geometry"]
        for line in page.lines:
            left, top, right, bottom = artifact.metrics[line.id]["ink_bounds_bp"]
            line.bbox = (left - 1.3, top - 1.6, right + 1.2, bottom + 1.4)
            line.baseline += (line.order % 3 - 1) * 0.85
            line.dx = line.dy = line.cjk_tracking_adjust_em = 0.0
            line.style_id = line.role
    book.styles = {
        role: truth.styles[role].model_copy(update={"size": size, "cjk_tracking": 0.0})
        for role, size in (("body", 10.0), ("heading", 12.0), ("footnote", 9.25))
    }
    return book


def read_text(path):
    with pdfplumber.open(path) as pdf:
        return [[c["text"] for c in page.chars] for page in pdf.pages]


def parameter_errors(truth, input_book, trial, output):
    arms = {"before": input_book}
    arms.update(
        (arm, BookSpec.load(output / f"{arm}.book.json"))
        for arm in trial["pdfs"]
        if arm != "before"
    )
    reference = {line.id: parameters(truth, line) for page in truth.pages for line in page.lines}
    pairs = {
        arm: {line.id: parameters(book, line) for page in book.pages for line in page.lines}
        for arm, book in arms.items()
    }
    rows = {}
    for condition, page in zip(CONDITIONS, truth.pages, strict=True):
        for line in page.lines:
            identifier = line.id
            observed = trial["rows"].get(identifier)
            rows[identifier] = {
                "condition": condition,
                "role": line.role,
                "selected": observed["selected"] if observed else "unmeasured",
                "truth": reference[identifier],
                "estimates": {arm: values[identifier] for arm, values in pairs.items()},
                "absolute_errors": {
                    arm: {
                        key: abs(value - reference[identifier][key])
                        for key, value in values[identifier].items()
                    }
                    for arm, values in pairs.items()
                },
            }
    return rows


def summaries(rows):
    grouped = defaultdict(list)
    for row in rows.values():
        grouped[row["condition"]].append(row)
    grouped["all"] = list(rows.values())
    return {
        group: {
            "rows": len(members),
            "interior_changed": sum(
                row["selected"] not in {"before", "unmeasured"} for row in members
            ),
            "unmeasured": sum(row["selected"] == "unmeasured" for row in members),
            "mean_absolute_error": {
                arm: {
                    name: float(np.mean([row["absolute_errors"][arm][name] for row in members]))
                    for name in errors
                }
                for arm, errors in members[0]["absolute_errors"].items()
            },
        }
        for group, members in grouped.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/layout/ink-fit/synthetic"))
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    truth = truth_book()
    artifact = render_legacy_book(truth, output / "truth", dpi=DPI)
    truth.input_pdf = artifact.pdf_path
    truth.input_sha256 = file_hash(artifact.pdf_path)
    truth.save(output / "truth.book.json")
    seed = make_input(truth, artifact, output)
    seed.save(output / "input.book.json")
    trial = fit_lines(seed, output)
    truth_text = read_text(artifact.pdf_path)
    for arm, path in trial["pdfs"].items():
        if read_text(path) != truth_text:
            raise ValueError(f"Synthetic arm {arm} changed the physical text stream")
    rows = parameter_errors(truth, seed, trial, output)
    summary = summaries(rows)
    write_json(
        output / "parameter-errors.json",
        {
            "seed": SEED,
            "dpi": DPI,
            "degradation": CONDITIONS,
            "truth_pdf_sha256": truth.input_sha256,
            "input": "Oracle text and padded ink boxes, perturbed initial style and line origins",
            "font_recovery_tested": False,
            "pdf_text_matches_truth": True,
            "summary": summary,
            "rows": rows,
        },
    )
    for condition, stats in summary.items():
        print(condition, stats, flush=True)


if __name__ == "__main__":
    main()
