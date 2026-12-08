"""Offline inspection of final g output and actual upright-fix trial renders."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pdfplumber
from pypdf import PdfReader

from bookrecon.geometry import estimate_skew
from bookrecon.models import BookSpec, RenderArtifact
from bookrecon.renderer import render
from bookrecon.rules import add_observed_rules

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/audits/upright-audit"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inspect(book, artifact, label):
    reader = PdfReader(artifact.pdf_path)
    pages = []
    with pdfplumber.open(artifact.pdf_path) as document:
        for index, source_page in enumerate(book.pages):
            page = document.pages[index]
            chars = page.chars
            matrices = Counter(tuple(c["matrix"][:4]) for c in chars)
            rows = []
            metrics = artifact.metrics
            active = [line for line in source_page.lines if line.id in metrics]
            assigned = {line.id: [] for line in active}
            for char in chars:
                baseline = page.height - char["matrix"][5]
                x = char["matrix"][4]
                possible = [
                    line
                    for line in active
                    if metrics[line.id]["left_bp"] - 2 <= x <= metrics[line.id]["right_bp"] + 2
                ]

                def score(line, metrics=metrics, baseline=baseline):
                    m = metrics[line.id]
                    penalty = 0 if m["top_bp"] - 2 <= baseline <= m["bottom_bp"] + 2 else 100
                    return penalty + abs(baseline - m["baseline_bp"]) / max(
                        5, m["height"] + m["depth"]
                    )

                if possible:
                    assigned[min(possible, key=score).id].append(char)
            for line in active:
                m = metrics[line.id]
                members = assigned[line.id]
                text = "".join(c["text"] for c in members)
                baselines = [page.height - c["matrix"][5] for c in members]
                runs, cursor = [], 0
                for run_index, run in enumerate(line.runs):
                    item = {
                        "index": run_index,
                        "kind": run.kind,
                        "text": run.text,
                        "declared_raise_bp": run.raise_bp,
                        "expected_anchor_baseline_bp": m["baseline_bp"] - run.raise_bp,
                    }
                    if run.kind == "text":
                        position = text.find(run.text, cursor)
                        item["exact_visible_text_located"] = position >= 0
                        if position >= 0:
                            selected = baselines[position : position + len(run.text)]
                            cursor = position + len(run.text)
                            item.update(
                                {
                                    "actual_baselines_bp": sorted({round(y, 6) for y in selected}),
                                    "within_run_baseline_spread_bp": max(selected) - min(selected),
                                    "max_anchor_error_bp": max(
                                        abs(y - item["expected_anchor_baseline_bp"])
                                        for y in selected
                                    ),
                                }
                            )
                    else:
                        item["interpretation"] = (
                            "Math has structural row, script and extensible-symbol positions; multiple glyph baselines are expected. TeX box anchor audited separately."
                        )
                    runs.append(item)
                formula = all(run.kind == "math" and run.display for run in line.runs)
                target_center = (line.bbox[1] + line.bbox[3]) / 2 + line.dy
                actual_center = (m["top_bp"] + m["bottom_bp"]) / 2
                rows.append(
                    {
                        "line_id": line.id,
                        "role": line.role,
                        "vertical_anchor": line.vertical_anchor,
                        "observed_baseline_bp": line.baseline,
                        "actual_box_baseline_bp": m["baseline_bp"],
                        "actual_char_baseline_levels_bp": sorted({round(y, 6) for y in baselines}),
                        "char_count": len(members),
                        "runs": runs,
                        "pure_display_formula": formula,
                        "target_bbox_center_bp": target_center,
                        "actual_tex_box_center_bp": actual_center,
                        "tex_box_center_error_bp": actual_center - target_center,
                        "center_anchor_baseline_candidate_bp": target_center
                        + (m["height"] - m["depth"]) / 2,
                        "fonts": sorted({c["fontname"] for c in members}),
                        "styles": [
                            book.styles[run.style_id or line.style_id].model_dump()
                            for run in line.runs
                        ],
                    }
                )
            long_rules = []
            for rule in page.lines:
                pts = rule["pts"]
                dx, dy = pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]
                if abs(dx) >= page.width * 0.15:
                    long_rules.append(
                        {
                            "points_top_left_bp": pts,
                            "width_bp": rule["linewidth"],
                            "dy_bp": dy,
                            "angle_degrees": math.degrees(math.atan2(dy, dx)),
                        }
                    )
            placements = []

            def operation(op, args, cm, tm, placements=placements):
                if op == b"Do":
                    placements.append(
                        {
                            "name": str(args[0]),
                            "ctm": [float(v) for v in cm],
                            "rotation_degrees": math.degrees(math.atan2(cm[1], cm[0])),
                            "off_diagonal_b": float(cm[1]),
                            "off_diagonal_c": float(cm[2]),
                        }
                    )

            reader.pages[index].extract_text(visitor_operand_before=operation)
            crops = []
            crop_dir = OUT / "embedded-crops" / label
            crop_dir.mkdir(parents=True, exist_ok=True)
            for image_index, embedded in enumerate(reader.pages[index].images):
                path = crop_dir / f"page-{index + 1}-image-{image_index + 1}.png"
                embedded.image.save(path)
                gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                crops.append(
                    {
                        "resource": embedded.name,
                        "path": str(path),
                        "pixel_size": embedded.image.size,
                        "additional_projection_deskew_estimate_degrees": estimate_skew(gray),
                        "measurement_limit": "Projection estimate is conservative, not proof of zero curvature; graph structure can be horizontal while raster text retains local scan distortion.",
                    }
                )
            # Low-x body starts reveal scan-derived margin drift despite truly
            # horizontal per-line text matrices. Paragraph indents are excluded.
            body = [
                line
                for line in active
                if line.role in ["body", "text"]
                and line.bbox[0] < source_page.width * 0.15
                and source_page.height * 0.1 < line.baseline < source_page.height * 0.85
            ]
            margin = None
            if len(body) >= 3:
                ys = np.array([metrics[line.id]["baseline_bp"] for line in body])
                xs = np.array([metrics[line.id]["left_bp"] for line in body])
                slope, _intercept = np.polyfit(ys, xs, 1)
                margin = {
                    "line_ids": [line.id for line in body],
                    "left_positions_bp": xs.tolist(),
                    "baseline_positions_bp": ys.tolist(),
                    "dx_per_dy": slope,
                    "lean_angle_from_vertical_degrees": math.degrees(math.atan(slope)),
                    "left_span_bp": float(np.ptp(xs)),
                    "interpretation": "Source bbox starts are retained. Per-line glyphs are upright, but a publisher template should fit common margin anchors instead of preserving this scan-column drift.",
                }
            pages.append(
                {
                    "page_id": source_page.id,
                    "char_count": len(chars),
                    "text_matrix_linear_parts": [
                        {"abcd": matrix, "count": count} for matrix, count in matrices.items()
                    ],
                    "all_chars_upright_without_affine_shear": all(
                        abs(m[1]) < 1e-10 and abs(m[2]) < 1e-10 and m[0] > 0 and m[3] > 0
                        for m in matrices
                    ),
                    "line_and_run_audit": rows,
                    "long_vector_rules": long_rules,
                    "image_placements": placements,
                    "embedded_source_crops": crops,
                    "body_margin_drift": margin,
                    "notes": [
                        "Glyph outline italics in mathematical variables are font design, not PDF matrix shear.",
                        "Baseline matching uses actual PDF characters and measured TeX boxes; structural math script baselines are not flattened.",
                    ],
                }
            )
    return {
        "pdf_path": artifact.pdf_path,
        "pdf_sha256": sha(artifact.pdf_path),
        "pages": pages,
        "artifact_warnings": artifact.warnings,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = {
        "method": "No paid calls. Inspect actual final PDF text matrices, glyph baselines, vector paths and embedded raster pixels, then real-render isolated rule/formula fixes.",
        "books": {},
    }
    for key in ["math", "social"]:
        source_spec = ROOT / f"results/validation/probe-hybrid/{key}/book.json"
        source_artifact = ROOT / f"results/validation/probe-hybrid/{key}/artifact.json"
        book = BookSpec.load(source_spec)
        artifact = RenderArtifact.model_validate_json(source_artifact.read_text())
        snapshots = OUT / "before" / key
        snapshots.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(artifact.pdf_path, snapshots / "reconstructed.pdf")
        book.save(snapshots / "book.json")
        snapshot_artifact = artifact.model_copy(
            update={"pdf_path": str(snapshots / "reconstructed.pdf")}
        )
        before = inspect(book, snapshot_artifact, f"before-{key}")
        trial = book.model_copy(deep=True)
        for index, page in enumerate(trial.pages):
            page.elements = [
                element for element in page.elements if ":observed-rule:" not in element.id
            ]
            page = add_observed_rules(page)
            for line in page.lines:
                if all(run.kind == "math" and run.display for run in line.runs):
                    line.vertical_anchor = "bbox_center"
            trial.pages[index] = page
        trial.save(OUT / "upright-proof" / key / "book.json")
        trial_artifact = render(trial, OUT / "upright-proof" / key, dpi=150)
        after = inspect(trial, trial_artifact, f"after-{key}")
        result["books"][key] = {
            "original_book_spec": str(source_spec),
            "original_artifact": str(source_artifact),
            "before": before,
            "isolated_upright_trial": after,
            "adoption_note": "This proof changes only rule projection and pure-display box anchoring. It does not claim font/style/layout matching or replace the pipeline result.",
        }
    result["findings"] = [
        {
            "cause": "Observed scan-rule slope copied to ideal vector endpoints",
            "component": "rules",
            "fix": "v2 stores observed angle as evidence; both drawn endpoints use median observed center. Union bbox rechecked against all occupied content.",
        },
        {
            "cause": "Display cases use OCR text baseline heuristic at bbox bottom85%, while native arrays extend below baseline",
            "component": "layout/renderer anchor contract",
            "fix": "Explicit bbox_center anchor uses actual TeX h/d in the same compile; observed baseline is retained and authored default baseline behavior is unchanged.",
        },
        {
            "cause": "Original line starts still inherit scan-column drift",
            "component": "page/shared-template inference",
            "fix": "Fit common page margin and indentation anchors with bounded local residuals; renderer already renders each line without rotation.",
        },
        {
            "cause": "Social quote/raised-note typography not expressed in adopted BookSpec",
            "component": "style/content structure inference",
            "fix": "Assign verified Kai style to the quote block and smaller raised runs to circled body note marks; do not add affine shear to fake calligraphic glyphs.",
        },
        {
            "cause": "Raster fallback retains local source distortions",
            "component": "geometry/crop preparation",
            "fix": "Provide corrected crops through explicit geometry mapping; changing a PDF image placement matrix alone cannot undo internal scan curvature.",
        },
    ]
    result["independent_source_pixel_and_visual_audit"] = str(OUT / "visual-findings.json")
    result["audit_limit"] = (
        "TeX center anchoring fixes placement; it does not itself verify optical glyph matching, shared style inference, page-column recovery, raster dewarping, or content correctness."
    )
    (OUT / "g-audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(str(OUT / "g-audit.json"))


if __name__ == "__main__":
    main()
