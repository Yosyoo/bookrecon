"""Source-fixed independent PDF audit. No candidate objects/fitter/evaluator imported."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pdfplumber
from PIL import Image
from pypdf import PdfReader

from bookrecon.util import executable

HERE = Path(__file__).resolve().parents[2] / "results/audits/figure-fit-audit"


def _circle_paint(curve):
    return any(c[0] == "c" for c in curve.get("path", []))


def _triangle(curve):
    path = curve.get("path", [])
    vertices = [v[1] for v in path if v[0] in ("m", "l")]
    return (
        np.asarray(vertices, dtype=float)
        if len(vertices) == 3 and not _circle_paint(curve)
        else None
    )


def _triangle_heading(vertices):
    angles = []
    for i, p in enumerate(vertices):
        v = vertices[(i + 1) % 3] - p
        w = vertices[(i + 2) % 3] - p
        angles.append(math.acos(np.clip(v @ w / (np.linalg.norm(v) * np.linalg.norm(w)), -1, 1)))
    i = int(np.argmin(angles))
    return vertices[i] - np.mean(np.delete(vertices, i, axis=0), axis=0)


def audit(pdf_path, document_path, scene_dir, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    refpath = HERE / "source-reference.json"
    ref = json.loads(refpath.read_text())
    digest = hashlib.sha256(refpath.read_bytes()).hexdigest()
    assert digest == (HERE / "source-reference.sha256").read_text().split()[0], (
        "Frozen source reference changed"
    )
    pdf_path = Path(pdf_path)
    data = pdf_path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    snap = out / "audited.pdf"
    snap.write_bytes(data)
    doc = json.loads(Path(document_path).read_text())
    ids = [p["id"] for p in doc["pages"]]
    result = {
        "scope": "independent source-fixed marker, topology and actual PDF audit; source visual reading not human-certified and fonts not publisher truth",
        "pdf_sha256": sha,
        "source_reference_sha256": digest,
        "candidate_objects_read": False,
        "fitter_or_evaluator_imported": False,
        "pages": [],
    }
    reader = PdfReader(snap)
    with pdfplumber.open(snap) as pdf:
        for f in ref["figures"]:
            matching = [i for i in ids if i.endswith(f["id"])]
            if not matching:
                continue
            page_id = matching[0]
            page_i = ids.index(page_id)
            pg = pdf.pages[page_i]
            frame_path = Path(scene_dir) / (page_id + ".fitted.json")
            if not frame_path.exists():
                frame_path = Path(scene_dir) / (page_id + ".geometry.json")
            metadata = json.loads(frame_path.read_text())["source"]
            page_offset = np.asarray(metadata["page_bbox_bp"][:2])
            size = np.asarray([float(pg.width), float(pg.height)])
            prefix = out / f["id"]
            subprocess.run(
                [
                    executable("pdftoppm"),
                    "-f",
                    str(page_i + 1),
                    "-l",
                    str(page_i + 1),
                    "-singlefile",
                    "-r",
                    "600",
                    "-png",
                    str(snap),
                    str(prefix),
                ],
                check=True,
                capture_output=True,
                timeout=60,
            )
            poppler = subprocess.check_output(
                [
                    executable("pdftotext"),
                    "-f",
                    str(page_i + 1),
                    "-l",
                    str(page_i + 1),
                    "-layout",
                    str(snap),
                    "-",
                ],
                timeout=60,
            ).decode("utf8")
            gray = cv2.imread(str(prefix.with_suffix(".png")), 0)
            sx, sy = gray.shape[1] / size[0], gray.shape[0] / size[1]
            checks = {}
            details = {}
            checks["no_images_in_actual_page"] = not pg.images
            curved = [c for c in pg.curves if _circle_paint(c)]
            triangles = [_triangle(c) for c in pg.curves if _triangle(c) is not None]
            checks["actual_circle_path_count"] = len(curved) == len(f["markers"])
            checks["actual_axis_arrow_count"] = len(triangles) == 2
            directions = [_triangle_heading(t) for t in triangles]
            right = [d for d in directions if d[0] > 0 and abs(d[1]) < abs(d[0]) * 0.35]
            up = [d for d in directions if d[1] < 0 and abs(d[0]) < abs(d[1]) * 0.35]
            checks["actual_arrow_directions_right_and_up"] = len(right) == 1 and len(up) == 1
            details["actual_triangle_headings"] = [v.tolist() for v in directions]
            origin = np.asarray(f["anchors"]["origin"]["corrected_page_bp"]) - page_offset
            slanted = [
                l
                for l in pg.lines
                if abs(l["x1"] - l["x0"]) > 10 and abs(l["bottom"] - l["top"]) > 10
            ]
            if f["id"] == "figure-1-3":
                endpoints = []
                for l in slanted:
                    pts = np.asarray(l["pts"], float)
                    endpoints.append(pts[np.argmin(np.linalg.norm(pts - origin, axis=1))])
                errors = [float(np.linalg.norm(p - origin)) for p in endpoints]
                checks["V_branches_meet_source_origin"] = len(endpoints) == 2 and max(errors) < 0.9
                details["V_near_endpoints_bp"] = [p.tolist() for p in endpoints]
                details["V_source_origin_bp"] = origin.tolist()
                details["V_endpoint_source_distance_bp"] = errors
            probes = []
            for marker in f["markers"]:
                c = np.asarray(marker["center_corrected_page_bp"]) - page_offset
                window = 2.6
                x0 = max(0, int((c[0] - window) * sx))
                x1 = min(gray.shape[1], int((c[0] + window) * sx) + 1)
                y0 = max(0, int((c[1] - window) * sy))
                y1 = min(gray.shape[0], int((c[1] + window) * sy) + 1)
                yy, xx = np.mgrid[y0:y1, x0:x1]
                radius = np.sqrt(((xx + 0.5) / sx - c[0]) ** 2 + ((yy + 0.5) / sy - c[1]) ** 2)
                core = radius <= 0.6
                ring = (radius >= 1.2) & (radius <= 1.9)
                p = gray[y0:y1, x0:x1]
                readings = []
                for threshold in (128, 145, 170):
                    ink = p < threshold
                    core_ink = float(ink[core].mean())
                    ring_ink = float(ink[ring].mean())
                    readings.append(
                        {
                            "threshold": threshold,
                            "core_ink": core_ink,
                            "ring_ink": ring_ink,
                            "passed": ring_ink >= 0.2
                            and (
                                core_ink <= 0.25 if marker["type"] == "open" else core_ink >= 0.55
                            ),
                        }
                    )
                nearest = (
                    min(
                        curved,
                        key=lambda a: np.linalg.norm(
                            np.array([(a["x0"] + a["x1"]) / 2, (a["top"] + a["bottom"]) / 2]) - c
                        ),
                    )
                    if curved
                    else None
                )
                center_error = (
                    None
                    if nearest is None
                    else float(
                        np.linalg.norm(
                            np.array(
                                [
                                    (nearest["x0"] + nearest["x1"]) / 2,
                                    (nearest["top"] + nearest["bottom"]) / 2,
                                ]
                            )
                            - c
                        )
                    )
                )
                fill = None if nearest is None else nearest["non_stroking_color"]
                expected_fill = (1.0, 1.0, 1.0) if marker["type"] == "open" else (0.0, 0.0, 0.0)
                paint = (
                    nearest is not None
                    and nearest["fill"]
                    and nearest["stroke"]
                    and np.allclose(fill, expected_fill, atol=0.001)
                    and center_error < 0.75
                )
                probes.append(
                    {
                        "id": marker["id"],
                        "source_expected": marker["type"],
                        "fixed_source_center_local_bp": c.tolist(),
                        "source_center_uncertainty_bp": 0.48,
                        "actual_pdf_center_error_bp": center_error,
                        "actual_pdf_fill": fill,
                        "actual_pdf_marker_paint_passed": bool(paint),
                        "fixed_source_pixel_readings": readings,
                        "passed": bool(paint) and all(v["passed"] for v in readings),
                    }
                )
                Image.fromarray(p).resize((p.shape[1] * 4, p.shape[0] * 4)).save(
                    out / f"{f['id']}-{marker['id']}-actual-4x.png"
                )
            checks["fixed_source_marker_probes"] = all(p["passed"] for p in probes)
            if f["id"] == "figure-1-4":
                joins = []
                for marker in (m for m in f["markers"] if m["type"] == "open"):
                    c = np.asarray(marker["center_corrected_page_bp"]) - page_offset
                    candidate = [
                        l
                        for l in pg.lines
                        if abs(l["bottom"] - l["top"]) < 0.75
                        and min(abs(l["top"] - c[1]), abs(l["bottom"] - c[1])) < 0.75
                    ]
                    if not candidate:
                        joins.append({"id": marker["id"], "passed": False})
                        continue
                    l = max(candidate, key=lambda l: l["x1"] - l["x0"])
                    pts = np.asarray(l["pts"], float)
                    near = pts[np.argmin(np.linalg.norm(pts - c, axis=1))]
                    far = pts[np.argmax(np.linalg.norm(pts - c, axis=1))]
                    right = marker["id"] == "upper-marker"
                    passed = np.linalg.norm(near - c) < 0.9 and (
                        (far[0] > c[0] + 10) if right else (far[0] < c[0] - 10)
                    )
                    joins.append(
                        {
                            "id": marker["id"],
                            "near_endpoint_bp": near.tolist(),
                            "far_endpoint_bp": far.tolist(),
                            "source_center_distance_bp": float(np.linalg.norm(near - c)),
                            "passed": bool(passed),
                        }
                    )
                details["signum_branch_joins"] = joins
                checks["signum_branches_join_correct_source_sides"] = all(
                    j["passed"] for j in joins
                )
            actual_texts = {
                "pdfplumber": pg.extract_text() or "",
                "pypdf": reader.pages[page_i].extract_text() or "",
                "poppler": poppler,
            }
            checks["expected_visible_label_strings"] = (
                all(
                    all(
                        s in " ".join(t.split())
                        for s in ["O", "x", "y", "y=|x|"]
                        if f["id"] == "figure-1-3"
                    )
                    for t in actual_texts.values()
                )
                if f["id"] == "figure-1-3"
                else all(
                    all(s in " ".join(t.split()) for s in ["O", "x", "y", "y=sgn x", "1"])
                    and any(s in t for s in ["−1", "-1"])
                    for t in actual_texts.values()
                )
            )
            fonts = []
            for entry in reader.pages[page_i].get("/Resources", {}).get("/Font", {}).values():
                font = entry.get_object()
                desc = [d.get_object() for d in font.get("/DescendantFonts", [])] or [font]
                fds = [d.get("/FontDescriptor", {}).get_object() for d in desc]
                fonts.append(
                    {
                        "base_font": str(font.get("/BaseFont")),
                        "embedded": all(
                            any(k in d for k in ("/FontFile", "/FontFile2", "/FontFile3"))
                            for d in fds
                        ),
                        "ToUnicode": font.get("/ToUnicode") is not None,
                    }
                )
            checks["all_actual_fonts_embedded_with_ToUnicode"] = bool(fonts) and all(
                v["embedded"] and v["ToUnicode"] for v in fonts
            )
            result["pages"].append(
                {
                    "figure_id": f["id"],
                    "pdf_page_1based": page_i + 1,
                    "source_page_offset_bp": page_offset.tolist(),
                    "checks": checks,
                    "details": details,
                    "marker_probes": probes,
                    "actual_text": actual_texts,
                    "fonts": fonts,
                    "actual_render": str(prefix.with_suffix(".png")),
                    "passed": all(checks.values()),
                }
            )
    result["pdf_unchanged"] = hashlib.sha256(pdf_path.read_bytes()).hexdigest() == sha
    result["passed"] = (
        bool(result["pages"])
        and result["pdf_unchanged"]
        and all(p["passed"] for p in result["pages"])
    )
    (out / "final-pdf-audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {
                "pdf_sha256": sha,
                "passed": result["passed"],
                "pages": [
                    {k: p[k] for k in ("figure_id", "checks", "passed")} for p in result["pages"]
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pdf", type=Path, required=True)
    p.add_argument("--document", type=Path, required=True)
    p.add_argument("--scene-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, default=HERE / "final-export")
    a = p.parse_args()
    audit(a.pdf, a.document, a.scene_dir, a.output)
