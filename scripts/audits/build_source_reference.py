"""Freeze source-only observations; does not import a figure candidate/fitter."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description="Recompute the source observations for the two figures.")
parser.add_argument("--output", type=Path, default=ROOT / "results/runs/figure-source-reference")
OUT = parser.parse_args().output
OUT.mkdir(parents=True, exist_ok=True)
book = json.loads((ROOT / "results/geometry/upright-rebuild/math/book.json").read_text())
page = book["pages"][0]
g = page["geometry"]
source = Path(g["source_image"])
corrected = Path(g["corrected_image"])
H = np.asarray(g["source_to_corrected"], dtype=float)
scale = np.asarray(
    [page["width"] / g["corrected_size"][0], page["height"] / g["corrected_size"][1]]
)
source_im = Image.open(source).convert("RGB")
source_gray = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
corrected_im = Image.open(corrected).convert("RGB")


def mapped(points):
    p = np.c_[np.asarray(points, dtype=float), np.ones(len(points))] @ H.T
    return (p[:, :2] / p[:, 2:3] * scale).tolist()


def box_record(box):
    x0, y0, x1, y1 = box
    q = np.asarray(mapped([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
    aabb = np.r_[q.min(axis=0), q.max(axis=0)].tolist()
    return {
        "source_global_bbox_px": box,
        "corrected_page_quad_bp": q.tolist(),
        "corrected_page_bbox_bp": aabb,
        "corrected_ink_size_bp": [aabb[2] - aabb[0], aabb[3] - aabb[1]],
    }


# Windows and observations were read from the ORIGINAL source images. These
# values do not come from a fitted FigureScene or manually-authored native demo.
figures = [
    {
        "id": "figure-1-3",
        "crop": [335, 1070, 910, 1530],
        "labels": [
            ("y", "y", [600, 1148, 618, 1169], "italic math variable"),
            ("x", "x", [842, 1410, 858, 1425], "italic math variable"),
            (
                "origin-label",
                "O",
                [594, 1403, 617, 1427],
                "italic oval; O versus digit 0 is not uniquely identifiable from raster",
            ),
            (
                "function-label",
                "y=|x|",
                [672, 1244, 740, 1273],
                "y and x italic; full-height absolute-value bars; branch pixels excluded manually",
            ),
            (
                "caption",
                "图 1–3",
                [579, 1472, 680, 1501],
                "source caption visual transcription; dash Unicode and spaces are not ground truth",
            ),
        ],
        "anchors": {
            "origin": [622, 1395],
            "axis-x-left": [380, 1396],
            "axis-x-tip": [875, 1395],
            "axis-y-bottom": [622, 1435],
            "axis-y-tip": [621, 1136],
            "left-branch-end": [425, 1199],
            "right-branch-end": [821, 1200],
        },
        "markers": [],
        "structure": [
            {
                "assertion": "marker_count",
                "expected": 0,
                "basis": "No distinct point marker surrounds the line junction at origin; compare original enlargement, not only its black centre pixel.",
            },
            {
                "assertion": "arrows",
                "expected": [{"axis": "x", "heading": "right"}, {"axis": "y", "heading": "up"}],
            },
            {"assertion": "branch_endpoint_arrows", "expected": 0},
            {
                "assertion": "branches_meet",
                "expected": "both slanted branches meet each other and both coordinate axes at origin",
            },
            {
                "assertion": "branches_quadrants",
                "expected": ["upper-left from origin", "upper-right from origin"],
            },
        ],
        "semantic_label": "absolute value function; confirmed shape is a V, no implied arrows on V endpoints",
    },
    {
        "id": "figure-1-4",
        "crop": [965, 970, 1600, 1530],
        "labels": [
            ("y", "y", [1237, 1026, 1256, 1048], "italic math variable"),
            ("x", "x", [1512, 1248, 1528, 1263], "italic math variable"),
            (
                "origin-label",
                "O",
                [1231, 1243, 1254, 1266],
                "italic oval; O versus digit 0 is not uniquely identifiable from raster",
            ),
            ("upper-value", "1", [1240, 1144, 1248, 1167], "upright digit"),
            (
                "lower-value",
                "−1",
                [1276, 1307, 1304, 1330],
                "visible horizontal minus and upright digit; exact minus Unicode is not source evidence",
            ),
            (
                "function-label",
                "y=sgn x",
                [1075, 1135, 1184, 1158],
                "y and x italic; sgn upright; source shows a word-space before x",
            ),
            (
                "caption",
                "图 1–4",
                [1232, 1470, 1333, 1500],
                "source caption visual transcription; dash Unicode and spaces are not ground truth",
            ),
        ],
        "anchors": {
            "origin": [1260, 1237],
            "upper-marker": [1260.19, 1155.47],
            "lower-marker": [1260.76, 1316.03],
            "axis-x-left": [1010, 1238],
            "axis-x-tip": [1544, 1236],
            "axis-y-bottom": [1261, 1435],
            "axis-y-tip": [1261, 1016],
            "upper-branch-right": [1513, 1155],
            "lower-branch-left": [1010, 1318],
        },
        "markers": [
            {
                "id": "upper-marker",
                "type": "open",
                "center_source_px": [1260.19, 1155.47],
                "source_inspection_bbox_px": [1246, 1141, 1276, 1171],
            },
            {
                "id": "origin",
                "type": "filled",
                "center_source_px": [1260, 1237],
                "source_inspection_bbox_px": [1246, 1223, 1276, 1253],
            },
            {
                "id": "lower-marker",
                "type": "open",
                "center_source_px": [1260.76, 1316.03],
                "source_inspection_bbox_px": [1246, 1302, 1276, 1332],
            },
        ],
        "structure": [
            {"assertion": "marker_count", "expected": 3},
            {
                "assertion": "marker_types",
                "expected": {"upper-marker": "open", "origin": "filled", "lower-marker": "open"},
            },
            {
                "assertion": "open_marker_occlusion",
                "expected": "The y-axis ink does not remain visible inside either hollow marker.",
            },
            {
                "assertion": "arrows",
                "expected": [{"axis": "x", "heading": "right"}, {"axis": "y", "heading": "up"}],
            },
            {"assertion": "branch_endpoint_arrows", "expected": 0},
            {"assertion": "upper_branch", "expected": "from upper open marker only to right"},
            {"assertion": "lower_branch", "expected": "from lower open marker only to left"},
            {
                "assertion": "marker_alignment",
                "expected": "all three marker centres lie on vertical axis; upper/open is above filled origin, lower/open below",
            },
        ],
        "semantic_label": "signum function; label does not authorize changing source endpoint/marker appearance",
    },
]

for f in figures:
    crop = f.pop("crop")
    f["source_crop"] = box_record(crop)
    crop_im = source_im.crop(crop)
    annot = crop_im.resize((crop_im.width * 2, crop_im.height * 2))
    draw = ImageDraw.Draw(annot)
    labels = []
    for ident, visible, bbox, note in f.pop("labels"):
        r = {
            "id": ident,
            "visual_transcription": visible,
            "transcription_status": "assistant source visual observation; not human-certified publisher Unicode",
            "note": note,
            **box_record(bbox),
            "observed_ink_bbox_uncertainty_px": 1.5,
            "publisher_font_identity": None,
            "publisher_font_size_bp": None,
            "font_size_note": "Ink height is observable. Point size requires a font-specific outline fit and is not a source fact.",
        }
        labels.append(r)
        x0, y0, x1, y1 = bbox
        rect = [(x0 - crop[0]) * 2, (y0 - crop[1]) * 2, (x1 - crop[0]) * 2, (y1 - crop[1]) * 2]
        draw.rectangle(rect, outline="#c4312c", width=2)
        draw.text((rect[0], rect[1] - 12), ident, fill="#b32020")
        source_im.crop(bbox).resize(((x1 - x0) * 4, (y1 - y0) * 4)).save(
            OUT / f"{f['id']}-{ident}-source-4x.png"
        )
    f["labels"] = labels
    f["anchors"] = {
        k: {
            "source_global_pixel": v,
            "corrected_page_bp": mapped([v])[0],
            "uncertainty_source_px": 2.0,
            "status": "source-only manual approximate coordinate; not an optimized target",
        }
        for k, v in f["anchors"].items()
    }
    for m in f["markers"]:
        m["center_corrected_page_bp"] = mapped([m["center_source_px"]])[0]
        cx, cy = m["center_source_px"]
        x0, y0, x1, y1 = m["source_inspection_bbox_px"]
        p = source_gray[y0:y1, x0:x1]
        py, px = np.mgrid[y0:y1, x0:x1]
        radius = np.sqrt((px - cx) ** 2 + (py - cy) ** 2)
        stats = []
        for threshold in (128, 145, 170):
            ink = p < threshold
            center = ink[radius <= 2.5]
            ring = ink[(radius >= 5) & (radius <= 7.5)]
            contours, hierarchy = cv2.findContours(
                ink.astype("uint8") * 255, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
            )
            holes = []
            if hierarchy is not None:
                holes = [
                    float(cv2.contourArea(c))
                    for i, c in enumerate(contours)
                    if hierarchy[0, i, 3] >= 0 and cv2.contourArea(c) >= 5
                ]
            stats.append(
                {
                    "threshold": threshold,
                    "inner_disk_ink_fraction_r2_5px": float(center.mean()),
                    "ring_ink_fraction_r5_to7_5px": float(ring.mean()),
                    "white_hole_areas_px2": holes,
                }
            )
        m["source_threshold_sensitivity"] = stats
        local = (int(cx - crop[0]), int(cy - crop[1]))
        draw.ellipse(
            [(local[0] - 10) * 2, (local[1] - 10) * 2, (local[0] + 10) * 2, (local[1] + 10) * 2],
            outline="#1969b0",
            width=2,
        )
    annot.save(OUT / f"{f['id']}-source-annotated.png")
    q = np.asarray(f["source_crop"]["corrected_page_quad_bp"]) / scale
    cb = np.r_[np.floor(q.min(axis=0)), np.ceil(q.max(axis=0))].astype(int).tolist()
    corrected_im.crop(cb).save(OUT / f"{f['id']}-corrected.png")
    f["corrected_preview_bbox_px"] = cb
    f["reference_origin"] = (
        "Frozen by source-only reading before viewing fitted candidate; neither candidate structure nor candidate geometry imported."
    )
    f["topology_limit"] = (
        "The source is a raster. Mathematical meaning is a visual interpretation; arbitrary black crossings cannot reveal hidden original vector connectivity."
    )

result = {
    "schema": "independent-figure-source-reference/0.1",
    "scope": "two real-source development ROIs, math physical PDF page 20 printed page 5; not held-out recovery test",
    "source_image": str(source),
    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "source_size_px": list(source_im.size),
    "corrected_image": str(corrected),
    "corrected_sha256": hashlib.sha256(corrected.read_bytes()).hexdigest(),
    "page_id": page["id"],
    "source_pdf_index_1based": 20,
    "printed_page_label": "5",
    "page_size_bp": [page["width"], page["height"]],
    "source_to_corrected": H.tolist(),
    "corrected_px_to_bp": scale.tolist(),
    "coordinate_note": "Source global pixel centres use top-left origin; bbox bounds are half-open. Homography then per-axis page-size scale yields current top-left canonical PDF bp; not publisher native geometry.",
    "reference_status": "assistant visual source audit plus simple threshold measurements; not independently human-certified ground truth",
    "candidate_dependencies": [],
    "figures": figures,
    "acceptance_proposal": {
        "hard_gates": [
            "Actual PDF geometry and marker paint agree with frozen source structure",
            "Actual PDF has no source-raster substitution for reconstructed graph",
            "Actual PDF text/font maps yield the chosen label strings with unknown Unicode explicitly reviewed",
            "Fresh Poppler local probes reject open/filled reversal, reverse arrows, missing marker masks and displaced branch joins",
        ],
        "secondary": [
            "Foreground distance in the fixed source frame",
            "Source support residual and uncertainty",
            "Label glyph ink bbox and spacing fit",
        ],
        "adversarial_cases": [
            "Swap open and filled marker paint but retain correct candidate metadata",
            "Leave y-axis visible through an allegedly open circle",
            "Reverse either axis arrow without changing candidate semantics",
            "Move either branch away from its marker",
            "Swap left/right branch directions in signum plot",
            "Add a filled origin disk to figure 1-3",
            "Replace figure with raster and hidden correct labels",
        ],
    },
}
path = OUT / "source-reference.json"
path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
(OUT / "source-reference.sha256").write_text(
    hashlib.sha256(path.read_bytes()).hexdigest() + "  source-reference.json\n"
)
print(path)
for f in figures:
    print(f["id"])
    for label in f["labels"]:
        print(
            label["id"],
            label["visual_transcription"],
            [round(x, 3) for x in label["corrected_page_bbox_bp"]],
            [round(x, 3) for x in label["corrected_ink_size_bp"]],
        )
    for m in f["markers"]:
        print(m["id"], m["type"], m["source_threshold_sensitivity"])
