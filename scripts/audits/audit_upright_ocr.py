"""Local-only independent pixel/quad measurements; never contacts an OCR service."""

import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bookrecon.geometry import transform_points

OUT = Path(__file__).resolve().parents[2] / "results/audits/upright-audit"


def projection_angle(gray, quad):
    bounds = np.array(quad)
    x0, y0 = np.maximum(0, np.floor(bounds.min(0) - [2, 5])).astype(int)
    x1, y1 = np.minimum(gray.shape[::-1], np.ceil(bounds.max(0) + [2, 5])).astype(int)
    local = gray[y0:y1, x0:x1]
    binary = cv2.threshold(local, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    _n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= 3
    keep[0] = False
    yy, xx = np.nonzero(keep[labels])
    stride = max(1, math.ceil(len(xx) / 25000))
    x, y = xx[::stride] - local.shape[1] / 2, yy[::stride] - local.shape[0] / 2
    offset = int(np.hypot(*local.shape)) + 5

    def score(angle):
        r = np.deg2rad(angle)
        p = np.cos(r) * y - np.sin(r) * x + offset
        f = np.floor(p).astype(int)
        h = np.bincount(f, weights=1 - p + f, minlength=offset * 2 + 5)
        h += np.bincount(f + 1, weights=p - f, minlength=offset * 2 + 5)
        h = np.convolve(h, [0.25, 0.5, 0.25], mode="same")
        return h @ h

    angles = np.linspace(-1, 1, 201)
    scores = [score(a) for a in angles]
    index = int(np.argmax(scores))
    return {
        "angle_degrees": float(angles[index]),
        "gain_vs_horizontal": float(scores[index] / score(0) - 1),
        "bounds": [int(x0), int(y0), int(x1), int(y1)],
    }


def run():
    results = {}
    for name, number in [("math", 20), ("social", 12)]:
        path = Path(f"results/validation/probe-hybrid/{name}/pages/page-{number:04}/prepared.json")
        page = json.loads(path.read_text())["page"]
        geometry = page["geometry"]
        sha = hashlib.sha256(Path(geometry["corrected_image"]).read_bytes()).hexdigest()
        matches = [
            p
            for p in Path("results/validation/probe-hybrid/cache/rapidocr").glob("*/response.json")
            if json.loads(p.read_text())["request"]["image_sha256"] == sha
        ]
        raw = json.loads(matches[0].read_text())
        corrected = cv2.imread(geometry["corrected_image"], 0)
        source = cv2.imread(geometry["source_image"], 0)
        rows = []
        for index, line in enumerate(raw["lines"]):
            q = np.array(line["box"])
            if np.linalg.norm(q[1] - q[0]) < corrected.shape[1] * 0.3 or len(line["text"]) < 15:
                continue
            original = transform_points(q, geometry["corrected_to_source"])

            def angle(poly):
                v = (poly[1] - poly[0] + poly[2] - poly[3]) / 2
                return float(np.rad2deg(np.arctan2(v[1], v[0])))

            rows.append(
                {
                    "index": index,
                    "text": line["text"],
                    "quad_corrected": q.tolist(),
                    "quad_original": original.tolist(),
                    "y": float(q[:, 1].mean()),
                    "quad_original_angle": angle(original),
                    "quad_corrected_angle": angle(q),
                    "pixel_original": projection_angle(source, original),
                    "pixel_corrected": projection_angle(corrected, q),
                }
            )
        results[name] = {
            "source": geometry["source_image"],
            "corrected": geometry["corrected_image"],
            "source_sha256": hashlib.sha256(
                Path(geometry["source_image"]).read_bytes()
            ).hexdigest(),
            "corrected_sha256": sha,
            "geometry": geometry,
            "ocr_cache": str(matches[0]),
            "rows": rows,
        }
        font = ImageFont.load_default(size=17)
        chart = Image.new("RGB", (1050, 850), "white")
        draw = ImageDraw.Draw(chart)
        draw.text(
            (30, 15),
            name + ": independent raster angles vs OCR quad angles",
            font=font,
            fill="black",
        )
        colors = [
            ("quad_original_angle", "blue"),
            ("quad_corrected_angle", "green"),
            ("pixel_original", "purple"),
            ("pixel_corrected", "red"),
        ]
        for k, (key, color) in enumerate(colors):
            draw.text(
                (25, 45 + k * 24), key + " (screen + = down to the right)", font=font, fill=color
            )
        for a in np.arange(-0.8, 0.81, 0.2):
            x = 130 + (a + 0.8) / 1.6 * 800
            draw.line((x, 170, x, 800), fill="#dddddd")
            draw.text((x - 25, 805), f"{a:+.1f} deg", fill="black", font=font)
        for row in rows:
            y = 175 + row["y"] / corrected.shape[0] * 610
            for key, color in colors:
                a = row[key]["angle_degrees"] if key.startswith("pixel") else row[key]
                x = 130 + (a + 0.8) / 1.6 * 800
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        chart.save(OUT / f"{name}-angles.png")
        samples = [rows[0], rows[len(rows) // 2], rows[-1]]
        panels = []
        for row in samples:
            for kind, image in [("original", source), ("corrected", corrected)]:
                box = row[f"pixel_{kind}"]["bounds"]
                crop = Image.fromarray(image).convert("RGB").crop(box)
                canvas = Image.new("RGB", (1800, crop.height + 32), "white")
                canvas.paste(crop, (0, 30))
                d = ImageDraw.Draw(canvas)
                d.text(
                    (2, 3),
                    f"row {row['index']:02} {kind}, pixel angle {row[f'pixel_{kind}']['angle_degrees']:+.3f} deg",
                    font=font,
                    fill="red",
                )
                d.line((0, 30 + crop.height / 2, 1799, 30 + crop.height / 2), fill="blue", width=1)
                panels.append(canvas)
        contact = Image.new("RGB", (1800, sum(p.height + 8 for p in panels)), "#eeeeee")
        y = 0
        for panel in panels:
            contact.paste(panel, (0, y))
            y += panel.height + 8
        contact.save(OUT / f"{name}-pixel-strips.png")
    (OUT / "measurements.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    for name, result in results.items():
        print(
            name,
            [
                {
                    "row": r["index"],
                    "y": round(r["y"]),
                    "original": r["pixel_original"]["angle_degrees"],
                    "corrected": r["pixel_corrected"]["angle_degrees"],
                    "quad": r["quad_corrected_angle"],
                }
                for r in result["rows"]
            ],
        )


if __name__ == "__main__":
    run()
