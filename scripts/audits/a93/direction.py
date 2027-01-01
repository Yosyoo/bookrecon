"""A local arrowhead reversal veto, diagnostic only. Abstain for ambiguous endpoints."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium

from bookrecon.nontext.svg_candidate import parse_svg

from ..a92.scan import write


def arrows(gray):
    """Find isolated straight shafts with two symmetric wings near one endpoint."""
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    result = []
    for index in range(1, count):
        x, y, w, h, n = map(int, stats[index])
        if n < 32 or max(w, h) < max(24, 0.08 * min(gray.shape)):
            continue
        yy, xx = np.where(labels[y : y + h, x : x + w] == index)
        points = np.column_stack([xx + x, yy + y]).astype(float)
        center = points.mean(0)
        _, _, axes = np.linalg.svd(points - center, full_matrices=False)
        along, across = ((points - center) @ axes.T).T
        length = float(np.ptp(along))
        if length < 24 or np.ptp(across) > length / 2:
            continue
        t = (along - along.min()) / length
        mid = (t > 0.25) & (t < 0.75)
        if mid.sum() < 10:
            continue
        thickness = max(1, float(np.percentile(np.abs(across[mid]), 98)))
        if thickness > 0.05 * length or len(np.unique(np.round(along[mid]))) < length * 0.35:
            continue

        def wings(end, across=across, thickness=thickness):
            cross = across[end]
            return min(float(cross.max()), float(-cross.min())) / thickness

        low, high = wings(t < 0.2), wings(t > 0.8)
        if max(low, high) < 2.5 or min(low, high) > 1.8:
            continue
        # A wide terminal cap or T-junction has no taper to the tip.
        to_tip = t if low > high else 1 - t
        if wings(to_tip < 0.018) > 0.75 * max(low, high):
            continue
        unit = axes[0] * (1 if high > low else -1)
        midpoint = center + axes[0] * (along.max() + along.min()) / 2
        result.append((midpoint, unit, length))
    return result


def audit_direction(scan, render):
    if scan.shape != render.shape:
        raise ValueError("inconsistent figure sizes")
    a, b = arrows(scan), arrows(render)

    def compatible(u, v):
        return (
            np.linalg.norm(u[0] - v[0]) < 0.08 * u[2]
            and abs(u[2] - v[2]) < 0.15 * u[2]
            and abs(u[1] @ v[1]) > 0.95
        )

    votes = []
    for source in a:
        matches = [item for item in b if compatible(source, item)]
        if len(matches) == 1 and sum(compatible(other, matches[0]) for other in a) == 1:
            votes.append(bool(source[1] @ matches[0][1] < 0))
    return {
        "source": len(a),
        "render": len(b),
        "matched": len(votes),
        "reversed": sum(votes),
        "consistent": False
        if any(votes)
        else True
        if votes and len(a) == len(b) == len(votes)
        else None,
    }


def controls(root):
    from .figures import vector
    from .prepare import prepare

    prepare(root, [])
    for j in range(2):
        folder = root / f"s{j}"
        scan = cv2.imread(str(folder / "scan.png"), 0)
        for k in range(2):
            dest = folder / f"variant{k}"
            dest.mkdir()
            tip = 330 if not k else 150
            back = 316 if not k else 164
            code = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 240" width="480" height="240">
            <g fill="none" stroke="black" stroke-width="4">
            <circle cx="90" cy="120" r="51"/><circle cx="390" cy="120" r="51"/>
            <path d="M150 120H330 M{back} 106 L{tip} 120 L{back} 134"/></g>
            <text x="78" y="134" font-size="38">A</text><text x="378" y="134" font-size="38">B</text></svg>"""
            vector(parse_svg(code, []), dest, 480, 240)
            with pdfium.PdfDocument(dest / "art.pdf") as pdf:
                rendered = np.asarray(
                    pdf[0].render(scale=2.5).to_pil().convert("L").resize((480, 240))
                )
            cv2.imwrite(str(dest / "compare-p1.png"), np.hstack([scan, rendered]))
            verdict = audit_direction(scan, rendered)
            write(dest / "direction.json", verdict)
            print(j, k, verdict)


if __name__ == "__main__":
    controls(Path(sys.argv[1]))
