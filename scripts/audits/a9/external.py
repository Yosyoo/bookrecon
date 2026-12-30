"""First-page comparison. Never execute generated source outside the filesystem sandbox."""

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import pdfplumber
import pypdfium2 as pdfium
from PIL import Image

from ..a7 import normalized
from ..a8_invert import raster


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1] / max(1, len(a))


def compile_tex(folder):
    if (
        not (folder / "info.json").exists()
        or not json.loads((folder / "info.json").read_text())["complete"]
    ):
        return False
    raw = (folder / "raw.txt").read_text().strip()
    src = raw.removeprefix("```latex").removeprefix("```tex").removesuffix("```").strip()
    # TexOCR targets LaTeX body fragments. Supply a uniform minimal preamble.
    if r"\documentclass" not in src:
        src = (
            r"""\documentclass{article}
\usepackage{amsmath,amssymb,graphicx,booktabs,multicol}
\pagestyle{empty}
\begin{document}
"""
            + src
            + "\n"
            + r"\end{document}"
        )
    (folder / "trial.tex").write_text(src)
    try:
        with (folder / "compile.log").open("wb") as log:
            p = subprocess.run(
                [
                    "pdflatex",
                    "-no-shell-escape",
                    "-halt-on-error",
                    "-interaction=nonstopmode",
                    "trial.tex",
                ],
                check=False,
                timeout=18,
                cwd=folder,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    "PATH": os.environ["PATH"],
                    "openin_any": "p",
                    "openout_any": "p",
                    "HOME": str(folder.resolve()),
                },
            )
        return p.returncode == 0 and (folder / "trial.pdf").exists()
    except subprocess.TimeoutExpired:
        return False


def first_text(path):
    with pdfplumber.open(path) as doc:
        return normalized("".join(c["text"] for c in doc.pages[0].chars))


def measure(d):
    reference = first_text(d / "reference.pdf")
    result = {}
    for psm in (3, 6):
        ocr = subprocess.run(
            ["tesseract", str(d / "scan.png"), "stdout", "-l", "eng", "--psm", str(psm)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        (d / f"ocr-{psm}.txt").write_text(ocr)
        result[f"tesseract-{psm}"] = distance(reference, normalized(ocr))
    for name in ("direct", "single", "texocr"):
        folder = d / name
        if name == "texocr" and not compile_tex(folder):
            result[name] = {"compiled": False}
            continue
        path = folder / "trial.pdf" if name == "texocr" else folder / "base/trial.pdf"
        if not path.exists():
            result[name] = {"compiled": False}
            continue
        a = cv2.imread(str(d / "scan.png"), 0)
        b = raster(path.read_bytes())
        scaled = cv2.resize(b, a.shape[::-1], interpolation=cv2.INTER_AREA)
        pair = cv2.hconcat([a, scaled])
        Image.fromarray(pair).save(folder / "normalized.png")
        with pdfium.PdfDocument(path) as pdf:
            result[name] = {
                "compiled": True,
                "pages": len(pdf),
                "size": pdf[0].get_size(),
                "cer": distance(reference, first_text(path)),
                "ink_dice": 2
                * float(cv2.min(255 - a, 255 - scaled).sum())
                / float((255 - a).sum() + (255 - scaled).sum()),
            }
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with (root / "external.jsonl").open("x") as out:
        for scan in sorted(root.glob("*/scan.png")):
            print(
                json.dumps({"case": scan.parent.name, **measure(scan.parent)}), file=out, flush=True
            )
