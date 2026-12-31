"""Optional script and weight observations. No semantic decisions."""

import sys
from functools import cache
from pathlib import Path

import cv2
import typst

from bookrecon.glyphs.font_catalog import typst_family_name
from bookrecon.glyphs.font_detector_onnx import classify_page_lines_onnx

from ..a92.scan import read, write

_FAMILIES = {
    "songti": ("Source Han Serif CN", "Songti SC", "Noto Serif CJK SC", "SimSun"),
    "heiti": ("PingFang SC", "Source Han Sans CN", "Noto Sans CJK SC", "Microsoft YaHei"),
    "kaiti": ("LXGW WenKai", "Kaiti SC", "KaiTi"),
    "fangsong": ("STFangsong", "FZFangSong-Z02", "FangSong", "FandolFang"),
}


@cache
def available_faces():
    faces = {}
    for font in typst.Fonts(font_paths=["fonts"]).fonts():
        if font.style == "normal":
            faces.setdefault(font.family.casefold(), set()).add(font.weight)
    return faces


def resolve(script, weight, faces=None):
    """Prefer a locally registered face matching the requested weight."""
    requested = {"light": 300, "regular": 400, "bold": 700}.get(weight, 400)
    if faces is None:
        faces = available_faces()
    choices = []
    for rank, source in enumerate(_FAMILIES.get(script, ())):
        family = typst_family_name(source)
        for w in faces.get(family.casefold(), ()):
            choices.append((abs(w - requested), rank, w, family))
    if not choices:
        return None
    _, _, w, family = min(choices)
    return family, w


def observe(d):
    data = read(d / "ocr.json")
    w, h = data["size"]
    predictions = classify_page_lines_onnx(
        {
            "width_bp": w,
            "height_bp": h,
            "lines": [{"source_bbox_bp": row[:4], "text": row[4]} for row in data["rows"]],
        },
        cv2.imread(str(d / "scan.png"), 0),
    )
    return {str(i + 1): p.model_dump() for i, p in predictions.items()}


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for i in range(len(read(root / "split.json"))):
        d = root / str(i)
        write(d / "type-evidence.json", observe(d))
