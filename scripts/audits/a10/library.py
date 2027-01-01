"""Freeze physically available project fonts and compare actual rendered strips."""

import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import typst
from fontTools.ttLib import TTFont

from ..a92.scan import read, write
from .faces import measure


def font_index():
    faces = {}
    for f in typst.Fonts(
        font_paths=["fonts"], include_system_fonts=False, include_embedded_fonts=False
    ).fonts():
        file = Path(f.path)
        if f.style not in ("normal", "italic"):
            continue
        with TTFont(file, fontNumber=f.index, lazy=True) as font:
            cmap = set((font.getBestCmap() or {}).keys())
            fs = int(getattr(font.get("OS/2"), "fsType", 0))
            ps = font["name"].getDebugName(6)
        allowed = not fs & (2 | 256 | 512)
        key = f.family, f.weight, f.style == "italic"
        if key in faces:
            raise ValueError("ambiguous font file")
        faces[key] = (
            cmap,
            {
                "file": file.name,
                "family": f.family,
                "weight": f.weight,
                "style": f.style,
                "ps": ps,
                "allowed": allowed,
                "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            },
        )
    return faces


def eligible(index, rows):
    pool = defaultdict(dict)
    for (family, weight, italic), (cmap, meta) in index.items():
        if not meta["allowed"]:
            continue
        ids = []
        cjk = sum(0x4E00 <= n <= 0x9FFF for n in cmap) > 500
        for i, row in enumerate(rows, 1):
            points = {ord(c) for c in row[4] if not c.isspace()}
            if any(0x4E00 <= n <= 0x9FFF for n in points) != cjk or not points <= cmap:
                continue
            ids.append(i)
        if ids:
            pool[family][weight, italic] = ids
    return pool


def scope(d):
    return {
        n: hashlib.sha256((d / n).read_bytes()).hexdigest()
        for n in ("scan.png", "ocr.json", "theme.json")
    }


def run(source, out):
    out.mkdir(parents=True)
    index = font_index()
    write(out / "manifest.json", [meta for _, meta in index.values()])
    for i, _ in enumerate(read(source / "split.json")):
        d = source / str(i)
        original = scope(d)
        report = measure(d, out / str(i), library=eligible(index, read(d / "ocr.json")["rows"]))
        if scope(d) != original:
            raise ValueError("specimen scope changed during measurement")
        write(out / str(i) / "scope.json", original)
        print(i, len(report), sum(len(f["rows"]) for f in report), flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
