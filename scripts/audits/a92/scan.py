"""Freeze the split first. Only rasterized PDF pixels enter recognition."""

import json
import sys
from pathlib import Path

import pypdfium2 as pdfium

from bookrecon.glyphs.atlas import _get_rapidocr_engine


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read(path):
    return json.loads(path.read_text())


def scan(root, books, split):
    if split == "pool":
        root.mkdir(mode=0o700, parents=True)
        plan = {}
        for i, path in enumerate(books):
            with pdfium.PdfDocument(path) as doc:
                start = max(1, len(doc) // 4)
                if start + 7 > len(doc):
                    raise ValueError("Too few pages")
                plan[str(i)] = {
                    "path": str(path),
                    "pool": list(range(start, start + 4)),
                    "target": [start + 6, start + 7],
                }
        write(root / "split.json", plan)
    elif split != "target":
        raise ValueError(split)
    engine = _get_rapidocr_engine()
    for key, entry in read(root / "split.json").items():
        d = root / key
        if split == "target":
            read(d / "frozen.json")
        with pdfium.PdfDocument(entry["path"]) as doc:
            for n in entry[split]:
                folder = d / str(n)
                folder.mkdir(parents=True)
                page = doc[n - 1]
                pic = page.render(scale=2.5).to_pil().convert("RGB")
                pic.save(folder / "scan.png")
                out = engine(pic)
                rows = []
                for box, t, c in zip(out.boxes, out.txts, out.scores, strict=True):
                    rows.append(
                        [
                            *[round(float(x) / 2.5, 1) for x in (*box.min(0), *box.max(0))],
                            t,
                            float(c),
                        ]
                    )
                write(folder / "ocr.json", {"size": page.get_size(), "rows": rows})
                print(key, n, len(rows), flush=True)


if __name__ == "__main__":
    scan(Path(sys.argv[1]), map(Path, sys.argv[3:]), sys.argv[2])
