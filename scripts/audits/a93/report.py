"""Audit all rendered trial pages independently of plan acceptance or PDF count."""

import sys
from collections import Counter
from pathlib import Path

import pdfplumber

from bookrecon.bench.strict_eval import _count_char_overlap_collisions

from ..a92.anchors import score
from ..a92.render import norm
from ..a92.scan import read, write
from .render import references


def inspect(folder):
    source = read(folder.parent / "ocr.json")
    expected = Counter(norm("".join(row[4] for row in source["rows"])))
    anchors = references(source)
    info = {"anchors": len(anchors), "source_chars": expected.total(), "published": False}
    report = read(folder / "report.json")
    if "error" in report:
        return info | {"error": report["error"]}
    pdf = folder / "trial.pdf"
    text = Counter()
    pages = []
    with pdfplumber.open(pdf) as doc:
        for i, page in enumerate(doc.pages, 1):
            chars = page.chars
            if not (folder / f"compare-p{i}.png").exists():
                raise ValueError("Missing page comparison")
            text.update(norm("".join(c["text"] for c in chars)))
            pages.append(
                {
                    "chars": len(chars),
                    "images": len(page.images),
                    "collisions": _count_char_overlap_collisions(chars),
                    "fonts": sorted({(c["fontname"], round(c["size"], 2)) for c in chars}),
                    "outside": sum(
                        c["x0"] < -0.1
                        or c["x1"] > page.width + 0.1
                        or c["top"] < -0.1
                        or c["bottom"] > page.height + 0.1
                        for c in chars
                    ),
                }
            )
    if len(pages) != report["pages"]:
        raise ValueError("Page count changed since trial")
    return (
        info
        | score(anchors, pdf)
        | {
            "pages": pages,
            "missing": (expected - text).total(),
            "extra": (text - expected).total(),
            "embedded": report.get("embedded", {}),
        }
    )


def audit(root):
    arms = {}
    for p in sorted(root.glob("*/*/report.json")):
        folder = p.parent
        arms.setdefault(folder.name, {})[folder.parent.name] = inspect(folder)
    write(root / "audit.json", arms)
    for name, results in arms.items():
        docs = list(results.values())
        pages = [page for d in docs for page in d.get("pages", [])]
        print(
            name,
            sum("pages" in d for d in docs),
            len(pages),
            *(
                sum(d.get(k, 0) for d in docs)
                for k in ("anchors", "found", "within_5pt", "missing", "extra")
            ),
            *(sum(p[k] for p in pages) for k in ("collisions", "outside", "images")),
        )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
