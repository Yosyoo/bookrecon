"""Compare behavioral equivalence classes using actual paragraph reflow."""

import sys
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pdfplumber
import typst

from bookrecon.ir.book import ContentStream

from .render import norm, source
from .scan import read, write


def signature(src):
    # Ignore point positions, retain paragraph text breaks and page boundaries.
    with pdfplumber.open(BytesIO(typst.compile(src.encode(), font_paths=["fonts"]))) as pdf:
        lines = [
            [norm(line["text"]) for line in p.extract_text_lines(x_tolerance=1, y_tolerance=2)]
            for p in pdf.pages
        ]
    return sha256(repr(lines).encode()).hexdigest()


def audit(d, n):
    frozen = read(d / "frozen.json")
    plan = read(d / "plan.json")
    stream = ContentStream.model_validate(read(d / "streams.json")["body"])
    size = read(d / str(n) / "ocr.json")["size"]
    continued = read(d / "target.json")[0]["continues"]
    records = []
    for i in frozen["active"]["survivors"]:
        params = plan["support"][i]
        pair = []
        for ratio in (1, 0.9):
            scaled = [params[0] * ratio, *params[1:]]
            src = source(size, frozen["font"], scaled, stream, continued, frozen["columns"])
            pair.append(signature(src))
        records.append([i, *pair])
    counts = [len(Counter(row[j] for row in records)) for j in (1, 2)]
    joint = len({tuple(row[1:]) for row in records})
    print(d.name, len(records), counts, joint, flush=True)
    write(d / "equivalence.json", {"classes": counts, "joint": joint, "records": records})


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for k, m in read(root / "split.json").items():
        audit(root / k, m["target"][0])
