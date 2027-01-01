"""Frozen-program counterfactual, with a literal insertion and no changes to layout."""

import sys
from collections import Counter
from io import BytesIO
from pathlib import Path

import pdfplumber
import typst

from bookrecon.ir.ocr_flow import join_fragments
from bookrecon.typst_engine.literals import encode_typst_string_literal as quote

from ..a92.render import norm
from ..a92.scan import read, write
from .joint import topology


def insertion(before, after, added):
    """Existence of one contiguous insertion in document object order, including repeats."""
    if not added or len(after) != len(before) + len(added):
        return False
    start = after.find(added)
    while start >= 0:
        if after[:start] + after[start + len(added) :] == before:
            return True
        start = after.find(added, start + 1)
    return False


def extract(blob):
    with pdfplumber.open(BytesIO(blob)) as pdf:
        return (
            norm("".join(c["text"] for p in pdf.pages for c in p.chars)),
            [topology(p.chars) for p in pdf.pages],
        )


def edit(d, trial):
    rows = read(d / "ocr.json")["rows"]
    plan = read(trial / "proposal.json")
    streams = read(trial / "graph.json")["composition"]["streams"]
    eligible = {
        s["order"][0]
        for s in streams
        if s["role"] == "body" and s["style"] in ("plain", "indented")
    }
    paragraphs = [
        p for s in plan["streams"] if int(s["frames"][0][1:]) in eligible for p in s["paragraphs"]
    ]
    program = (trial / "trial.typ").read_text(encoding="utf8")
    choices = []
    for ids in paragraphs:
        content = join_fragments([rows[i - 1][4] for i in ids])
        if len(content) >= 32 and program.count(quote(content)) == 1:
            choices.append((content, ids[0]))
    if not choices:
        return {"unknown": "no long uniquely editable paragraph"}
    content, first = max(choices, key=lambda t: len(t[0]))
    # Test a small paste at the beginning of the longest eligible paragraph.
    # The text is drawn from this document itself. No source OCR or graph changes.
    extra = content[:12] + " "
    edited = program.replace(quote(content), quote(extra + content), 1)
    dest = trial / "paste"
    dest.mkdir()
    (dest / "trial.typ").write_text(edited, encoding="utf8")
    blob, warnings = typst.compile_with_warnings(
        edited.encode(), root=str(d.resolve()), font_paths=["fonts"]
    )
    (dest / "trial.pdf").write_bytes(blob)
    before, old = extract((trial / "trial.pdf").read_bytes())
    after, new = extract(blob)
    added = norm(extra)
    return {
        "first_row": first,
        "added": len(added),
        "pages": len(new),
        "prior_pages": len(old),
        "exact_counts": Counter(after) == Counter(before) + Counter(added),
        "contiguous": insertion(before, after, added),
        "line_count_change": sum(map(len, new)) - sum(map(len, old)),
        "warnings": list(map(str, warnings)),
    }


def run(root):
    results = []
    for i, _ in enumerate(read(root / "split.json")):
        d = root / str(i)
        selected = read(d / "status.json")["selected"] if (d / "status.json").exists() else None
        if not selected:
            results.append({"unknown": "no selected trial"})
            continue
        if not selected.startswith("H") or not selected[1:].isdigit():
            raise ValueError("invalid trial")
        try:
            result = edit(d, d / selected)
        except (ValueError, typst.TypstError) as exc:
            result = {"failure": str(exc)[:200]}
        results.append(result)
    write(root / "paste.json", results)
    return results


if __name__ == "__main__":
    for folder in map(Path, sys.argv[1:]):
        results = run(folder)
        measured = [r for r in results if "pages" in r]
        print(
            folder,
            len(measured),
            sum(r["exact_counts"] for r in measured),
            sum(r["contiguous"] for r in measured),
            sum(r["pages"] > r["prior_pages"] for r in measured),
        )
