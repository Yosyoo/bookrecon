"""Compare Latin type styles on common source letters after two independent PDF audits.

This is a font-name proxy. It does not identify ink weight or prove semantic
alignment. Unknown font names and short or unmatched runs stay outside the
error denominator. No source text is emitted or passed into reconstruction.
"""

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

import pdfplumber

from bookrecon.util import file_hash


def _style(font: str) -> tuple[bool, bool] | None:
    name = font.split("+")[-1].lower()
    # Computer Modern uses distinct family codes for Roman, text italic and bold extended.
    if match := re.fullmatch(r"cm(r|ti|bx)\d+", name):
        return match[1] == "bx", match[1] == "ti"
    if "math" in name or "symbol" in name:
        return None
    if match := re.search(
        r"[-,](regular|roman|bold|black|heavy|italic|oblique|boldit|bolditalic)(?:mt)?$", name
    ):
        label = match[1]
        return label.startswith(("bold", "black", "heavy")), label.endswith(
            ("it", "italic", "oblique")
        )
    return None


def _letters(pages):
    return [
        (c["text"], _style(c["fontname"]))
        for page in pages
        for c in page.chars
        if re.fullmatch("[A-Za-z]", c["text"])
    ]


def _match(source, target):
    a = "".join(ch for ch, _ in source)
    b = "".join(ch for ch, _ in target)
    pairs = {}
    for i, j, size in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        if size >= 4:
            for offset in range(size):
                style = target[j + offset][1]
                if source[i + offset][1] is not None and style is not None:
                    pairs[i + offset] = style
    return pairs


def compare_styles(source, before, after):
    pairs = [_match(source, output) for output in (before, after)]
    common = pairs[0].keys() & pairs[1].keys()
    result = {
        "source_letters": len(source),
        "source_with_style": sum(style is not None for _, style in source),
        "matched_before": len(pairs[0]),
        "matched_after": len(pairs[1]),
        "common": len(common),
    }
    for pos, role in enumerate(("bold", "italic")):
        result[role] = (
            None
            if not common
            else {
                "source_count": sum(source[k][1][pos] for k in common),
                **{
                    label: {
                        "count": sum(mapping[k][pos] for k in common),
                        "mismatches": sum(mapping[k][pos] != source[k][1][pos] for k in common),
                    }
                    for label, mapping in zip(("before", "after"), pairs, strict=True)
                },
            }
        )
    return result


def _checked_run(folder, source_hash):
    audit = json.loads((folder / "assembled/assembled.json").read_text())
    pdf = folder / "hierarchy_typst/book.pdf"
    if (
        audit["source_sha256"] != source_hash
        or audit.get("pdf_hash_confirmed") is not True
        or audit["pdf_sha256"] != file_hash(pdf)
    ):
        raise ValueError("Unconfirmed source or output digest")
    ranges = {}
    start = 1
    for row in audit["details"]:
        n = row["page_number"]
        pages = [p["output_page"] for p in row["outputs"]]
        if not pages or n in ranges or pages != list(range(start, start + len(pages))):
            raise ValueError("Invalid output ranges")
        ranges[n] = [i - 1 for i in pages]
        start += len(pages)
    return pdf, audit["pdf_sha256"], ranges


def audit_pair(source: Path, before: Path, after: Path):
    digest = file_hash(source)
    first, a, left = _checked_run(before, digest)
    second, b, right = _checked_run(after, digest)
    if not left or list(left) != list(right):
        raise ValueError("Different source page samples")
    rows = []
    with (
        pdfplumber.open(source, pages=list(left)) as src,
        pdfplumber.open(first) as old,
        pdfplumber.open(second) as new,
    ):
        if (
            sum(map(len, left.values())) != len(old.pages)
            or sum(map(len, right.values())) != len(new.pages)
            or len(src.pages) != len(left)
        ):
            raise ValueError("Missing or unreported pages")
        for page in src.pages:
            n = page.page_number
            result = compare_styles(
                _letters([page]),
                _letters(old.pages[i] for i in left[n]),
                _letters(new.pages[i] for i in right[n]),
            )
            rows.append({"page": n, **result})
    return {
        "method": __doc__,
        "source_sha256": digest,
        "before_sha256": a,
        "after_sha256": b,
        "pages": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "before", "after"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = audit_pair(args.source, args.before, args.after)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
