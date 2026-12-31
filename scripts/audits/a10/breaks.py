"""Compare natural line endings without giving the agent transcription targets."""

from collections import Counter
from statistics import median

import pdfplumber

from ..a92.render import norm


def endings(source, output, length=4):
    def tails(lines):
        return Counter(line[-length:] for line in lines if len(line) >= length)

    # Ignore ambiguous repeated endings and run-ins shorter than the context.
    original = {t for t, n in tails(source).items() if n == 1}
    sequence = "".join(output)
    boundaries = {0}
    offset = 0
    for line in output:
        offset += len(line)
        boundaries.add(offset)
    shifts = []
    for tail in original:
        start = sequence.find(tail)
        if start >= 0 and sequence.find(tail, start + 1) < 0:
            end = start + length
            shifts.append(min(abs(b - end) for b in boundaries))
    return {
        "source": len(original),
        "found": len(shifts),
        "matched": shifts.count(0),
        "median_distance_chars": median(shifts) if shifts else None,
    }


def measure_breaks(rows, pdf):
    lines = []
    with pdfplumber.open(pdf) as doc:
        for page in doc.pages:
            line = []
            previous = None
            for c in page.chars:
                if previous:
                    em = max(previous["size"], c["size"])
                    if (
                        abs(c["bottom"] - previous["bottom"]) > em / 2
                        or c["x0"] - previous["x1"] > em
                        or c["x0"] < previous["x0"] - em / 2
                    ):
                        lines.append(norm("".join(line)))
                        line = []
                line.append(c["text"])
                previous = c
            lines.append(norm("".join(line)))
    return endings([norm(row[4]) for row in rows], lines)
