"""Independent, ordered PDF truth for controlled reflow experiments.

The fitter receives no PDF objects from the reference. Unlike scan proxies,
these coordinates are actual glyph origins and baselines, including ligatures.
"""

from collections import defaultdict
from difflib import SequenceMatcher
from unicodedata import normalize

import numpy as np
import pdfplumber


def read_glyphs(source):
    result = []
    with pdfplumber.open(source) as doc:
        for index, page in enumerate(doc.pages):
            for c in page.chars:
                # Use text matrix translations, not font-dependent bounding boxes.
                x, y = c["matrix"][4:]
                for symbol in normalize("NFKC", c["text"]):
                    if not symbol.isspace():
                        result.append(
                            (
                                symbol,
                                index,
                                x,
                                page.height - y,
                                c["fontname"].split("+")[-1],
                                c["size"],
                            )
                        )
        return result, len(doc.pages)


def compare_truth(source, candidate):
    """Report recall and error tails separately. Missing symbols stay in the denominator."""
    a, na = read_glyphs(source)
    b, nb = read_glyphs(candidate)
    left, right = ("".join(row[0] for row in seq) for seq in (a, b))
    alignment = SequenceMatcher(None, left, right, autojunk=False)
    by_page = defaultdict(list)
    aligned = {}
    for i, j, n in alignment.get_matching_blocks():
        for k in range(n):
            u, v = a[i + k], b[j + k]
            aligned[i + k] = j + k
            if u[1] == v[1]:
                by_page[u[1]].append((v[2] - u[2], v[3] - u[3]))
    errors, translations = [], {}
    for index, offsets in by_page.items():
        delta = np.median(offsets, axis=0)
        translations[index] = delta.tolist()
        errors.extend(np.asarray(offsets) - delta)
    distance = [float(np.linalg.norm(e)) for e in errors]

    def end(seq, i):
        return (
            i + 1 == len(seq)
            or seq[i][1] != seq[i + 1][1]
            or abs(seq[i][3] - seq[i + 1][3]) > seq[i][5] * 0.5
        )

    breaks = [i for i in range(len(a)) if end(a, i)]
    return {
        "pages": [na, nb],
        "characters": [len(a), len(b)],
        "ordered_match": len(aligned),
        "same_page": len(errors),
        "translation_pt": translations,
        "within_01pt": sum(d <= 0.1 for d in distance),
        "distance_pt": np.percentile(distance, [50, 95, 100]).tolist() if errors else None,
        "baseline_p95_pt": float(np.percentile(np.abs(np.asarray(errors)[:, 1]), 95))
        if errors
        else None,
        "line_ends": len(breaks),
        "retained_ends": sum(
            i in aligned and a[i][1] == b[aligned[i]][1] and end(b, aligned[i]) for i in breaks
        ),
        "identical_face": sum(a[i][4] == b[j][4] for i, j in aligned.items()),
        "identical_size": sum(abs(a[i][5] - b[j][5]) < 0.01 for i, j in aligned.items()),
    }
