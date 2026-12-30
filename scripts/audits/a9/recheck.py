"""Apply column consensus to previously acquired dense evidence, without new calls."""

import json
import sys
from pathlib import Path

import numpy as np

from bookrecon.ir.book import BookIR

from ..a8_invert import bind
from .invert import consensus, median, render, save, scan, vary


def run(root):
    for diagnostic in root.glob("*/diagnostic/recovered.json"):
        d = diagnostic.parents[1]
        original = scan(d / "scan.png")
        dense = scan(d / "dense.png")
        base = consensus(BookIR.model_validate_json(diagnostic.read_text()), dense)
        proposal = json.loads(
            json.loads(next(diagnostic.parent.glob("*.response.json")).read_text())["content"]
            .removeprefix("```json")
            .removesuffix("```")
            .strip()
        )
        flows = bind(proposal, json.loads((d / "dense.json").read_text()))
        # A gap cannot be as wide as the least distance between column origins.
        cols = base.masters["page"].graph.columns
        limit = min(cols[:-1]) + base.design.gutter
        matches = []
        for g in range(1, int(limit)):
            b = vary(base, g)
            if np.array_equal(render(b), original) and np.array_equal(
                render(b.model_copy(update={"streams": flows})), dense
            ):
                matches.append(g)
        (diagnostic.parent / "support.json").write_text(json.dumps(matches))
        if matches:
            save(d / "diagnostic-consensus", vary(base, median(matches)))
        print(d.name, matches)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
