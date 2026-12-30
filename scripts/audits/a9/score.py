"""Open the hidden design only after inference and acquisition have finished."""

import json
import sys
from itertools import combinations
from pathlib import Path

import typst

from bookrecon.ir.book import BookIR

from ..a8_score import score
from .invert import median, save, vary


def policies(folder):
    plan = json.loads((folder / "plan.json").read_text())
    support = plan["support"]
    yield "midpoint", [support]
    if len(support) < 2:
        for name in ("longest", "random", "active", "random2", "active2"):
            yield name, [support]
        return
    controls = json.loads((folder / "controls.json").read_text())
    selected = json.loads((folder / "selected.json").read_text())
    yield "longest", [controls[plan["longest"]]]
    yield "random", list(controls.values())
    yield "active", [selected["after_one"]]
    yield "random2", [sorted(set(a) & set(b)) for a, b in combinations(controls.values(), 2)]
    yield "active2", [selected["after_two"]]


def evaluate(d, revised=False):
    source = d
    if revised:
        d = d / "consensus"
    truth = json.loads((source / "truth.json").read_text())
    details = {}

    def measure(mode):
        if mode not in details:
            details[mode] = {}
            for edit in ("base", "body", "aside", "wider"):
                try:
                    details[mode][edit] = score(
                        source, edit, ("consensus/" if revised else "") + mode
                    )
                except (FileNotFoundError, ValueError, typst.TypstError) as e:
                    details[mode][edit] = {"exact": False, "failure": type(e).__name__}
        return details[mode]

    def row(mode, support=None):
        if mode is None:
            return {
                "geometry": 0,
                "pixels": 0,
                "edits": 0,
                "base": 0,
                "parameters": 0,
                "structure": 0,
                "coverage": 0,
                "unique": 0,
            }
        result = measure(mode)
        base = result["base"]
        ok = base.get("structure", False)
        params = (
            ok
            and not any(base["errors"]["widths"])
            and not any(v for k, v in base["errors"].items() if k != "widths")
        )
        return {
            "geometry": sum(r["exact"] for r in result.values()),
            "pixels": sum(r.get("pixels", False) for r in result.values()),
            "edits": sum(r["exact"] for k, r in result.items() if k != "base"),
            "base": int(base["exact"]),
            "structure": int(ok),
            "parameters": int(params),
            "coverage": int(support is not None and truth["gutter"] in support),
            "unique": int(support is not None and len(support) == 1),
        }

    rows = {"direct": row("direct"), "single": row("single")}
    if (d / "plan.json").exists():
        book = BookIR.model_validate_json((d / "single/recovered.json").read_text())
        for policy, sets in policies(d):
            values = []
            for support in sets:
                g = median(support)
                if g is None:
                    values.append(row(None))
                    continue
                mode = f"gap-{g}"
                if mode not in details:
                    save(d / mode, vary(book, g))
                values.append(row(mode, support))
            rows[policy] = {k: sum(x[k] for x in values) / len(values) for k in values[0]}
    else:
        for policy in ("midpoint", "active", "active2", "longest", "random", "random2"):
            rows[policy] = row(None)
    (d / "measurements.json").write_text(json.dumps(details))
    return rows


def main(root, revised=False):
    prefix = "revised-" if revised else ""
    if revised:
        previous = json.loads((root / "cases.json").read_text())
    records = []
    for i in range(len(json.loads((root / "split.json").read_text())["seeds"])):
        d = root / str(i)
        if (
            revised
            and (d / "consensus/single/recovered.json").exists()
            and (d / "consensus/single/recovered.json").read_bytes()
            == (d / "single/recovered.json").read_bytes()
            and json.loads((d / "plan.json").read_text())["support"]
            == json.loads((d / "consensus/plan.json").read_text())["support"]
        ):
            records.append(previous[i])
            (d / "consensus/identical.txt").write_text(
                "Identical source and feasible set; see original measurements."
            )
        else:
            records.append(evaluate(d, revised))
        (root / (prefix + "cases.json")).write_text(json.dumps(records, indent=2))
        print(i, flush=True)
    totals = {
        name: {k: sum(record[name][k] for record in records) for k in row}
        for name, row in records[0].items()
    }
    (root / (prefix + "totals.json")).write_text(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--consensus" in sys.argv)
