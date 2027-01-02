"""Compare fresh live arms with fixed denominators and separate failure coverage."""

import hashlib
from collections import Counter
from pathlib import Path

from ..a92.scan import read, write
from ..a93.render import references
from .breaks import measure_breaks


def usage(path):
    result = Counter()
    for p in path.rglob("ledger.json"):
        for event in read(p):
            status = event["status"]
            result["calls"] += 1
            result["attempts"] += status["attempts"]
            result[status["outcome"]] += 1
            if not status.get("usage"):
                result["unmetered"] += 1
            else:
                result.update(status["usage"])
    return result


def assess(folder):
    available = set()
    sums = Counter()
    rows = []
    for i, _ in enumerate(read(folder / "split.json")):
        d = folder / str(i)
        scan = read(d / "ocr.json")
        n = len(references(scan))
        sums["samples"] += 1
        sums["anchors"] += n
        status = read(d / "status.json") if (d / "status.json").exists() else {}
        selected = status.get("selected")
        row = {"sample": i, "anchors": n, "selected": selected}
        rows.append(row)
        if not (selected and status["completed"]):
            sums["failed"] += 1
            sums["unattempted"] += int(not status)
            continue
        if not selected.startswith("H") or not selected[1:].isdigit():
            raise ValueError("invalid trial name")
        trial = d / selected
        path = trial / "trial.pdf"
        review = read(d / ("review.json" if (d / "review.json").exists() else "measurement.json"))
        checks = read(trial / "checks.json")
        if (
            review["selected"] != selected
            or checks != review["checks"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != review["digest"]
            or checks["anchors"] != n
        ):
            raise ValueError("selected artifact differs from review")
        available.add(i)
        edit = read(d / "edit.json")
        breaks = measure_breaks(scan["rows"], path)
        pages = checks["pages"]
        values = {k: checks[k] for k in ("within_5pt", "found", "missing", "extra")}
        values.update({k: sum(p[k] for p in pages) for k in ("outside", "images", "collisions")})
        values.update(
            decisions=1,
            measured_anchors=n,
            pages=len(pages),
            spills=len(pages) - 1,
            reviewed=int(isinstance(review.get("visual", {}).get("faithful"), bool)),
            positive=int(review.get("consistent_positive") is True),
            matched=breaks["matched"],
            endings=breaks["source"],
            edits=int("ordered_text" in edit),
            ordered=int(edit.get("ordered_text") is True),
            reflow=int(edit.get("ordered_text") is True and edit.get("breaks_changed") is True),
        )
        sums.update(values)
        row.update(values, median_pt=checks["median_pt"])
    return {"rows": rows, "total": sums, "usage": usage(folder)}, available


def compare(roots):
    arms = {}
    samples = None
    common = None
    totals = []
    for number, root in enumerate(roots, 1):
        protocol = read(root / "protocol.json")
        scope = (
            protocol["inputs"],
            protocol["budget"],
            protocol.get("model"),
            protocol.get("fonts"),
        )
        if samples and samples != scope:
            raise ValueError("inputs or call budget changed, or model/font scope differs")
        samples = scope
        totals.append(usage(root))
        for name in protocol["arms"]:
            report, covered = assess(root / name)
            arms[f"{number}-{name}"] = report
            common = covered if common is None else common & covered
    # Empty common support must be visible. Never rank by conditional averages alone.
    return {"arms": arms, "usage_by_run": totals, "common": sorted(common or []), "accepted": False}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument(
        "--measure", action="store_true", help="Recheck existing live selections before reporting"
    )
    args = parser.parse_args()
    roots = args.roots
    if args.measure:
        from .arms import audit

        for root in roots:
            for arm in read(root / "protocol.json")["arms"]:
                folder = root / arm
                if not (folder / "mechanical").exists():
                    audit(folder, None, arm, measured_only=True)
    report = compare(roots)
    write(roots[0] / "comparison.json", report)
    for tag, item in report["arms"].items():
        print(tag, dict(item["total"]), item["usage"]["calls"], item["usage"]["total_tokens"])
    print("common decisions", report["common"])
