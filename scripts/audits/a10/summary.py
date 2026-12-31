"""Report all frozen samples, retaining failures and denominators."""

import sys
from collections import Counter
from pathlib import Path

from ..a92.scan import read, write
from ..a93.render import references
from .breaks import measure_breaks


def summary(root):
    groups = ("agent", "capacity", "shared", "selected")
    totals = {tag: Counter() for tag in groups}
    samples = []
    for i, source in enumerate(read(root / "split.json")):
        d = root / str(i)
        ocr = read(d / "ocr.json")
        count = len(references(ocr))

        def choice(path):
            return read(path).get("selected") if path.exists() else None

        choices = dict(
            zip(
                groups,
                ["H01", choice(d / "baseline.json"), "H20", choice(d / "status.json")],
                strict=True,
            )
        )
        row = {"sample": i, "source": source, "anchors": count, "stages": {}}
        cache = {}
        for stage, trial in choices.items():
            totals[stage]["anchors"] += count
            if (
                not trial
                or not trial.startswith("H")
                or not trial[1:].isdigit()
                or not (d / trial / "checks.json").exists()
            ):
                row["stages"][stage] = None
                totals[stage]["failed"] += 1
                continue
            if trial not in cache:
                folder = d / trial
                checks = read(folder / "checks.json")
                if checks["anchors"] != count:
                    raise ValueError("inconsistent OCR denominator")
                wraps = measure_breaks(ocr["rows"], folder / "trial.pdf")
                metrics = {
                    k: checks[k] for k in ("found", "same", "within_5pt", "missing", "extra")
                }
                metrics.update(
                    {
                        k: sum(p[k] for p in checks["pages"])
                        for k in ("collisions", "images", "outside")
                    }
                )
                metrics.update(
                    pages=len(checks["pages"]), endings=wraps["source"], matched=wraps["matched"]
                )
                cache[trial] = (metrics, checks["median_pt"])
            metrics, median = cache[trial]
            totals[stage].update(metrics)
            row["stages"][stage] = {"trial": trial, **metrics, "median_pt": median}
        samples.append(row)
    return {"samples": samples, "totals": totals, "accepted": False}


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = summary(root)
    write(root / "stages.json", result)
    for key, values in result["totals"].items():
        print(key, dict(values))
