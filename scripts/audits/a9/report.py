"""Aggregate diagnostics only after decisions are frozen. No model inference."""

import json
import sys
from pathlib import Path
from statistics import mean


def report(root):
    files = list(root.glob("*/*/ledger.json"))
    calls = [item["status"] for f in files for item in json.loads(f.read_text())]
    out = {
        "usage": {
            k: sum(s.get("usage", {}).get(k, 0) for s in calls)
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        },
        "attempts": sum(s["attempts"] for s in calls),
    }
    n = len(json.loads((root / "split.json").read_text())["seeds"])
    for prefix in ("", "revised-"):
        rows = json.loads((root / f"{prefix}cases.json").read_text())
        if len(rows) != n:
            raise ValueError("missing cases")
        out[prefix + "totals"] = json.loads((root / f"{prefix}totals.json").read_text())
    for name in ("stress", "external"):
        f = root / f"{name}.jsonl"
        if not f.exists():
            continue
        rows = list(map(json.loads, f.read_text().splitlines()))
        if len(rows) != n or {int(r["case"]) for r in rows} != set(range(n)):
            raise ValueError("incomplete records")
        data = {}
        if name == "external":
            for label in ("tesseract-3", "tesseract-6"):
                data[label] = mean(r[label] for r in rows)
            for label in ("texocr", "direct", "single"):
                ok = [r[label] for r in rows if r[label]["compiled"]]
                data[label] = {
                    "compiled": len(ok),
                    "cer": mean(r["cer"] for r in ok) if ok else None,
                    "dice": mean(r["ink_dice"] for r in ok) if ok else None,
                }
        else:
            gaps = [
                json.loads((root / r["case"] / "truth.json").read_text())["gutter"] for r in rows
            ]
            for i, sigma in enumerate((0.5, 1.0)):
                for method in ("raw", "profile"):
                    for bound in ("0", "0.01", "0.02"):
                        sets = [r["results"][i][method][bound] for r in rows]
                        data[f"{sigma}-{method}-{bound}"] = {
                            "covered": sum(g in s for g, s in zip(gaps, sets, strict=True)),
                            "unique_correct": sum(
                                s == [g] for g, s in zip(gaps, sets, strict=True)
                            ),
                            "mean_count": mean(map(len, sets)),
                        }
        out[name] = data
    (root / "summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
