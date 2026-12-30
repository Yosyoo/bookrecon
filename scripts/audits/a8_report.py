"""Summarize complete score sets without excluding failures or repeated calls."""

import json
import sys
from pathlib import Path


def summarize(root):
    split = json.loads((root / "split.json").read_text())
    size = len(split if isinstance(split, list) else split["seeds"])
    statuses = [
        e["status"] for f in root.glob("*/*/ledger.json") for e in json.loads(f.read_text())
    ]
    usage = {
        key: sum(s.get("usage", {}).get(key, 0) for s in statuses)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    report = {
        "scenes": size,
        "attempts": sum(s["attempts"] for s in statuses),
        "missing_usage": sum("usage" not in s for s in statuses),
        "usage": usage,
    }
    for f in root.glob("*.jsonl"):
        rows = list(map(json.loads, f.read_text().splitlines()))
        expected = {
            (str(i), edit) for i in range(size) for edit in ("base", "body", "aside", "wider")
        }
        if len(rows) != len(expected) or {(r["case"], r["edit"]) for r in rows} != expected:
            raise ValueError(f"incomplete or duplicate scores: {f.name}")
        base = [r for r in rows if r["edit"] == "base"]
        report[f.stem] = {
            "structure": sum(r.get("structure", False) for r in base),
            "parameters": sum(
                r.get("structure", False)
                and not any(r["errors"]["widths"])
                and not any(x for k, x in r["errors"].items() if k != "widths")
                for r in base
            ),
            "geometry": sum(r["exact"] for r in rows),
            "pixels": sum(r.get("pixels", False) for r in rows),
            "pages": sum(r.get("pages", 0) for r in rows),
            "content": sum(r.get("content", False) for r in rows),
            "per_edit": {
                edit: sum(r["exact"] for r in rows if r["edit"] == edit)
                for edit in ("base", "body", "aside", "wider")
            },
            "failures": [[r["case"], r["edit"]] for r in rows if not r["exact"]],
        }
    return report


if __name__ == "__main__":
    root = Path(sys.argv[1])
    result = summarize(root)
    (root / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
