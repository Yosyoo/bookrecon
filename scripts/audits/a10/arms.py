"""Matched live budget. D shares the fresh structure calls of A. No saved answer input."""

import hashlib
import json
import sys
from collections import Counter
from copy import deepcopy
from io import BytesIO
from pathlib import Path

import pdfplumber
import typst

from bookrecon.cli import _load_config
from bookrecon.ir.region_graph import RegionGraph
from bookrecon.vlm_client import record_model_calls, verified_vision

from ..a92.render import norm
from ..a92.scan import read, write
from ..a93.render import compile_source
from . import agent, assemble, faces, joint, review, revision, type_evidence
from .inverse import Style, slots


def inspect_edit(d, trial):
    """Apply a common narrowing request after freezing. Never refit the result."""
    plan = deepcopy(read(trial / "proposal.json"))
    graph = RegionGraph.model_validate_json((trial / "graph.json").read_text(encoding="utf-8"))
    style = {}
    if trial.name in ("H20", "H25") and (trial / "search.json").exists():
        data = read(trial / "search.json")
        body_scope = data.get("body_scope", data["scope"])
        style = dict.fromkeys(body_scope, Style(**data["selected"]))
        for k, v in (data.get("secondary_overrides") or {}).items():
            style[int(k)] = Style(**v)
    widths = {
        k: -0.5 * read(d / "theme.json")["pt"]
        for s in plan["streams"]
        if s["role"] == "body"
        for k in s["frames"]
    }
    old = deepcopy(plan["tree"])
    list(slots(plan["tree"], [0, 0, *read(d / "ocr.json")["size"]], widths))
    if plan["tree"] == old:
        return {"unknown": "no adjacent blank track"}
    code = compile_source(d, plan, True, graph=graph, typography=style)
    (trial / "narrow.typ").write_text(code, encoding="utf-8")
    blob, warnings = typst.compile_with_warnings(
        code.encode(), root=str(d.resolve()), font_paths=["fonts"]
    )
    (trial / "narrow.pdf").write_bytes(blob)

    def extract(file):
        with pdfplumber.open(file) as doc:
            return (
                norm("".join(c["text"] for p in doc.pages for c in p.chars)),
                [joint.topology(p.chars) for p in doc.pages],
            )

    before, ends = extract(trial / "trial.pdf")
    after, new = extract(BytesIO(blob))
    return {
        "ordered_text": before == after,
        "pages": len(new),
        "breaks_changed": ends != new,
        "missing": sum((Counter(before) - Counter(after)).values()),
        "warnings": list(map(str, warnings)),
    }


def preserve(path, data):
    if path.exists():
        if read(path) != json.loads(json.dumps(data)):
            raise ValueError(f"evidence changed at {path}")
        return
    write(path, data)


def audit(root, cfg, arm, *, measured_only=False):
    records = []
    for i, _ in enumerate(read(root / "split.json")):
        d = root / str(i)
        if arm != "D" and not (d / "status.json").exists():
            if measured_only:
                records.append({"failure": "not attempted"})
                continue
            raise ValueError("missing live decision status")
        if arm == "D":
            valid = (d / "H20/checks.json").is_file() and not (d / "joint-failure.json").exists()
            preserve(
                d / "status.json",
                {"completed": valid, "selected": "H20" if valid else None, "accepted": False},
            )
        if measured_only:
            report = review.measure(d)
            preserve(d / "measurement.json", report)
        elif (d / "review.json").is_file():
            raise ValueError("preserve completed independent reviews")
        else:
            report = review.review(d, cfg)
            write(d / "review.json", report)
        if report["selected"] and not (d / "edit.json").exists():
            try:
                edit = inspect_edit(d, d / report["selected"])
            except (ValueError, typst.TypstError) as exc:
                edit = {"failure": str(exc)[:300]}
            write(d / "edit.json", edit)
        records.append(report)
    if all(r.get("digest") for r in records):
        assemble.assemble(root, measured_only=measured_only)


def account(root):
    ledger = {}
    for p in root.rglob("ledger.json"):
        calls = read(p)
        ledger[str(p.relative_to(root))] = {
            "calls": len(calls),
            "tokens": [(c["status"].get("usage") or {}).get("total_tokens") for c in calls],
        }
    shared = "D" in read(root / "protocol.json")["arms"]
    write(
        root / "usage.json",
        {
            "ledgers": ledger,
            "actual_cost": None,
            "shared_structure": "A and D" if shared else None,
        },
    )


def run(seed, root, budget, *, components_only=False, grid_only=False):
    if not 4 <= budget <= 12:
        raise ValueError("expected 4 to 12 live turns")
    root.mkdir(parents=True)
    samples = read(seed / "split.json")
    agents = "C" if grid_only else ("BC" if components_only else "ABC")
    revised = agents != "ABC"
    write(
        root / "protocol.json",
        {
            "budget": budget,
            "arms": list(agents if revised else "ABCD"),
            "study": "interface revision" if revised else "matched",
            "fonts": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(Path("fonts").iterdir())
                if p.suffix.lower() in (".otf", ".ttf", ".ttc") and p.is_file()
            },
            "model": _load_config(Path("configs/vision-probe.yaml")).vlm.model,
            "sources": {
                str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for folder in ("scripts/audits/a10", "scripts/audits/a93", "src/bookrecon")
                for p in sorted(Path(folder).rglob("*"))
                if p.suffix in {".py", ".typ"} and p.is_file()
            },
            "inputs": {
                str(p.relative_to(seed)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(seed.rglob("*"))
                if p.is_file()
            },
            "accepted": False,
        },
    )
    cfg = _load_config(Path("configs/vision-probe.yaml")).vlm
    try:
        with record_model_calls(root / "probe") as calls:
            result = verified_vision(cfg)
        write(root / "probe/ledger.json", calls)
        write(root / "probe/result.json", result)
        if not result["vision_verified"]:
            raise RuntimeError("verified live vision required")
        for arm in agents:
            agent.prepare(root / arm, seed)
        # Rotate call order across samples. No plan or response crosses arms.
        for i in range(len(samples)):
            for j in range(len(agents)):
                arm = agents[(i + j) % len(agents)]
                d = root / arm / str(i)
                agent.run(d, cfg, budget, arm)
                if arm == "A":
                    write(d / "type-evidence.json", type_evidence.observe(d))
                    faces.measure(d, root / "faces" / str(i))
        for arm in agents:
            audit(root / arm, cfg, arm)
        if revised:
            return
        if not all(
            read(root / "A" / str(i) / "status.json")["completed"] for i in range(len(samples))
        ):
            raise RuntimeError("A incomplete, D needs fresh decisions")
        revision.snapshot(root / "A", root / "D")
        try:
            joint.run(root / "D", root / "faces")
        finally:
            audit(root / "D", cfg, "D")
    finally:
        account(root)


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        int(sys.argv[3]),
        components_only="--bc" in sys.argv[4:],
        grid_only="--grid" in sys.argv[4:],
    )
