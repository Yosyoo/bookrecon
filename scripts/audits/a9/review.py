"""Separate, higher-budget diagnostic only when the first feasible set is empty."""

import json
import sys
from pathlib import Path

from bookrecon.cli import _load_config
from bookrecon.harness.prompts import complete_stream_prompt
from bookrecon.typst_engine.thread import compile_threads
from bookrecon.vlm_client import call_mllm_vision, record_model_calls

from ..a8_invert import infer
from ..a8_live import clusters
from .invert import scan


def run(root):
    cfg = _load_config(Path("configs/vision-probe.yaml")).vlm
    for plan in root.glob("*/consensus/plan.json"):
        if json.loads(plan.read_text())["support"]:
            continue
        d = plan.parents[1]
        extra = d / "dense.png"
        count = len(clusters(scan(extra)))
        folder = d / "diagnostic"
        folder.mkdir(mode=0o700)
        with record_model_calls(folder) as calls:
            raw = call_mllm_vision(
                complete_stream_prompt(count), [extra], cfg, lossless=True, max_tokens=1024
            )
        (folder / "ledger.json").write_text(json.dumps(calls))
        if not raw:
            raise RuntimeError("missing visual inference")
        proposal = json.loads(raw.removeprefix("```json").removesuffix("```").strip())
        if sorted(k for s in proposal["streams"] for k in s["columns"]) != list(
            range(1, count + 1)
        ):
            raise ValueError("incomplete coverage")
        error, book, pdf, trace = infer(
            scan(d / "scan.png"),
            proposal,
            json.loads((d / "scan.json").read_text()),
            (scan(extra), json.loads((d / "dense.json").read_text())),
            True,
        )
        (folder / "search.json").write_text(json.dumps(trace))
        (folder / "recovered.json").write_text(book.model_dump_json())
        (folder / "trial.typ").write_text(compile_threads(book))
        (folder / "trial.pdf").write_bytes(pdf)
        print(d.name, count, error)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
