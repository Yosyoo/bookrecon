"""Post-hoc spill repair policy, no access to anchor scores or reference plans."""

import json
import sys
from pathlib import Path

from bookrecon.cli import _load_config
from bookrecon.harness.prompts import audit_flow_prompt
from bookrecon.vlm_client import call_mllm_vision, record_model_calls

from ..a92.scan import read, write


def first_fit(d):
    for name in ("H", "Hwide", "Hfull"):
        trial = d / name
        report = read(trial / "report.json")
        if "error" in report:
            return None
        if report["pages"] == 1:
            return trial
    return None


def check(root, cfg):
    for i in range(len(read(root / "split.json"))):
        d = root / str(i)
        out = d / "visual"
        if (out / "result.json").exists():
            continue
        trial = first_fit(d)
        out.mkdir()
        if trial is None:
            write(out / "result.json", {"failure": "no complete single page"})
            continue
        inputs = [d / "scan.png", *sorted(trial.glob("render-*.png"))]
        with record_model_calls(out) as calls:
            raw = call_mllm_vision(audit_flow_prompt(), inputs, cfg, lossless=True, max_tokens=900)
        write(out / "ledger.json", calls)
        if not raw:
            raise RuntimeError("Vision check failed")
        result = json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
        write(out / "result.json", {"trial": trial.name, "review": result, "published": False})
        print(i, trial.name, result.get("faithful"), flush=True)


if __name__ == "__main__":
    check(Path(sys.argv[1]), _load_config(Path("configs/vision-probe.yaml")).vlm)
