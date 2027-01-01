"""Independent check on the agent's chosen diagnostic PDF. No plan or self-critique sent."""

import hashlib
import json
import sys
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageChops

from bookrecon.cli import _load_config
from bookrecon.harness.prompts import audit_flow_prompt
from bookrecon.vlm_client import call_mllm_vision, record_model_calls

from ..a92.scan import read, write
from ..a93.render import references
from ..a93.report import inspect


def measure(d):
    status = read(d / "status.json")
    choice = status.get("selected")
    result = {
        "selected": choice,
        "accepted": False,
        "anchors": len(references(read(d / "ocr.json"))),
    }
    if not status["completed"] or not choice:
        return result | {"failure": "no decision"}
    if not choice.startswith("H") or not choice[1:].isdigit():
        raise ValueError("invalid trial")
    trial = d / choice
    checks = inspect(trial)
    if read(trial / "checks.json") != json.loads(json.dumps(checks)):
        raise ValueError("PDF measurements changed")
    with pdfium.PdfDocument(trial / "trial.pdf") as pdf:
        for j, page in enumerate(pdf):
            rendered = page.render(scale=1.5).to_pil().convert("RGB")
            path = trial / f"render-{j:03}.png"
            with Image.open(path) as previous:
                if (
                    previous.size != rendered.size
                    or ImageChops.difference(rendered, previous.convert("RGB")).getbbox()
                ):
                    raise ValueError("PDF or inspection evidence changed")
    return result | {
        "digest": hashlib.sha256((trial / "trial.pdf").read_bytes()).hexdigest(),
        "checks": checks,
    }


def review(d, cfg):
    result = measure(d)
    if "digest" not in result:
        return result
    trial = d / result["selected"]
    images = [d / "scan.png"] + [
        trial / f"render-{j:03}.png" for j in range(len(result["checks"]["pages"]))
    ]
    verdict = {"error": "review budget exhausted"}
    for name, budget in [("independent", 1500), ("independent-retry", 2800)]:
        out = d / name
        if out.exists():
            continue
        with record_model_calls(out) as ledger:
            raw = call_mllm_vision(
                audit_flow_prompt(), images, cfg, lossless=True, max_tokens=budget
            )
        write(out / "ledger.json", ledger)
        if not raw:
            if ledger[-1]["status"]["outcome"] == "truncated":
                continue
            raise RuntimeError("independent vision unavailable")
        try:
            response = json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
        except ValueError:
            continue
        if (
            isinstance(response, dict)
            and type(response.get("faithful")) is bool
            and isinstance(response.get("defects"), list)
        ):
            verdict = response
            break
    return result | {
        "visual": verdict,
        "consistent_positive": verdict.get("faithful") is True
        and verdict.get("defects") == []
        and verdict.get("reading_order") == "correct",
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    cfg = _load_config(Path("configs/vision-probe.yaml")).vlm
    for i in range(len(read(root / "split.json"))):
        d = root / str(i)
        if not (d / "status.json").exists() or (d / "review.json").exists():
            continue
        result = review(d, cfg)
        write(d / "review.json", result)
        print(i, result.get("selected"), result.get("visual", {}).get("faithful"), flush=True)
