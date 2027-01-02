"""Second independent visual gate on whole-page positives. Never confer acceptance."""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium

from bookrecon.cli import _load_config
from bookrecon.harness.prompts import audit_tiles_prompt
from bookrecon.vlm_client import call_mllm_vision, record_model_calls, verified_vision

from ..a92.scan import read, write
from .review import measure


def panels(scan, render):
    h, w = render.shape[:2]
    source = cv2.resize(scan, (w, h), interpolation=cv2.INTER_AREA)
    for y in (0, h * 45 // 100):
        for x in (0, w * 45 // 100):
            a, b = (
                p[y : y + (h * 55 + 99) // 100, x : x + (w * 55 + 99) // 100]
                for p in (source, render)
            )
            yield np.hstack([a, np.full((len(a), 6, 3), 175, np.uint8), b])


def assess(d, out, cfg):
    prior = read(d / "review.json")
    evidence = measure(d)
    if not prior["consistent_positive"] or prior["digest"] != evidence["digest"]:
        raise ValueError("expected a verified whole-page positive")
    root = d.parent
    pdf = d / prior["selected"] / "trial.pdf"
    start = 0
    proof = root / "diagnostics/proof.pdf"
    if proof.is_file():
        audit = read(root / "diagnostics/audit.json")
        if hashlib.sha256(proof.read_bytes()).hexdigest() != audit["digest"]:
            raise ValueError("assembled PDF changed")
        item = audit["trials"][int(d.name)]
        if item["choice"] != prior["selected"] or item["sample"] != int(d.name):
            raise ValueError("incorrect range")
        start = item["range"][0] - 1
    else:
        proof = pdf
    if len(evidence["checks"]["pages"]) != 1:
        raise ValueError("spill cannot pass strict gate")
    with pdfium.PdfDocument(proof) as doc, pdfium.PdfDocument(pdf) as trial:
        image = doc[start].render(scale=2.5).to_numpy().copy()
        if not np.array_equal(image, trial[0].render(scale=2.5).to_numpy()):
            raise ValueError("assembled crop differs")
    out.mkdir(parents=True)
    paths = []
    for j, pair in enumerate(panels(cv2.imread(str(d / "scan.png")), image)):
        path = out / f"tile-{j}.png"
        if not cv2.imwrite(str(path), pair):
            raise ValueError("missing crop")
        paths.append(path)
    with record_model_calls(out / "independent") as calls:
        raw = call_mllm_vision(audit_tiles_prompt(), paths, cfg, lossless=True, max_tokens=1400)
    write(out / "ledger.json", calls)
    if not raw:
        raise RuntimeError("independent vision unavailable")
    try:
        decision = json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
    except ValueError:
        decision = None
    positive = (
        isinstance(decision, dict)
        and decision.get("faithful") is True
        and decision.get("defects") == []
        and decision.get("unknown") == []
    )
    report = {
        "sample": int(d.name),
        "digest": prior["digest"],
        "visual": decision,
        "consistent_positive": positive,
        "accepted": False,
    }
    write(out / "review.json", report)
    return report


def run(roots, out, cfg):
    out.mkdir(parents=True)
    with record_model_calls(out / "probe") as ledger:
        result = verified_vision(cfg)
    write(out / "probe/ledger.json", ledger)
    if not result["vision_verified"]:
        raise RuntimeError("verified live vision required")
    seen = {}
    for i, root in enumerate(roots):
        for path in sorted(root.glob("[0-9]*/review.json")):
            d = path.parent
            prior = read(path)
            if not prior.get("consistent_positive"):
                continue
            report = assess(d, out / str(i) / d.name, cfg)
            seen[str(d)] = report
            print(i, d.name, report["consistent_positive"], flush=True)
    write(out / "report.json", seen)


if __name__ == "__main__":
    run(
        list(map(Path, sys.argv[2:])),
        Path(sys.argv[1]),
        _load_config(Path("configs/vision-probe.yaml")).vlm,
    )
