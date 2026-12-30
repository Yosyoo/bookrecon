"""First-page image-only semantic inference, no access to press or text inventory."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium

from bookrecon.cli import _load_config
from bookrecon.harness.prompts import (
    complete_stream_prompt,
    measured_stream_prompt,
    stream_feedback_prompt,
    stream_inversion_prompt,
)
from bookrecon.vlm_client import call_mllm_vision, record_model_calls


def clusters(image):
    """Long blank vertical corridors, relative to physical page width."""
    ink = np.flatnonzero((image < 170).any(axis=0))
    return [
        [int(a[0]), int(a[-1])]
        for a in np.split(ink, np.flatnonzero(np.diff(ink) > image.shape[1] * 0.012) + 1)
        if len(a)
    ]


def run(root, feedback=False, measured=False, repair=False):
    cfg = _load_config(Path("configs/vision-probe.yaml")).vlm
    for scan in sorted(root.glob("*/scan.png")):
        d = scan.parent / ("revision" if feedback else "prediction")
        images = [scan]
        prompt = stream_inversion_prompt()
        if feedback:
            # Gate solely on optical disagreement. No reference PDF or edited target.
            data = json.loads((scan.parent / "search.json").read_text())
            if min(row[3] for row in data) <= 0.05:
                continue
            render = scan.parent / "candidate.png"
            with pdfium.PdfDocument(scan.parent / "trial.pdf") as pdf:
                pdf[0].render(scale=3).to_pil().save(render)
            images.extend([render, scan.parent / "dense.png"])
            prompt = stream_feedback_prompt()
        if measured:
            prior = scan.parent / "revision/proposal.json"
            if not prior.exists():
                continue
            slots = clusters(cv2.imread(str(scan.parent / "dense.png"), 0))
            if len(slots) == sum(
                len(s["columns"]) for s in json.loads(prior.read_text())["streams"]
            ):
                continue
            d = scan.parent / "measured"
            images = [scan.parent / "dense.png", scan]
            prompt = measured_stream_prompt(slots)
        if repair:
            plan = scan.parent / "measured/proposal.json"
            if not plan.exists():
                continue
            images = [scan.parent / "dense.png"]
            n = len(clusters(cv2.imread(str(images[0]), 0)))
            columns = sorted(
                c for s in json.loads(plan.read_text())["streams"] for c in s["columns"]
            )
            if columns == list(range(1, n + 1)):
                continue
            d = scan.parent / "repair"
            prompt = complete_stream_prompt(n)
        d.mkdir(mode=0o700)
        with record_model_calls(d) as calls:
            raw = call_mllm_vision(prompt, images, cfg, lossless=True, max_tokens=1024)
        (d / "ledger.json").write_text(json.dumps(calls))
        if not raw:
            raise RuntimeError("Live vision unavailable or incomplete")
        try:
            proposal = json.loads(raw.removeprefix("```json").removesuffix("```").strip())
        except ValueError:
            continue
        (d / "proposal.json").write_text(json.dumps(proposal))


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        "--feedback" in sys.argv,
        "--measured" in sys.argv,
        "--repair" in sys.argv,
    )
