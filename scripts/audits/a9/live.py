"""One real image-only call shared by direct estimates and physical refinement."""

import json
import sys
from pathlib import Path

from PIL import Image

from bookrecon.cli import _load_config
from bookrecon.harness.prompts import publication_estimate_prompt
from bookrecon.vlm_client import call_mllm_vision, record_model_calls


def run(root):
    cfg = _load_config(Path("configs/vision-probe.yaml")).vlm
    for scan in sorted(root.glob("*/scan.png")):
        d = scan.parent / "prediction"
        d.mkdir(mode=0o700)
        with Image.open(scan) as im:
            prompt = publication_estimate_prompt(im.width / 3, im.height / 3)
        with record_model_calls(d) as calls:
            raw = call_mllm_vision(prompt, [scan], cfg, lossless=True, max_tokens=1200)
        (d / "ledger.json").write_text(json.dumps(calls))
        if not raw:
            raise RuntimeError("Vision failed; inspect the private ledger")
        try:
            proposal = json.loads(raw.removeprefix("```json").removesuffix("```").strip())
        except ValueError:
            continue
        (d / "proposal.json").write_text(json.dumps(proposal))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
