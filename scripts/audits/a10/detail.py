"""Independent localized review of edits, including rejected alternatives."""

import json
import sys
from pathlib import Path

import cv2

from bookrecon.cli import _load_config
from bookrecon.harness.prompts import crop_type_prompt
from bookrecon.vlm_client import call_mllm_vision, record_model_calls

from ..a92.scan import read, write
from .inverse import slots, verify_scope


def detail(d, cfg, tag="H30", audit="detail"):
    old, new = d / "H20", d / tag
    scope = set(read(new / "search.json")["scope"])
    size = read(d / "ocr.json")["size"]
    verify_scope(old, new, size, scope)
    rects = []
    for folder in (old, new):
        plan = read(folder / "proposal.json")
        bounds = dict(slots(plan["tree"], [0, 0, *size], {}))
        for stream in plan["streams"]:
            if int(stream["frames"][0][1:]) in scope:
                rects.extend(bounds[k] for k in stream["frames"])
    pad = read(d / "theme.json")["pt"]
    left, top, right, bottom = zip(*rects, strict=True)
    images = []
    for path in [d / "scan.png", old / "render-000.png", new / "render-000.png"]:
        image = cv2.imread(str(path))
        scale = image.shape[1] / size[0]
        x, y, r, b = [
            max(0, round(v * scale))
            for v in (min(left) - pad, min(top) - pad, max(right) + pad, max(bottom) + pad)
        ]
        crop = image[y:b, x:r]
        images.append(
            cv2.resize(
                crop,
                (
                    round((max(right) - min(left) + 2 * pad) * 3),
                    round((max(bottom) - min(top) + 2 * pad) * 3),
                ),
            )
        )
    out = d / audit
    with record_model_calls(out) as calls:
        raw = call_mllm_vision(crop_type_prompt(), images, cfg, lossless=True, max_tokens=1100)
    write(out / "ledger.json", calls)
    cv2.imwrite(str(out / "compare.png"), cv2.vconcat(images))
    if not raw:
        raise RuntimeError("missing local review")
    verdict = json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
    write(out / "decision.json", verdict)
    print(d.name, verdict.get("keep"), flush=True)
    return verdict.get("keep") is True


if __name__ == "__main__":
    cfg = _load_config(Path("configs/vision-probe.yaml")).vlm
    for trial in sorted(Path(sys.argv[1]).glob("*/H30")):
        if not (trial.parent / "detail").exists():
            detail(trial.parent, cfg)
