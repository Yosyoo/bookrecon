"""Two-factor scan-only layout experiment. One bounded repair per arm."""

import json
import sys
from pathlib import Path

import cv2

from bookrecon.cli import _load_config
from bookrecon.harness.prompts import composition_experiment_prompt, composition_retry_prompt
from bookrecon.nontext.layout import run_doclayout
from bookrecon.vlm_client import call_mllm_vision, record_model_calls

from ..a92.scan import read, write


def prepare(root, inputs):
    root.mkdir(parents=True, mode=0o700)
    write(root / "split.json", [str(p) for p in inputs])
    for j, p in enumerate(inputs):
        d = root / str(j)
        d.mkdir()
        scan = cv2.imread(str(p / "scan.png"))
        cv2.imwrite(str(d / "scan.png"), scan)
        ocr = read(p / "ocr.json")
        write(d / "ocr.json", ocr)
        rects = run_doclayout(scan)
        write(d / "regions.json", [r.model_dump() for r in rects])
        assets = {}
        for r in rects:
            if r.label in ("image", "chart"):
                x, y, u, v = map(round, r.bbox_px)
                key = f"I{len(assets) + 1}"
                crop = scan[y:v, x:u]
                cv2.imwrite(str(d / (key + ".png")), crop)
                assets[key] = [round(z / 2.5, 2) for z in (x, y, u - x, v - y)]
        write(d / "assets.json", assets)
        # Only already frozen calibration metrics, never target answers.
        frozen = read(p.parent / "frozen.json")
        _, pt, t, pitch, _ = frozen["active"]["diagnostic"]
        write(d / "theme.json", {"font": frozen["font"], "pt": pt, "tracking": t, "pitch": pitch})


def ask(d, arm, cfg, repair=False):
    free = arm in "BD"
    tools = arm in "CD"
    ocr = read(d / "ocr.json")
    evidence = {
        "page": ocr["size"],
        "theme": read(d / "theme.json"),
        "images": {k: (v if tools else v[2:]) for k, v in read(d / "assets.json").items()},
        "rows": [[i, *r[:5]] if tools else [i, r[4]] for i, r in enumerate(ocr["rows"], 1)],
    }
    if tools:
        evidence["geometry"] = "images x,y,w,h. OCR id,x0,y0,x1,y1,text. detector hints in pt."
        evidence["regions"] = [
            [r["label"], *[round(x / 2.5, 1) for x in r["bbox_px"]]]
            for r in read(d / "regions.json")
        ]
    scans = [d / "scan.png"]
    previous = ""
    if repair:
        old = d / arm
        previous = composition_retry_prompt(read(old / "proposal.json"), read(old / "report.json"))
        scans += sorted(old.glob("render-*.png"))
    dest = d / (arm + ("2" if repair else ""))
    if (dest / "proposal.json").exists():
        return
    dest.mkdir()
    with record_model_calls(dest) as calls:
        raw = call_mllm_vision(
            composition_experiment_prompt(evidence, free, previous),
            scans,
            cfg,
            lossless=True,
            max_tokens=3200,
        )
    write(dest / "ledger.json", calls)
    if not raw:
        if calls[-1]["status"]["outcome"] != "truncated":
            raise RuntimeError("Vision unavailable")
        write(dest / "proposal.json", None)
        return
    try:
        ans = json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
    except ValueError:
        ans = None
    write(dest / "proposal.json", ans)
    print(dest, flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    stage = sys.argv[2]
    if stage == "prepare":
        prepare(root, list(map(Path, sys.argv[3:])))
    elif stage in ("first", "repair"):
        cfg = _load_config(Path("configs/vision-probe.yaml")).vlm
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(2) as executor:
            tasks = [
                executor.submit(ask, root / str(i), arm, cfg, stage == "repair")
                for i in range(len(read(root / "split.json")))
                for arm in "ABCD"
            ]
            for task in tasks:
                task.result()
    else:
        raise ValueError(stage)
