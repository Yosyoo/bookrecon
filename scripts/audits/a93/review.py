"""Blind per-asset visual review. A diagnostic shortlist cannot authorize publication."""

import json
import sys
from pathlib import Path
from random import Random
from shutil import copyfile

import cv2

from bookrecon.cli import _load_config
from bookrecon.harness.prompts import figure_review_prompt
from bookrecon.nontext.svg_candidate import parse_svg, refine_circles
from bookrecon.vlm_client import call_mllm_vision, record_model_calls

from ..a92.scan import read, write
from .figures import inspect, vector


def candidates(d, names):
    scan = d / "scan.png"
    im = cv2.imread(str(scan))
    h, w = im.shape[:2]
    options = {"contour": read(d / "contour.json")}
    for name in names:
        report = read(d / (name + ".json"))
        if "error" in report:
            continue
        options[name] = report["before"]
        if any(report["translation"]):
            options[name + "/registered"] = report["after"]
        root = parse_svg((d / name / "art.svg").read_text())
        changes = refine_circles(root, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        if changes:
            dest = d / name / "rings"
            dest.mkdir(exist_ok=True)
            vector(root, dest, w, h)
            options[name + "/rings"] = inspect(scan, dest, im)[1]
            write(dest / "fit.json", changes)
    # Negative control lives only in the audit harness, never the generator.
    if "direction" in read(d / "source.json"):
        others = [
            p.parent
            for p in d.parent.glob("*/source.json")
            if read(p).get("direction") == -read(d / "source.json")["direction"]
        ]
        if len(others) != 1:
            raise ValueError("Need one inverse control")
        control = d / "inverse"
        control.mkdir(exist_ok=True)
        copyfile(others[0] / "contour/art.pdf", control / "art.pdf")
        options["inverse"] = inspect(scan, control, im)[1]
    return options


def review(d, names, cfg):
    dest = d / "review"
    if (dest / "verdict.json").exists():
        return
    options = candidates(d, names)
    order = list(options)
    Random(d.name).shuffle(order)
    dest.mkdir(exist_ok=False)
    write(dest / "order.json", order)
    inputs = []
    for i, name in enumerate(["", *order]):
        if i:
            im = cv2.imread(str(d / name / "compare-p1.png"))
            im = im[:, im.shape[1] // 2 :]
        else:
            im = cv2.imread(str(d / "scan.png"))
        im = cv2.copyMakeBorder(im, 40, 0, 0, 0, cv2.BORDER_CONSTANT, value=(230, 230, 230))
        cv2.putText(
            im,
            f"ID {i}" if i else "SOURCE",
            (8, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        path = dest / f"{i}.png"
        cv2.imwrite(str(path), im)
        inputs.append(path)
    with record_model_calls(dest) as calls:
        raw = call_mllm_vision(
            figure_review_prompt(len(order)), inputs, cfg, lossless=True, max_tokens=1800
        )
    write(dest / "ledger.json", calls)
    if not raw:
        raise RuntimeError("Vision review failed")
    response = json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
    if [v.get("id") for v in response["candidates"]] != list(range(1, len(order) + 1)):
        write(dest / "verdict.json", {"error": "incomplete or ambiguous review"})
        print(d, "rejected invalid review", flush=True)
        return
    out = {}
    for name, review in zip(order, response["candidates"], strict=True):
        stats = options[name]
        out[name] = {
            "render": stats,
            "visual": review,
            "shortlist": bool(
                name != "inverse"
                and stats["gate"]
                and stats["images"] == 0
                and review.get("equivalent") is True
            ),
        }
    write(
        dest / "verdict.json",
        {"source_direction": response.get("source_direction"), "results": out},
    )
    print(d, [k for k, v in out.items() if v["shortlist"]], flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    cfg = _load_config(Path("configs/vision-probe.yaml")).vlm
    for scan in sorted(root.glob("*/scan.png")):
        if all((scan.parent / (n + ".json")).exists() for n in sys.argv[2:]):
            review(scan.parent, sys.argv[2:], cfg)
