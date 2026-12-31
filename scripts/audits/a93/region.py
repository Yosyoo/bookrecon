"""Factor out geometric compilation. The model links observed regions semantically."""

import json
import sys
from itertools import pairwise
from pathlib import Path

from bookrecon.cli import _load_config
from bookrecon.harness.prompts import (
    flow_edge_prompt,
    link_regions_prompt,
    region_retry_prompt,
    transitions_prompt,
)
from bookrecon.vlm_client import call_mllm_vision, record_model_calls

from ..a92.scan import read, write


def boxes(d):
    rows = read(d / "ocr.json")["rows"]
    regions = [
        ([v / 2.5 for v in r["bbox_px"]], r["label"], [])
        for r in read(d / "regions.json")
        if r["label"] not in ("image", "chart", "inline_formula", "seal", "header_image")
    ]
    missing = []
    for i, (x, y, u, v, t, _) in enumerate(rows, 1):

        def overlap(r, x=x, y=y, u=u, v=v):
            a, b, c, e = r[0]
            return max(0, min(c, u) - max(a, x)) * max(0, min(v, e) - max(b, y))

        region = max(regions, key=overlap, default=None)
        if region and overlap(region) > 0:
            region[2].append([i, t])
        else:
            missing.append(([x, y, u, v], "unassigned", [[i, t]]))
    regions.extend(missing)
    return [
        [j, [round(v, 1) for v in rect], label, data]
        for j, (rect, label, data) in enumerate((r for r in regions if r[2]), 1)
    ]


def transitions(evidence):
    table = []
    for i, (x, _, u, v), _, text in evidence:
        below = sorted(
            (b - v, j, t[0][1])
            for j, (a, b, c, _), _, t in evidence
            if b >= v and min(c, u) > max(x, a)
        )
        table.append([i, text[0][1], text[-1][1], [[j, t] for _, j, t in below[:3]]])
    return table


if __name__ == "__main__":
    root = Path(sys.argv[1])
    cfg = _load_config(Path("configs/vision-probe.yaml")).vlm
    for i in range(len(read(root / "split.json"))):
        d = root / str(i)
        evidence = boxes(d)
        for name in sys.argv[2:] or ("links", "relink"):
            if name not in {"links", "relink", "edges", "neighbors"}:
                raise ValueError(name)
            dest = d / name
            if (dest / "answer.json").exists():
                continue
            dest.mkdir()
            scans = [d / "scan.png"]
            feedback = ""
            if name == "relink":
                old = d / "F"
                if not (old / "report.json").exists():
                    dest.rmdir()
                    break
                scans += sorted(old.glob("render-*.png"))
                feedback = region_retry_prompt(
                    read(d / "links/answer.json"), read(old / "report.json")
                )
            if name == "edges":
                scans += sorted((d / "F2").glob("render-*.png"))
                data = {i: t for i, _, _, t in evidence}
                links = []
                for stream in read(d / "relink/answer.json"):
                    edges = [[a, data[a][-1], b, data[b][0]] for a, b in pairwise(stream["order"])]
                    links.append([stream, edges])
                feedback = flow_edge_prompt(links, read(d / "F2/report.json"))
            if name == "neighbors":
                feedback = transitions_prompt(transitions(evidence))
            write(dest / "observations.json", evidence)
            with record_model_calls(dest) as calls:
                s = call_mllm_vision(
                    link_regions_prompt(evidence, feedback, read(d / "assets.json")),
                    scans,
                    cfg,
                    lossless=True,
                    max_tokens=3200,
                )
            write(dest / "ledger.json", calls)
            if not s:
                raise RuntimeError("Vision failed")
            write(
                dest / "answer.json",
                json.loads(s.strip().removeprefix("```json").removesuffix("```")),
            )
            print(i, name, flush=True)
