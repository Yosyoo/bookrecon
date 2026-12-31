"""Ask for one component edit and use fresh renders for rollback decisions."""

import json
import sys
from collections import Counter
from pathlib import Path

from bookrecon.cli import _load_config
from bookrecon.harness.prompts import compare_type_prompt, scope_tool, scoped_type_prompt
from bookrecon.vlm_client import call_mllm_vision, record_model_calls

from ..a92.scan import read, write
from .detail import detail
from .inverse import Page, optimize


def ask(d, cfg, name, prompt, a, b, tools=None):
    out = d / name
    with record_model_calls(out) as calls:
        raw = call_mllm_vision(
            prompt,
            [d / "scan.png", d / a / "render-000.png", d / b / "render-000.png"],
            cfg,
            tools=tools,
            lossless=True,
            max_tokens=1500,
        )
    write(out / "ledger.json", calls)
    if not raw:
        raise RuntimeError("no live visual decision")
    result = json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
    if tools:
        if (
            not isinstance(result, list)
            or len(result) != 1
            or result[0].get("name") != "select_component"
        ):
            raise ValueError("invalid tool selection")
        result = json.loads(result[0]["arguments"])
    if not isinstance(result, dict):
        raise TypeError("invalid response")
    write(out / "decision.json", result)
    return result


def edit(d, cfg):
    parent = "H20"
    plan = read(d / parent / "proposal.json")
    votes = read(d / "type-evidence.json")
    options = {}
    styles = {
        s["order"][0]: s["style"] for s in read(d / parent / "graph.json")["composition"]["streams"]
    }
    for stream in plan["streams"]:
        if stream["role"] not in ("heading", "caption", "running", "aside"):
            continue
        ids = [str(i) for p in stream["paragraphs"] for i in p]
        first = int(stream["frames"][0][1:])
        if styles[first] == "upright":
            continue
        records = [votes[i] for i in ids if i in votes]
        options[first] = [
            stream["role"],
            Counter(v["script_class"] for v in records),
            Counter(v["weight_class"] for v in records),
        ]
    if not options:
        return parent
    original = read(d / "baseline.json")["selected"]
    decision = ask(
        d, cfg, "scope", scoped_type_prompt(options), original, parent, scope_tool(options)
    )
    first = decision.get("first")
    if type(first) != int or (first and first not in options):
        raise ValueError("invalid scope")
    if first:
        page = Page(d, first, parent)
        proposed = optimize([page])
        write(d / "local-search.json", page.history)
        if proposed != page.origin:
            page.save(proposed, "H30")
            verdict = ask(d, cfg, "rollback", compare_type_prompt(), parent, "H30")
            crop_ok = detail(d, cfg)
            if crop_ok and verdict.get("keep") is True:
                return "H30"
    return parent


if __name__ == "__main__":
    root = Path(sys.argv[1])
    cfg = _load_config(Path("configs/vision-probe.yaml")).vlm
    for i in range(len(read(root / "split.json"))):
        d = root / str(i)
        if (d / "status.json").exists():
            continue
        try:
            chosen = edit(d, cfg)
        except (TypeError, ValueError) as exc:
            write(d / "rejected.json", str(exc))
            chosen = "H20"
        print(i, chosen, flush=True)
        write(
            d / "status.json",
            {"selected": chosen, "completed": True, "accepted": False, "reason": "diagnostic only"},
        )
