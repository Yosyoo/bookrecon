"""Search unused whitespace independently for each overflowing text thread."""

import json

import typst

from ..a93.assist import build
from ..a93.render import compile_source


def solve(d, graph, evidence):
    streams = [s.model_dump() for s in graph.composition.streams]
    base = {"tight": 1 / 12, "normal": 0.25, "wide": 0.5}[graph.composition.width]
    active = {}
    trace = []
    best = {}

    def layout():
        return build(d, streams, evidence, base, graph=graph, reserve=active)

    for next_margin in (0.25, 0.5, 1, 1.5, 2, 3, 5, None):
        plan = layout()
        code = compile_source(d, plan, True, graph=graph, probe=True)
        values = json.loads(
            typst.query(
                code.encode(),
                "metadata",
                field="value",
                root=str(d.resolve()),
                font_paths=["fonts"],
            )
        )
        if len(values) != len(plan["streams"]):
            raise ValueError("missing Typst measurements")
        trace.append({"reserve": active.copy(), "remaining": values})
        active.clear()
        for key, remaining in values:
            if key not in best or remaining < best[key][0]:
                best[key] = (remaining, trace[-1]["reserve"].get(key, 0))
            active[key] = best[key][1] if not best[key][0] else next_margin
        if all(not v[0] for v in best.values()):
            break
    active = {k: v[1] for k, v in best.items()}
    return layout(), trace
