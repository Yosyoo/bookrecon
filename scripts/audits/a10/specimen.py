"""Test an independent font hypothesis using advances measured by Typst."""

import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import median

import typst

from bookrecon.cli import _load_config
from bookrecon.typst_engine.components import style_for
from bookrecon.typst_engine.literals import encode_typst_string_literal as quote

from ..a92.scan import read, write
from .detail import detail
from .inverse import Page
from .type_evidence import resolve


def estimate(page, first):
    votes = Counter((v["script_class"], v["weight_class"]) for v in page.votes)
    if not votes:
        return None
    script, weight = votes.most_common(1)[0][0]
    face = resolve(script, weight)
    if not face:
        return None
    candidate = replace(page.origin, weight=face[1], family=face[0], tracking=0)
    rows = read(page.d / "ocr.json")["rows"]
    style = candidate.wrap("it => {" + style_for(page.graph, first, explicit_weight=True) + "}")
    items = ",".join(quote(rows[i - 1][4]) for i in page.ids)
    code = f"#context {{ let apply = {style}; for s in ({items},) {{ metadata(measure(apply(text(s))).width.pt()) }} }}"
    advances = json.loads(
        typst.query(code.encode(), "metadata", field="value", font_paths=["fonts"])
    )
    ratios = [
        (rows[i - 1][2] - rows[i - 1][0]) / w
        for i, w in zip(page.ids, advances, strict=True)
        if w > 0
    ]
    if not ratios:
        return None
    scale = median(ratios)
    if not 0.65 <= scale <= 1.35:
        return None
    return replace(candidate, pt=candidate.pt * scale, pitch=candidate.pitch * scale)


def refine(d, cfg):
    first = read(d / "scope/decision.json")["first"]
    if not first:
        return
    page = Page(d, first, "H20")
    center = estimate(page, first)
    if not center:
        return
    choices = [center, replace(center, pt=center.pt * 0.98), replace(center, pt=center.pt * 1.02)]
    scores = [(page.test(s), i) for i, s in enumerate(choices)]
    usable = [(v, i) for v, i in scores if v is not None]
    write(d / "specimens.json", page.history)
    # A competing metric may reject an otherwise safe font. Audit the disagreement
    # without changing the selected trial or its acceptance status.
    if not usable:
        usable = [
            (step["loss"], i)
            for i, step in enumerate(page.history)
            if step.get("error") == "regression" and step["collisions"] <= page.start["collisions"]
        ]
    if usable:
        if (d / "H40").exists():
            raise FileExistsError(d / "H40")
        page.save(choices[min(usable)[1]], "H40")
        detail(d, cfg, "H40", "font-review")


if __name__ == "__main__":
    cfg = _load_config(Path("configs/vision-probe.yaml")).vlm
    for scope in sorted(Path(sys.argv[1]).glob("*/scope")):
        refine(scope.parent, cfg)
