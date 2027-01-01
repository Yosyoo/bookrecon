"""Order-reversed, blind live type comparisons on selected body streams."""

import json

import cv2
import numpy as np

from bookrecon.glyphs.font_catalog import typst_family_name
from bookrecon.harness.prompts import type_ballot_prompt
from bookrecon.solver.imprint import trimmed
from bookrecon.vlm_client import call_mllm_vision, record_model_calls

from ..a92.scan import read, write
from .faces import candidates, specimens


def shortlist(report, ids, default):
    options = candidates(report, ids)
    if not options:
        return []
    cutoff = 0.8 * max(o["n"] for o in options)
    eligible = [o for o in options if o["n"] >= cutoff]
    chosen = []
    for opt in eligible:
        if opt["family"] not in {v["family"] for v in chosen}:
            chosen.append(opt)
        if len(chosen) >= 3:
            break
    for opt in eligible:
        if (
            opt["family"].casefold() == default.casefold()
            and opt["weight"] == 400
            and opt not in chosen
        ):
            chosen.append(opt)
            break
    if len(chosen) < 4:
        chosen.extend([o for o in eligible if o not in chosen][: 4 - len(chosen)])
    return chosen


def panel(images):
    strips = []
    for a in images:
        image, _ = trimmed(a)
        w = round(image.shape[1] * 42 / image.shape[0])
        resized = cv2.resize(image, (w, 42), interpolation=cv2.INTER_LINEAR)
        strips.append(np.uint8(255 * (1 - resized)))
    sheet = np.full(
        (len(strips) * 60 + 12, min(1500, max(s.shape[1] for s in strips)) + 20), 255, np.uint8
    )
    for j, item in enumerate(strips):
        w = min(item.shape[1], 1500)
        sheet[12 + j * 60 : 54 + j * 60, 10 : 10 + w] = item[:, :w]
    return sheet


def vote(d, report, ids, cfg):
    out = d / "ballot"
    out.mkdir()
    theme = read(d / "theme.json")
    rows = read(d / "ocr.json")["rows"]
    choices = shortlist(report, ids, typst_family_name(theme["font"]))
    common = set(ids)
    for opt in choices:
        match = next(
            f
            for f in report
            if f["family"] == opt["family"] and f["weight"] == opt["weight"] and not f["italic"]
        )
        common.intersection_update(map(int, match["rows"]))
    selected = sorted(common, key=lambda i: (abs(len(rows[i - 1][4]) - 24), -rows[i - 1][5], i))[:4]
    if len(selected) < 2 or len(choices) < 2:
        write(out / "decision.json", {"selected": None, "reason": "insufficient shared samples"})
        return None
    observed = cv2.imread(str(d / "scan.png"), 0)
    scale = observed.shape[1] / read(d / "ocr.json")["size"][0]
    strips = []
    texts = []
    for i in selected:
        x, y, r, b, text, _ = rows[i - 1]
        strips.append(
            observed[round(y * scale) : round(b * scale), round(x * scale) : round(r * scale)]
        )
        texts.append(text)

    def save(name, items):
        path = out / f"{name}.png"
        if not cv2.imwrite(str(path), panel(items)):
            raise ValueError("missing type comparison")
        return path

    scan = save("source", strips)
    views = []
    for j, opt in enumerate(choices):
        samples = specimens(
            texts, opt["family"], opt["weight"], theme["pt"], out / f"{j}.pdf", project=True
        )
        views.append(save(j, [im for im, _, _ in samples]))
    write(out / "options.json", {"rows": selected, "choices": choices})
    picks = []
    for label, order in [
        ("first", list(range(len(views)))),
        ("reverse", list(reversed(range(len(views))))),
    ]:
        with record_model_calls(out / label) as ledger:
            raw = call_mllm_vision(
                type_ballot_prompt(len(views)),
                [scan, *[views[k] for k in order]],
                cfg,
                lossless=True,
                max_tokens=500,
            )
        write(out / label / "ledger.json", ledger)
        if not raw:
            raise RuntimeError("missing live type verdict")
        try:
            result = json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
            pick = result.get("pick") if isinstance(result, dict) else None
        except ValueError:
            pick = None
        picks.append(order[pick - 1] if type(pick) is int and 1 <= pick <= len(order) else None)
    winner = choices[picks[0]] if picks[0] is not None and picks[0] == picks[1] else None
    write(out / "decision.json", {"indices": picks, "selected": winner, "accepted": False})
    return winner
