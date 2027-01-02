"""Order-reversed, blind live type comparisons and Pareto candidate visual arbitration."""

import json

import cv2
import numpy as np
import pypdfium2 as pdfium

from bookrecon.glyphs.font_catalog import typst_family_name
from bookrecon.harness.prompts import candidate_arbitration_prompt, type_ballot_prompt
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


def _parse_pick(raw, order):
    if not raw:
        return None
    try:
        cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        result = json.loads(cleaned)
        pick = result.get("pick") if isinstance(result, dict) else None
    except ValueError:
        return None
    return order[pick - 1] if type(pick) is int and 1 <= pick <= len(order) else None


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
        picks.append(_parse_pick(raw, order))
    winner = choices[picks[0]] if picks[0] is not None and picks[0] == picks[1] else None
    write(out / "decision.json", {"indices": picks, "selected": winner, "accepted": False})
    return winner


def _banner_label(img_bgr, label):
    """Prepend a neutral high-contrast banner header so each blind crop carries its own slot ID."""
    _h, w = img_bgr.shape[:2]
    bar_h = 40
    bar = np.full((bar_h, w, 3), 245, dtype=np.uint8)
    cv2.line(bar, (0, bar_h - 2), (w, bar_h - 2), (40, 40, 40), 2)
    cv2.putText(
        bar,
        label,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (15, 15, 15),
        2,
        cv2.LINE_AA,
    )
    return np.vstack([bar, img_bgr])


def _crop_frame_pdf(pdf_bytes, box, scale=2.5):
    with pdfium.PdfDocument(pdf_bytes) as doc:
        page = np.array(doc[0].render(scale=scale).to_pil().convert("RGB"))
    x, y, r, b = box
    h, w = page.shape[:2]
    x0 = max(0, round(x * scale))
    y0 = max(0, round(y * scale))
    x1 = min(w, round(r * scale))
    y1 = min(h, round(b * scale))
    return page[y0:y1, x0:x1], (w, h)


def arbitrate_candidates(page, challengers, cfg, out):
    """Run order-reversed blind visual arbitration across optimized Pareto challengers.

    challengers is a list of dicts:
      {"style": Style, "pdf_bytes": bytes, "summary": dict}
    Crops the largest active body frame at 2.5x scale so stroke terminals, weight,
    punctuation spacing, and line breaks are directly comparable at native detail.
    Returns the unanimously chosen challenger dict, or None on abstention/disagreement.
    """
    if len(challengers) < 2 or cfg is None:
        return None
    out.mkdir(parents=True, exist_ok=True)
    # Pick the largest active body frame on this page as the matched comparison window.
    target_key = max(
        page.frames,
        key=lambda k: (page.bounds[k][2] - page.bounds[k][0])
        * (page.bounds[k][3] - page.bounds[k][1]),
    )
    box = list(page.bounds[target_key])
    # Cap height to ~260 pt around the top/middle of the frame so glyphs remain high-res.
    if box[3] - box[1] > 260:
        box[3] = box[1] + 260
    views = []
    view_bgrs = []
    ref_size = None
    for j, item in enumerate(challengers):
        crop, page_wh = _crop_frame_pdf(item["pdf_bytes"], box, scale=2.5)
        ref_size = page_wh
        bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        path = out / f"cand-{j}.png"
        cv2.imwrite(str(path), bgr)
        views.append(path)
        view_bgrs.append(bgr)
    scan_bgr = cv2.imread(str(page.d / "scan.png"))
    scan_scaled = cv2.resize(scan_bgr, ref_size, interpolation=cv2.INTER_AREA)
    x0 = max(0, round(box[0] * 2.5))
    y0 = max(0, round(box[1] * 2.5))
    x1 = min(ref_size[0], round(box[2] * 2.5))
    y1 = min(ref_size[1], round(box[3] * 2.5))
    scan_crop = scan_scaled[y0:y1, x0:x1]
    scan_path = out / "scan-crop.png"
    cv2.imwrite(str(scan_path), scan_crop)
    labeled_scan = out / "scan-labeled.png"
    cv2.imwrite(str(labeled_scan), _banner_label(scan_crop, "SCAN"))

    write(
        out / "options.json",
        {
            "frame": target_key,
            "box_pt": box,
            "challengers": [item["summary"] for item in challengers],
        },
    )
    picks = []
    for label, order in [
        ("first", list(range(len(views)))),
        ("reverse", list(reversed(range(len(views))))),
    ]:
        round_dir = out / label
        round_dir.mkdir(parents=True, exist_ok=True)
        labeled_views = []
        for slot_num, idx in enumerate(order, start=1):
            p_slot = round_dir / f"candidate-{slot_num}.png"
            cv2.imwrite(str(p_slot), _banner_label(view_bgrs[idx], f"CANDIDATE {slot_num}"))
            labeled_views.append(p_slot)
        with record_model_calls(round_dir) as ledger:
            raw = call_mllm_vision(
                candidate_arbitration_prompt(len(views)),
                [labeled_scan, *labeled_views],
                cfg,
                lossless=True,
                max_tokens=500,
            )
        write(round_dir / "ledger.json", ledger)
        if not raw:
            picks.append(None)
            continue
        picks.append(_parse_pick(raw, order))
    winner_idx = picks[0] if picks[0] is not None and picks[0] == picks[1] else None
    write(
        out / "decision.json",
        {
            "indices": picks,
            "winner_index": winner_idx,
            "winner": challengers[winner_idx]["summary"] if winner_idx is not None else None,
            "accepted": False,
        },
    )
    return challengers[winner_idx] if winner_idx is not None else None
