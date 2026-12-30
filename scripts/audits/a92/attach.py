"""Resolve nonlocal references using the scans and all pages of the proof."""

import json
import sys
from pathlib import Path

import pypdfium2 as pdfium

from bookrecon.cli import _load_config
from bookrecon.harness.prompts import attachment_prompt
from bookrecon.ir.ocr_flow import check_links
from bookrecon.vlm_client import call_mllm_vision, record_model_calls

from .scan import read, write


def attach(d, ns):
    cfg = _load_config(Path("configs/vision-probe.yaml")).vlm
    folder = d / "proof-review"
    images = [d / str(n) / "scan.png" for n in ns]
    rows = [read(p.parent / "ocr.json")["rows"] for p in images]
    items = read(folder / "items.json")
    groups = []
    for i, b in enumerate(items):
        coords = [rows[j][k - 1] for j, k, _ in b["rows"]]
        box = [fun(r[t] for r in coords) for t, fun in enumerate((min, min, max, max))]
        groups.append([i, b["rows"][0][0], b["role"], box, "".join(r[4] for r in coords)])
    with pdfium.PdfDocument(folder / "flow.pdf") as pdf:
        for j, p in enumerate(pdf):
            png = folder / f"trial-{j}.png"
            p.render(scale=1.8).to_pil().save(png)
            images.append(png)
    for attempt in range(2):
        dest = d / f"links-flow-{attempt}"
        dest.mkdir(mode=0o700)
        with record_model_calls(dest) as calls:
            raw = call_mllm_vision(
                attachment_prompt(groups), images, cfg, lossless=True, max_tokens=2000
            )
        write(dest / "ledger.json", calls)
        if not raw:
            raise RuntimeError("Vision unavailable")
        try:
            ans = json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
            check_links(ans, items)
        except (KeyError, ValueError, TypeError, IndexError):
            continue
        write(d / "links.json", ans)
        return
    raise RuntimeError("Invalid links")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for k, m in read(root / "split.json").items():
        if not (root / k / "links.json").exists():
            attach(root / k, m["target"])
