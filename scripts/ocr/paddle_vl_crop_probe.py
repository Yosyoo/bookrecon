"""Replay the six historical crop measurements with the project recognition backend."""

import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import torch
from PIL import Image

from bookrecon.local_vl import LocalVL
from bookrecon.phrase_observe import local_reader

project = Path(__file__).resolve().parents[2]
root = project / "results/ocr/vl16-probe"
torch.set_num_threads(4)
reader = local_reader()
jobs = [(name, "OCR:") for name in ("math40", "math19", "math20", "social12")]
jobs += [("math40-formula", "Formula Recognition:"), ("math40", "Spotting:")]

with TemporaryDirectory() as cache:
    start = monotonic()
    engine = LocalVL(project / "models/PaddleOCR-VL-1.6", cache)
    report = {
        "model": engine.identity,
        "device": "cpu",
        "dtype": "float32",
        "machine": platform.machine(),
        "load_seconds": round(monotonic() - start, 2),
        "results": [],
    }
    for name, prompt in jobs:
        path = root / "crops" / (name + ".png")
        prior = reader(str(path), use_det=False, use_rec=True, use_cls=False)
        with Image.open(path) as im:
            start = monotonic()
            answer = engine.read(im, prompt)
        report["results"].append(
            {
                "sample": name,
                "task": prompt,
                "rapidocr_same_crop": prior.txts,
                "vl_raw": answer["raw"],
                "tokens": answer["tokens"],
                "seconds": round(monotonic() - start, 2),
            }
        )
(root / "replay.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
