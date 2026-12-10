"""Deterministic CPU ONNX Mathematical Formula Recognizer (`PP-FormulaNet_plus-M` / `-S`).

Runs pure `onnxruntime` CPU inference (~200–650 ms per display formula, zero GPU, zero API cost)
on `PP-DocLayoutV3` `display_formula` crops to supply high-accuracy LaTeX reference transcriptions
(including exact multi-line breaks `\\\\`) to Stage 2 semantic composition.

Graceful offline fallback: if local ONNX weights are absent (or `BOOKRECON_FORMULA_ONNX_DIR=""`),
`get_onnx_formula_recognizer()` returns `None` and the pipeline falls back cleanly to VLM-only math reading.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel

_INPUT_SIZE = 384
_MEAN = 0.7931
_STD = 0.1738


class RecognizedFormula(BaseModel):
    """Single recognized display equation mapped back to page points (bp)."""

    bbox_bp: tuple[float, float, float, float]
    latex: str
    score: float = 1.0


def _find_formula_model_dir() -> Path | None:
    """Locate local `PP-FormulaNet` ONNX directory containing `.onnx` + `tokenizer.json` (or `inference.yml`)."""
    if "BOOKRECON_FORMULA_ONNX_DIR" in os.environ:
        env_dir = os.environ["BOOKRECON_FORMULA_ONNX_DIR"].strip()
        if not env_dir:
            return None
        d = Path(env_dir)
        return d if _is_valid_formula_dir(d) else None

    repo_root = Path(__file__).resolve().parents[3]
    for sub in ("pp-formulanet-plus-m", "pp-formulanet-plus-s"):
        for base in (Path.cwd() / "models", repo_root / "models"):
            cand = base / sub
            if _is_valid_formula_dir(cand):
                return cand
    return None


def _is_valid_formula_dir(d: Path) -> bool:
    if not d.is_dir():
        return False
    has_onnx = any(d.glob("pp_formulanet*.onnx"))
    has_tok = (d / "tokenizer.json").is_file() or (d / "inference.yml").is_file()
    return has_onnx and has_tok


def _load_id2tok(model_dir: Path) -> dict[int, str]:
    tok_json = model_dir / "tokenizer.json"
    if tok_json.is_file():
        ft = json.loads(tok_json.read_text(encoding="utf-8"))
    else:
        import yaml

        cfg = yaml.safe_load((model_dir / "inference.yml").read_text(encoding="utf-8"))
        ft = cfg["PostProcess"]["character_dict"]["fast_tokenizer_file"]
        try:
            tok_json.write_text(json.dumps(ft, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
    vocab = ft["model"]["vocab"]
    if isinstance(vocab, dict):
        id2tok = {int(v): str(k) for k, v in vocab.items()}
    else:
        id2tok = {i: str(item[0]) for i, item in enumerate(vocab)}
    for at in ft.get("added_tokens", []):
        id2tok[int(at["id"])] = str(at["content"])
    return id2tok


def prep_formula_tensor(crop_gray: np.ndarray, size: int = _INPUT_SIZE) -> np.ndarray:
    """Official `UniMERNetImgDecode` + `UniMERNetTestTransform` black-padded `[1, 1, 384, 384]` tensor."""
    img = Image.fromarray(crop_gray).convert("RGB")
    data = np.asarray(img.convert("L"), dtype=np.float32)
    mn, mx = float(data.min()), float(data.max())
    if mx > mn:
        norm = (data - mn) / (mx - mn) * 255.0
        coords = cv2.findNonZero((255 * (norm < 200.0)).astype(np.uint8))
        if coords is not None:
            a, b, w, h = cv2.boundingRect(coords)
            if w > 0 and h > 0:
                img = img.crop((a, b, a + w, b + h))
    w, h = img.size
    if w > 0 and h > 0:
        short, long = (w, h) if w <= h else (h, w)
        nw, nh = (size, max(1, int(size * long / max(short, 1)))) if w <= h else (max(1, int(size * long / max(short, 1))), size)
        img = img.resize((nw, nh), resample=Image.Resampling.BILINEAR)
        img.thumbnail((size, size))
    dw = max(0, size - img.width)
    dh = max(0, size - img.height)
    pw, ph = dw // 2, dh // 2
    padded = np.asarray(ImageOps.expand(img, (pw, ph, dw - pw, dh - ph)), dtype=np.float32)
    arr = (padded / 255.0 - _MEAN) / _STD
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    return gray[None, None, :, :].astype(np.float32)


def _decode_formula_tokens(token_ids: np.ndarray, id2tok: dict[int, str]) -> str:
    toks: list[str] = []
    for raw_id in token_ids:
        tid = int(raw_id)
        if tid == 2:  # </s>
            break
        if tid in (0, 1):  # <s>, <pad>
            continue
        toks.append(id2tok.get(tid, ""))
    latex = "".join(toks).replace("Ġ", " ").replace("▁", " ").strip()
    latex = re.sub(r"\s{2,}", " ", latex)
    return latex


class ONNXFormulaRecognizer:
    """Thread-safe CPU ONNX runtime wrapper for `PP-FormulaNet_plus` LaTeX recognition."""

    def __init__(self, model_dir: Path, threads: int = 4) -> None:
        import onnxruntime as ort

        self.model_dir = model_dir
        onnx_path = next(model_dir.glob("pp_formulanet*.onnx"))
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self._input_name = self._sess.get_inputs()[0].name
        self._id2tok = _load_id2tok(model_dir)

    def recognize_crop(self, crop_gray: np.ndarray) -> str:
        """Recognize one grayscale formula crop into a clean LaTeX string."""
        if crop_gray.size == 0 or min(crop_gray.shape[:2]) < 8:
            return ""
        tensor = prep_formula_tensor(crop_gray)
        out = self._sess.run(None, {self._input_name: tensor})[0]
        if out is None or len(out) == 0:
            return ""
        return _decode_formula_tokens(out[0], self._id2tok)


@lru_cache(maxsize=1)
def get_onnx_formula_recognizer() -> ONNXFormulaRecognizer | None:
    """Return cached `ONNXFormulaRecognizer` singleton, or `None` cleanly if weights/runtime are absent."""
    model_dir = _find_formula_model_dir()
    if model_dir is None:
        return None
    try:
        return ONNXFormulaRecognizer(model_dir)
    except Exception:  # noqa: BLE001
        return None


def recognize_page_display_formulas_onnx(
    scan_gray: np.ndarray,
    layout_boxes_bp: list[dict[str, Any]],
    pw_bp: float,
    ph_bp: float,
    *,
    max_formulas: int = 24,
) -> list[RecognizedFormula]:
    """Run local `PP-FormulaNet+` ONNX on all `display_formula` regions detected by `PP-DocLayoutV3`."""
    rec = get_onnx_formula_recognizer()
    if rec is None or not layout_boxes_bp:
        return []
    sh, sw = scan_gray.shape[:2]
    if pw_bp <= 1.0 or ph_bp <= 1.0 or sh < 16 or sw < 16:
        return []
    sx, sy = sw / pw_bp, sh / ph_bp

    formula_boxes = [
        b
        for b in layout_boxes_bp
        if str(b.get("label", "")) == "display_formula"
        and b.get("bbox_bp")
        and len(b["bbox_bp"]) == 4
    ]
    formula_boxes.sort(key=lambda b: (float(b["bbox_bp"][1]), float(b["bbox_bp"][0])))

    results: list[RecognizedFormula] = []
    for b in formula_boxes[:max_formulas]:
        bx0, by0, bx1, by1 = (float(v) for v in b["bbox_bp"])
        x0 = max(0, int((bx0 - 2.0) * sx))
        y0 = max(0, int((by0 - 2.0) * sy))
        x1 = min(sw, int((bx1 + 2.0) * sx))
        y1 = min(sh, int((by1 + 2.0) * sy))
        if (x1 - x0) < 16 or (y1 - y0) < 10:
            continue
        crop = scan_gray[y0:y1, x0:x1]
        try:
            latex = rec.recognize_crop(crop)
        except Exception:  # noqa: BLE001
            latex = ""
        if latex:
            results.append(
                RecognizedFormula(
                    bbox_bp=(round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)),
                    latex=latex,
                    score=round(float(b.get("score", 1.0)), 4),
                )
            )
    return results
