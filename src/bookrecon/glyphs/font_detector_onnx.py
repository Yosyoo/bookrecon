"""Deterministic local ONNX CJK font-family, script-class, and weight classifier.

Wraps the MIT-licensed `YuzuMarker.FontDetection` ONNX model (6,150 CJK/Latin typefaces)
for millisecond-scale, 100%-deterministic per-role and per-line typeface classification on
300-DPI scanned line crops — with graceful fallback when local weights are absent.

Model directory search order:
  1. `BOOKRECON_FONT_ONNX_DIR` environment variable
  2. `./models/yuzumarker-font-detection/`
  3. `<package_root>/../../models/yuzumarker-font-detection/`
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel

ScriptClass = Literal["songti", "heiti", "kaiti", "fangsong"]
WeightClass = Literal["light", "regular", "bold"]
FontRoleName = Literal["body", "heading", "secondary", "fangsong"]

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_HEADING_PREFIX = re.compile(
    r"^(?:第[一二三四五六七八九十\d]+[章节篇]|[一二三四五六七八九十]+、|（[一二三四五六七八九十]）|定理|引理|推论|习\s*题)"
)
_RE_CAPTION_PREFIX = re.compile(r"^(?:图|表|Fig\.?|Table)\s*\d")
_RE_FOOTNOTE_PREFIX = re.compile(r"^[①②③④⑤⑥⑦⑧⑨⑩]")
_RE_SOURCE_NOTE_PREFIX = re.compile(r"^(?:资料来源|数据来源|来源|注)\s*[:：]")

_NUM_FONT_CLASSES = 6150


class LineFontPrediction(BaseModel):
    script_class: ScriptClass = "songti"
    weight_class: WeightClass = "regular"
    confidence: float = 0.0
    top_font_name: str = ""


class RoleScriptVote(BaseModel):
    role: str
    script_class: ScriptClass = "songti"
    weight_class: WeightClass = "regular"
    confidence: float = 0.0
    sample_count: int = 0
    top_fonts: list[str] = []


def classify_font_label(font_path: str, serif_flag: bool) -> tuple[ScriptClass, WeightClass]:
    """Map a raw typeface filename from the 6,150-font catalog to `(script_class, weight_class)`."""
    s = font_path.lower()
    # 1. Script class (check Fangsong and Kaiti before Songti/Heiti to avoid substring collisions)
    script: ScriptClass
    if (
        any(k in s for k in ("fangsong", "仿宋", "fzfs", "fandolfang", "stfang", "fs_gb", "fang_"))
        and "kai" not in s
        and "hei" not in s
    ):
        script = "fangsong"
    elif any(k in s for k in ("kai", "楷", "fzkt", "stkaiti", "biau", "kaiti", "wenkai", "标楷", "行楷", "魏碑")):
        script = "kaiti"
    elif any(
        k in s
        for k in (
            "song",
            "明",
            "ming",
            "serif",
            "宋体",
            "书宋",
            "报宋",
            "标宋",
            "fzss",
            "fzbs",
            "fzxs",
            "simsun",
            "nsimsun",
            "pming",
            "mincho",
        )
    ):
        script = "songti"
    elif any(
        k in s
        for k in (
            "hei",
            "黑",
            "sans",
            "gothic",
            "ゴシック",
            "kaku",
            "maru",
            "圆",
            "yuan",
            "fzht",
            "fzlt",
            "fzzy",
            "simhei",
            "yahei",
            "pingfang",
            "dengxian",
            "等线",
            "幼圆",
        )
    ):
        script = "heiti"
    else:
        script = "songti" if serif_flag else "heiti"

    # 2. Weight class from filename tokens
    if any(
        k in s
        for k in (
            "extralight",
            "ultralight",
            "thin",
            "light",
            "细",
            "纤",
            "w1",
            "w2",
            "w3",
            "-el",
            "-l.",
        )
    ):
        weight: WeightClass = "light"
    elif any(
        k in s
        for k in (
            "heavy",
            "black",
            "extrabold",
            "semibold",
            "demibold",
            "bold",
            "粗",
            "中黑",
            "大黑",
            "w6",
            "w7",
            "w8",
            "w9",
            "-b.",
            "-eb",
            "-h.",
        )
    ):
        weight = "bold"
    else:
        weight = "regular"

    return script, weight


def script_to_font_role(script: ScriptClass, body_script: ScriptClass = "songti") -> FontRoleName:
    """Convert an objective CJK script class into our locked theme `FontRole`."""
    if script == body_script:
        return "body"
    if script == "heiti":
        return "heading"
    if script == "kaiti":
        return "secondary"
    if script == "fangsong":
        return "fangsong"
    return "body"


def _prep_line_tensor(crop_gray: np.ndarray) -> np.ndarray:
    """Pack a scanned line crop into an aspect-ratio-preserving 512x512 RGB [0, 1] NCHW tensor.

    Long horizontal lines are sliced into up to 3 stacked chunks on a clean white square canvas
    (matching the square multi-line aspect ratio seen during `YuzuMarker.FontDetection` training).
    """
    h, w = crop_gray.shape[:2]
    h = max(1, h)
    w = max(1, w)
    chunk_w = max(h * 3, min(w, int(h * 4.5)))
    chunks: list[np.ndarray] = []
    for x in range(0, w, chunk_w):
        ch = crop_gray[:, x : min(w, x + chunk_w)]
        if ch.shape[1] >= max(8, int(h * 1.1)) and int((ch < 190).sum()) > 16:
            chunks.append(ch)
        if len(chunks) >= 3:
            break
    if not chunks:
        chunks = [crop_gray]

    cw = max(c.shape[1] for c in chunks)
    gap = max(6, int(h * 0.45))
    tot_h = len(chunks) * h + (len(chunks) - 1) * gap
    side = max(tot_h, cw) + 24
    canvas = np.full((side, side), 255, dtype=np.uint8)
    y_cur = (side - tot_h) // 2
    for c in chunks:
        x0 = (side - c.shape[1]) // 2
        canvas[y_cur : y_cur + c.shape[0], x0 : x0 + c.shape[1]] = c
        y_cur += h + gap

    pil = Image.fromarray(canvas).convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    return arr.transpose(2, 0, 1)


def _find_model_dir() -> Path | None:
    """Locate `models/yuzumarker-font-detection` containing `font-detector.onnx` + `font-labels-ex.json`."""
    if "BOOKRECON_FONT_ONNX_DIR" in os.environ:
        env_dir = os.environ["BOOKRECON_FONT_ONNX_DIR"].strip()
        if not env_dir:
            return None
        d = Path(env_dir)
        return d if ((d / "font-detector.onnx").is_file() and (d / "font-labels-ex.json").is_file()) else None
    candidates = [
        Path.cwd() / "models" / "yuzumarker-font-detection",
        Path(__file__).resolve().parents[3] / "models" / "yuzumarker-font-detection",
    ]
    for d in candidates:
        if (d / "font-detector.onnx").is_file() and (d / "font-labels-ex.json").is_file():
            return d
    return None


class ONNXFontDetector:
    """Thread-safe CPU ONNX runtime wrapper for deterministic CJK font classification."""

    def __init__(self, model_dir: Path) -> None:
        import onnxruntime as ort

        self.model_dir = model_dir
        self._sess = ort.InferenceSession(
            str(model_dir / "font-detector.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._sess.get_inputs()[0].name
        raw_labels = json.loads((model_dir / "font-labels-ex.json").read_text(encoding="utf-8"))
        self._labels: list[tuple[str, ScriptClass, WeightClass]] = [
            (
                str(ent.get("path", "")).split("/")[-1],
                *classify_font_label(str(ent.get("path", "")), bool(ent.get("serif", False))),
            )
            for ent in raw_labels
        ]

    def predict_batch(self, crops: list[np.ndarray], batch_size: int = 8) -> list[LineFontPrediction]:
        """Classify a batch of grayscale line crops into `(script_class, weight_class, confidence)`."""
        if not crops:
            return []
        preds: list[LineFontPrediction] = []
        n_cls = min(_NUM_FONT_CLASSES, len(self._labels))
        for start in range(0, len(crops), max(1, batch_size)):
            chunk = crops[start : start + batch_size]
            batch = np.stack([_prep_line_tensor(c) for c in chunk], axis=0)
            out = self._sess.run(None, {self._input_name: batch})[0]
            for row in out:
                logits = row[:n_cls]
                ex = np.exp(logits - float(logits.max()))
                probs = ex / float(ex.sum())
                top_idx = np.argsort(-logits)[:10]
                script_scores: dict[ScriptClass, float] = {}
                weight_scores: dict[WeightClass, float] = {}
                for rank, idx in enumerate(top_idx):
                    _fname, sc, wt = self._labels[int(idx)]
                    p = float(probs[int(idx)])
                    script_scores[sc] = script_scores.get(sc, 0.0) + p
                    if rank < 5:
                        weight_scores[wt] = weight_scores.get(wt, 0.0) + p
                best_sc = max(script_scores.items(), key=lambda kv: kv[1])[0]
                best_wt = max(weight_scores.items(), key=lambda kv: kv[1])[0]
                top_name = self._labels[int(top_idx[0])][0]
                preds.append(
                    LineFontPrediction(
                        script_class=best_sc,
                        weight_class=best_wt,
                        confidence=round(float(script_scores[best_sc]), 4),
                        top_font_name=top_name,
                    )
                )
        return preds


@lru_cache(maxsize=1)
def get_onnx_font_detector() -> ONNXFontDetector | None:
    """Return a cached `ONNXFontDetector` singleton, or `None` if ONNX runtime/weights are unavailable."""
    model_dir = _find_model_dir()
    if model_dir is None:
        return None
    try:
        return ONNXFontDetector(model_dir)
    except Exception:  # noqa: BLE001
        return None


def _crop_bbox_bp(scan_gray: np.ndarray, pw: float, ph: float, sb: list[float], pad_bp: float = 3.0) -> np.ndarray | None:
    sh, sw = scan_gray.shape[:2]
    if pw <= 1.0 or ph <= 1.0 or sh < 16 or sw < 16:
        return None
    sx, sy = sw / pw, sh / ph
    x0 = max(0, int((float(sb[0]) - pad_bp) * sx))
    y0 = max(0, int((float(sb[1]) - pad_bp) * sy))
    x1 = min(sw, int((float(sb[2]) + pad_bp) * sx))
    y1 = min(sh, int((float(sb[3]) + pad_bp) * sy))
    if (x1 - x0) < 16 or (y1 - y0) < 10:
        return None
    return scan_gray[y0:y1, x0:x1]


def _match_layout_role(sb: list[float], page_layout_boxes: list[dict[str, Any]] | None) -> str | None:
    """Return the dominant PP-DocLayoutV3 semantic role overlapping line bbox `sb` (IoA >= 0.40)."""
    if not page_layout_boxes:
        return None
    lx0, ly0, lx1, ly1 = (float(v) for v in sb)
    l_area = max(1.0, (lx1 - lx0) * (ly1 - ly0))
    best_role: str | None = None
    best_ov = 0.40
    for box in page_layout_boxes:
        bb = box.get("bbox_bp")
        if not bb or len(bb) != 4:
            continue
        ix0, iy0 = max(lx0, float(bb[0])), max(ly0, float(bb[1]))
        ix1, iy1 = min(lx1, float(bb[2])), min(ly1, float(bb[3]))
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        ov = ((ix1 - ix0) * (iy1 - iy0)) / l_area
        if ov >= best_ov:
            best_ov = ov
            best_role = str(box.get("role") or box.get("label") or "")
    return best_role


def classify_book_role_scripts_onnx(
    program: Any,
    scan_grays: dict[int, np.ndarray],
    *,
    max_per_role: int = 6,
    layout_boxes_by_page: dict[int, list[dict[str, Any]]] | None = None,
) -> dict[str, RoleScriptVote]:
    """Deterministically vote book-wide script & weight classes for every visual role via ONNX."""
    det = get_onnx_font_detector()
    if det is None:
        return {}

    role_crops: dict[str, list[np.ndarray]] = {
        "body": [],
        "heading": [],
        "header": [],
        "caption": [],
        "footnote": [],
        "source_note": [],
        "quote": [],
    }

    for pg in program.content.get("pages", []):
        pnum = int(pg["page_number"])
        scan_g = scan_grays.get(pnum)
        if scan_g is None:
            continue
        pw = float(pg.get("width_bp", 420.0))
        ph = float(pg.get("height_bp", 595.0))
        lines = pg.get("lines", []) or []

        # Estimate page body left margin for indented quote sampling
        body_x0s = [
            float(ln["source_bbox_bp"][0])
            for ln in lines
            if ln.get("source_bbox_bp")
            and len(ln["source_bbox_bp"]) == 4
            and 0.10 * ph <= float(ln["source_bbox_bp"][1]) <= 0.86 * ph
            and (float(ln["source_bbox_bp"][2]) - float(ln["source_bbox_bp"][0])) >= 0.45 * pw
            and str(ln.get("style_id", "body")) == "body"
        ]
        pg_body_x0 = float(np.percentile(body_x0s, 15)) if body_x0s else 0.12 * pw

        for ln in lines:
            txt = str(ln.get("text", "")).strip()
            sb = ln.get("source_bbox_bp")
            if not txt or not sb or len(sb) != 4:
                continue
            bx0, by0, bx1, by1 = (float(v) for v in sb)
            bw, bh = bx1 - bx0, by1 - by0
            if bw < 28.0 or bh < 5.5 or bh > 45.0:
                continue
            cjk_cnt = len(_RE_CJK.findall(txt))
            if cjk_cnt < 2:
                continue
            role = str(ln.get("style_id", "body"))
            is_math = bool(ln.get("is_formula")) or ("$" in txt)
            lay_role = _match_layout_role(
                sb,
                layout_boxes_by_page.get(pnum) if layout_boxes_by_page else None,
            )
            if lay_role == "stamp_or_seal":
                continue
            in_header = lay_role == "header" or role == "header" or by0 < 0.095 * ph
            in_footer = lay_role in ("footer", "folio") or role == "folio" or by0 > 0.915 * ph
            in_body = (not in_header) and (not in_footer)

            target_role: str | None = None
            if in_header and cjk_cnt >= 4:
                target_role = "header"
            elif in_body and (lay_role == "source_note" or _RE_SOURCE_NOTE_PREFIX.match(txt)) and cjk_cnt >= 5:
                target_role = "source_note"
            elif (
                in_body
                and (lay_role == "footnote" or _RE_FOOTNOTE_PREFIX.match(txt) or role in ("footnote", "secondary_1"))
                and cjk_cnt >= 6
            ):
                target_role = "footnote"
            elif in_body and (lay_role == "caption" or _RE_CAPTION_PREFIX.match(txt)) and cjk_cnt >= 2:
                target_role = "caption"
            elif (
                in_body
                and not is_math
                and (
                    lay_role == "title"
                    or role in ("heading", "chapter", "section", "subsection")
                    or _RE_HEADING_PREFIX.match(txt)
                )
                and cjk_cnt >= 3
            ):
                target_role = "heading"
            elif (
                in_body
                and not is_math
                and cjk_cnt >= 10
                and (role in ("quote", "secondary_2") or (bx0 >= pg_body_x0 + 14.0 and bw >= 0.45 * pw))
            ):
                target_role = "quote"
            elif in_body and role == "body" and not is_math and cjk_cnt >= 12 and bw >= 0.50 * pw:
                target_role = "body"

            if target_role is not None and len(role_crops[target_role]) < max_per_role:
                crop = _crop_bbox_bp(scan_g, pw, ph, sb)
                if crop is not None:
                    role_crops[target_role].append(crop)

        for nt in pg.get("nontext_blocks", []) or []:
            if len(role_crops["caption"]) >= max_per_role:
                break
            cb = nt.get("caption_bbox_bp")
            cap_txt = str(nt.get("caption", "") or "").strip()
            if cb and len(cb) == 4 and len(_RE_CJK.findall(cap_txt)) >= 2:
                crop = _crop_bbox_bp(scan_g, pw, ph, cb, pad_bp=2.5)
                if crop is not None:
                    role_crops["caption"].append(crop)

    # Whole-book exemplar supplementation: when `layout_boxes_by_page` includes additional whole-book
    # exemplar pages beyond `program.content["pages"]`, harvest their PP-DocLayoutV3 visual role crops
    # (especially `title`, `header`, `footnote`, `source_note`, `caption`) so small or table/TOC-heavy
    # target slices still vote heading/role fonts accurately across the whole book!
    if layout_boxes_by_page:
        prog_pnums = {int(pg["page_number"]) for pg in program.content.get("pages", [])}
        ref_pw = float(
            next((pg.get("width_bp", 420.0) for pg in program.content.get("pages", []) if pg.get("width_bp")), 420.0)
        )
        ref_ph = float(
            next((pg.get("height_bp", 595.0) for pg in program.content.get("pages", []) if pg.get("height_bp")), 595.0)
        )
        _lay_to_font_role = {
            "title": "heading",
            "header": "header",
            "footnote": "footnote",
            "source_note": "source_note",
            "caption": "caption",
        }
        for ex_pnum, lboxes in sorted(layout_boxes_by_page.items()):
            if ex_pnum in prog_pnums:
                continue
            ex_g = scan_grays.get(ex_pnum)
            if ex_g is None or ex_g.size == 0:
                continue
            for lb in lboxes:
                f_role = _lay_to_font_role.get(str(lb.get("role") or ""))
                if f_role is None or len(role_crops[f_role]) >= max_per_role:
                    continue
                bb = lb.get("bbox_bp")
                if not bb or len(bb) != 4:
                    continue
                bw, bh = float(bb[2]) - float(bb[0]), float(bb[3]) - float(bb[1])
                if bw < 32.0 or bh < 6.0 or bh > 44.0:
                    continue
                # For heading/header boxes, prefer clean single-line strips (`bh <= 28pt`) so ONNX sees crisp glyphs
                if f_role in ("heading", "header") and bh > 28.0:
                    continue
                crop = _crop_bbox_bp(ex_g, ref_pw, ref_ph, bb, pad_bp=2.5)
                if crop is not None:
                    role_crops[f_role].append(crop)

    flat_roles: list[str] = []
    flat_crops: list[np.ndarray] = []
    for r_name, c_list in role_crops.items():
        for c in c_list:
            flat_roles.append(r_name)
            flat_crops.append(c)

    if not flat_crops:
        return {}

    preds = det.predict_batch(flat_crops, batch_size=8)
    grouped: dict[str, list[LineFontPrediction]] = {}
    for r_name, pred in zip(flat_roles, preds):
        grouped.setdefault(r_name, []).append(pred)

    votes: dict[str, RoleScriptVote] = {}
    for r_name, plist in grouped.items():
        sc_weights: dict[ScriptClass, float] = {}
        wt_counts: Counter[WeightClass] = Counter()
        for p in plist:
            sc_weights[p.script_class] = sc_weights.get(p.script_class, 0.0) + max(0.1, p.confidence)
            wt_counts[p.weight_class] += 1
        win_sc = max(sc_weights.items(), key=lambda kv: kv[1])[0]
        win_wt = wt_counts.most_common(1)[0][0]
        matching = [p for p in plist if p.script_class == win_sc]
        mean_conf = sum(p.confidence for p in matching) / max(len(plist), 1)
        votes[r_name] = RoleScriptVote(
            role=r_name,
            script_class=win_sc,
            weight_class=win_wt,
            confidence=round(mean_conf, 4),
            sample_count=len(plist),
            top_fonts=[p.top_font_name for p in matching[:3]],
        )
    return votes


def classify_page_lines_onnx(
    prog_page: dict[str, Any],
    scan_gray: np.ndarray,
) -> dict[int, LineFontPrediction]:
    """Classify every CJK-bearing non-formula line on a single page (indexed by line position in `lines`)."""
    det = get_onnx_font_detector()
    if det is None or scan_gray is None:
        return {}
    pw = float(prog_page.get("width_bp", 420.0))
    ph = float(prog_page.get("height_bp", 595.0))
    indices: list[int] = []
    crops: list[np.ndarray] = []
    for idx, ln in enumerate(prog_page.get("lines", []) or []):
        txt = str(ln.get("text", "")).strip()
        sb = ln.get("source_bbox_bp")
        if not txt or not sb or len(sb) != 4 or ln.get("is_formula"):
            continue
        if len(_RE_CJK.findall(txt)) < 3:
            continue
        crop = _crop_bbox_bp(scan_gray, pw, ph, sb)
        if crop is not None:
            indices.append(idx)
            crops.append(crop)
    if not crops:
        return {}
    preds = det.predict_batch(crops, batch_size=8)
    return dict(zip(indices, preds))
