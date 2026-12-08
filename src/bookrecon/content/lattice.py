"""Candidate lattice generation & forward-domain render-and-compare slot scorer (S5 / M4)."""

from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..forward.degrade import _subpixel_ink_spread
from ..glyphs.atlas import GlyphAtlas
from ..glyphs.retrieve import CandidateFont
from ..program import DegradationParams
from ..typeset.clreq import CharClass, classify_char

# Half-width <-> full-width punctuation pairs (NOTE: `.` is NOT hardcoded to `。` because Chinese STEM
# books use fullwidth solid dot `．` (U+FF0E) or `.` rather than hollow circle `。` (U+3002)!)
HALF_TO_FULL_PUNCT: dict[str, str] = {
    ":": "：",
    ",": "，",
    ";": "；",
    "?": "？",
    "!": "！",
    "(": "（",
    ")": "）",
    "-": "—",
}
FULL_TO_HALF_PUNCT: dict[str, str] = {v: k for k, v in HALF_TO_FULL_PUNCT.items()}
PERIOD_CHARS: frozenset[str] = frozenset({".", "．", "。"})

# Visual confusion groups for degraded Chinese book scans
_CONFUSION_GROUPS: tuple[str, ...] = (
    "日曰目田由甲申电白自百",
    "己已巳巴",
    "未末本木术禾",
    "人入八大太天夫央",
    "土士工干王玉主",
    "体休保呆",
    "版板饭返",
    "治冶始抬",
    "候侯",
    "辩辨瓣辫",
    "形型刊",
    "在左存右石",
    "间问闷闹闻",
    "字宇守安",
    "实买头卖",
    "设没投股段",
    "定实宜宝",
    "数教散敢",
    "理埋里",
    "页项须顺顶",
    "微徽征",
    "均匀构钩",
    "行衍衔",
    "度席座废",
    "规现观视",
    "模摸膜漠",
    "式试拭",
    "纸低抵底",
    "墨黑默",
    "排推描",
    "格络略路",
    "系紧累素",
    "统续读",
    "引张弘",
    "文丈义父",
    "注柱住往",
    "第弟递",
    "节艺草",
    "章童意音",
    "书韦事",
    "历厉厂广",
    "史吏更使便",
    "农衣表",
    "村材林",
    "民氏良",
    "社杜土",
    "会合全含",
    "组租粗祖",
    "织识职",
    "论伦轮",
    "研形并",
    "究空穷突",
    "分公八",
    "析折拆",
    "0Oo",
    "1lI|",
    "2Z",
    "5S",
    "8B",
    "的约的",
    "与写马",
    "为办力",
    "中申冲",
    "国固园因团",
    "义叉又",
    "化代伐",
    "成戒或我",
    "正止上",
    "则测侧",
    "明朗阴",
    "时村付对",
    "代伐化",
    "同向问周",
    "学字觉",
    "生主王",
    "和知种利",
    "地他她池",
    "从众丛",
    "进近连选",
    "出山击",
    "用甩同",
    "多夕岁",
    "然燃照",
    "后启石",
    "高商亮",
    "部都陪",
    "通涌痛",
    "过迁近",
    "常党堂",
    "内肉丙",
    "容客官",
    "比此北",
    "较校效",
    "特持待",
    "性姓往",
    "可司句",
    "能态熊",
    "具真直",
    "有存右",
    "无天元",
    "不木下",
    "是足走",
    "了子予",
    "一二三",
    "十千干于",
)

_CONFUSION_MAP: dict[str, tuple[str, ...]] = {}
for _grp in _CONFUSION_GROUPS:
    _uniq = list(dict.fromkeys(_grp))
    for _ch in _uniq:
        prev = list(_CONFUSION_MAP.get(_ch, ()))
        for _other in _uniq:
            if _other != _ch and _other not in prev:
                prev.append(_other)
        _CONFUSION_MAP[_ch] = tuple(prev)


def slot_candidates(
    ocr_char: str,
    ocr_conf: float,
    *,
    is_cjk_context: bool = True,
    force_expand: bool = False,
    atlas_neighbors: list[str] | None = None,
    book_period_char: str | None = None,
) -> list[str]:
    """Generate focused candidate characters for one OCR character slot."""
    cands: list[str] = [ocr_char]

    # Period handling: NEVER hardcode `.` -> `。`! Offer pixel-verifiable period candidates respecting book convention.
    if ocr_char in PERIOD_CHARS and is_cjk_context:
        if book_period_char and book_period_char in PERIOD_CHARS:
            if book_period_char not in cands:
                cands.append(book_period_char)
        else:
            for p_alt in ("．", "。", "."):
                if p_alt not in cands:
                    cands.append(p_alt)
    # Always allow half-width <-> full-width punctuation verification in CJK lines
    elif ocr_char in HALF_TO_FULL_PUNCT:
        cands.append(HALF_TO_FULL_PUNCT[ocr_char])
    elif ocr_char in FULL_TO_HALF_PUNCT and not is_cjk_context:
        cands.append(FULL_TO_HALF_PUNCT[ocr_char])

    # Expand visual confusion lattice on low confidence or layout-inconsistency re-decode
    # Keep punctuation within punctuation (never mutate '《' into a CJK ideograph!)
    cls = classify_char(ocr_char)
    is_punct = cls in {
        CharClass.OPEN_PUNCT,
        CharClass.CLOSE_PUNCT,
        CharClass.FULL_STOP,
        CharClass.COMMA_PAUSE,
        CharClass.MID_DOT,
        CharClass.INSEPARABLE,
    } or ocr_char in HALF_TO_FULL_PUNCT or ocr_char in PERIOD_CHARS
    if not is_punct and (force_expand or ocr_conf < 0.96):
        for alt in _CONFUSION_MAP.get(ocr_char, ()):
            if alt not in cands:
                cands.append(alt)
        if atlas_neighbors and cls == CharClass.CJK:
            for alt in atlas_neighbors:
                if alt not in cands and classify_char(alt) == CharClass.CJK:
                    cands.append(alt)

    # Allow hallucination deletion ONLY on very low confidence non-punctuation noise
    if not is_punct and ocr_conf < 0.50:
        cands.append("")

    return cands


@lru_cache(maxsize=32)
def _pil_font_cached(path: str, size_px: int, face_index: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=size_px, index=face_index)


class RenderCompareScorer:
    """Forward-domain pixel & width scorer: `Degrade(Render(c, font, size), sigma, delta)` vs crop."""

    def __init__(
        self,
        font: CandidateFont,
        pitch_px: float,
        degradation: DegradationParams,
        *,
        latin_font_path: str | None = None,
        atlas: GlyphAtlas | None = None,
        supersample: int = 2,
    ) -> None:
        self.font = font
        self.latin_font_path = latin_font_path
        self.pitch_px = float(pitch_px)
        self.degradation = degradation
        self.supersample = supersample
        self.canvas_1x = max(25, round(1.35 * pitch_px) | 1)
        self._template_cache: dict[tuple[str, int], tuple[np.ndarray, float]] = {}
        self._atlas_1x: dict[str, np.ndarray] = {}
        if atlas is not None:
            for ch, entry in atlas.entries.items():
                img = np.asarray(Image.open(entry.blur_4x_path).convert("L"), dtype=np.float32)
                dens = 1.0 - img / 255.0
                small = cv2.resize(
                    dens, (self.canvas_1x, self.canvas_1x), interpolation=cv2.INTER_AREA
                )
                self._atlas_1x[ch] = small.astype(np.float32)

    def nearest_atlas_chars(self, obs_patch: np.ndarray, top_k: int = 6) -> list[str]:
        """Find visually closest characters in the book's S4 GlyphAtlas via fast 1x NCC."""
        if not self._atlas_1x:
            return []
        obs = obs_patch
        if obs.shape != (self.canvas_1x, self.canvas_1x):
            obs = cv2.resize(obs, (self.canvas_1x, self.canvas_1x), interpolation=cv2.INTER_AREA)
        a = obs - float(obs.mean())
        na = float(np.linalg.norm(a))
        if na < 1e-5:
            return []

        scored: list[tuple[float, str]] = []
        for ch, tmpl in self._atlas_1x.items():
            b = tmpl - float(tmpl.mean())
            nb = float(np.linalg.norm(b))
            if nb < 1e-5:
                continue
            ncc = float(np.sum(a * b) / (na * nb))
            scored.append((ncc, ch))
        scored.sort(key=lambda t: -t[0])
        return [ch for _, ch in scored[:top_k]]

    def _render_degraded_template(
        self, char: str, size_px: float
    ) -> tuple[np.ndarray, float] | None:
        """Render & forward-degrade one character template at 1x scan scale.

        Returns `(template_1x_density, expected_ink_width_px)` or None if unrenderable.
        """
        sz_key = round(size_px * 2)
        key = (char, sz_key)
        if key in self._template_cache:
            return self._template_cache[key]

        if char == "":
            blank = np.zeros((self.canvas_1x, self.canvas_1x), dtype=np.float32)
            self._template_cache[key] = (blank, 0.0)
            return blank, 0.0

        ss = self.supersample
        c_hi = self.canvas_1x * ss
        sz_hi = max(8, round(size_px * ss))
        # Prefer Latin serif font for pure ASCII when provided
        use_latin = (
            self.latin_font_path is not None
            and ord(char) < 128
            and classify_char(char) == CharClass.LATIN_NUM
        )
        fpath = self.latin_font_path if (use_latin and self.latin_font_path) else self.font.path
        fidx = 0 if use_latin else self.font.face_index
        pil_font = _pil_font_cached(fpath, sz_hi, fidx)
        bbox = pil_font.getbbox(char)
        if bbox is None:
            return None
        bx0, by0, bx1, by1 = bbox
        gw, gh = bx1 - bx0, by1 - by0
        if gw <= 0 or gh <= 0:
            return None

        img = Image.new("L", (c_hi, c_hi), 0)
        draw = ImageDraw.Draw(img)
        ox = (c_hi - gw) * 0.5 - bx0
        oy = (c_hi - gh) * 0.5 - by0
        draw.text((ox, oy), char, fill=255, font=pil_font)
        ink_hi = np.asarray(img, dtype=np.float32) / 255.0

        # Apply forward S8 degradation (ink spread + Gaussian PSF) at supersampled res
        if abs(self.degradation.delta_px) >= 0.02:
            ink_hi = _subpixel_ink_spread(ink_hi, self.degradation.delta_px * ss)
        sigma_hi = self.degradation.sigma_px * ss
        if sigma_hi > 0.05:
            ksize = max(3, math.ceil(sigma_hi * 3.5) * 2 + 1)
            ink_hi = cv2.GaussianBlur(
                ink_hi,
                (ksize, ksize),
                sigmaX=sigma_hi,
                sigmaY=sigma_hi,
                borderType=cv2.BORDER_REPLICATE,
            )

        tmpl = cv2.resize(ink_hi, (self.canvas_1x, self.canvas_1x), interpolation=cv2.INTER_AREA)
        expected_w = gw / ss
        self._template_cache[key] = (tmpl.astype(np.float32), float(expected_w))
        return tmpl.astype(np.float32), float(expected_w)

    def score_candidate(
        self,
        obs_patch: np.ndarray,
        char: str,
        size_px: float,
        slot_width_px: float,
        *,
        is_cjk_context: bool = True,
    ) -> float:
        """Compute forward-domain visual + width score (higher is better, roughly in [-1, 1.5])."""
        if char == "":
            # Blank candidate only wins when the crop is genuinely empty paper (<2% ink)
            c = self.canvas_1x // 2
            r = max(3, round(0.4 * size_px))
            core = obs_patch[max(0, c - r) : c + r + 1, max(0, c - r) : c + r + 1]
            ink_ratio = float(np.mean(core > 0.35))
            return 0.65 if ink_ratio < 0.02 else -1.0

        res = self._render_degraded_template(char, size_px)
        if res is None:
            return -2.0
        tmpl, exp_w = res

        obs = obs_patch
        if obs.shape != tmpl.shape:
            obs = cv2.resize(obs, (tmpl.shape[1], tmpl.shape[0]), interpolation=cv2.INTER_AREA)

        # Mask extreme borders so adjacent chars don't pollute correlation
        s = tmpl.shape[0]
        half_w = min(s // 2, max(4, round(0.55 * max(exp_w, size_px * 0.5))))
        half_h = min(s // 2, max(4, round(0.55 * size_px)))
        c = s // 2
        y0, y1 = max(0, c - half_h), min(s, c + half_h + 1)
        x0, x1 = max(0, c - half_w), min(s, c + half_w + 1)

        # Subpixel phase-correlation shift alignment inside bounded window
        (dx, dy), _ = cv2.phaseCorrelate(tmpl.astype(np.float32), obs.astype(np.float32))
        max_s = max(2.5, 0.20 * size_px)
        if math.hypot(dx, dy) > max_s:
            dx, dy = 0.0, 0.0
        mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        aligned = cv2.warpAffine(
            tmpl, mat, (s, s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )

        p_sub = aligned[y0:y1, x0:x1]
        o_sub = obs[y0:y1, x0:x1]

        # 1. Grayscale NCC
        a = p_sub - float(p_sub.mean())
        b = o_sub - float(o_sub.mean())
        den = float(np.linalg.norm(a) * np.linalg.norm(b))
        ncc = float(np.sum(a * b) / den) if den > 1e-6 else 0.0

        # 2. Soft Dice / IoU
        p_bin = p_sub >= 0.42
        o_bin = o_sub >= 0.42
        inter = int(np.sum(p_bin & o_bin))
        union = int(np.sum(p_bin | o_bin))
        iou = inter / max(union, 1)

        # 3. Localized L2 residual (sharp discriminator for 1-stroke pairs like 未/末, 土/士)
        rms_err = float(np.sqrt(np.mean((p_sub - o_sub) ** 2)))

        # 4. Width / punctuation-width consistency bonus
        w_bonus = 0.0
        if char in FULL_TO_HALF_PUNCT and is_cjk_context:
            # In Chinese text, fullwidth punctuation occupies ~0.5..1.0 em slot
            if slot_width_px >= 0.42 * size_px:
                w_bonus = 0.25
        elif char in HALF_TO_FULL_PUNCT and is_cjk_context and slot_width_px >= 0.45 * size_px:
            w_bonus = -0.25

        return float(0.50 * ncc + 0.45 * iou - 0.80 * rms_err + w_bonus)
