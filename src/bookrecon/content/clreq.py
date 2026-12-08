"""W3C clreq / GB/T 15834 Chinese punctuation compression, kinsoku, and line justification solver."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class CharClass(str, Enum):
    OPEN_PUNCT = "open_punct"  # （《「『【〔〈“‘
    CLOSE_PUNCT = "close_punct"  # ）》」』】〕〉”’
    FULL_STOP = "full_stop"  # 。．！？
    COMMA_PAUSE = "comma_pause"  # ，、；：
    MID_DOT = "mid_dot"  # ·・
    INSEPARABLE = "inseparable"  # —…
    CJK = "cjk"
    LATIN_NUM = "latin_num"
    SPACE = "space"
    OTHER = "other"


OPEN_PUNCT_CHARS = frozenset("（《「『【〔〈“‘")
CLOSE_PUNCT_CHARS = frozenset("）》」』】〕〉”’")
FULL_STOP_CHARS = frozenset("。．！？")
COMMA_PAUSE_CHARS = frozenset("，、；：")
MID_DOT_CHARS = frozenset("·・")
INSEPARABLE_CHARS = frozenset("—…")

# Kinsoku (避头尾): forbidden at line start / forbidden at line end
FORBIDDEN_LINE_START = CLOSE_PUNCT_CHARS | FULL_STOP_CHARS | COMMA_PAUSE_CHARS | MID_DOT_CHARS
FORBIDDEN_LINE_END = OPEN_PUNCT_CHARS


def classify_char(ch: str) -> CharClass:
    if not ch:
        return CharClass.OTHER
    if ch in OPEN_PUNCT_CHARS:
        return CharClass.OPEN_PUNCT
    if ch in CLOSE_PUNCT_CHARS:
        return CharClass.CLOSE_PUNCT
    if ch in FULL_STOP_CHARS:
        return CharClass.FULL_STOP
    if ch in COMMA_PAUSE_CHARS:
        return CharClass.COMMA_PAUSE
    if ch in MID_DOT_CHARS:
        return CharClass.MID_DOT
    if ch in INSEPARABLE_CHARS:
        return CharClass.INSEPARABLE
    if ch.isspace():
        return CharClass.SPACE
    cp = ord(ch)
    if (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0xF900 <= cp <= 0xFAFF
        or 0x3000 <= cp <= 0x303F
    ):
        return CharClass.CJK
    if cp < 128 and (ch.isalnum() or ch in "+-*/=<>.,;:!?()[]{}'\"%"):
        return CharClass.LATIN_NUM
    return CharClass.OTHER


@dataclass(frozen=True)
class PunctuationProfile:
    """Discrete publisher punctuation & spacing rule profile."""

    name: Literal["founder-default", "indesign-cjk", "ctex"]
    # Natural advance (in em) of fullwidth punct before adjacent squeeze
    punct_natural_em: float
    # Advance after adjacent punctuation pair squeeze (in em)
    adjacent_punct_em: float
    # Line-end closing/comma/stop punctuation hanging/compression (in em)
    line_end_punct_em: float
    # CJK <-> Latin/digit boundary gap (natural, min, max) in em
    cjk_latin_natural_em: float
    cjk_latin_min_em: float
    cjk_latin_max_em: float
    # Maximum permitted inter-CJK tracking adjustment for valid justification (in em)
    max_inter_cjk_adjust_em: float = 0.055


PUNCTUATION_PROFILES: dict[str, PunctuationProfile] = {
    "founder-default": PunctuationProfile(
        name="founder-default",
        punct_natural_em=1.0,
        adjacent_punct_em=0.5,
        line_end_punct_em=0.5,
        cjk_latin_natural_em=0.25,
        cjk_latin_min_em=0.125,
        cjk_latin_max_em=0.35,
        max_inter_cjk_adjust_em=0.055,
    ),
    "indesign-cjk": PunctuationProfile(
        name="indesign-cjk",
        punct_natural_em=1.0,
        adjacent_punct_em=0.5,
        line_end_punct_em=0.5,
        cjk_latin_natural_em=0.25,
        cjk_latin_min_em=0.125,
        cjk_latin_max_em=0.375,
        max_inter_cjk_adjust_em=0.055,
    ),
    "ctex": PunctuationProfile(
        name="ctex",
        punct_natural_em=1.0,
        adjacent_punct_em=0.5,
        line_end_punct_em=0.5,
        cjk_latin_natural_em=0.25,
        cjk_latin_min_em=0.15,
        cjk_latin_max_em=0.40,
        max_inter_cjk_adjust_em=0.06,
    ),
}


def _approx_latin_advance_em(ch: str) -> float:
    """Approximate serif proportional advance in em for ASCII when HarfBuzz metrics aren't passed."""
    if ch.isspace():
        return 0.25
    if ch in "ilIjtfr1.,;:!'|":
        return 0.30
    if ch in "mwMW@":
        return 0.78
    if ch.isdigit():
        return 0.50
    if ch.isupper():
        return 0.66
    return 0.48


class LineLayoutAnalysis(BaseModel):
    """Deterministic clreq layout measurement & consistency check for one physical line."""

    text: str
    profile: str
    size_bp: float
    natural_width_bp: float
    min_width_bp: float
    max_width_bp: float
    target_width_bp: float | None = None
    width_residual_em: float = 0.0
    required_inter_char_em: float = 0.0
    layout_consistent: bool = True
    kinsoku_violations: list[str] = Field(default_factory=list)
    char_advances_bp: list[float] = Field(default_factory=list)
    char_centers_bp: list[float] = Field(default_factory=list)


def _is_compressible_punct(cls: CharClass) -> bool:
    return cls in {
        CharClass.OPEN_PUNCT,
        CharClass.CLOSE_PUNCT,
        CharClass.FULL_STOP,
        CharClass.COMMA_PAUSE,
    }


def measure_line_layout(
    text: str,
    size_bp: float,
    *,
    profile_name: str = "ctex",
    target_width_bp: float | None = None,
    char_advances_override_bp: dict[str, float] | None = None,
    tracking_em: float = 0.0,
) -> LineLayoutAnalysis:
    """Measure a line under W3C clreq punctuation compression & justification rules.

    Compression priority (per spec S6):
      1. Adjacent punctuation pairs (squeeze to `adjacent_punct_em`)
      2. Line-end / line-start punctuation (`line_end_punct_em`)
      3. CJK-Latin gaps (`cjk_latin_min_em` .. `cjk_latin_max_em`)
      4. Uniform inter-character tracking (`+-max_inter_cjk_adjust_em`)
    """
    prof = PUNCTUATION_PROFILES.get(profile_name, PUNCTUATION_PROFILES["ctex"])
    chars = list(text)
    n = len(chars)
    if n == 0:
        return LineLayoutAnalysis(
            text=text,
            profile=prof.name,
            size_bp=size_bp,
            natural_width_bp=0.0,
            min_width_bp=0.0,
            max_width_bp=0.0,
            target_width_bp=target_width_bp,
        )

    classes = [classify_char(ch) for ch in chars]
    overrides = char_advances_override_bp or {}

    # Kinsoku (避头尾) diagnostics
    kinsoku: list[str] = []
    if chars[0] in FORBIDDEN_LINE_START:
        kinsoku.append(f"line_start_forbidden:{chars[0]}")
    if chars[-1] in FORBIDDEN_LINE_END:
        kinsoku.append(f"line_end_forbidden:{chars[-1]}")

    # 1. Compute base per-char advance (natural, min, max) in bp
    nat_adv: list[float] = []
    min_adv: list[float] = []
    max_adv: list[float] = []
    for i, (ch, cls) in enumerate(zip(chars, classes)):
        if ch in overrides:
            base = overrides[ch]
        elif cls == CharClass.CJK or cls == CharClass.INSEPARABLE:
            base = size_bp * (1.0 + tracking_em)
        elif _is_compressible_punct(cls):
            base = size_bp * prof.punct_natural_em
        elif cls == CharClass.MID_DOT:
            base = size_bp * 0.5
        elif cls == CharClass.LATIN_NUM or cls == CharClass.SPACE:
            base = size_bp * _approx_latin_advance_em(ch)
        else:
            base = size_bp * 0.8

        c_min = base
        c_max = base

        # Priority 1: Adjacent punctuation compression
        prev_punct = i > 0 and _is_compressible_punct(classes[i - 1])
        next_punct = i + 1 < n and _is_compressible_punct(classes[i + 1])
        if _is_compressible_punct(cls):
            if prev_punct or next_punct:
                # In ctex & InDesign, adjacent punct naturally squeezes to 0.5 em
                if prof.name in ("ctex", "indesign-cjk"):
                    base = size_bp * prof.adjacent_punct_em
                c_min = size_bp * prof.adjacent_punct_em
            # Priority 2: Line-end / line-start punctuation compression
            if (
                i == n - 1
                and cls in (CharClass.CLOSE_PUNCT, CharClass.FULL_STOP, CharClass.COMMA_PAUSE)
            ) or (i == 0 and cls == CharClass.OPEN_PUNCT):
                if prof.name == "ctex":
                    base = size_bp * prof.line_end_punct_em
                c_min = min(c_min, size_bp * prof.line_end_punct_em)
            else:
                # Non-adjacent fullwidth punct still permits up to 0.5 em squeeze under pressure
                c_min = min(c_min, size_bp * 0.5)

        nat_adv.append(base)
        min_adv.append(c_min)
        max_adv.append(c_max)

    # 2. Boundary gaps between adjacent characters (Priority 3: CJK-Latin glue)
    gap_nat: list[float] = []
    gap_min: list[float] = []
    gap_max: list[float] = []
    n_cjk_gaps = 0
    for i in range(n - 1):
        c1, c2 = classes[i], classes[i + 1]
        is_cjk_lat = (c1 == CharClass.CJK and c2 == CharClass.LATIN_NUM) or (
            c1 == CharClass.LATIN_NUM and c2 == CharClass.CJK
        )
        if is_cjk_lat:
            gap_nat.append(size_bp * prof.cjk_latin_natural_em)
            gap_min.append(size_bp * prof.cjk_latin_min_em)
            gap_max.append(size_bp * prof.cjk_latin_max_em)
        else:
            gap_nat.append(0.0)
            gap_min.append(0.0)
            gap_max.append(0.0)
            if c1 == CharClass.CJK and c2 == CharClass.CJK:
                n_cjk_gaps += 1

    natural_bp = sum(nat_adv) + sum(gap_nat)
    # Min/max width achievable purely via punctuation & CJK-Latin glue (before inter-CJK tracking)
    glue_min_bp = sum(min_adv) + sum(gap_min)
    glue_max_bp = sum(max_adv) + sum(gap_max)

    # Bounded inter-character adjustment (Priority 4)
    cjk_flex_bp = max(1, n - 1) * prof.max_inter_cjk_adjust_em * size_bp
    min_bp = glue_min_bp - cjk_flex_bp
    max_bp = glue_max_bp + cjk_flex_bp

    width_res_em = 0.0
    req_inter_em = 0.0
    consistent = True
    final_adv = list(nat_adv)
    final_gap = list(gap_nat)

    if target_width_bp is not None and target_width_bp > 0:
        diff_bp = target_width_bp - natural_bp
        width_res_em = diff_bp / size_bp

        if diff_bp < 0:
            # Need compression: apply Priority 1-3 (punctuation & CJK-Latin) first
            need = -diff_bp
            avail_p = natural_bp - glue_min_bp
            if avail_p > 1e-6:
                ratio = min(1.0, need / avail_p)
                for i in range(n):
                    final_adv[i] = nat_adv[i] - ratio * (nat_adv[i] - min_adv[i])
                for i in range(n - 1):
                    final_gap[i] = gap_nat[i] - ratio * (gap_nat[i] - gap_min[i])
                need = max(0.0, need - avail_p)
            if need > 1e-6:
                per_gap = -need / max(1, n - 1)
                req_inter_em = per_gap / size_bp
                for i in range(n - 1):
                    final_gap[i] += per_gap
        elif diff_bp > 0:
            # Need stretch: apply CJK-Latin glue first, then uniform inter-char stretch
            need = diff_bp
            avail_s = glue_max_bp - natural_bp
            if avail_s > 1e-6:
                ratio = min(1.0, need / avail_s)
                for i in range(n - 1):
                    final_gap[i] = gap_nat[i] + ratio * (gap_max[i] - gap_nat[i])
                need = max(0.0, need - avail_s)
            if need > 1e-6:
                per_gap = need / max(1, n - 1)
                req_inter_em = per_gap / size_bp
                for i in range(n - 1):
                    final_gap[i] += per_gap

        consistent = (abs(req_inter_em) <= prof.max_inter_cjk_adjust_em) and (
            abs(width_res_em) <= 1.25
        )

    # Compute predicted character center positions along the line
    centers: list[float] = []
    cursor = 0.0
    for i in range(n):
        centers.append(round(cursor + 0.5 * final_adv[i], 4))
        cursor += final_adv[i]
        if i < n - 1:
            cursor += final_gap[i]

    return LineLayoutAnalysis(
        text=text,
        profile=prof.name,
        size_bp=round(size_bp, 4),
        natural_width_bp=round(natural_bp, 4),
        min_width_bp=round(min_bp, 4),
        max_width_bp=round(max_bp, 4),
        target_width_bp=round(target_width_bp, 4) if target_width_bp is not None else None,
        width_residual_em=round(width_res_em, 4),
        required_inter_char_em=round(req_inter_em, 5),
        layout_consistent=consistent,
        kinsoku_violations=kinsoku,
        char_advances_bp=[round(a, 4) for a in final_adv],
        char_centers_bp=centers,
    )


def select_punctuation_profile(
    observed_lines: list[tuple[str, float]],
    size_bp: float,
) -> tuple[Literal["founder-default", "indesign-cjk", "ctex"], dict[str, float]]:
    """Select the publisher punctuation profile minimizing width residual on observed full lines."""
    if not observed_lines:
        return "founder-default", {}

    scores: dict[str, float] = {}
    for name in PUNCTUATION_PROFILES:
        errs = []
        for txt, width_bp in observed_lines:
            an = measure_line_layout(txt, size_bp, profile_name=name, target_width_bp=width_bp)
            errs.append(abs(an.required_inter_char_em) + 0.1 * abs(an.width_residual_em))
        scores[name] = round(sum(errs) / max(len(errs), 1), 5)

    best = min(scores, key=lambda k: scores[k])
    return best, scores  # type: ignore[return-value]
