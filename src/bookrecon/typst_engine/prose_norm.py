"""Paragraph-level publishing typography & inline-math normalizer (`normalize_prose_typography`).

Fixes inconsistencies introduced by per-line OCR / lazy-VL decoding WITHOUT char-by-char
placement:
  1. Matched full-width Chinese parentheses `（...）` when enclosing CJK text or Chinese dates.
  2. Publishing OCR digit/punctuation hygiene (`1。` -> `1. `, `l942年` -> `1942年`, `49-l-11` -> `49-1-11`).
  3. On STEM / math-bearing paragraphs, promotes bare ASCII math tokens (`f(x)`, `x=0`, `[a,b]`,
     `3k`, `x 轴`, single-letter math variables in math context) into proper `$...$` math mode so
     a single sentence never mixes upright roman `f(x)` with italic `$x_0$`.
"""

from __future__ import annotations

import re
from typing import Any

# Protected spans that must NOT be altered by prose normalization
_RE_PROTECTED = re.compile(r"\\uwave\{[^{}]+\}|\$\$[^$]+\$\$|\$[^$]+\$")

# Asymmetric or half-width parentheses around CJK text or Chinese date strings (e.g. `(1942年2月22日）`, `(扛）`, `（防歪)`)
_RE_MIXED_PAREN_1 = re.compile(r"\(([^()$]{1,28}[\u4e00-\u9fff][^()$]{0,12})[)）]")
_RE_MIXED_PAREN_2 = re.compile(r"（([^()$]{1,28}[\u4e00-\u9fff][^()$]{0,12})\)")
_RE_MIXED_PAREN_3 = re.compile(r"\(([\u4e00-\u9fff][^()$]{0,24})\)")
_RE_CJK_DATE_PAREN = re.compile(r"\((\d{4}年[^()$]{0,16})[)）]")

# OCR digit/punctuation slips in Chinese books
_RE_LIST_NUM_FULLSTOP = re.compile(r"(^|[\s。；！？])(\d{1,2})。(?=[\u4e00-\u9fff\(（])")
_RE_YEAR_L_SLIP = re.compile(r"(?<![A-Za-z0-9])[lI](\d{3}年)")
_RE_ARCHIVE_L_SLIP = re.compile(r"(\d+)-[lI]-(\d+)")
_RE_ARCHIVE_DASH_SLIP = re.compile(r"(\d+-\d+)一(\d+-\d+)")
_RE_DUP_RQUOTE = re.compile(r"””")

# Bare inline math tokens in STEM prose (strictly outside existing `$...$`)
_RE_BARE_FUNC = re.compile(r"(?<![A-Za-z0-9_\\])([fFgGhHφψ]\s*\([a-zA-Z0-9_,\s+\-]{1,12}\))")
_RE_BARE_INTERVAL = re.compile(
    r"(?<=[\u4e00-\u9fff\s])(\[[a-zA-Z0-9\-+]+\s*,\s*[a-zA-Z0-9\-+]+\])(?=[\u4e00-\u9fff\s。，；：.])"
)
_RE_BARE_EQ = re.compile(
    r"(?<![A-Za-z0-9_\\])([a-zA-Z]\s*(?:=|<=|>=|!=|<|>|≤|≥|≠)\s*[-+]?[a-zA-Z0-9]+(?:\s*[,，]\s*[-+]?\d+)?)"
)
_RE_BARE_MONOMIAL = re.compile(r"(?<![A-Za-z0-9.])(\d+\s*[a-z])(?=[，。；：、（）()\s\u4e00-\u9fff]|$)")
_RE_BARE_SINGLE_VAR_CJK = re.compile(
    r"(?<=[点弦线数轴值段为是与和及或在到从于中问取（(])(\s*[A-Za-z](?:[A-Z])?\s*)(?=[处轴段上内中为是与和及的，。；：、（）()\.\s])"
)
_RE_BARE_DIFF_VAR = re.compile(r"(?<=[\u4e00-\u9fff\s])(d[a-z])(?=[\u4e00-\u9fff\s，。；：、）)])")
_RE_BARE_TRAILING_VAR = re.compile(
    r"(?<=[作求为是取])\s*([a-zA-Z])\s*(?=[。，；：、）).]|$)"
)
_UNIT_WORDS = frozenset({"km", "cm", "mm", "kg", "mg", "ml", "hz", "db", "kb", "mb", "gb"})


def _clean_plain_segment(seg: str, *, math_mode: bool) -> str:
    # 1. OCR digit & list-number hygiene (safe across ALL books!)
    s = _RE_YEAR_L_SLIP.sub(r"1\1", seg)
    s = _RE_ARCHIVE_L_SLIP.sub(r"\1-1-\2", s)
    s = _RE_ARCHIVE_DASH_SLIP.sub(r"\1-\2", s)
    s = _RE_DUP_RQUOTE.sub("”", s)
    s = _RE_LIST_NUM_FULLSTOP.sub(r"\1\2. ", s)

    # 2. Balanced full-width Chinese parentheses around CJK text & dates
    s = _RE_CJK_DATE_PAREN.sub(r"（\1）", s)
    s = _RE_MIXED_PAREN_1.sub(r"（\1）", s)
    s = _RE_MIXED_PAREN_2.sub(r"（\1）", s)
    s = _RE_MIXED_PAREN_3.sub(r"（\1）", s)

    if not math_mode:
        return s

    # 3. Promote bare STEM math tokens into `$...$` so sentences have 100% consistent math typography!
    s = _RE_BARE_FUNC.sub(r"$\1$", s)
    s = _RE_BARE_INTERVAL.sub(r"$\1$", s)

    def _wrap_eq(m: re.Match[str]) -> str:
        expr = m.group(1).replace("，", ", ")
        return f"${expr}$"

    # Protect newly created `$...$` before running subsequent passes
    def _apply_outside_math(text: str, fn: Any) -> str:
        out: list[str] = []
        pos = 0
        for pm in _RE_PROTECTED.finditer(text):
            if pm.start() > pos:
                out.append(fn(text[pos : pm.start()]))
            out.append(pm.group(0))
            pos = pm.end()
        if pos < len(text):
            out.append(fn(text[pos:]))
        return "".join(out)

    s = _apply_outside_math(s, lambda t: _RE_BARE_EQ.sub(_wrap_eq, t))

    def _wrap_monomial(m: re.Match[str]) -> str:
        tok = m.group(1).strip()
        letters = re.sub(r"[^a-zA-Z]", "", tok).lower()
        if letters in _UNIT_WORDS or letters in {"m", "g", "s", "h", "d", "l"}:
            return m.group(0)
        return f"${tok}$"

    s = _apply_outside_math(s, lambda t: _RE_BARE_MONOMIAL.sub(_wrap_monomial, t))

    def _wrap_single_var(m: re.Match[str]) -> str:
        tok = m.group(1).strip()
        if tok.lower() in _UNIT_WORDS:
            return m.group(0)
        return f"${tok}$"

    s = _apply_outside_math(s, lambda t: _RE_BARE_DIFF_VAR.sub(lambda m: f"$\\mathrm{{d}}{m.group(1)[1]}$", t))
    s = _apply_outside_math(s, lambda t: _RE_BARE_SINGLE_VAR_CJK.sub(_wrap_single_var, t))
    s = _apply_outside_math(s, lambda t: _RE_BARE_TRAILING_VAR.sub(lambda m: f"${m.group(1)}$", t))
    return s


def normalize_prose_typography(text: str, *, math_mode: bool = False) -> str:
    """Normalize punctuation, OCR digit slips, and (when `math_mode=True`) bare inline math tokens."""
    if not text:
        return text
    out: list[str] = []
    pos = 0
    for m in _RE_PROTECTED.finditer(text):
        if m.start() > pos:
            out.append(_clean_plain_segment(text[pos : m.start()], math_mode=math_mode))
        tok = m.group(0)
        # Inside `\uwave{...}`, also normalize inner text cleanly (e.g. `闭区间[a,b]上可导`)!
        if tok.startswith(r"\uwave{") and tok.endswith("}"):
            inner = normalize_prose_typography(tok[7:-1], math_mode=math_mode)
            out.append(f"\\uwave{{{inner}}}")
        else:
            out.append(tok)
        pos = m.end()
    if pos < len(text):
        out.append(_clean_plain_segment(text[pos:], math_mode=math_mode))
    return "".join(out)
