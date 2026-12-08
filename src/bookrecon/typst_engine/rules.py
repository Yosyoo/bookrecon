"""Book-Level Global Typographic Rules & Folio Specification (`BookGlobalRules`).

Combines deterministic cross-page physical consensus with optional single-shot MLLM
arbitration (1 cheap call per book!) to lock book-wide publisher invariants:
  - `BookFolioSpec`: exact arithmetic page-number progression (`printed_n = pdf_page + offset`),
    canonical symmetric ornament (`{n}`, `· {n} ·`, `— {n} —`, `- {n} -`), and odd/even mirror alignment.
  - `BookStyleGrammar`: book-level domain (`stem_math` / `humanities` / `general`),
    valid typeface roles (preventing random single-line Kaiti flips on math prose),
    heading minimum size invariant (`>= body_size_pt`), and theorem bolding convention.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from ..config import VLMConfig
from ..program import BookProgram
from ..tex.mllm_composer import call_mllm_vision, vlm_is_configured
from ..tex.template import BookTemplate


class BookFolioSpec(BaseModel):
    """Book-wide locked folio numbering, ornament template, and parity alignment."""

    enabled: bool = True
    offset: int | None = None  # printed_folio = pdf_page_number + offset
    template: str = "{n}"  # e.g. "{n}", "· {n} ·", "— {n} —", "- {n} -"
    align_mode: Literal["outer_mirror", "center"] = "outer_mirror"
    y_bp: float | None = None
    size_pt: float = 9.5
    source: Literal["consensus", "mllm_verified"] = "consensus"

    def format_folio(self, pdf_page_number: int, fallback_text: str = "") -> str:
        if self.offset is not None:
            n = pdf_page_number + self.offset
            if n >= 1:
                return self.template.format(n=n)
        m = re.search(r"\d+", fallback_text)
        if m:
            return self.template.format(n=int(m.group(0)))
        return fallback_text.strip()


class BookGlobalRules(BaseModel):
    """Book-wide semantic typography constraints governing every reconstructed page."""

    book_domain: Literal["stem_math", "humanities", "general"] = "general"
    folio: BookFolioSpec = Field(default_factory=BookFolioSpec)
    allow_unindented_kaiti_prose: bool = False
    theorem_heiti_enabled: bool = False
    heading_min_size_pt: float = 10.5
    math_inline_normalize: bool = False
    source: Literal["offline_consensus", "mllm_arbitrated"] = "offline_consensus"


def _classify_folio_ornament(raw_text: str) -> str:
    """Map noisy OCR folio string (e.g. `·80.`, `·183.`, `· 26 ·`, `— 12 —`, `150`) to canonical template."""
    s = raw_text.strip()
    m = re.search(r"\d+", s)
    if not m:
        return "{n}"
    left = s[: m.start()].strip()
    right = s[m.end() :].strip()
    # Symmetric dot / middle-dot ornament (OCR often misreads one side `·` as `.`, `•`, `・`, `-`, `,`)
    dot_chars = set("·•・.。,，*")
    dash_chars = set("—–-_一")
    # Distinguish `· 26 ·` from trailing period `150.` (require left ornament or right middle-dot)
    if (left and any(c in dot_chars for c in left)) or (right and any(c in "·•・" for c in right)):
        return "· {n} ·"
    if (left and any(c in dash_chars for c in left)) or (right and any(c in dash_chars for c in right)):
        return "— {n} —" if ("—" in left or "—" in right) else "- {n} -"
    return "{n}"


def _invert_folio_spec_offline(program: BookProgram, template: BookTemplate) -> BookFolioSpec:
    """Infer book-wide folio arithmetic offset, canonical ornament, and parity alignment."""
    offsets: list[int] = []
    ornaments: Counter[str] = Counter()
    y_vals: list[float] = []
    center_votes = 0
    outer_votes = 0

    for pg in program.content.get("pages", []):
        pnum = int(pg["page_number"])
        pw = float(pg.get("width_bp", template.trim_width_bp))
        margins = program.spec.margins_odd_pt if (pnum % 2 == 1) else program.spec.margins_even_pt
        if margins is None:
            margins = program.spec.margins_odd_pt or program.spec.margins_even_pt
        ml = margins[0] if margins is not None else template.margin_inner_bp
        mr = margins[1] if margins is not None else (pw - template.margin_outer_bp)
        mid = 0.5 * (ml + mr)
        tw = max(120.0, mr - ml)

        for ln in pg.get("lines", []):
            if ln.get("style_id") != "folio":
                continue
            txt = str(ln.get("text", "")).strip()
            m = re.search(r"\d+", txt)
            if not m:
                continue
            val = int(m.group(0))
            offsets.append(val - pnum)
            ornaments[_classify_folio_ornament(txt)] += 1
            sb = ln.get("source_bbox_bp")
            lx0 = float(sb[0]) if sb else float(ln["x_bp"])
            lx1 = float(sb[2]) if sb else (lx0 + float(ln["width_bp"]))
            ly0 = float(sb[1]) if sb else (float(ln["baseline_y_bp"]) - 0.85 * template.folio.size_pt)
            y_vals.append(ly0)
            xc = 0.5 * (lx0 + lx1)
            if abs(xc - mid) <= 0.12 * tw:
                center_votes += 1
            else:
                outer_votes += 1

    # Majority exact integer offset (robust against single-page OCR digit error!)
    best_offset: int | None = None
    if offsets:
        off_counts = Counter(offsets)
        top_off, top_cnt = off_counts.most_common(1)[0]
        if top_cnt >= 2 or len(offsets) == 1:
            best_offset = int(top_off)
        else:
            best_offset = round(float(np.median(offsets)))

    best_tmpl = ornaments.most_common(1)[0][0] if ornaments else "{n}"
    align_mode: Literal["outer_mirror", "center"] = (
        "center" if center_votes > outer_votes else "outer_mirror"
    )
    med_y = round(float(np.median(y_vals)), 2) if y_vals else None
    return BookFolioSpec(
        enabled=True,
        offset=best_offset,
        template=best_tmpl,
        align_mode=align_mode,
        y_bp=med_y,
        size_pt=template.folio.size_pt,
        source="consensus",
    )


def _query_mllm_global_rules(
    scan_grays: dict[int, np.ndarray],
    offline_rules: BookGlobalRules,
    vlm_config: VLMConfig,
) -> dict[str, Any] | None:
    """Single cheap book-level MLLM call inspecting up to 2 sample pages to lock global style rules."""
    if not vlm_is_configured(vlm_config) or not scan_grays:
        return None
    pnums = sorted(scan_grays.keys())
    # Pick up to 2 representative pages (ideally 1 odd + 1 even)
    picks: list[int] = [pnums[0]]
    for pn in pnums[1:]:
        if (pn % 2) != (picks[0] % 2):
            picks.append(pn)
            break
    if len(picks) == 1 and len(pnums) >= 2:
        picks.append(pnums[-1])

    imgs: list[np.ndarray] = []
    for pn in picks:
        g = scan_grays[pn]
        h, w = g.shape[:2]
        scale = min(1.0, 960.0 / max(h, 1))
        bgr = cv2.cvtColor(
            cv2.resize(g, (max(64, round(w * scale)), max(64, round(h * scale))), interpolation=cv2.INTER_AREA),
            cv2.COLOR_GRAY2BGR,
        )
        imgs.append(bgr)

    prompt = (
        "You are a senior book typography director inspecting sample scanned pages of ONE Chinese book "
        "to establish GLOBAL book-wide typesetting rules (preventing per-line style jitter).\n"
        f"Current offline estimates: domain={offline_rules.book_domain}, "
        f"folio_template={offline_rules.folio.template!r}, folio_align={offline_rules.folio.align_mode}.\n\n"
        "Inspect the page images carefully and determine the BOOK-WIDE publisher rules:\n"
        "1. `book_domain`: \"stem_math\" (math/physics/engineering textbook with inline variables & formulas), "
        "\"humanities\" (history/monograph/prose with footnotes/quotes/tables), or \"general\".\n"
        "2. `folio_template`: exact symmetric page number format seen at bottom/top of pages, e.g. "
        "\"{n}\" (plain digits like 150, 183), \"· {n} ·\" (middle-dot flanked like · 26 ·, · 130 ·), "
        "\"— {n} —\", or \"- {n} -\".\n"
        "3. `folio_align`: \"outer_mirror\" (even pages near left margin, odd pages near right margin) or \"center\".\n"
        "4. `theorem_heiti_enabled`: true if theorem statements / section headings / example lead-ins use bold Heiti.\n"
        "5. `allow_unindented_kaiti_prose`: true ONLY if normal unindented paragraphs in this book switch to Kaiti "
        "(false if Kaiti is strictly restricted to indented block quotes, table notes, or dedicated analysis remarks).\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "book_domain": "stem_math" | "humanities" | "general",\n'
        '  "folio_template": "{n}" | "· {n} ·" | "— {n} —" | "- {n} -",\n'
        '  "folio_align": "outer_mirror" | "center",\n'
        '  "theorem_heiti_enabled": true | false,\n'
        '  "allow_unindented_kaiti_prose": true | false\n'
        "}"
    )
    raw = call_mllm_vision(prompt, imgs, vlm_config, max_tokens=512, temperature=0.0)
    if not raw:
        return None
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL).strip()
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        return None


def invert_book_global_rules(
    program: BookProgram,
    template: BookTemplate,
    scan_grays: dict[int, np.ndarray] | None = None,
    *,
    vlm_config: VLMConfig | None = None,
) -> BookGlobalRules:
    """Invert book-wide global folio & semantic typography rules (offline + optional 1-shot MLLM arbitration)."""
    folio_spec = _invert_folio_spec_offline(program, template)

    # Detect book domain from math-formula prevalence across decoded pages
    total_lines = 0
    math_lines = 0
    for pg in program.content.get("pages", []):
        for ln in pg.get("lines", []):
            if ln.get("style_id") in {"body", "small_body", "quote"}:
                total_lines += 1
                if "$" in str(ln.get("text", "")):
                    math_lines += 1
    math_ratio = math_lines / max(total_lines, 1)
    domain: Literal["stem_math", "humanities", "general"] = (
        "stem_math" if math_ratio >= 0.18 else ("humanities" if math_ratio <= 0.03 else "general")
    )

    body_pt = template.body_size_pt
    rules = BookGlobalRules(
        book_domain=domain,
        folio=folio_spec,
        allow_unindented_kaiti_prose=False,
        theorem_heiti_enabled=(domain == "stem_math"),
        heading_min_size_pt=max(body_pt, template.heading_size_pt),
        math_inline_normalize=(domain == "stem_math"),
        source="offline_consensus",
    )

    # Optional 1-shot MLLM global rule arbitration (1 call for the ENTIRE book!)
    if vlm_config is not None and scan_grays:
        arb = _query_mllm_global_rules(scan_grays, rules, vlm_config)
        if arb:
            if arb.get("book_domain") in {"stem_math", "humanities", "general"}:
                rules.book_domain = arb["book_domain"]
                rules.math_inline_normalize = rules.book_domain == "stem_math"
            ft = str(arb.get("folio_template", "")).strip()
            if "{n}" in ft and len(ft) <= 12:
                rules.folio.template = ft
                rules.folio.source = "mllm_verified"
            fa = arb.get("folio_align")
            if fa in {"outer_mirror", "center"}:
                rules.folio.align_mode = fa
            if isinstance(arb.get("theorem_heiti_enabled"), bool):
                rules.theorem_heiti_enabled = arb["theorem_heiti_enabled"]
            if isinstance(arb.get("allow_unindented_kaiti_prose"), bool):
                rules.allow_unindented_kaiti_prose = arb["allow_unindented_kaiti_prose"]
            rules.source = "mllm_arbitrated"

    return rules
