"""Universal Multi-Script Publishing Font Catalog & MLLM Visual Font Arbitrator.

Provides:
  1. `discover_multiscript_catalog()`: indexes 50+ CJK publishing fonts (Songti / Heiti / Kaiti /
     Fangsong / Display) plus 30+ TeX Live & system Latin Serif/Sans/Mono and 14+ OpenType Math
     families (`TeX Gyre Termes Math`, `NewComputerModernMath`, `STIX Two Math`, `TeX Gyre Pagella Math`,
     `Libertinus Math`, `Fira Math`, `IBM Plex Math`, etc.).
  2. `infer_book_font_palette_mllm()`: extracts high-res scan crops for each visual role in ANY unseen
     book (Body CJK, Heading CJK, Secondary/Callout/Quote CJK, Latin/Numerals, Math), compiles a live
     Typst 0.15 visual specimen comparison sheet of candidate families, and asks the MLLM Vision
     Arbitrator (grounded by S4 pixel-match scores) to pick the strictest visual match per role!
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from pydantic import BaseModel, Field

from ..config import VLMConfig
from ..program import BookProgram
from .retrieve import CandidateFont, discover_cjk_fonts

FontCategory = Literal[
    "cjk_songti",
    "cjk_heiti",
    "cjk_kaiti",
    "cjk_fangsong",
    "cjk_display",
    "latin_serif",
    "latin_sans",
    "latin_mono",
    "math",
]

_TEXLIVE_OTF_SUBDIRS = (
    "public/lm",
    "public/lm-math",
    "public/newcomputermodern",
    "public/tex-gyre",
    "public/tex-gyre-math",
    "public/stix2-otf",
    "public/libertinus-fonts",
    "public/xits",
    "public/fira",
    "public/firamath",
    "public/concmath-otf",
    "public/garamond-math",
    "adobe/sourceserif",
    "adobe/sourcesans",
    "adobe/sourcecodepro",
    "ibm/plex",
)


def _discover_texlive_otf_roots() -> list[Path]:
    """Dynamically locate TeX Live & system OpenType font directories without hardcoding a year or OS."""
    base_roots: list[Path] = []
    tl_parent = Path("/usr/local/texlive")
    if tl_parent.is_dir():
        for yr in sorted(tl_parent.iterdir(), reverse=True):
            cand = yr / "texmf-dist" / "fonts" / "opentype"
            if cand.is_dir():
                base_roots.append(cand)
                break
    for alt in (
        Path("/Library/TeX/Root/texmf-dist/fonts/opentype"),
        Path("/usr/share/texlive/texmf-dist/fonts/opentype"),
        Path("/usr/share/texmf/fonts/opentype"),
    ):
        if alt.is_dir() and alt not in base_roots:
            base_roots.append(alt)
    out: list[Path] = []
    for base in base_roots:
        for rel in _TEXLIVE_OTF_SUBDIRS:
            d = base / rel
            if d.is_dir():
                out.append(d)
    for sys_otf in (Path("/usr/share/fonts/opentype"), Path("/usr/local/share/fonts")):
        if sys_otf.is_dir():
            out.append(sys_otf)
    return out


_TEXLIVE_OTF_ROOTS = _discover_texlive_otf_roots()

# Clean curated Latin/Math publishing families to surface (avoids obscure Devanagari/Uncial noise)
_LATIN_SERIF_FAMILIES = (
    "Latin Modern Roman",
    "NewComputerModern10",
    "TeX Gyre Termes",
    "STIX Two Text",
    "TeX Gyre Pagella",
    "Libertinus Serif",
    "Source Serif 4",
    "IBM Plex Serif",
    "TeX Gyre Schola",
    "TeX Gyre Bonum",
    "XITS",
)
_LATIN_SANS_FAMILIES = (
    "TeX Gyre Heros",
    "Latin Modern Sans",
    "Source Sans 3",
    "IBM Plex Sans",
    "Fira Sans",
    "Libertinus Sans",
    "NewComputerModernSans10",
    "TeX Gyre Adventor",
)
_LATIN_MONO_FAMILIES = (
    "Source Code Pro",
    "Latin Modern Mono",
    "IBM Plex Mono",
    "Fira Mono",
    "TeX Gyre Cursor",
    "NewComputerModernMono10",
    "Libertinus Mono",
)
_MATH_FAMILIES = (
    "Latin Modern Math",
    "NewComputerModernMath",
    "TeX Gyre Termes Math",
    "STIX Two Math",
    "TeX Gyre Pagella Math",
    "Libertinus Math",
    "XITS Math",
    "Fira Math",
    "IBM Plex Math",
    "Concrete Math",
    "Garamond-Math",
    "TeX Gyre Schola Math",
    "TeX Gyre Bonum Math",
)

_LATIN_TO_MATH_PAIR: dict[str, str] = {
    "Latin Modern Roman": "Latin Modern Math",
    "NewComputerModern10": "NewComputerModernMath",
    "TeX Gyre Termes": "TeX Gyre Termes Math",
    "STIX Two Text": "STIX Two Math",
    "TeX Gyre Pagella": "TeX Gyre Pagella Math",
    "Libertinus Serif": "Libertinus Math",
    "XITS": "XITS Math",
    "IBM Plex Serif": "IBM Plex Math",
    "TeX Gyre Schola": "TeX Gyre Schola Math",
    "TeX Gyre Bonum": "TeX Gyre Bonum Math",
}

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_LATIN_DIGIT = re.compile(r"[A-Za-z0-9]")


# Typst 0.15 Rust fontdb family-name quirks (verified empirically via embedded PDF inspection):
#   - Typst parses trailing " CN" as CSS FontStretch::Condensed, stripping it from the registered family!
#   - FandolFang-Regular registers as "FandolFang R"; LXGWWenKai-Medium registers under its first nameID=16 "霞鶩文楷".
_TYPST_FAMILY_ALIAS: dict[str, str] = {
    "source han serif cn": "Source Han Serif",
    "source han sans cn": "Source Han Sans",
    "fandolfang": "FandolFang R",
    "lxgw wenkai": "霞鶩文楷",
}


def typst_family_name(family: str) -> str:
    """Translate a catalog/OpenType family name into the exact family string Typst 0.15 resolves."""
    s = family.strip()
    if not s:
        return s
    mapped = _TYPST_FAMILY_ALIAS.get(s.lower())
    if mapped:
        return mapped
    return s


class FontFamilyEntry(BaseModel):
    family: str
    typst_family: str = ""
    category: FontCategory
    weights: list[str] = Field(default_factory=list)
    font_dirs: list[str] = Field(default_factory=list)
    sample_path: str


class MultiScriptFontCatalog(BaseModel):
    families: list[FontFamilyEntry] = Field(default_factory=list)
    font_dirs: list[str] = Field(default_factory=list)

    def by_category(self, category: FontCategory) -> list[FontFamilyEntry]:
        return [f for f in self.families if f.category == category]

    def typst_name(self, family: str) -> str:
        """Return the exact Typst 0.15 resolvable family string for any catalog family name."""
        low = family.strip().lower()
        for f in self.families:
            if f.family.lower() == low or f.typst_family.lower() == low:
                return f.typst_family or typst_family_name(f.family)
        return typst_family_name(family)

    def has_family(self, family: str) -> bool:
        low = family.strip().lower()
        return any(f.family.lower() == low or f.typst_family.lower() == low for f in self.families)

    def resolve_family(self, requested: str, fallback_category: FontCategory, default: str) -> str:
        req = requested.strip()
        if req:
            for f in self.families:
                if f.family.lower() == req.lower() or f.typst_family.lower() == req.lower():
                    return f.family
            # Fuzzy substring match within requested category first
            for f in self.by_category(fallback_category):
                if req.lower() in f.family.lower() or f.family.lower() in req.lower():
                    return f.family
        for f in self.by_category(fallback_category):
            if f.family.lower() == default.lower():
                return f.family
        cat = self.by_category(fallback_category)
        return cat[0].family if cat else default

    def dirs_for_families(self, families: list[str]) -> list[str]:
        want = {fam.strip().lower() for fam in families if fam.strip()}
        dirs: list[str] = []
        seen: set[str] = set()
        for f in self.families:
            if f.family.lower() in want or f.typst_family.lower() in want:
                for d in f.font_dirs:
                    if d not in seen:
                        seen.add(d)
                        dirs.append(d)
        return dirs


class InferredFontPalette(BaseModel):
    body_cjk_family: str = "FZShuSong-Z01"
    body_cjk_weight: str = "regular"
    body_tracking_em: float = 0.0
    heading_cjk_family: str = "FZHei-B01"
    heading_cjk_weight: str = "bold"
    secondary_cjk_family: str = "FZKai-Z03"
    fangsong_family: str = "FZFangSong-Z02"
    latin_serif_family: str = "TeX Gyre Termes"
    latin_sans_family: str = "TeX Gyre Heros"
    latin_mono_family: str = "Source Code Pro"
    primary_latin_role: Literal["serif", "sans"] = "serif"
    math_family: str = "TeX Gyre Termes Math"
    math_bold_vector_style: Literal["bold_upright", "blackboard"] = "bold_upright"
    body_script_class: Literal["songti", "heiti", "kaiti", "fangsong"] = "songti"
    header_cjk_role: Literal["body", "heading", "secondary", "fangsong"] = "body"
    header_cjk_weight: Literal["light", "regular", "bold"] = "regular"
    footnote_cjk_role: Literal["body", "heading", "secondary", "fangsong"] = "body"
    source_note_cjk_role: Literal["body", "heading", "secondary", "fangsong"] = "body"
    caption_cjk_role: Literal["body", "heading", "secondary", "fangsong"] = "heading"
    quote_cjk_role: Literal["secondary", "fangsong", "body"] = "secondary"
    onnx_role_votes: dict[str, Any] = Field(default_factory=dict)
    specimen_sheet_path: str | None = None
    source: Literal["mllm_arbitrated", "s4_catalog_fallback"] = "s4_catalog_fallback"
    reasoning: str = ""


def _classify_cjk_family(c: CandidateFont) -> FontCategory:
    s = f"{c.family} {c.postscript_name}".lower()
    if any(k in s for k in ("fangsong", "fzfs", "fandolfang", "zhuque", "仿宋")):
        return "cjk_fangsong"
    if any(k in s for k in ("kai", "fzkt", "wenkai", "zhenkai", "楷")):
        return "cjk_kaiti"
    if any(
        k in s
        for k in (
            "hei",
            "fzht",
            "fzlt",
            "sans",
            "gothic",
            "xihei",
            "pingfang",
            "lanting",
            "黑",
        )
    ):
        return "cjk_heiti"
    if any(k in s for k in ("weibei", "libian", "baoli", "yuanti", "xingkai", "lingwai")):
        return "cjk_display"
    return "cjk_songti"


@lru_cache(maxsize=1)
def discover_multiscript_catalog() -> MultiScriptFontCatalog:
    """Discover and index ALL available CJK, Latin Serif/Sans/Mono, and OpenType Math families."""
    grouped: dict[tuple[str, FontCategory], FontFamilyEntry] = {}
    all_dirs: list[str] = []
    seen_dirs: set[str] = set()

    def _add_dir(d: str) -> None:
        if d and d not in seen_dirs and Path(d).is_dir():
            seen_dirs.add(d)
            all_dirs.append(d)

    # 1. CJK book fonts (standard + optional display faces)
    cjk_book = discover_cjk_fonts()
    cjk_all = discover_cjk_fonts(include_all_cjk=True)
    display_tokens = ("weibei", "libian", "baoli", "yuanti", "pingfang")
    cjk_candidates = list(cjk_book)
    seen_cjk_ids = {c.font_id for c in cjk_candidates}
    for c in cjk_all:
        if c.font_id in seen_cjk_ids:
            continue
        low = f"{c.family} {c.subfamily}".lower()
        if any(tok in low for tok in display_tokens) and not any(
            bad in low for bad in (" tc", " hk", " mo")
        ):
            cjk_candidates.append(c)
            seen_cjk_ids.add(c.font_id)

    for c in cjk_candidates:
        cat = _classify_cjk_family(c)
        fdir = str(Path(c.path).resolve().parent)
        _add_dir(fdir)
        key = (c.family, cat)
        if key not in grouped:
            grouped[key] = FontFamilyEntry(
                family=c.family,
                typst_family=typst_family_name(c.family),
                category=cat,
                weights=[c.subfamily],
                font_dirs=[fdir],
                sample_path=c.path,
            )
        else:
            if c.subfamily not in grouped[key].weights:
                grouped[key].weights.append(c.subfamily)
            if fdir not in grouped[key].font_dirs:
                grouped[key].font_dirs.append(fdir)

    # 2. TeX Live OpenType Latin & Math fonts
    for root in (Path(__file__).resolve().parents[3] / "fonts", *_TEXLIVE_OTF_ROOTS):
        if not root.is_dir():
            continue
        rdir = str(root.resolve())
        for fp in sorted(root.glob("*.otf")):
            try:
                tt = TTFont(fp, lazy=True)
                has_math = "MATH" in tt
                nm = tt["name"]
                fam = (nm.getDebugName(16) or nm.getDebugName(1) or fp.stem).strip()
                sub = (nm.getDebugName(17) or nm.getDebugName(2) or "Regular").strip()
                tt.close()
            except Exception:  # noqa: BLE001, S112
                continue

            cat: FontCategory | None = None
            if has_math and fam in _MATH_FAMILIES:
                cat = "math"
            elif fam in _LATIN_SERIF_FAMILIES:
                cat = "latin_serif"
            elif fam in _LATIN_SANS_FAMILIES:
                cat = "latin_sans"
            elif fam in _LATIN_MONO_FAMILIES:
                cat = "latin_mono"
            if cat is None:
                continue

            _add_dir(rdir)
            key = (fam, cat)
            stem_low = fp.stem.lower()
            is_pref_sample = (
                ("regular" in stem_low or "10-regular" in stem_low or "book" in stem_low)
                and not any(bad in stem_low for bad in ("bold", "italic", "oblique", "slanted", "cond"))
                and ("10" in stem_low or not re.search(r"[56789]|12|17", stem_low))
            )
            if key not in grouped:
                grouped[key] = FontFamilyEntry(
                    family=fam,
                    typst_family=typst_family_name(fam),
                    category=cat,
                    weights=[sub],
                    font_dirs=[rdir],
                    sample_path=str(fp.resolve()),
                )
            else:
                if sub not in grouped[key].weights:
                    grouped[key].weights.append(sub)
                if rdir not in grouped[key].font_dirs:
                    grouped[key].font_dirs.append(rdir)
                cur_stem = Path(grouped[key].sample_path).stem.lower()
                cur_is_pref = (
                    ("regular" in cur_stem or "10-regular" in cur_stem)
                    and not any(bad in cur_stem for bad in ("bold", "italic", "oblique", "slanted"))
                    and ("10" in cur_stem or not re.search(r"[56789]|12|17", cur_stem))
                )
                if is_pref_sample and not cur_is_pref:
                    grouped[key].sample_path = str(fp.resolve())

    entries = sorted(grouped.values(), key=lambda e: (e.category, e.family.lower()))
    return MultiScriptFontCatalog(families=entries, font_dirs=all_dirs)


def _crop_scan_band(
    scan_g: np.ndarray,
    pw_bp: float,
    ph_bp: float,
    bbox_bp: list[float] | tuple[float, float, float, float],
    pad_bp: float = 4.0,
) -> np.ndarray | None:
    sh, sw = scan_g.shape[:2]
    sx = sw / max(pw_bp, 1.0)
    sy = sh / max(ph_bp, 1.0)
    x0 = max(0, round((float(bbox_bp[0]) - pad_bp) * sx))
    y0 = max(0, round((float(bbox_bp[1]) - pad_bp) * sy))
    x1 = min(sw, round((float(bbox_bp[2]) + pad_bp) * sx))
    y1 = min(sh, round((float(bbox_bp[3]) + pad_bp) * sy))
    if x1 - x0 < 20 or y1 - y0 < 10:
        return None
    return scan_g[y0:y1, x0:x1]


def _extract_role_crops_and_samples(
    program: BookProgram,
    scan_grays: dict[int, np.ndarray],
) -> tuple[list[tuple[str, np.ndarray]], dict[str, str]]:
    """Extract clean native-resolution scan crops + short sample text for each universal visual role."""
    crops: list[tuple[str, np.ndarray]] = []
    samples: dict[str, str] = {
        "cjk": "永和九年岁在癸丑暮春之初书版字形采样",
        "latin": "The quick brown fox 0123456789 (A, B)",
        "math": "f(x) = integral_a^b frac(p(t), q(t)) dif t",
    }

    body_cand: tuple[float, np.ndarray, str] | None = None
    heading_cand: tuple[float, np.ndarray, str] | None = None
    header_cand: tuple[float, np.ndarray, str] | None = None
    secondary_cand: tuple[float, np.ndarray, str] | None = None
    footnote_cand: tuple[float, np.ndarray, str] | None = None
    caption_cand: tuple[float, np.ndarray, str] | None = None
    latin_cand: tuple[float, np.ndarray, str] | None = None
    math_cand: tuple[float, np.ndarray, str] | None = None

    _re_heading_txt = re.compile(
        r"^(?:第[一二三四五六七八九十\d]+[章节篇]|[一二三四五六七八九十]+、|（[一二三四五六七八九十]）|"
        r"例\s*\d+|定理|定义|命题|引理|推论|习\s*题|Chapter\s+\d|Section\s+\d|Theorem\s+\d|Definition\s+\d)"
    )
    _re_caption_txt = re.compile(r"^(?:图|表|Fig\.?|Figure|Table)\s*\d", re.IGNORECASE)
    _re_footnote_txt = re.compile(r"^(?:[①②③④⑤⑥⑦⑧⑨⑩]|资料来源|数据来源|来源|出处|摘自|注[:：]|Source:|Note:)", re.IGNORECASE)

    for pg in program.content.get("pages", []):
        pnum = int(pg["page_number"])
        scan_g = scan_grays.get(pnum)
        if scan_g is None:
            continue
        pw = float(pg.get("width_bp", 420.0))
        ph = float(pg.get("height_bp", 595.0))
        # Estimate page body left edge so indented quote lines are detected accurately
        body_x0s = [
            float(ln["source_bbox_bp"][0])
            for ln in (pg.get("lines", []) or [])
            if ln.get("source_bbox_bp")
            and len(ln["source_bbox_bp"]) == 4
            and 0.10 * ph <= float(ln["source_bbox_bp"][1]) <= 0.86 * ph
            and (float(ln["source_bbox_bp"][2]) - float(ln["source_bbox_bp"][0])) >= 0.45 * pw
            and str(ln.get("style_id", "body")) == "body"
        ]
        pg_body_x0 = float(np.percentile(body_x0s, 15)) if body_x0s else 0.12 * pw

        for ln in pg.get("lines", []) or []:
            txt = str(ln.get("text", "")).strip()
            sb = ln.get("source_bbox_bp")
            if not txt or not sb or len(sb) != 4:
                continue
            bx0, by0, bx1, by1 = (float(v) for v in sb)
            bw = bx1 - bx0
            bh = by1 - by0
            if bw < 28.0 or bh < 5.5 or bh > 45.0:
                continue
            role = str(ln.get("style_id", "body"))
            cjk_cnt = len(_RE_CJK.findall(txt))
            lat_cnt = len(_RE_LATIN_DIGIT.findall(txt))
            is_math = bool(ln.get("is_formula")) or ("$" in txt)
            in_header_band = role == "header" or by0 < 0.095 * ph
            in_footer_band = role == "folio" or by0 > 0.91 * ph
            in_body_band = (not in_header_band) and (not in_footer_band)

            # 1. Dedicated Running Header crop (so Heiti vs Songti headers are seen directly!)
            if in_header_band and cjk_cnt >= 4:
                score = float(min(cjk_cnt, 18)) + (6.0 if role == "header" else 0.0)
                if header_cand is None or score > header_cand[0]:
                    crop = _crop_scan_band(scan_g, pw, ph, sb, pad_bp=3.0)
                    if crop is not None:
                        header_cand = (score, crop, txt[:18])

            # 2. Body prose line (strictly inside body band, non-footnote, non-caption!)
            if (
                in_body_band
                and role == "body"
                and not is_math
                and cjk_cnt >= 10
                and not _re_footnote_txt.match(txt)
                and not _re_caption_txt.match(txt)
                and bw >= 0.50 * pw
            ):
                score = cjk_cnt - 0.5 * lat_cnt
                if body_cand is None or score > body_cand[0]:
                    crop = _crop_scan_band(scan_g, pw, ph, sb, pad_bp=3.5)
                    if crop is not None:
                        body_cand = (score, crop, txt[:18])

            # 3. Body Heading / Title line (STRICTLY exclude running headers!)
            if (
                in_body_band
                and not _re_footnote_txt.match(txt)
                and (
                    role in ("heading", "chapter", "section", "subsection")
                    or (bh >= 13.5 and not is_math)
                    or _re_heading_txt.match(txt)
                )
                and cjk_cnt >= 3
            ):
                score = bh * 2.5 + min(cjk_cnt, 12) + (12.0 if _re_heading_txt.match(txt) else 0.0)
                if heading_cand is None or score > heading_cand[0]:
                    crop = _crop_scan_band(scan_g, pw, ph, sb, pad_bp=4.0)
                    if crop is not None:
                        heading_cand = (score, crop, txt[:16])

            # 4. Figure / Table Caption crop (图 X-Y / 表 X-Y)
            if in_body_band and _re_caption_txt.match(txt) and cjk_cnt >= 1:
                score = float(min(len(txt), 24)) + (8.0 if txt.startswith(("图", "表")) else 0.0)
                if caption_cand is None or score > caption_cand[0]:
                    crop = _crop_scan_band(scan_g, pw, ph, sb, pad_bp=3.5)
                    if crop is not None:
                        caption_cand = (score, crop, txt[:18])

            # 5. Footnote / Source Note crop (Fangsong vs Songti vs Kaiti!)
            if (
                not in_header_band
                and not in_footer_band
                and (
                    role in ("footnote", "secondary_1")
                    or _re_footnote_txt.match(txt)
                    or (by0 >= 0.78 * ph and bh <= 10.5 and cjk_cnt >= 6)
                )
                and cjk_cnt >= 6
            ):
                score = (14.0 if _re_footnote_txt.match(txt) else 6.0) + min(cjk_cnt, 18)
                if footnote_cand is None or score > footnote_cand[0]:
                    crop = _crop_scan_band(scan_g, pw, ph, sb, pad_bp=3.0)
                    if crop is not None:
                        footnote_cand = (score, crop, txt[:18])

            # 6. Secondary / Blockquote line (STRICTLY exclude headers & footnotes — catch true Kaiti/Fangsong quotes!)
            if (
                in_body_band
                and not is_math
                and not _re_footnote_txt.match(txt)
                and not _re_heading_txt.match(txt)
                and not _re_caption_txt.match(txt)
                and cjk_cnt >= 10
                and (
                    role in ("quote", "secondary_2")
                    or (bx0 >= pg_body_x0 + 14.0 and bw >= 0.45 * pw)
                )
            ):
                score = (18.0 if role in ("quote", "secondary_2") else 10.0) + min(cjk_cnt, 20)
                if secondary_cand is None or score > secondary_cand[0]:
                    crop = _crop_scan_band(scan_g, pw, ph, sb, pad_bp=3.5)
                    if crop is not None:
                        secondary_cand = (score, crop, txt[:18])

            # 7. Latin / numeral rich line (prefer body band over footnotes!)
            if in_body_band and lat_cnt >= 6 and not is_math:
                score = float(lat_cnt) + (0.0 if _re_footnote_txt.match(txt) else 8.0)
                if latin_cand is None or score > latin_cand[0]:
                    crop = _crop_scan_band(scan_g, pw, ph, sb, pad_bp=3.5)
                    if crop is not None:
                        latin_cand = (score, crop, re.sub(r"[^A-Za-z0-9 .,()\-:;]", "", txt).strip()[:36])

            # 8. Math formula line
            if is_math and len(txt) >= 5:
                score = float(min(len(txt), 40)) + (10.0 if any(k in txt for k in ("\\frac", "\\int", "\\sum", "dim", "=")) else 0.0)
                if math_cand is None or score > math_cand[0]:
                    crop = _crop_scan_band(scan_g, pw, ph, sb, pad_bp=5.0)
                    if crop is not None:
                        math_cand = (score, crop, txt[:40])

    if body_cand is not None:
        crops.append(("SCAN: BODY PROSE", body_cand[1]))
        clean_cjk = "".join(_RE_CJK.findall(body_cand[2]))
        if len(clean_cjk) >= 6:
            samples["cjk"] = clean_cjk[:14]
    if heading_cand is not None:
        crops.append(("SCAN: HEADING / TITLE", heading_cand[1]))
    if header_cand is not None:
        crops.append(("SCAN: RUNNING HEADER", header_cand[1]))
    if caption_cand is not None:
        crops.append(("SCAN: FIG/TBL CAPTION", caption_cand[1]))
    if secondary_cand is not None:
        crops.append(("SCAN: SECONDARY / QUOTE", secondary_cand[1]))
    if footnote_cand is not None:
        crops.append(("SCAN: FOOTNOTE / NOTE", footnote_cand[1]))
    if latin_cand is not None:
        crops.append(("SCAN: LATIN & NUMERALS", latin_cand[1]))
        if len(latin_cand[2]) >= 8:
            samples["latin"] = latin_cand[2]
    if math_cand is not None:
        crops.append(("SCAN: MATH FORMULA", math_cand[1]))

    return crops, samples


def _render_candidate_specimen_sheet(
    catalog: MultiScriptFontCatalog,
    crops: list[tuple[str, np.ndarray]],
    samples: dict[str, str],
    work_dir: Path,
) -> Path | None:
    """Compile a crisp visual font specimen sheet with real Typst 0.15 & stack scan crops on top."""
    from ..typst_engine.compiler import compile_book_typst
    from ..typst_engine.palette import BookTypstPalette

    # Curate representative diverse candidates from the live catalog
    cjk_body_fams = [
        f.family
        for f in (
            catalog.by_category("cjk_songti")
            + catalog.by_category("cjk_fangsong")
            + catalog.by_category("cjk_heiti")
            + catalog.by_category("cjk_kaiti")
        )
        if f.family
        in {
            "FZShuSong-Z01",
            "Source Han Serif CN",
            "Songti SC",
            "FandolSong",
            "LXGW Neo ZhiSong Plus",
            "FZFangSong-Z02",
            "Zhuque Fangsong (technical preview)",
            "Source Han Sans CN",
            "FZHei-B01",
            "LXGW WenKai",
        }
    ][:10]
    cjk_head_fams = [
        f.family
        for f in (catalog.by_category("cjk_heiti") + catalog.by_category("cjk_songti"))
        if f.family
        in {
            "FZHei-B01",
            "Source Han Sans CN",
            "Lantinghei SC",
            "Heiti SC",
            "LXGW Neo XiHei Plus",
            "FandolHei",
        }
    ][:6]
    cjk_sec_fams = [
        f.family
        for f in (catalog.by_category("cjk_kaiti") + catalog.by_category("cjk_fangsong"))
        if f.family
        in {
            "FZKai-Z03",
            "Kaiti SC",
            "LXGW WenKai",
            "FandolKai",
            "FZFangSong-Z02",
            "Zhuque Fangsong (technical preview)",
        }
    ][:6]
    latin_fams = [
        f.family
        for f in (catalog.by_category("latin_serif") + catalog.by_category("latin_sans"))
        if f.family
        in {
            "TeX Gyre Termes",
            "STIX Two Text",
            "NewComputerModern10",
            "TeX Gyre Pagella",
            "Libertinus Serif",
            "TeX Gyre Heros",
            "Source Sans 3",
        }
    ][:7]
    math_fams = [
        f.family
        for f in catalog.by_category("math")
        if f.family
        in {
            "TeX Gyre Termes Math",
            "STIX Two Math",
            "NewComputerModernMath",
            "TeX Gyre Pagella Math",
            "Libertinus Math",
            "Fira Math",
        }
    ][:6]

    def _esc(s: str) -> str:
        return s.replace("\\", "").replace("#", "").replace("$", "").replace("[", "(").replace("]", ")")

    cjk_txt = _esc(samples["cjk"])
    lat_txt = _esc(samples["latin"])

    lines: list[str] = [
        '#set page(width: 620pt, height: auto, margin: 14pt)',
        '#set text(size: 12pt, lang: "zh", region: "cn")',
        '#set par(leading: 6pt, spacing: 6pt)',
        '=== CANDIDATE CJK BODY (20pt LARGE GLYPHS — compare serifs, stroke contrast & tilt!) ===',
    ]
    for fam in cjk_body_fams:
        tf = catalog.typst_name(fam)
        lines.append(f'`{fam}`: #text(font: "{tf}", size: 19pt, weight: "regular")[{cjk_txt[:8]} 1234]')
    lines.append('#v(5pt)\n=== CANDIDATE CJK HEADING (Heiti / Sans) ===')
    for fam in cjk_head_fams:
        tf = catalog.typst_name(fam)
        lines.append(f'`{fam}`: #text(font: "{tf}", size: 16pt, weight: "bold")[{cjk_txt[:7]} 标题样式]')
    lines.append('#v(5pt)\n=== CANDIDATE CJK SECONDARY (Kaiti / Fangsong) ===')
    for fam in cjk_sec_fams:
        tf = catalog.typst_name(fam)
        lines.append(f'`{fam}`: #text(font: "{tf}", size: 16pt)[{cjk_txt[:8]} 引文注释]')
    lines.append('#v(5pt)\n=== CANDIDATE LATIN TEXT (Serif & Sans) ===')
    for fam in latin_fams:
        lines.append(f'`{fam}`: #text(font: "{fam}", size: 13pt)[{lat_txt[:28]}  0123456789 AbgQ]')
    lines.append('#v(5pt)\n=== CANDIDATE OPENTYPE MATH ===')
    for fam in math_fams:
        lines.append(
            f'`{fam}`: #text(font: "{fam}", size: 13pt)[$f(x) = frac(a + b, c), quad '
            f'integral_0^1 x^2 dif x, quad bold(upright(R))^n, quad RR^n, quad alpha + dots.c + omega$]'
        )

    all_used = cjk_body_fams + cjk_head_fams + cjk_sec_fams + latin_fams + math_fams
    pal = BookTypstPalette(font_dirs=catalog.dirs_for_families(all_used))
    spec_dir = work_dir / "_font_specimens"
    try:
        comp = compile_book_typst("\n\n".join(lines), pal, spec_dir, ppi=144.0)
    except Exception:  # noqa: BLE001
        return None
    if not comp.page_images:
        return None

    spec_img = cv2.imread(comp.page_images[0], cv2.IMREAD_COLOR)
    if spec_img is None:
        return None
    target_w = spec_img.shape[1]

    # Stack native-res scan role crops cleanly above the rendered candidate specimens!
    top_blocks: list[np.ndarray] = []
    hdr = np.full((28, target_w, 3), 232, dtype=np.uint8)
    cv2.putText(
        hdr,
        "GROUND TRUTH 300-DPI SCAN ROLE CROPS (MATCH CANDIDATE SPECIMENS BELOW!)",
        (12, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (20, 20, 170),
        1,
        cv2.LINE_AA,
    )
    top_blocks.append(hdr)
    for label, crop_g in crops:
        ch, cw = crop_g.shape[:2]
        # Scale up crisply (especially BODY PROSE) so serifs / flat sans terminals are 100% unmistakable!
        max_cw = max(260, target_w - 250)
        max_h = 88.0 if "BODY" in label else 72.0
        sc = min(2.4, max_cw / max(cw, 1), max_h / max(ch, 1))
        nw, nh = max(40, round(cw * sc)), max(26, round(ch * sc))
        resized = cv2.cvtColor(cv2.resize(crop_g, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        row = np.full((max(nh + 10, 38), target_w, 3), 255, dtype=np.uint8)
        cv2.putText(row, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (40, 40, 40), 1, cv2.LINE_AA)
        row[5 : 5 + nh, 238 : 238 + nw] = resized
        cv2.line(row, (0, row.shape[0] - 1), (target_w, row.shape[0] - 1), (225, 225, 225), 1)
        top_blocks.append(row)

    divider = np.full((6, target_w, 3), 140, dtype=np.uint8)
    combined = np.vstack(top_blocks + [divider, spec_img])
    out_png = work_dir / "font_specimens.png"
    cv2.imwrite(str(out_png), combined)
    return out_png


def _retrieve_latin_and_math_offline(
    program: BookProgram,
    scan_grays: dict[int, np.ndarray],
    catalog: MultiScriptFontCatalog,
) -> tuple[str, str]:
    """Retrieve the book's actual Latin Serif & paired OpenType Math family by 2D pixel render-and-compare.

    Directly compares scanned Latin/digit tokens (e.g. `0-9`, `a-z`, `A-Z`) against live FreeType
    renders of `Latin Modern Roman`, `NewComputerModern10`, `TeX Gyre Termes`, `STIX Two Text`,
    `Libertinus Serif`, `TeX Gyre Pagella`, and `Source Serif 4` — ZERO hardcoded Termes default!
    """
    from PIL import Image, ImageDraw, ImageFont

    default_lat = catalog.resolve_family("TeX Gyre Termes", "latin_serif", "STIX Two Text")
    default_math = catalog.resolve_family("TeX Gyre Termes Math", "math", "STIX Two Math")

    lat_entries = [
        e
        for e in catalog.by_category("latin_serif")
        if Path(e.sample_path).is_file() and e.family in _LATIN_TO_MATH_PAIR
    ]
    if len(lat_entries) < 2:
        return default_lat, default_math

    # Extract clean body-line scan strips containing ASCII numerals/words (skipping bold theorem headings & headers!)
    # and match every candidate Latin serif family via 2D `matchTemplate` + stroke-fill similarity at exact `body_pt`!
    probes: list[tuple[str, np.ndarray, float]] = []
    body_pt = (
        float(program.spec.styles["body"].size.size_pt)
        if "body" in program.spec.styles
        else 10.5
    )
    for pg in program.content.get("pages", [])[:6]:
        pnum = int(pg["page_number"])
        scan_g = scan_grays.get(pnum)
        if scan_g is None:
            continue
        sh, sw = scan_g.shape[:2]
        pw = float(pg.get("width_bp", 420.0))
        ph = float(pg.get("height_bp", 595.0))
        sx, sy = sw / max(pw, 1.0), sh / max(ph, 1.0)
        paper_l = float(np.percentile(scan_g, 92))
        ink_l = float(np.percentile(scan_g, 4))
        ink_d = np.clip((paper_l - scan_g.astype(np.float32)) / max(paper_l - ink_l, 30.0), 0.0, 1.0)

        for ln in pg.get("lines", []):
            txt = str(ln.get("text", "") or "").strip()
            bb = ln.get("source_bbox_bp")
            if not txt or not bb or len(bb) != 4:
                continue
            x0, y0, x1, y1 = (float(v) for v in bb)
            if y0 < 0.095 * ph or y1 > 0.90 * ph:
                continue
            # Skip bold section / theorem / example headings (e.g. `1.2 ...`)
            if re.match(r"^\d+(?:\.\d+)+\s", txt):
                continue
            lh = y1 - y0
            if not (0.55 * body_pt <= lh <= 1.75 * body_pt):
                continue
            toks = re.findall(
                r"(?<![A-Za-z0-9\\])(?:\d+\.\d{1,2}|\d{3,4}|dim|sin|cos|lim|max|min|log|exp)(?![A-Za-z0-9])",
                txt,
            )
            if not toks:
                continue
            px0, py0 = max(0, round((x0 - 2.0) * sx)), max(0, round((y0 - 2.0) * sy))
            px1, py1 = min(sw, round((x1 + 2.0) * sx)), min(sh, round((y1 + 2.0) * sy))
            if px1 - px0 < 20 or py1 - py0 < 10:
                continue
            roi = ink_d[py0:py1, px0:px1]
            if float((roi > 0.25).sum()) < 16:
                continue
            probes.append((toks[0], roi, sy))
            if len(probes) >= 16:
                break
        if len(probes) >= 16:
            break

    if len(probes) < 2:
        return default_lat, default_math

    best_fam = default_lat
    best_score = -1e9
    for ent in lat_entries:
        scores: list[float] = []
        for tok, roi, sy in probes:
            sz_px = max(12, round(body_pt * sy))
            try:
                pil_f = ImageFont.truetype(ent.sample_path, size=sz_px)
                canvas = Image.new("L", (max(40, sz_px * len(tok) + 24), max(32, sz_px * 2 + 20)), 0)
                ImageDraw.Draw(canvas).text((10, 10), tok, fill=255, font=pil_f)
                arr = np.asarray(canvas, dtype=np.float32) / 255.0
                ys, xs = np.where(arr > 0.08)
                if ys.size < 8:
                    continue
                tmpl = arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
                if tmpl.shape[0] >= roi.shape[0] or tmpl.shape[1] >= roi.shape[1]:
                    continue
                res = cv2.matchTemplate(roi, tmpl, cv2.TM_CCOEFF_NORMED)
                _min_v, max_v, _min_loc, max_loc = cv2.minMaxLoc(res)
                patch = roi[max_loc[1] : max_loc[1] + tmpl.shape[0], max_loc[0] : max_loc[0] + tmpl.shape[1]]
                fill_sim = 1.0 - abs(float(patch.mean()) - float(tmpl.mean()))
                scores.append(0.75 * float(max_v) + 0.25 * fill_sim)
            except (OSError, ValueError):
                continue
        if scores:
            mean_sc = float(np.mean(scores))
            if mean_sc > best_score:
                best_score = mean_sc
                best_fam = ent.family

    paired_math = _LATIN_TO_MATH_PAIR.get(best_fam, default_math)
    math_fam = catalog.resolve_family(paired_math, "math", default_math)
    return best_fam, math_fam


def infer_book_font_palette_mllm(
    program: BookProgram,
    scan_grays: dict[int, np.ndarray],
    work_dir: Path,
    *,
    vlm_config: VLMConfig | None = None,
    s4_hint: dict[str, Any] | None = None,
    layout_boxes_by_page: dict[int, list[dict[str, Any]]] | None = None,
) -> tuple[InferredFontPalette, MultiScriptFontCatalog]:
    """Infer strict per-role CJK + Latin + OpenType Math fonts using S4 metrology + MLLM visual inspection."""
    catalog = discover_multiscript_catalog()
    work_dir.mkdir(parents=True, exist_ok=True)

    # S4 baseline body font hint (ALWAYS prefer true S4 Rank-1 font from program.fonts[0], NOT hardcoded Songti!)
    s4_body = ""
    s4_tracking = 0.0
    if program.fonts:
        s4_body = str(program.fonts[0].font_id or "")
    if not s4_body and s4_hint:
        s4_body = str(s4_hint.get("family", "") or "")
    if s4_hint:
        s4_tracking = float(s4_hint.get("tracking_em", 0.0) or 0.0)

    # Map S4 PostScript/font_id back to exact family name across ALL CJK categories (Songti/Fangsong/Heiti/Kaiti!)
    default_body = ""
    for c in discover_cjk_fonts():
        if s4_body and (c.font_id == s4_body or c.postscript_name == s4_body or c.family == s4_body):
            default_body = c.family
            break
    if not default_body:
        default_body = catalog.resolve_family(s4_body, "cjk_songti", "FZShuSong-Z01")

    # Prefer multi-weight Heiti (`Source Han Sans CN` / `FandolHei`) for headings so `weight: "bold"` renders TRUE bold!
    default_heading = (
        "Source Han Sans CN"
        if catalog.has_family("Source Han Sans CN")
        else catalog.resolve_family("FandolHei", "cjk_heiti", "FZHei-B01")
    )
    lat_serif_retrieved, math_retrieved = _retrieve_latin_and_math_offline(program, scan_grays, catalog)
    fallback = InferredFontPalette(
        body_cjk_family=default_body,
        body_tracking_em=round(s4_tracking, 4),
        heading_cjk_family=default_heading,
        secondary_cjk_family=catalog.resolve_family("FZKai-Z03", "cjk_kaiti", "FZKai-Z03"),
        fangsong_family=catalog.resolve_family("FZFangSong-Z02", "cjk_fangsong", "FZFangSong-Z02"),
        latin_serif_family=lat_serif_retrieved,
        latin_sans_family=catalog.resolve_family("TeX Gyre Heros", "latin_sans", "Source Sans 3"),
        latin_mono_family=catalog.resolve_family("Source Code Pro", "latin_mono", "Fira Mono"),
        math_family=math_retrieved,
    )

    from .font_detector_onnx import classify_book_role_scripts_onnx, script_to_font_role

    onnx_votes = classify_book_role_scripts_onnx(
        program,
        scan_grays,
        layout_boxes_by_page=layout_boxes_by_page,
    )
    body_script = onnx_votes["body"].script_class if "body" in onnx_votes else "songti"

    def _apply_onnx_roles(pal_obj: InferredFontPalette) -> InferredFontPalette:
        if not onnx_votes:
            return pal_obj
        upd: dict[str, Any] = {
            "body_script_class": body_script,
            "onnx_role_votes": {k: v.model_dump() for k, v in onnx_votes.items()},
        }
        if "header" in onnx_votes and onnx_votes["header"].confidence >= 0.65:
            upd["header_cjk_role"] = script_to_font_role(onnx_votes["header"].script_class, body_script)
            upd["header_cjk_weight"] = onnx_votes["header"].weight_class
        if "footnote" in onnx_votes and onnx_votes["footnote"].confidence >= 0.65:
            upd["footnote_cjk_role"] = script_to_font_role(onnx_votes["footnote"].script_class, body_script)
        if "source_note" in onnx_votes and onnx_votes["source_note"].confidence >= 0.65:
            upd["source_note_cjk_role"] = script_to_font_role(onnx_votes["source_note"].script_class, body_script)
        elif "footnote" in onnx_votes and onnx_votes["footnote"].confidence >= 0.65:
            upd["source_note_cjk_role"] = script_to_font_role(onnx_votes["footnote"].script_class, body_script)
        if "caption" in onnx_votes and onnx_votes["caption"].confidence >= 0.65:
            upd["caption_cjk_role"] = script_to_font_role(onnx_votes["caption"].script_class, body_script)
        if "quote" in onnx_votes and onnx_votes["quote"].confidence >= 0.65:
            qr = script_to_font_role(onnx_votes["quote"].script_class, body_script)
            upd["quote_cjk_role"] = qr if qr in ("secondary", "fangsong", "body") else "secondary"
        # When ONNX objectively verifies headings are BOLD Heiti, ensure `heading_cjk_family` supports true bold weight!
        if (
            "heading" in onnx_votes
            and onnx_votes["heading"].script_class == "heiti"
            and onnx_votes["heading"].weight_class == "bold"
            and onnx_votes["heading"].confidence >= 0.70
        ):
            cur_ent = next(
                (e for e in catalog.families if e.family.lower() == pal_obj.heading_cjk_family.lower()),
                None,
            )
            has_true_bold = cur_ent is not None and any(
                any(k in w.lower() for k in ("bold", "heavy", "semibold", "black", "demi"))
                for w in cur_ent.weights
            )
            if not has_true_bold:
                bold_heiti = next(
                    (
                        e.family
                        for e in catalog.by_category("cjk_heiti")
                        if any(
                            any(k in w.lower() for k in ("bold", "heavy", "semibold", "black"))
                            for w in e.weights
                        )
                    ),
                    None,
                )
                if bold_heiti:
                    upd["heading_cjk_family"] = bold_heiti
                    upd["heading_cjk_weight"] = "bold"
        return pal_obj.model_copy(update=upd)

    fallback = _apply_onnx_roles(fallback)
    crops, samples = _extract_role_crops_and_samples(program, scan_grays)
    specimen_png = _render_candidate_specimen_sheet(catalog, crops, samples, work_dir)
    if specimen_png is not None:
        fallback.specimen_sheet_path = str(specimen_png)

    if vlm_config is None or specimen_png is None:
        return fallback, catalog

    from ..vlm_client import call_mllm_vision, vlm_is_configured

    if not vlm_is_configured(vlm_config):
        return fallback, catalog

    spec_bgr = cv2.imread(str(specimen_png), cv2.IMREAD_COLOR)
    if spec_bgr is None:
        return fallback, catalog

    avail_summary = {
        "cjk_body": [f.family for f in catalog.by_category("cjk_songti") + catalog.by_category("cjk_fangsong") + catalog.by_category("cjk_kaiti") + catalog.by_category("cjk_heiti")],
        "cjk_heading": [f.family for f in catalog.by_category("cjk_heiti") + catalog.by_category("cjk_songti") + catalog.by_category("cjk_display")],
        "cjk_secondary": [f.family for f in catalog.by_category("cjk_kaiti") + catalog.by_category("cjk_fangsong") + catalog.by_category("cjk_songti")],
        "latin_serif": [f.family for f in catalog.by_category("latin_serif")],
        "latin_sans": [f.family for f in catalog.by_category("latin_sans")],
        "latin_mono": [f.family for f in catalog.by_category("latin_mono")],
        "math": [f.family for f in catalog.by_category("math")],
    }

    # Compute universal objective stroke physics on the BODY PROSE scan crop (fill, V/H contrast, oblique ratio)
    stroke_clue = ""
    for lbl, crop_g in crops:
        if "BODY" in lbl:
            try:
                from ..spec.hierarchy import _measure_stroke_physics

                ink_roi = np.clip((255.0 - crop_g.astype(np.float32)) / 255.0, 0.0, 1.0)
                fill, vh_ratio, obl = _measure_stroke_physics([ink_roi])
                stroke_clue = (
                    f"Measured body-crop stroke physics: ink_fill={fill:.3f}, "
                    f"V/H_stroke_contrast={vh_ratio:.2f}, oblique_edge_ratio={obl:.3f} "
                    "(Universal CJK stroke physics: Classic Songti has V/H >= 1.40 with triangular serifs; "
                    "Modern Source Han Serif has fuller strokes + clean serifs; "
                    "Sans/Heiti has V/H ~ 0.95-1.20 with uniform stroke thickness, ZERO serifs, flat terminals; "
                    "Fangsong has thin tilted strokes with low fill < 0.24 and high oblique ratio).\n"
                )
            except Exception:  # noqa: BLE001
                stroke_clue = ""
            break

    from ..harness.prompts import build_font_arbitration_prompt

    prompt = build_font_arbitration_prompt(
        stroke_clue=stroke_clue,
        default_body=default_body,
        s4_tracking=s4_tracking,
        avail_summary=avail_summary,
    )

    raw = call_mllm_vision(prompt, [spec_bgr], vlm_config, max_tokens=700, temperature=0.0)
    if not raw:
        return fallback, catalog

    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return fallback, catalog
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return fallback, catalog

    def _pick_any_cjk(name: str, cat: FontCategory, dflt: str) -> str:
        s = str(name or "").strip()
        if s and catalog.has_family(s):
            for e in catalog.families:
                if e.family.lower() == s.lower():
                    return e.family
        return catalog.resolve_family(s, cat, dflt)

    _valid_roles = ("body", "heading", "secondary", "fangsong")
    _hdr_r = str(data.get("header_cjk_role", "body")).lower()
    _fn_r = str(data.get("footnote_cjk_role", "body")).lower()
    _cap_r = str(data.get("caption_cjk_role", "heading")).lower()
    _qt_r = str(data.get("quote_cjk_role", "secondary")).lower()
    inferred = InferredFontPalette(
        body_cjk_family=_pick_any_cjk(data.get("body_cjk_family", ""), "cjk_songti", fallback.body_cjk_family),
        body_cjk_weight=str(data.get("body_cjk_weight", "regular")).lower()
        if str(data.get("body_cjk_weight", "")).lower() in ("light", "regular", "medium")
        else "regular",
        body_tracking_em=fallback.body_tracking_em,
        heading_cjk_family=_pick_any_cjk(data.get("heading_cjk_family", ""), "cjk_heiti", fallback.heading_cjk_family),
        heading_cjk_weight=str(data.get("heading_cjk_weight", "bold")).lower()
        if str(data.get("heading_cjk_weight", "")).lower() in ("regular", "medium", "semibold", "bold", "heavy")
        else "bold",
        secondary_cjk_family=_pick_any_cjk(
            data.get("secondary_cjk_family", ""), "cjk_kaiti", fallback.secondary_cjk_family
        ),
        fangsong_family=_pick_any_cjk(data.get("fangsong_family", ""), "cjk_fangsong", fallback.fangsong_family),
        header_cjk_role=_hdr_r if _hdr_r in _valid_roles else "body",  # type: ignore[arg-type]
        footnote_cjk_role=_fn_r if _fn_r in _valid_roles else "body",  # type: ignore[arg-type]
        source_note_cjk_role=_fn_r if _fn_r in _valid_roles else "body",  # type: ignore[arg-type]
        caption_cjk_role=_cap_r if _cap_r in _valid_roles else "heading",  # type: ignore[arg-type]
        quote_cjk_role=_qt_r if _qt_r in ("secondary", "fangsong", "body") else "secondary",  # type: ignore[arg-type]
        latin_serif_family=catalog.resolve_family(
            str(data.get("latin_serif_family", "")), "latin_serif", fallback.latin_serif_family
        ),
        latin_sans_family=catalog.resolve_family(
            str(data.get("latin_sans_family", "")), "latin_sans", fallback.latin_sans_family
        ),
        latin_mono_family=catalog.resolve_family(
            str(data.get("latin_mono_family", "")), "latin_mono", fallback.latin_mono_family
        ),
        primary_latin_role="sans" if str(data.get("primary_latin_role", "")).lower() == "sans" else "serif",
        math_family=catalog.resolve_family(str(data.get("math_family", "")), "math", fallback.math_family),
        math_bold_vector_style="blackboard"
        if str(data.get("math_bold_vector_style", "")).lower() == "blackboard"
        else "bold_upright",
        specimen_sheet_path=str(specimen_png),
        source="mllm_arbitrated",
        reasoning=str(data.get("reasoning", ""))[:400],
    )
    return _apply_onnx_roles(inferred), catalog
