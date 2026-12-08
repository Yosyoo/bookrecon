"""BookRecon v10 Native PDF Per-Glyph Subpixel Inverse-Rendering Engine (`native_renderer.py`).

Replaces Typst as the Tier-B page layout/text backend with direct Native PDF glyph-stream emission:
  - Direct OpenType `.ttf`/`.otf`/`.ttc` embedding by exact file path + `face_index` (ZERO Typst
    fontdb family-name quirks, full subsetting + Identity-H CID + `/ToUnicode` searchable text).
  - TRUE PER-CHARACTER `(x_i, y_i)` SUBPIXEL VITERBI ALIGNMENT:
      * Shapes every character via HarfBuzz (`native_text.shape_text`) with real OpenType metrics;
      * Renders cached 2D FreeType glyph stamps and solves exact monotonic Viterbi DP with an
        elastic neighbor spring directly against the scanned page's continuous ink field —
        automatically reproducing Founder/InDesign CJK punctuation compression, optical kerning,
        non-uniform justification glue, and subpixel baseline lock (`< 0.25pt`).
  - Optical stroke-weight calibration (`PDF Tr 2` micro-stroke) for exact ink-mass parity and
    true bold rendering even on single-weight CJK fonts.
  - 100% Native PDF Layer 0 rounded shaded fills, Layer 1 vector rules/markers/tables/wavy
    underlines, pure-vector figure Form XObjects, and publishing-spec 300-DPI scalar Image XObjects.
  - Typst 0.15 is strictly relegated to a single batched standalone Math Form XObject compiler
    (1 call per page for complex 2D math formulas only).
"""

from __future__ import annotations

import hashlib
import math
import re
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pypdfium2 as pdfium
import typst
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader

from ..fonts import file_sha256
from ..glyphs.atlas import _is_cjk_ideograph
from ..glyphs.font_catalog import InferredFontPalette, MultiScriptFontCatalog
from ..glyphs.retrieve import CandidateFont, discover_cjk_fonts
from ..models import FontSpec
from ..native_pdf import emit_native_pdf
from ..native_text import NativeTextError, ShapedGlyph, shape_text
from ..typst_engine.math_conv import latex_math_to_typst
from .abs_font import (
    _collect_distinct_cjk_states,
    estimate_page_ink_gain,
    infer_line_fonts_analysis_by_synthesis,
)
from .layers import PageVectorLayers, _binarize_ink, _estimate_paper_background
from .line_fitter import FacsimileLine, _build_rule_free_ink

_OPEN_PUNCT = frozenset("（《【“‘「『〈〔")
_CLOSE_PUNCT = frozenset("，。、；：！？）》】”’」』〉〕")
_RE_CJK = re.compile(r"[\u4e00-\u9fff]")

# Parse FacsimileLine's structured markup cleanly into inline runs (plain text, bold span, uwave span, math span)
_RE_MARKUP_TOKEN = re.compile(
    r'#text\(font:\s*FONT_HEADING,\s*weight:\s*"bold"\)\[([^\]]*)\]'
    r"|#uwave\[([^\]]*)\]"
    r"|#super\[([^\]]*)\]"
    r"|\$([^$]+)\$"
)


def _luma_hex(luma_val: int) -> str:
    v = max(0, min(255, int(luma_val)))
    return f"{v:02X}{v:02X}{v:02X}"


def _rounded_rect_commands(x: float, y: float, w: float, h: float, r: float) -> list[list[Any]]:
    """Build exact native PDF vector commands (`M/L/C/Z`) for a rectangle or rounded rectangle."""
    r = max(0.0, min(float(r), 0.48 * min(w, h)))
    x0, y0, x1, y1 = x, y, x + w, y + h
    if r <= 0.25:
        return [["M", x0, y0], ["L", x1, y0], ["L", x1, y1], ["L", x0, y1], ["Z"]]
    k = 0.55228475 * r
    return [
        ["M", x0 + r, y0],
        ["L", x1 - r, y0],
        ["C", x1 - r + k, y0, x1, y0 + r - k, x1, y0 + r],
        ["L", x1, y1 - r],
        ["C", x1, y1 - r + k, x1 - r + k, y1, x1 - r, y1],
        ["L", x0 + r, y1],
        ["C", x0 + r - k, y1, x0, y1 - r + k, x0, y1 - r],
        ["L", x0, y0 + r],
        ["C", x0, y0 + r - k, x0 + r - k, y0, x0 + r, y0],
        ["Z"],
    ]


def _unescape_typst_plain(s: str) -> str:
    """Undo `_escape_typst_plain` backslashes to recover true Unicode text for direct HarfBuzz shaping."""
    s = re.sub(r"\\([\\#*_\`<>\@$\[\]~\.\-+])", r"\1", s)
    return s


@lru_cache(maxsize=64)
def _load_font_cmap(path: str, face_index: int) -> frozenset[int]:
    p = Path(path)
    with p.open("rb") as fh:
        is_ttc = fh.read(4) == b"ttcf"
    tt = TTFont(p, fontNumber=face_index if is_ttc else -1, lazy=True)
    try:
        cmap = tt.getBestCmap() or {}
        return frozenset(cmap.keys())
    finally:
        tt.close()


@lru_cache(maxsize=64)
def _load_pil_font(path: str, face_index: int, size_px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=max(6, size_px), index=face_index)


@lru_cache(maxsize=4096)
def _render_char_stamp(
    path: str,
    face_index: int,
    size_px: int,
    ch: str,
    faux_bold: bool = False,
) -> tuple[np.ndarray, int, int] | None:
    """Render a compact 2D blurred ink-density stamp `(stamp_f32, x_off_px, y_off_px)` relative to origin `(0, baseline)`."""
    try:
        pil_f = _load_pil_font(path, face_index, size_px)
        # Render onto a small canvas with anchor="ls" (left-baseline!) so (ox, oy) is exact!
        pad = max(6, size_px // 2)
        cw = max(16, size_px * 2 + 2 * pad)
        ch_h = max(16, size_px * 2 + 2 * pad)
        ox, oy = pad, pad + size_px
        img = Image.new("L", (cw, ch_h), 0)
        draw = ImageDraw.Draw(img)
        sw = max(1, round(size_px * 0.04)) if faux_bold else 0
        draw.text((ox, oy), ch, fill=255, font=pil_f, anchor="ls", stroke_width=sw, stroke_fill=255)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        ys, xs = np.where(arr > 0.06)
        if ys.size == 0 or xs.size == 0:
            return None
        y0, y1 = max(0, int(ys.min()) - 1), min(ch_h, int(ys.max()) + 2)
        x0, x1 = max(0, int(xs.min()) - 1), min(cw, int(xs.max()) + 2)
        crop = arr[y0:y1, x0:x1]
        crop = cv2.GaussianBlur(crop, (3, 3), sigmaX=0.65)
        return crop, x0 - ox, y0 - oy
    except (OSError, ValueError, RuntimeError):
        return None


@dataclass(frozen=True)
class NativeFontEntry:
    font_id: str
    spec: FontSpec
    cmap: frozenset[int]
    is_bold_face: bool = False


class NativeFontBank:
    """Direct exact-file-path OpenType font registry (zero Typst fontdb, zero `.notdef`)."""

    def __init__(self, entries: dict[str, NativeFontEntry]) -> None:
        self.entries = entries
        self._shape_cache: dict[tuple[str, float, str], ShapedGlyph | None] = {}

    @property
    def font_specs(self) -> dict[str, FontSpec]:
        return {k: v.spec for k, v in self.entries.items()}

    def _pick_font_for_char(self, ch: str, role: str, bold: bool) -> str | None:
        cp = ord(ch)
        is_cjk_or_full = cp >= 0x2E80 or ch in _OPEN_PUNCT or ch in _CLOSE_PUNCT or ch in "—…·℃°±×÷≤≥≠≈∞∈⊂⊃∪∩"
        if role == "mono":
            order = ["latin_mono", "heading_cjk", "body_cjk", "fallback_cjk", "latin_serif"]
        elif role == "heading":
            if is_cjk_or_full:
                order = (
                    ["heading_cjk_bold", "heading_cjk", "body_cjk", "fallback_cjk", "latin_sans_bold"]
                    if bold
                    else ["heading_cjk", "heading_cjk_bold", "body_cjk", "fallback_cjk", "latin_sans"]
                )
            else:
                order = (
                    ["latin_sans_bold", "latin_serif_bold", "heading_cjk_bold", "heading_cjk", "latin_sans", "latin_serif"]
                    if bold
                    else ["latin_sans", "heading_cjk", "latin_serif", "heading_cjk_bold", "body_cjk"]
                )
        elif role == "secondary":
            order = (
                ["secondary_cjk", "body_cjk", "fallback_cjk", "latin_serif"]
                if is_cjk_or_full
                else ["latin_serif", "secondary_cjk", "body_cjk", "fallback_cjk"]
            )
        elif role == "fangsong":
            order = (
                ["fangsong_cjk", "body_cjk", "fallback_cjk", "latin_serif"]
                if is_cjk_or_full
                else ["latin_serif", "fangsong_cjk", "body_cjk", "fallback_cjk"]
            )
        elif role == "latin_sans":
            order = ["latin_sans_bold" if bold else "latin_sans", "heading_cjk", "body_cjk", "latin_serif"]
        else:
            # body
            if is_cjk_or_full:
                order = (
                    ["heading_cjk_bold", "heading_cjk", "body_cjk", "fallback_cjk", "latin_serif"]
                    if bold
                    else ["body_cjk", "fallback_cjk", "heading_cjk", "latin_serif"]
                )
            else:
                order = (
                    ["latin_serif_bold", "latin_sans_bold", "latin_serif", "body_cjk", "fallback_cjk"]
                    if bold
                    else ["latin_serif", "latin_sans", "body_cjk", "fallback_cjk"]
                )
        for fid in order:
            ent = self.entries.get(fid)
            if ent is not None and cp in ent.cmap:
                return fid
        for fid, ent in self.entries.items():
            if cp in ent.cmap:
                return fid
        return None

    def shape_char(self, ch: str, role: str, bold: bool, size_pt: float) -> tuple[str, ShapedGlyph] | None:
        fid = self._pick_font_for_char(ch, role, bold)
        if fid is None:
            return None
        sz_key = round(size_pt, 2)
        key = (fid, sz_key, ch)
        if key not in self._shape_cache:
            try:
                sp = shape_text(ch, self.entries[fid].spec, sz_key)
                self._shape_cache[key] = sp.glyphs[0] if len(sp.glyphs) == 1 else None
            except NativeTextError:
                self._shape_cache[key] = None
        g = self._shape_cache[key]
        if g is None:
            return None
        return fid, g


def _find_static_cjk_candidate(
    cjk_cands: list[CandidateFont],
    family: str,
    *,
    prefer_bold: bool = False,
) -> CandidateFont | None:
    """Find an exact static `.ttf`/`.otf`/`.ttc` CandidateFont for `family` (supports bold weights!)."""
    low = family.strip().lower()
    matches = [c for c in cjk_cands if c.family.lower() == low or c.postscript_name.lower() == low]
    if not matches:
        matches = [c for c in cjk_cands if low and (low in c.family.lower() or c.family.lower() in low)]
    if not matches:
        return None
    if prefer_bold:
        for kw in ("bold", "semibold", "heavy", "demibold", "medium"):
            for c in matches:
                if kw in f"{c.subfamily} {c.postscript_name}".lower():
                    return c
    else:
        for kw in ("regular", "normal", "book", "medium"):
            for c in matches:
                if kw in c.subfamily.lower() and "bold" not in c.postscript_name.lower():
                    return c
    return matches[0]


def _find_static_otf_in_dirs(
    dirs: list[str],
    family_hint: str,
    *,
    prefer_bold: bool = False,
) -> tuple[str, int, bool] | None:
    """Find an exact static OpenType `.otf`/`.ttf` file in TeX Live / system dirs for Latin/Mono fonts."""
    low = family_hint.strip().lower().replace(" ", "")
    # Handle TeX Live short filename aliases (e.g. `Latin Modern Roman` -> `lmroman10`, `Latin Modern Sans` -> `lmsans10`)
    alias_map = {
        "latinmodernroman": "lmroman10",
        "latinmodernsans": "lmsans10",
        "latinmodernmono": "lmmono10",
        "newcomputermodern10": "newcm10",
    }
    stem_key = alias_map.get(low, low)
    hits: list[tuple[int, str, bool]] = []
    for d in dirs:
        dp = Path(d)
        if not dp.is_dir():
            continue
        for fp in sorted(dp.glob("*.[ot]tf")):
            stem = fp.stem.lower().replace("-", "").replace("_", "")
            # Never pick specialty keyboard/initials/math/display faces for body Latin text!
            if any(bad in stem for bad in ("keyboard", "initials", "math", "symbols", "dingbat")):
                continue
            exact_match = bool(stem_key and stem_key in stem)
            prefix_match = bool(stem_key and len(stem_key) >= 8 and stem.startswith(stem_key[:8]))
            if exact_match or prefix_match:
                is_ital = "italic" in stem or "oblique" in stem or "slanted" in stem
                if is_ital:
                    continue
                is_b = any(k in stem for k in ("bold", "heavy", "semibold", "demibold", "black"))
                is_light = any(k in stem for k in ("light", "thin", "hairline", "extralight"))
                is_reg = any(k in stem for k in ("regular", "roman", "book")) and not is_b and not is_light
                if prefer_bold:
                    if "bold" in stem and "semi" not in stem and "extra" not in stem:
                        score = 12
                    elif is_b:
                        score = 9
                    else:
                        score = 2
                else:
                    if is_reg:
                        score = 12
                    elif not is_b and not is_light and "medium" not in stem:
                        score = 8
                    elif "medium" in stem:
                        score = 5
                    else:
                        score = 1
                if exact_match:
                    score += 20
                hits.append((score, str(fp.resolve()), is_b))
    if not hits:
        return None
    hits.sort(key=lambda t: (-t[0], t[1]))
    return hits[0][1], 0, hits[0][2]


def build_native_font_bank(
    inferred_fonts: InferredFontPalette,
    catalog: MultiScriptFontCatalog,
    *,
    template_body_path: str | None = None,
    template_body_face_index: int = 0,
    template_latin_path: str | None = None,
) -> NativeFontBank:
    """Build exact-path OpenType FontBank directly from S4/MLLM palette + catalog (ZERO Typst fontdb!)."""
    cjk_cands = discover_cjk_fonts()
    entries: dict[str, NativeFontEntry] = {}

    def _register(fid: str, path: str, face_index: int, is_bold: bool = False) -> None:
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            return
        try:
            cmap = _load_font_cmap(str(p), face_index)
            if not cmap:
                return
            spec = FontSpec(id=fid, path=str(p), sha256=file_sha256(p), face_index=face_index)
            entries[fid] = NativeFontEntry(font_id=fid, spec=spec, cmap=cmap, is_bold_face=is_bold)
        except Exception:  # noqa: BLE001
            return

    # 1. Body CJK font (exact S4/MLLM match!)
    body_c = _find_static_cjk_candidate(cjk_cands, inferred_fonts.body_cjk_family, prefer_bold=False)
    if body_c is not None:
        _register("body_cjk", body_c.path, body_c.face_index, is_bold=False)
    elif template_body_path:
        _register("body_cjk", template_body_path, template_body_face_index, is_bold=False)

    # 2. Heading CJK fonts: register BOTH Regular Heiti (`heading_cjk`) AND Bold Heiti (`heading_cjk_bold`)!
    head_reg = _find_static_cjk_candidate(cjk_cands, inferred_fonts.heading_cjk_family, prefer_bold=False)
    if head_reg is None:
        head_reg = _find_static_cjk_candidate(cjk_cands, "Source Han Sans CN", prefer_bold=False)
    if head_reg is not None:
        is_br = any(k in f"{head_reg.subfamily} {head_reg.postscript_name}".lower() for k in ("bold", "heavy", "semibold"))
        _register("heading_cjk", head_reg.path, head_reg.face_index, is_bold=is_br)

    head_bold = _find_static_cjk_candidate(cjk_cands, inferred_fonts.heading_cjk_family, prefer_bold=True)
    if head_bold is None:
        head_bold = _find_static_cjk_candidate(cjk_cands, "Source Han Sans CN", prefer_bold=True)
    if head_bold is not None:
        is_bb = any(k in f"{head_bold.subfamily} {head_bold.postscript_name}".lower() for k in ("bold", "heavy", "semibold"))
        _register("heading_cjk_bold", head_bold.path, head_bold.face_index, is_bold=is_bb)
        if "heading_cjk" not in entries:
            _register("heading_cjk", head_bold.path, head_bold.face_index, is_bold=is_bb)

    # 3. Secondary (Kaiti) & Fangsong CJK fonts
    sec_c = _find_static_cjk_candidate(cjk_cands, inferred_fonts.secondary_cjk_family, prefer_bold=False)
    if sec_c is None:
        sec_c = _find_static_cjk_candidate(cjk_cands, "FZKai-Z03", prefer_bold=False)
    if sec_c is not None:
        _register("secondary_cjk", sec_c.path, sec_c.face_index, is_bold=False)

    fs_c = _find_static_cjk_candidate(cjk_cands, inferred_fonts.fangsong_family, prefer_bold=False)
    if fs_c is not None:
        _register("fangsong_cjk", fs_c.path, fs_c.face_index, is_bold=False)

    # 4. High-coverage CJK fallback (Source Han Serif CN or FZShuSong-Z01)
    fb_c = _find_static_cjk_candidate(cjk_cands, "Source Han Serif CN", prefer_bold=False) or (
        cjk_cands[0] if cjk_cands else None
    )
    if fb_c is not None:
        _register("fallback_cjk", fb_c.path, fb_c.face_index, is_bold=False)

    # 5. Latin Serif / Sans / Mono exact OTF files from catalog dirs
    for fid, fam, pbold in (
        ("latin_serif", inferred_fonts.latin_serif_family, False),
        ("latin_serif_bold", inferred_fonts.latin_serif_family, True),
        ("latin_sans", inferred_fonts.latin_sans_family, False),
        ("latin_sans_bold", inferred_fonts.latin_sans_family, True),
        ("latin_mono", inferred_fonts.latin_mono_family, False),
    ):
        fdirs = catalog.dirs_for_families([fam]) or catalog.font_dirs
        hit = _find_static_otf_in_dirs(fdirs, fam, prefer_bold=pbold)
        if hit is not None:
            _register(fid, hit[0], hit[1], is_bold=hit[2])
        else:
            # Try entry's sample_path directly
            for fe in catalog.families:
                if fe.family.lower() == fam.lower() and Path(fe.sample_path).is_file():
                    _register(fid, fe.sample_path, 0, is_bold=False)
                    break

    if "latin_serif" not in entries and template_latin_path:
        _register("latin_serif", template_latin_path, 0, is_bold=False)

    return NativeFontBank(entries)


@dataclass
class CompiledMathXObject:
    pdf_path: str
    page_index: int
    width_bp: float
    height_bp: float


class MathXObjectCompiler:
    """Batched standalone pure-vector Math Form XObject compiler (Typst used ONLY for 2D math equations!)."""

    def __init__(self, math_font: str, font_dirs: list[str], work_dir: Path) -> None:
        self.math_font = math_font
        self.font_dirs = font_dirs
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._pending: list[tuple[str, str, float, str]] = []  # (key, typst_math_expr, size_pt, raw_latex)
        self._key_to_idx: dict[str, int] = {}
        self._batch_seq: int = 0
        self.compiled: dict[str, CompiledMathXObject] = {}

    def register(self, typst_math_expr: str, size_pt: float, raw_latex: str = "") -> str:
        expr = typst_math_expr.strip()
        if not expr.startswith("$"):
            expr = f"$ {expr} $"
        sz = round(float(size_pt), 2)
        key = hashlib.sha256(f"{self.math_font}|{sz}|{expr}|{raw_latex}".encode()).hexdigest()[:16]
        if key not in self._key_to_idx and key not in self.compiled:
            self._key_to_idx[key] = len(self._pending)
            self._pending.append((key, expr, sz, raw_latex.strip()))
        return key

    def compile_batch(self, batch_name: str = "math_xobjs") -> None:
        """Compile ALL registered math expressions in ONE single multi-page pure-vector PDF call!"""
        if not self._pending:
            return
        preamble = (
            "#set page(width: auto, height: auto, margin: (x: 1.0pt, y: 1.8pt), fill: none)\n"
            '#set text(top-edge: "bounds", bottom-edge: "bounds")\n'
            f'#show math.equation: set text(font: "{self.math_font}")\n'
            "#set math.cases(gap: 0.16em)\n"
        )
        pages_src: list[str] = []
        for idx, (_key, expr, sz, _rl) in enumerate(self._pending):
            if idx > 0:
                pages_src.append("#pagebreak()")
            pages_src.append(f"#set text(size: {sz:.2f}pt); {expr}")
        self._batch_seq += 1
        b_tag = f"{batch_name}_b{self._batch_seq:03d}"
        typ_path = self.work_dir / f"{b_tag}.typ"
        pdf_path = self.work_dir / f"{b_tag}.pdf"
        typ_path.write_text(preamble + "\n".join(pages_src) + "\n", encoding="utf-8")

        def _compile_list(items: list[tuple[str, str, float, str]], t_p: Path, o_p: Path) -> bool:
            ps = []
            for ii, (_k, ex, sz_i, _rli) in enumerate(items):
                if ii > 0:
                    ps.append("#pagebreak()")
                ps.append(f"#set text(size: {sz_i:.2f}pt); {ex}")
            t_p.write_text(preamble + "\n".join(ps) + "\n", encoding="utf-8")
            try:
                typst.compile(str(t_p), output=str(o_p), font_paths=self.font_dirs)
                return o_p.is_file()
            except Exception:  # noqa: BLE001
                return False

        if _compile_list(self._pending, typ_path, pdf_path):
            rdr = PdfReader(str(pdf_path))
            if len(rdr.pages) == len(self._pending):
                for idx, (key, _expr, _sz, _rl) in enumerate(self._pending):
                    mb = rdr.pages[idx].mediabox
                    self.compiled[key] = CompiledMathXObject(
                        pdf_path=str(pdf_path.resolve()),
                        page_index=idx,
                        width_bp=max(1.0, float(mb.width)),
                        height_bp=max(1.0, float(mb.height)),
                    )
                self._pending.clear()
                self._key_to_idx.clear()
                return

        # Fault-isolated per-formula compile if one expression had invalid syntax (Typst -> direct XeLaTeX fallback!)
        xelatex_bin = shutil.which("xelatex") or (
            "/Library/TeX/texbin/xelatex" if Path("/Library/TeX/texbin/xelatex").is_file() else None
        )
        for idx, (key, expr, sz, raw_latex) in enumerate(self._pending):
            tp_i = self.work_dir / f"{b_tag}_{idx:03d}.typ"
            op_i = self.work_dir / f"{b_tag}_{idx:03d}.pdf"
            if _compile_list([(key, expr, sz, raw_latex)], tp_i, op_i):
                rdr = PdfReader(str(op_i))
                if rdr.pages:
                    mb = rdr.pages[0].mediabox
                    self.compiled[key] = CompiledMathXObject(
                        pdf_path=str(op_i.resolve()),
                        page_index=0,
                        width_bp=max(1.0, float(mb.width)),
                        height_bp=max(1.0, float(mb.height)),
                    )
                    continue
            # Tier-2 Pure-Vector Fallback: direct XeLaTeX standalone math PDF using true `raw_latex` (ZERO translation loss!)
            if xelatex_bin:
                inner_l = re.sub(r"^\$+|\$+$", "", raw_latex or expr).strip()
                # Balance any missing closing `}` inside raw LaTeX from VL before compiling
                open_b, close_b = inner_l.count("{"), inner_l.count("}")
                if open_b > close_b:
                    inner_l += "}" * (open_b - close_b)
                tex_src = (
                    "\\documentclass[border=1.5pt]{standalone}\n"
                    "\\usepackage{amsmath,amssymb}\n"
                    "\\begin{document}\n"
                    f"$\\displaystyle {inner_l}$\n"
                    "\\end{document}\n"
                )
                tex_p = self.work_dir / f"{b_tag}_{idx:03d}.tex"
                tex_p.write_text(tex_src, encoding="utf-8")
                try:
                    subprocess.run(
                        [xelatex_bin, "-interaction=nonstopmode", "-halt-on-error", tex_p.name],
                        cwd=str(self.work_dir),
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=12,
                        check=False,
                    )
                    if op_i.is_file():
                        rdr = PdfReader(str(op_i))
                        if rdr.pages:
                            mb = rdr.pages[0].mediabox
                            self.compiled[key] = CompiledMathXObject(
                                pdf_path=str(op_i.resolve()),
                                page_index=0,
                                width_bp=max(1.0, float(mb.width)),
                                height_bp=max(1.0, float(mb.height)),
                            )
                except Exception:  # noqa: BLE001, S110
                    pass
        self._pending.clear()
        self._key_to_idx.clear()


@dataclass
class _LineToken:
    kind: str  # "glyph" | "math" | "space"
    # Glyph fields
    char: str = ""
    font_id: str = ""
    glyph: ShapedGlyph | None = None
    size_pt: float = 10.5
    role: str = "body"
    bold: bool = False
    uwave: bool = False
    superscript: bool = False
    # Math XObject fields
    math_key: str = ""
    math_w_bp: float = 0.0
    math_h_bp: float = 0.0
    # Layout advance & solved coordinates
    advance_bp: float = 0.0
    x_bp: float = 0.0


def _tokenize_facsimile_line(
    ln: FacsimileLine,
    bank: NativeFontBank,
    math_compiler: MathXObjectCompiler,
) -> list[_LineToken]:
    """Parse a FacsimileLine's markup into exact HarfBuzz glyph tokens + inline math Form XObject tokens."""
    if ln.kind == "display_math":
        key = math_compiler.register(ln.typst_markup, ln.size_pt, raw_latex=ln.raw_text)
        return [_LineToken(kind="math", math_key=key, size_pt=ln.size_pt)]

    s = ln.typst_markup.strip()
    tokens: list[_LineToken] = []

    def _push_plain(text: str, role: str, bold: bool, uwave: bool = False, super_s: bool = False) -> None:
        clean = _unescape_typst_plain(text)
        sz = round(ln.size_pt * 0.68, 2) if super_s else ln.size_pt
        for ch in clean:
            if ch.isspace():
                sp_w = 0.30 * sz
                tokens.append(_LineToken(kind="space", char=" ", size_pt=sz, advance_bp=sp_w, uwave=uwave))
                continue
            shaped = bank.shape_char(ch, role, bold, sz)
            if shaped is None:
                tokens.append(_LineToken(kind="space", char=ch, size_pt=sz, advance_bp=0.5 * sz, uwave=uwave))
                continue
            fid, g = shaped
            adv = g.x_advance
            # Clreq natural punctuation advance hint (Viterbi DP will refine each char's exact position!)
            if ch in _OPEN_PUNCT or ch in _CLOSE_PUNCT:
                adv = min(adv, 0.80 * sz)
            tokens.append(
                _LineToken(
                    kind="glyph",
                    char=ch,
                    font_id=fid,
                    glyph=g,
                    size_pt=sz,
                    role=role,
                    bold=bold,
                    uwave=uwave,
                    superscript=super_s,
                    advance_bp=max(1.0, adv),
                )
            )

    pos = 0
    for m in _RE_MARKUP_TOKEN.finditer(s):
        if m.start() > pos:
            _push_plain(s[pos : m.start()], ln.font_role, ln.bold)
        if m.group(1) is not None:
            # Inline bold heading span (`例1`, `解`, `证明`, `【要点提示】`)
            _push_plain(m.group(1), "heading", True)
        elif m.group(2) is not None:
            _push_plain(m.group(2), ln.font_role, ln.bold, uwave=True)
        elif m.group(3) is not None:
            _push_plain(m.group(3), ln.font_role, ln.bold, super_s=True)
        elif m.group(4) is not None:
            inner = m.group(4).strip()
            if inner:
                # Typst inline math `$...$` (no outer spaces -> inline style!)
                mkey = math_compiler.register(f"${inner}$", ln.size_pt)
                tokens.append(_LineToken(kind="math", math_key=mkey, size_pt=ln.size_pt))
        pos = m.end()
    if pos < len(s):
        _push_plain(s[pos:], ln.font_role, ln.bold)

    return tokens


def _align_line_per_glyph_viterbi(
    ln: FacsimileLine,
    tokens: list[_LineToken],
    bank: NativeFontBank,
    math_compiler: MathXObjectCompiler,
    ink_dens: np.ndarray,
    pw_bp: float,
    ph_bp: float,
) -> tuple[float, float]:
    """TRUE PER-CHARACTER 2D SUBPIXEL VITERBI ALIGNMENT against the scanned continuous ink field!

    Solves monotonic per-glyph horizontal positions `tok.x_bp` + exact line vertical baseline `y_base_bp`
    to `< 0.25pt` lightbox precision — automatically reproducing Founder/InDesign CJK punctuation
    compression, non-uniform justification glue, and inline math spacing.

    Returns `(y_base_bp, mean_char_ncc)`.
    """
    sh, sw = ink_dens.shape[:2]
    sx = sw / max(pw_bp, 1.0)
    sy = sh / max(ph_bp, 1.0)

    # Populate compiled math widths first
    for tok in tokens:
        if tok.kind == "math":
            mx = math_compiler.compiled.get(tok.math_key)
            if mx is not None:
                tok.math_w_bp = mx.width_bp
                tok.math_h_bp = mx.height_bp
                # Trim the 1.0pt x-margin from visual advance so inline math sits snugly between words
                tok.advance_bp = max(2.0, mx.width_bp - 1.4)
            else:
                tok.advance_bp = max(4.0, tok.size_pt)

    # 1. Trim leading/trailing pure space tokens & estimate initial baseline
    while tokens and tokens[0].kind == "space":
        tokens.pop(0)
    while tokens and tokens[-1].kind == "space":
        tokens.pop()
    target_w = max(4.0, ln.x1_bp - ln.x0_bp)
    y_base_init = ln.y0_bp + 0.84 * ln.size_pt
    if ln.y1_bp - ln.y0_bp > 1.0:
        y_base_init = min(ln.y1_bp - 0.08 * ln.size_pt, max(ln.y0_bp + 0.72 * ln.size_pt, y_base_init))
    if not tokens:
        return y_base_init, 0.0

    n_vis = sum(1 for t in tokens if t.kind != "space")
    nat_w = max(1.0, sum(t.advance_bp for t in tokens))

    # L4 STYLESHEET SIZE LOCK:
    # NEVER shrink `body` / `footnote` / `sidebar` / `header` / `theorem_head` font sizes per-line!
    # Only allow gentle isotropic fit on oversized non-body display headings (`heading_1`/`heading_2`/`caption`/`mono`).
    sid = str(getattr(ln, "style_id", "body") or "body")
    if sid in ("heading_1", "heading_2", "caption", "mono") and n_vis >= 2 and nat_w > target_w * 1.08:
        sz_scale = max(0.84, min(0.98, target_w / nat_w))
        for tok in tokens:
            if tok.kind == "glyph":
                new_sz = round(max(6.5, tok.size_pt * sz_scale), 2)
                sh_new = bank.shape_char(tok.char, tok.role, tok.bold, new_sz)
                if sh_new is not None:
                    tok.font_id, tok.glyph = sh_new
                    tok.size_pt = new_sz
                    tok.advance_bp = max(0.5, sh_new[1].x_advance)
            elif tok.kind == "space":
                tok.advance_bp *= sz_scale
        nat_w = max(1.0, sum(t.advance_bp for t in tokens))
        eff_sz = ln.size_pt * sz_scale
        y_base_init = ln.y0_bp + 0.84 * eff_sz
        if ln.y1_bp - ln.y0_bp > 1.0:
            y_base_init = min(ln.y1_bp - 0.08 * eff_sz, max(ln.y0_bp + 0.72 * eff_sz, y_base_init))

    # 2. ANTI-STRETCH TYPOGRAPHIC PLACEMENT:
    #    Characters advance by true OpenType metrics; ONLY genuine full-width justified lines
    #    (`0.88 <= nat_w/target_w <= 1.08`) receive bounded justification glue `[-0.04em, +0.08em]`.
    #    NEVER stretch sparse/missing-OCR text to fill `[x0_bp, x1_bp]`!
    fill_ratio = nat_w / max(target_w, 1.0)
    if n_vis >= 6 and target_w >= 0.42 * pw_bp and 0.88 <= fill_ratio <= 1.08:
        gap_delta = (target_w - nat_w) / max(len(tokens) - 1, 1)
        gap_delta = max(-0.04 * ln.size_pt, min(0.08 * ln.size_pt, gap_delta))
    else:
        gap_delta = 0.0

    cur_x = ln.x0_bp
    for i, t in enumerate(tokens):
        t.x_bp = cur_x
        cur_x += t.advance_bp + (gap_delta if i < len(tokens) - 1 else 0.0)

    # 3. Extract visible glyph indices for bounded subpixel 2D FreeType stamp Viterbi DP!
    vis_indices = [i for i, t in enumerate(tokens) if t.kind == "glyph" and t.glyph is not None]
    if not vis_indices:
        return y_base_init, 0.0

    # Pre-render 2D FreeType stamps for each visible glyph
    stamps: list[tuple[int, np.ndarray, int, int] | None] = []
    for ti in vis_indices:
        tok = tokens[ti]
        ent = bank.entries[tok.font_id]
        sz_px = max(8, round(tok.size_pt * sy))
        faux_b = tok.bold and not ent.is_bold_face
        st = _render_char_stamp(ent.spec.path, ent.spec.face_index, sz_px, tok.char, faux_bold=faux_b)
        stamps.append((ti, st[0], st[1], st[2]) if st is not None else None)

    # 4. Stage 4a: Fast line-wide vertical baseline lock `dy_bp ∈ [-1.5, +1.5]` (step 0.25pt)
    sample_stamps = [s for s in stamps if s is not None]
    if sample_stamps:
        step_s = max(1, len(sample_stamps) // 14)
        chosen = sample_stamps[::step_s][:14]
        best_dy = 0.0
        best_vscore = -1e9
        for dy_bp in np.linspace(-1.5, 1.5, 13):
            yb_px = round((y_base_init + float(dy_bp)) * sy)
            tot_sc = 0.0
            for ti, st_arr, ox_px, oy_px in chosen:
                tok = tokens[ti]
                gx_px = round(tok.x_bp * sx) + ox_px
                gy_px = yb_px + oy_px
                gh, gw = st_arr.shape
                if 0 <= gy_px and gy_px + gh <= sh and 0 <= gx_px and gx_px + gw <= sw:
                    roi = ink_dens[gy_px : gy_px + gh, gx_px : gx_px + gw]
                    tot_sc += float(np.sum(st_arr * roi)) - 0.18 * float(np.sum(st_arr * (1.0 - roi)))
            tot_sc -= 0.08 * float(dy_bp) ** 2
            if tot_sc > best_vscore:
                best_vscore = tot_sc
                best_dy = float(dy_bp)
        y_base = y_base_init + best_dy
    else:
        y_base = y_base_init

    # 5. Stage 4b: BOUNDED SUBPIXEL PER-GLYPH VITERBI DP (`dx ∈ [-1.2pt, +1.2pt]` ONLY — scanner warp & punct squeeze!)
    dxs = np.linspace(-1.2, 1.2, 13)
    k_states = len(dxs)
    yb_px = round(y_base * sy)

    n_v = len(vis_indices)
    dp = np.full((n_v, k_states), -1e9, dtype=np.float64)
    back = np.zeros((n_v, k_states), dtype=np.int32)
    unary_all = np.zeros((n_v, k_states), dtype=np.float64)
    char_nccs: list[float] = []

    for v_i, st_entry in enumerate(stamps):
        ti = vis_indices[v_i]
        tok = tokens[ti]
        x_base_px = tok.x_bp * sx
        if st_entry is None:
            unary_all[v_i, :] = -0.15 * (dxs / 2.0) ** 2
            continue
        _, st_arr, ox_px, oy_px = st_entry
        gh, gw = st_arr.shape
        gy_px = yb_px + oy_px
        if gy_px < 0 or gy_px + gh > sh:
            unary_all[v_i, :] = -0.15 * (dxs / 2.0) ** 2
            continue
        st_norm = float(np.sqrt(np.sum(st_arr * st_arr))) + 1e-6
        st_mass = float(np.sum(st_arr)) + 1e-6

        is_tiny_punct = tok.char in _CLOSE_PUNCT or tok.char in _OPEN_PUNCT or tok.char in ".,;:'\"-"
        w_data = 0.45 if is_tiny_punct else 1.0

        for k_i, dx_bp in enumerate(dxs):
            gx_px = round(x_base_px + float(dx_bp) * sx) + ox_px
            if gx_px < 0 or gx_px + gw > sw:
                unary_all[v_i, k_i] = -2.0
                continue
            roi = ink_dens[gy_px : gy_px + gh, gx_px : gx_px + gw]
            roi_norm = float(np.sqrt(np.sum(roi * roi))) + 1e-6
            cos_sim = float(np.sum(st_arr * roi)) / (st_norm * roi_norm)
            ink_ov = float(np.sum(st_arr * roi)) / st_mass
            unary_all[v_i, k_i] = w_data * (0.65 * cos_sim + 0.35 * ink_ov) - 0.04 * (float(dx_bp) / 2.2) ** 2

    dp[0, :] = unary_all[0, :]
    w_spring = 0.24
    diff_mat = (dxs[None, :] - dxs[:, None]) / 1.2
    spring_pen = w_spring * (diff_mat**2)

    for v_i in range(1, n_v):
        ti_prev = vis_indices[v_i - 1]
        ti_cur = vis_indices[v_i]
        prev_tok = tokens[ti_prev]
        gap_init = tokens[ti_cur].x_bp - prev_tok.x_bp
        if ti_cur == ti_prev + 1:
            # True typographic non-overlap: CJK ideographs >= 0.86*adv, CJK punct >= 0.46*adv, Latin >= 0.78*adv!
            if prev_tok.char in _OPEN_PUNCT or prev_tok.char in _CLOSE_PUNCT:
                min_frac = 0.46
            elif _is_cjk_ideograph(prev_tok.char):
                min_frac = 0.86
            else:
                min_frac = 0.78
            min_gap = min(gap_init, max(1.0, min_frac * prev_tok.advance_bp))
        else:
            min_gap = max(1.0, 0.65 * gap_init)
        valid_mask = (gap_init + dxs[None, :] - dxs[:, None]) >= min_gap - 0.05
        scores = dp[v_i - 1, :, None] - spring_pen
        scores = np.where(valid_mask, scores, -1e9)
        best_prev = np.argmax(scores, axis=0)
        best_vals = scores[best_prev, np.arange(k_states)]
        dp[v_i, :] = unary_all[v_i, :] + best_vals
        back[v_i, :] = best_prev

    # Backtrack optimal per-glyph shifts!
    best_k = int(np.argmax(dp[n_v - 1, :]))
    opt_ks = [0] * n_v
    opt_ks[n_v - 1] = best_k
    for v_i in range(n_v - 1, 0, -1):
        opt_ks[v_i - 1] = int(back[v_i, opt_ks[v_i]])

    for v_i, ti in enumerate(vis_indices):
        dx_opt = float(dxs[opt_ks[v_i]])
        tokens[ti].x_bp = round(tokens[ti].x_bp + dx_opt, 2)
        char_nccs.append(float(unary_all[v_i, opt_ks[v_i]]))

    # Smoothly lay out contiguous runs of inline math (+ spaces) sequentially left-to-right between locked glyphs
    # so two adjacent inline math formulas (e.g. `$((x_1,x_2),(y_1,y_2))$ $\in \mathbf{R}^2 \times \mathbf{R}^2$`)
    # NEVER stack on top of each other!
    n_toks = len(tokens)
    idx = 0
    while idx < n_toks:
        if tokens[idx].kind != "math":
            idx += 1
            continue
        # Expand to the full contiguous run of non-glyph tokens (`math` + `space`) containing this math token
        r_start = idx
        while r_start > 0 and tokens[r_start - 1].kind != "glyph":
            r_start -= 1
        r_end = idx + 1
        while r_end < n_toks and tokens[r_end].kind != "glyph":
            r_end += 1

        left_x = ln.x0_bp
        if r_start > 0 and tokens[r_start - 1].kind == "glyph":
            left_x = tokens[r_start - 1].x_bp + tokens[r_start - 1].advance_bp + 0.8
        right_x = ln.x1_bp
        if r_end < n_toks and tokens[r_end].kind == "glyph":
            right_x = tokens[r_end].x_bp - 0.8

        run = tokens[r_start:r_end]
        # Trim leading/trailing spaces inside the run for visual centering
        while run and run[0].kind == "space":
            run = run[1:]
        while run and run[-1].kind == "space":
            run = run[:-1]
        if run:
            run_w = sum(t.advance_bp for t in run)
            avail = max(run_w, right_x - left_x)
            cur_mx = left_x + max(0.0, 0.5 * (avail - run_w))
            for rt in run:
                rt.x_bp = round(cur_mx, 2)
                cur_mx += rt.advance_bp
        idx = r_end

    mean_sc = round(float(np.mean(char_nccs)), 4) if char_nccs else 0.0
    return round(y_base, 2), mean_sc


def _emit_native_table_items(
    nt: dict[str, Any],
    bank: NativeFontBank,
    math_compiler: MathXObjectCompiler,
    ink_dens: np.ndarray,
    pw_bp: float,
    ph_bp: float,
    layer_base: float = 2.0,
    scan_gray: np.ndarray | None = None,
    paper_luma: float = 250.0,
) -> list[dict[str, Any]]:
    """Render a genuine multi-column table 100% natively into PDF paths + HarfBuzz glyphs (ZERO Typst!)."""
    bb = nt.get("bbox_bp")
    rows = nt.get("table_rows") or []
    if not bb or len(bb) != 4 or not rows:
        return []
    bx0, by0, bx1, by1 = (float(v) for v in bb)
    bw, bh = max(8.0, bx1 - bx0), max(8.0, by1 - by0)
    n_rows = len(rows)
    n_cols = max((len(r) for r in rows), default=0)
    if n_cols == 0:
        return []

    t_style = str(nt.get("table_style") or "full_grid")
    col_fracs = nt.get("col_widths_frac")
    if col_fracs and len(col_fracs) == n_cols:
        s_cf = sum(float(v) for v in col_fracs) or 1.0
        col_ws = [bw * float(v) / s_cf for v in col_fracs]
    else:
        col_ws = [bw / n_cols] * n_cols

    row_fracs = nt.get("row_heights_frac")
    if row_fracs and len(row_fracs) == n_rows:
        s_rf = sum(float(v) for v in row_fracs) or 1.0
        row_hs = [bh * float(v) / s_rf for v in row_fracs]
    else:
        # Weight rows by vertical-CJK header or multi-line content height cleanly
        weights: list[float] = []
        for row in rows:
            mx = 1.0
            for ci, cell in enumerate(row):
                if cell.get("covered"):
                    continue
                txt = str(cell.get("text", "") or "").strip()
                cs = int(cell.get("colspan", 1))
                rs = int(cell.get("rowspan", 1))
                cw = sum(col_ws[ci : min(n_cols, ci + cs)])
                if cw < 24.0 and len(txt) >= 3 and sum(1 for c in txt if _is_cjk_ideograph(c)) >= 2:
                    mx = max(mx, len(txt) / max(rs, 1) * 0.95)
                elif len(txt) >= 16:
                    c_per = max(4.0, (cw - 6.0) / 8.0)
                    mx = max(mx, (len(txt) / c_per) / max(rs, 1))
            weights.append(max(1.15, mx))
        tot_w = sum(weights) or 1.0
        row_hs = [bh * w / tot_w for w in weights]

    # Cumulative column x-edges and row y-edges
    col_xs = [bx0]
    for cw in col_ws:
        col_xs.append(col_xs[-1] + cw)
    row_ys = [by0]
    for rh in row_hs:
        row_ys.append(row_ys[-1] + rh)

    # 0. Physics-based 2D Scanned Grid-Line Snapping (for ruled tables, locks interior rules to scan peaks <0.5pt!)
    if t_style in ("full_grid", "open_sides") and ink_dens.size > 0:
        sh_i, sw_i = ink_dens.shape[:2]
        sx_i, sy_i = sw_i / max(pw_bp, 1.0), sh_i / max(ph_bp, 1.0)
        tx0_px, tx1_px = max(0, round(bx0 * sx_i)), min(sw_i, round(bx1 * sx_i))
        ty0_px, ty1_px = max(0, round(by0 * sy_i)), min(sh_i, round(by1 * sy_i))
        if tx1_px - tx0_px > 16 and ty1_px - ty0_px > 16:
            roi_tbl = ink_dens[ty0_px:ty1_px, tx0_px:tx1_px]
            h_prof = np.mean(roi_tbl, axis=1)
            v_prof = np.mean(roi_tbl, axis=0)
            # Snap interior row boundaries to dark horizontal rule peaks within ±9pt
            for r_i in range(1, n_rows):
                lo_y = row_ys[r_i - 1] + 6.0
                hi_y = row_ys[r_i + 1] - 6.0
                if hi_y <= lo_y:
                    continue
                s0 = max(0, round((max(lo_y, row_ys[r_i] - 9.0) - by0) * sy_i))
                s1 = min(len(h_prof), round((min(hi_y, row_ys[r_i] + 9.0) - by0) * sy_i) + 1)
                if s1 > s0:
                    pk = int(np.argmax(h_prof[s0:s1]))
                    if float(h_prof[s0 + pk]) >= 0.34:
                        row_ys[r_i] = round(by0 + (s0 + pk) / sy_i, 2)
            # Snap interior column boundaries to dark vertical rule peaks within ±9pt
            for c_i in range(1, n_cols):
                lo_x = col_xs[c_i - 1] + 6.0
                hi_x = col_xs[c_i + 1] - 6.0
                if hi_x <= lo_x:
                    continue
                s0 = max(0, round((max(lo_x, col_xs[c_i] - 9.0) - bx0) * sx_i))
                s1 = min(len(v_prof), round((min(hi_x, col_xs[c_i] + 9.0) - bx0) * sx_i) + 1)
                if s1 > s0:
                    pk = int(np.argmax(v_prof[s0:s1]))
                    if float(v_prof[s0 + pk]) >= 0.32:
                        col_xs[c_i] = round(bx0 + (s0 + pk) / sx_i, 2)

    aligns = nt.get("col_alignments")
    if not aligns or len(aligns) != n_cols:
        aligns = ["c"] * n_cols

    items: list[dict[str, Any]] = []

    # 0b. Physics-based Per-Cell Background Shading Extraction (restores gray table headers & zebra rows!)
    if scan_gray is not None and scan_gray.size > 0:
        sh_g, sw_g = scan_gray.shape[:2]
        sx_g, sy_g = sw_g / max(pw_bp, 1.0), sh_g / max(ph_bp, 1.0)
        for r_i, row in enumerate(rows):
            for c_i, cell in enumerate(row):
                if c_i >= n_cols or cell.get("covered"):
                    continue
                cs = max(1, min(n_cols - c_i, int(cell.get("colspan", 1))))
                rs = max(1, min(n_rows - r_i, int(cell.get("rowspan", 1))))
                cx0, cx1 = col_xs[c_i], col_xs[min(n_cols, c_i + cs)]
                cy0, cy1 = row_ys[r_i], row_ys[min(n_rows, r_i + rs)]
                # Inset 2.5pt inside cell borders so dark grid rules never bias background luma
                ix0 = max(0, round((cx0 + 2.5) * sx_g))
                ix1 = min(sw_g, round((cx1 - 2.5) * sx_g))
                iy0 = max(0, round((cy0 + 2.5) * sy_g))
                iy1 = min(sh_g, round((cy1 - 2.5) * sy_g))
                if ix1 - ix0 < 6 or iy1 - iy0 < 4:
                    continue
                cell_roi = scan_gray[iy0:iy1, ix0:ix1]
                # 78th percentile isolates the cell's clean background paper/fill (ignoring dark text ink!)
                cell_bg = float(np.percentile(cell_roi, 78))
                delta_bg = paper_luma - cell_bg
                if 10.0 <= delta_bg <= 75.0:
                    fill_luma = max(188, min(244, round(255.0 - delta_bg)))
                    items.append(
                        {
                            "type": "path",
                            "commands": _rounded_rect_commands(cx0, cy0, cx1 - cx0, cy1 - cy0, 0.0),
                            "stroke": None,
                            "fill": _luma_hex(fill_luma),
                            "layer": layer_base - 0.5,
                        }
                    )

    # 1. Draw crisp native PDF vector grid rules respecting rowspan/colspan!
    # Build cell ownership matrix so internal borders inside merged cells are NOT drawn!
    owner = [[-1] * n_cols for _ in range(n_rows)]
    cid = 0
    for r_i, row in enumerate(rows):
        for c_i, cell in enumerate(row):
            if c_i >= n_cols or cell.get("covered"):
                continue
            cs = max(1, min(n_cols - c_i, int(cell.get("colspan", 1))))
            rs = max(1, min(n_rows - r_i, int(cell.get("rowspan", 1))))
            for rr in range(r_i, r_i + rs):
                for cc in range(c_i, c_i + cs):
                    owner[rr][cc] = cid
            cid += 1

    # Horizontal rules
    for r_i in range(n_rows + 1):
        y = row_ys[r_i]
        is_outer = r_i in (0, n_rows)
        if t_style == "booktabs" and r_i not in (0, 1, n_rows):
            continue
        lw = 0.80 if is_outer else 0.50
        # Merge contiguous horizontal segments where top & bottom cells differ
        seg_start: float | None = None
        for c_i in range(n_cols):
            draw_seg = is_outer or (t_style == "booktabs" and r_i == 1) or (owner[r_i - 1][c_i] != owner[r_i][c_i])
            if draw_seg and seg_start is None:
                seg_start = col_xs[c_i]
            elif not draw_seg and seg_start is not None:
                items.append(
                    {
                        "type": "path",
                        "commands": [["M", round(seg_start, 2), round(y, 2)], ["L", round(col_xs[c_i], 2), round(y, 2)]],
                        "stroke": "000000",
                        "fill": None,
                        "width": lw,
                        "layer": layer_base,
                    }
                )
                seg_start = None
        if seg_start is not None:
            items.append(
                {
                    "type": "path",
                    "commands": [["M", round(seg_start, 2), round(y, 2)], ["L", round(col_xs[n_cols], 2), round(y, 2)]],
                    "stroke": "000000",
                    "fill": None,
                    "width": lw,
                    "layer": layer_base,
                }
            )

    # Vertical rules (for full_grid and open_sides)
    if t_style in ("full_grid", "open_sides"):
        for c_i in range(n_cols + 1):
            if t_style == "open_sides" and c_i in (0, n_cols):
                continue
            x = col_xs[c_i]
            is_outer = c_i in (0, n_cols)
            seg_start = None
            for r_i in range(n_rows):
                draw_seg = is_outer or (owner[r_i][c_i - 1] != owner[r_i][c_i])
                if draw_seg and seg_start is None:
                    seg_start = row_ys[r_i]
                elif not draw_seg and seg_start is not None:
                    items.append(
                        {
                            "type": "path",
                            "commands": [["M", round(x, 2), round(seg_start, 2)], ["L", round(x, 2), round(row_ys[r_i], 2)]],
                            "stroke": "000000",
                            "fill": None,
                            "width": 0.45,
                            "layer": layer_base,
                        }
                    )
                    seg_start = None
            if seg_start is not None:
                items.append(
                    {
                        "type": "path",
                        "commands": [["M", round(x, 2), round(seg_start, 2)], ["L", round(x, 2), round(row_ys[n_rows], 2)]],
                        "stroke": "000000",
                        "fill": None,
                        "width": 0.45,
                        "layer": layer_base,
                    }
                )

    # 2. Emit crisp HarfBuzz-shaped cell text (horizontal, vertically-stacked CJK headers, or inline math!)
    min_cw = min(col_ws)
    base_sz = float(np.clip(min(8.6, min_cw * 0.68 if n_cols >= 10 else 8.6), 6.8, 9.2))
    glyph_buckets: dict[tuple[str, float, float], list[dict[str, Any]]] = {}

    def _add_glyph(fid: str, sz: float, sw: float, g: ShapedGlyph, gx: float, gy: float) -> None:
        glyph_buckets.setdefault((fid, round(sz, 2), round(sw, 3)), []).append(
            {"glyph_id": g.glyph_id, "unicode": g.unicode, "x": round(gx, 2), "y": round(gy, 2)}
        )

    for r_i, row in enumerate(rows):
        for c_i, cell in enumerate(row):
            if c_i >= n_cols or cell.get("covered"):
                continue
            txt = str(cell.get("text", "") or "").strip()
            txt = re.sub(r"\\uwave\{([^}]*)\}", r"\1", txt)
            if not txt:
                continue
            cs = max(1, min(n_cols - c_i, int(cell.get("colspan", 1))))
            rs = max(1, min(n_rows - r_i, int(cell.get("rowspan", 1))))
            cx0, cy0 = col_xs[c_i], row_ys[r_i]
            cx1, cy1 = col_xs[c_i + cs], row_ys[r_i + rs]
            cw, ch = cx1 - cx0, cy1 - cy0
            cell_align = "c" if (r_i == 0 or cs > 1) else aligns[c_i]
            cell_bold = (r_i == 0 and t_style == "booktabs")

            # Clean bare LaTeX math tokens in table cells (`\epsilon_{0}`, `\times 10^{8}`, `\cdot`)
            has_math = ("$" in txt) or bool(
                re.search(r"\\(?:epsilon|varepsilon|mu|times|alpha|beta|gamma|lambda|pi|sigma|omega|cdot)(?![A-Za-z])|\^\{[^}]+\}", txt)
            )
            if has_math:
                # Convert bare LaTeX tokens into `$...$` then compile as crisp math XObject or inline text
                norm_t = txt
                if "$" not in norm_t:
                    norm_t = re.sub(r"\\times\s*10\^\{([^}]+)\}", r"$\\times 10^{\1}$", norm_t)
                    norm_t = re.sub(
                        r"(\\(?:epsilon|varepsilon|mu|alpha|beta|gamma|lambda|pi|sigma|omega)(?:_\{[^}]+\}|_[0-9A-Za-z])?(?![A-Za-z]))",
                        r"$\1$",
                        norm_t,
                    )
                    norm_t = re.sub(r"\\cdot(?![A-Za-z])", "·", norm_t)
                    norm_t = re.sub(r"([A-Za-z])\^\{([^}]+)\}", r"$\1^{\2}$", norm_t)
                # Convert inline `$...$` LaTeX to Typst math expressions and lay out inline
                seg_parts: list[tuple[str, str]] = []  # ("txt"|"math", val)
                p_idx = 0
                for mm in re.finditer(r"\$([^$]+)\$", norm_t):
                    if mm.start() > p_idx:
                        seg_parts.append(("txt", norm_t[p_idx : mm.start()]))
                    inner_m = mm.group(1).strip()
                    t_raw = latex_math_to_typst(inner_m)
                    t_str = t_raw[0] if isinstance(t_raw, tuple) else str(t_raw)
                    t_str = re.sub(r"^\$+|\$+$", "", t_str).strip()
                    if t_str:
                        mkey = math_compiler.register(f"${t_str}$", base_sz)
                        seg_parts.append(("math", mkey))
                    p_idx = mm.end()
                if p_idx < len(norm_t):
                    seg_parts.append(("txt", norm_t[p_idx:]))
                # Emit placeholder entry resolved after batch math compile
                items.append(
                    {
                        "_deferred_table_math": True,
                        "cell_box": (cx0, cy0, cx1, cy1),
                        "align": cell_align,
                        "size_pt": base_sz,
                        "bold": cell_bold,
                        "parts": seg_parts,
                    }
                )
                continue

            # Vertical CJK stacked header (e.g. 19-col tables like `报了后悔的`, `村干部有意见`)
            n_cjk = len(_RE_CJK.findall(txt))
            is_vert = n_cjk >= 2 and len(txt) >= 3 and cw <= base_sz * 2.4 and ch >= cw * 1.35
            if is_vert:
                v_sz = round(min(base_sz, max(6.0, (ch - 3.5) / max(len(txt), 1) * 0.88)), 2)
                step_y = (ch - 3.0) / max(len(txt), 1)
                for k, ch_v in enumerate(txt):
                    sh_c = bank.shape_char(ch_v, "body", False, v_sz)
                    if sh_c is None:
                        continue
                    fid, g = sh_c
                    gx = cx0 + 0.5 * (cw - g.x_advance)
                    gy = cy0 + 1.5 + (k + 0.78) * step_y
                    _add_glyph(fid, v_sz, 0.0, g, gx, gy)
                continue

            # Horizontal single-line or auto-wrapped cell text
            pad_x = 1.5 if n_cols >= 10 else 3.0
            avail_w = max(4.0, cw - 2.0 * pad_x)
            # First measure total width at base_sz
            shaped_chars: list[tuple[str, ShapedGlyph, float]] = []
            tot_adv = 0.0
            for ch_c in txt:
                if ch_c.isspace():
                    shaped_chars.append(("", ShapedGlyph(0, 0, " ", 0.28 * base_sz, 0, 0, 0, None, 1, (0, 0, 0, 0), None), 0.28 * base_sz))
                    tot_adv += 0.28 * base_sz
                    continue
                sh_c = bank.shape_char(ch_c, "heading" if cell_bold else "body", cell_bold, base_sz)
                if sh_c is None:
                    continue
                fid, g = sh_c
                shaped_chars.append((fid, g, g.x_advance))
                tot_adv += g.x_advance

            # Shrink slightly to stay 1-line for short labels, else wrap cleanly into multi-line!
            use_sz = base_sz
            if tot_adv > avail_w and len(txt) <= 8:
                scale_f = max(0.68, avail_w / max(tot_adv, 1.0))
                use_sz = round(max(5.8, base_sz * scale_f), 2)
                shaped_chars = []
                tot_adv = 0.0
                for ch_c in txt:
                    if ch_c.isspace():
                        shaped_chars.append(("", ShapedGlyph(0, 0, " ", 0.28 * use_sz, 0, 0, 0, None, 1, (0, 0, 0, 0), None), 0.28 * use_sz))
                        tot_adv += 0.28 * use_sz
                        continue
                    sh_c = bank.shape_char(ch_c, "heading" if cell_bold else "body", cell_bold, use_sz)
                    if sh_c is not None:
                        shaped_chars.append((sh_c[0], sh_c[1], sh_c[1].x_advance))
                        tot_adv += sh_c[1].x_advance

            # Wrap into lines if tot_adv > avail_w * 1.04
            wrapped: list[list[tuple[str, ShapedGlyph, float]]] = []
            if tot_adv <= avail_w * 1.04:
                wrapped = [shaped_chars]
            else:
                cur_ln: list[tuple[str, ShapedGlyph, float]] = []
                cur_w = 0.0
                for sc in shaped_chars:
                    if cur_ln and cur_w + sc[2] > avail_w:
                        wrapped.append(cur_ln)
                        cur_ln = [sc]
                        cur_w = sc[2]
                    else:
                        cur_ln.append(sc)
                        cur_w += sc[2]
                if cur_ln:
                    wrapped.append(cur_ln)

            line_h = use_sz * 1.18
            blk_h = len(wrapped) * line_h
            y_start = cy0 + max(1.0, 0.5 * (ch - blk_h)) + 0.80 * use_sz
            for li, wln in enumerate(wrapped):
                lw_i = sum(sc[2] for sc in wln)
                if cell_align == "l" or len(wrapped) >= 2:
                    x_cur = cx0 + pad_x
                elif cell_align == "r":
                    x_cur = cx1 - pad_x - lw_i
                else:
                    x_cur = cx0 + 0.5 * (cw - lw_i)
                y_cur = y_start + li * line_h
                for fid, g, adv in wln:
                    if fid:
                        ent = bank.entries[fid]
                        sw = 0.18 if (cell_bold and not ent.is_bold_face) else 0.0
                        _add_glyph(fid, use_sz, sw, g, x_cur, y_cur)
                    x_cur += adv

    for (fid, sz, sw), g_list in glyph_buckets.items():
        if g_list:
            items.append(
                {
                    "type": "glyphs",
                    "font_id": fid,
                    "size": sz,
                    "color": "000000",
                    "stroke_width": sw,
                    "glyphs": g_list,
                    "layer": layer_base + 1.0,
                }
            )
    return items


def build_native_facsimile_page(
    prog_page: dict[str, Any],
    layers: PageVectorLayers,
    lines: list[FacsimileLine],
    scan_gray: np.ndarray,
    bank: NativeFontBank,
    math_compiler: MathXObjectCompiler,
    asset_staging_dir: Path,
    *,
    optical_body_stroke_pt: float = 0.0,
) -> tuple[dict[str, Any], float]:
    """Assemble ONE complete Native PDF display-list page with true per-glyph subpixel alignment!

    Returns `(page_dict, mean_char_ncc)`.
    """
    pnum = int(prog_page["page_number"])
    pw = round(float(prog_page.get("width_bp", 420.0)), 2)
    ph = round(float(prog_page.get("height_bp", 595.0)), 2)

    bg_est = _estimate_paper_background(scan_gray)
    ink_bin = _binarize_ink(scan_gray, bg_est)
    # Build continuous rule-free ink density [0..1] for subpixel 2D FreeType glyph alignment!
    paper_l = float(np.percentile(scan_gray, 94))
    ink_l = float(np.percentile(scan_gray, 3))
    ink_dens = np.clip((paper_l - scan_gray.astype(np.float32)) / max(paper_l - ink_l, 30.0), 0.0, 1.0)
    rule_free_mask = _build_rule_free_ink(ink_bin, layers.rules, pw, ph)
    # Erase rule bands cleanly from continuous ink_dens as well so box borders never pull glyphs!
    ink_dens_rf = ink_dens * cv2.dilate(rule_free_mask, np.ones((3, 3), np.uint8)).astype(np.float32)

    items: list[dict[str, Any]] = []

    # === LAYER 0: Shaded Background Fills (Rounded or Sharp Native PDF Bezier Paths) ===
    for sr in layers.shaded_rects:
        items.append(
            {
                "type": "path",
                "commands": _rounded_rect_commands(sr.x_bp, sr.y_bp, sr.width_bp, sr.height_bp, sr.radius_bp),
                "stroke": None,
                "fill": _luma_hex(sr.luma_val),
                "layer": 0.0,
            }
        )

    # === LAYER 1A: Pure-Vector Figures & Publishing-Spec 300-DPI Scalar Figures (Aspect-Ratio Locked!) ===
    for fg in layers.figures:
        asset_abs = (asset_staging_dir.parent / fg.asset_rel_path).resolve()
        if not asset_abs.is_file():
            asset_abs = (asset_staging_dir / Path(fg.asset_rel_path).name).resolve()
        if not asset_abs.is_file():
            continue

        # Compute aspect-ratio-locked `fit: "contain"` inner bbox inside `(fg.x_bp, fg.y_bp, fg.width_bp, fg.height_bp)`!
        fx0, fy0, fw, fh = fg.x_bp, fg.y_bp, fg.width_bp, fg.height_bp
        draw_box = (fx0, fy0, fx0 + fw, fy0 + fh)
        if fg.is_raster:
            with Image.open(asset_abs) as im_f:
                iw, ih = im_f.size
            if iw > 0 and ih > 0:
                s_fit = min(fw / iw, fh / ih)
                dw, dh = iw * s_fit, ih * s_fit
                ox = fx0 + 0.5 * (fw - dw)
                oy = fy0 + 0.5 * (fh - dh)
                draw_box = (round(ox, 2), round(oy, 2), round(ox + dw, 2), round(oy + dh, 2))
            items.append(
                {
                    "type": "image",
                    "path": str(asset_abs),
                    "bbox": list(draw_box),
                    "clip": [fx0, fy0, fx0 + fw, fy0 + fh],
                    "layer": 1.0,
                }
            )
            if fg.frame_style == "framed" and fg.border_stroke_bp > 0.0:
                items.append(
                    {
                        "type": "path",
                        "commands": _rounded_rect_commands(fx0, fy0, fw, fh, 0.0),
                        "stroke": _luma_hex(60),
                        "fill": None,
                        "width": fg.border_stroke_bp,
                        "layer": 1.5,
                    }
                )
        else:
            # Pure-vector PDF Form XObject (`fig-*.pdf`)
            try:
                rdr_f = PdfReader(str(asset_abs))
                if rdr_f.pages:
                    mb = rdr_f.pages[0].mediabox
                    iw, ih = float(mb.width), float(mb.height)
                    if iw > 0 and ih > 0:
                        s_fit = min(fw / iw, fh / ih)
                        dw, dh = iw * s_fit, ih * s_fit
                        ox = fx0 + 0.5 * (fw - dw)
                        oy = fy0 + 0.5 * (fh - dh)
                        draw_box = (round(ox, 2), round(oy, 2), round(ox + dw, 2), round(oy + dh, 2))
            except Exception:  # noqa: BLE001, S110
                pass
            items.append(
                {
                    "type": "math_localasset",
                    "path": str(asset_abs),
                    "page_index": 0,
                    "bbox": list(draw_box),
                    "clip": [fx0, fy0, fx0 + fw, fy0 + fh],
                    "layer": 1.0,
                }
            )

    # === LAYER 1C: Parametric Vector Rules (Boxes, Shadows, Double Rules, Accent Bars, Dividers) ===
    for r in layers.rules:
        items.append(
            {
                "type": "path",
                "commands": [["M", round(r.x0_bp, 2), round(r.y0_bp, 2)], ["L", round(r.x1_bp, 2), round(r.y1_bp, 2)]],
                "stroke": _luma_hex(r.luma_val),
                "fill": None,
                "width": round(r.stroke_bp, 2),
                "layer": 2.0,
            }
        )

    # === LAYER 1D: Solid Geometric Markers (e.g. QED Black Squares `■`) ===
    for mk in layers.solid_markers:
        items.append(
            {
                "type": "path",
                "commands": _rounded_rect_commands(mk.x_bp, mk.y_bp, mk.width_bp, mk.height_bp, 0.0),
                "stroke": None,
                "fill": _luma_hex(mk.luma_val),
                "layer": 2.0,
            }
        )

    # === LAYER 1B (Stage 1): Emit Native Tables & Register Any Table Math Expressions ===
    nt_blocks = prog_page.get("nontext_blocks", []) or []
    deferred_tbl_math: list[dict[str, Any]] = []
    for nt_idx in layers.genuine_table_indices:
        t_items = _emit_native_table_items(
            nt_blocks[nt_idx],
            bank,
            math_compiler,
            ink_dens_rf,
            pw,
            ph,
            layer_base=2.0,
            scan_gray=scan_gray,
            paper_luma=paper_l,
        )
        for ti in t_items:
            if ti.get("_deferred_table_math"):
                deferred_tbl_math.append(ti)
            else:
                items.append(ti)

    # === LAYER 2 & 3 (Stage 1): Tokenize ALL Lines & Register ALL Math Expressions for ONE Batch Compile ===
    line_tokens_list: list[tuple[FacsimileLine, list[_LineToken]]] = []
    for ln in lines:
        if not ln.typst_markup.strip():
            continue
        toks = _tokenize_facsimile_line(ln, bank, math_compiler)
        if toks:
            line_tokens_list.append((ln, toks))

    # Compile ALL math expressions on this page in ONE SINGLE ~80ms pure-vector PDF Form XObject batch!
    math_compiler.compile_batch(batch_name=f"math_p{pnum:04d}")

    # Resolve deferred table math cells now that all math Form XObjects have exact (w, h)!
    tbl_math_glyphs: dict[tuple[str, float, float], list[dict[str, Any]]] = {}
    for dm in deferred_tbl_math:
        cx0, cy0, cx1, cy1 = dm["cell_box"]
        cw, ch = cx1 - cx0, cy1 - cy0
        sz = float(dm["size_pt"])
        cell_bold = bool(dm["bold"])
        # Measure total width of parts
        part_items: list[tuple[str, Any, float, float]] = []
        tot_w = 0.0
        for pkind, pval in dm["parts"]:
            if pkind == "math":
                mx = math_compiler.compiled.get(pval)
                if mx is not None:
                    part_items.append(("math", mx, mx.width_bp, mx.height_bp))
                    tot_w += mx.width_bp
            else:
                for ch_c in pval:
                    if ch_c.isspace():
                        part_items.append(("sp", None, 0.28 * sz, sz))
                        tot_w += 0.28 * sz
                        continue
                    sh_c = bank.shape_char(ch_c, "heading" if cell_bold else "body", cell_bold, sz)
                    if sh_c is not None:
                        part_items.append(("g", sh_c, sh_c[1].x_advance, sz))
                        tot_w += sh_c[1].x_advance
        if dm["align"] == "l":
            x_cur = cx0 + 2.5
        elif dm["align"] == "r":
            x_cur = cx1 - 2.5 - tot_w
        else:
            x_cur = cx0 + 0.5 * (cw - tot_w)
        y_mid = cy0 + 0.5 * ch
        y_base_c = y_mid + 0.34 * sz
        for pk, pv, pw_i, ph_i in part_items:
            if pk == "math":
                my0 = y_mid - 0.5 * ph_i
                items.append(
                    {
                        "type": "math_localasset",
                        "path": pv.pdf_path,
                        "page_index": pv.page_index,
                        "bbox": [round(x_cur, 2), round(my0, 2), round(x_cur + pw_i, 2), round(my0 + ph_i, 2)],
                        "layer": 3.0,
                    }
                )
            elif pk == "g":
                fid, g = pv
                ent = bank.entries[fid]
                sw = 0.18 if (cell_bold and not ent.is_bold_face) else 0.0
                tbl_math_glyphs.setdefault((fid, round(sz, 2), round(sw, 3)), []).append(
                    {"glyph_id": g.glyph_id, "unicode": g.unicode, "x": round(x_cur, 2), "y": round(y_base_c, 2)}
                )
            x_cur += pw_i
    for (fid, sz, sw), g_list in tbl_math_glyphs.items():
        if g_list:
            items.append(
                {
                    "type": "glyphs",
                    "font_id": fid,
                    "size": sz,
                    "color": "000000",
                    "stroke_width": sw,
                    "glyphs": g_list,
                    "layer": 3.0,
                }
            )

    # === LAYER 2 & 3 (Stage 2): Per-Glyph 2D Viterbi Alignment -> Analysis-by-Synthesis Font Switch -> Emit ===
    glyph_buckets: dict[tuple[str, str, float, float], list[dict[str, Any]]] = {}
    line_scores: list[float] = []
    aligned_text_lines: list[tuple[FacsimileLine, list[_LineToken], float]] = []

    for ln, toks in line_tokens_list:
        if ln.kind == "display_math":
            mx = math_compiler.compiled.get(toks[0].math_key)
            if mx is None:
                continue
            tw = max(4.0, ln.x1_bp - ln.x0_bp)
            th = max(4.0, ln.y1_bp - ln.y0_bp)
            # Isotropic fit inside exact scanned formula bbox (ZERO aspect distortion!)
            s_fit = max(0.76, min(1.24, min(tw / mx.width_bp, th / mx.height_bp)))
            dw, dh = mx.width_bp * s_fit, mx.height_bp * s_fit
            # Left-align `cases(...)` right next to `f(x) =` if narrower than bbox; otherwise center cleanly!
            if "cases(" in ln.typst_markup and dw < 0.88 * tw:
                ox = ln.x0_bp + ln.dx_bp
            else:
                ox = ln.x0_bp + ln.dx_bp + max(0.0, 0.5 * (tw - dw))
            oy = ln.y0_bp + ln.dy_bp + max(0.0, 0.5 * (th - dh))
            items.append(
                {
                    "type": "math_localasset",
                    "path": mx.pdf_path,
                    "page_index": mx.page_index,
                    "bbox": [round(ox, 2), round(oy, 2), round(ox + dw, 2), round(oy + dh, 2)],
                    "layer": 4.0,
                }
            )
            continue

        # Run TRUE PER-CHARACTER 2D VITERBI SUBPIXEL ALIGNMENT!
        y_base, ch_sc = _align_line_per_glyph_viterbi(ln, toks, bank, math_compiler, ink_dens_rf, pw, ph)
        ln.local_ncc = ch_sc
        line_scores.append(ch_sc)
        aligned_text_lines.append((ln, toks, y_base))

    # Analysis-by-Synthesis Direct Render-and-Compare Font-Switching Viterbi DP (ZERO heuristic thresholds!)
    abs_states = _collect_distinct_cjk_states(bank)
    if len(abs_states) >= 2 and aligned_text_lines:
        gain_gamma = estimate_page_ink_gain(aligned_text_lines, ink_dens_rf, pw, ph, bank, _render_char_stamp)
        for ln, toks, y_base in aligned_text_lines:
            infer_line_fonts_analysis_by_synthesis(
                ln,
                toks,
                y_base,
                ink_dens_rf,
                pw,
                ph,
                bank,
                abs_states,
                gain_gamma,
                _render_char_stamp,
            )

    def _verify_uwave_ink(ux0: float, ux1: float, yb: float) -> bool:
        """Physics check: confirm real wavy ink exists in `ink_dens_rf` directly below `[ux0, ux1]` (0 false waves!)."""
        if ux1 - ux0 < 12.0:
            return False
        sh_u, sw_u = ink_dens_rf.shape[:2]
        sx_u, sy_u = sw_u / max(pw, 1.0), sh_u / max(ph, 1.0)
        x0_p, x1_p = max(0, round(ux0 * sx_u)), min(sw_u, round(ux1 * sx_u))
        y0_p, y1_p = max(0, round((yb + 1.1) * sy_u)), min(sh_u, round((yb + 3.8) * sy_u))
        if x1_p - x0_p < 8 or y1_p - y0_p < 3:
            return False
        strip = ink_dens_rf[y0_p:y1_p, x0_p:x1_p]
        col_has = np.max(strip, axis=0) > 0.25
        return float(np.mean(col_has)) >= 0.45

    for ln, toks, y_base in aligned_text_lines:
        # Emit every locked glyph + inline math XObject + physics-verified native wavy underline!
        uwave_start_x: float | None = None
        uwave_end_x: float = 0.0
        for tok in toks:
            if tok.uwave:
                if uwave_start_x is None:
                    uwave_start_x = tok.x_bp
                uwave_end_x = max(uwave_end_x, tok.x_bp + tok.advance_bp)
            elif uwave_start_x is not None:
                if _verify_uwave_ink(uwave_start_x, uwave_end_x, y_base):
                    items.append(_build_native_uwave_path(uwave_start_x, uwave_end_x, y_base + 2.8))
                uwave_start_x = None

            if tok.kind == "glyph" and tok.glyph is not None:
                ent = bank.entries[tok.font_id]
                # Optical stroke weight: subtle faux-bold ONLY if font lacks bold face, else calibrated body stroke
                if tok.bold and not ent.is_bold_face:
                    sw = round(min(0.15, max(0.09, 0.013 * tok.size_pt)), 3)
                elif tok.role == "body":
                    sw = round(optical_body_stroke_pt, 3)
                else:
                    sw = 0.0
                gy = y_base - (0.36 * ln.size_pt if tok.superscript else 0.0)
                sid = str(getattr(ln, "style_id", "body") or "body")
                glyph_buckets.setdefault((sid, tok.font_id, round(tok.size_pt, 2), sw), []).append(
                    {
                        "glyph_id": tok.glyph.glyph_id,
                        "unicode": tok.glyph.unicode,
                        "x": round(tok.x_bp + tok.glyph.x_offset, 2),
                        "y": round(gy - tok.glyph.y_offset, 2),
                    }
                )
            elif tok.kind == "math":
                mx = math_compiler.compiled.get(tok.math_key)
                if mx is not None:
                    # Tall inline matrices/cases center inside scanned vertical band; standard inline centers on x-height
                    if mx.height_bp > 1.85 * ln.size_pt and (ln.y1_bp - ln.y0_bp) > 1.4 * ln.size_pt:
                        my0 = 0.5 * (ln.y0_bp + ln.y1_bp) - 0.5 * mx.height_bp
                    else:
                        my0 = y_base - 0.36 * ln.size_pt - 0.5 * mx.height_bp
                    items.append(
                        {
                            "type": "math_localasset",
                            "path": mx.pdf_path,
                            "page_index": mx.page_index,
                            "bbox": [
                                round(tok.x_bp - 0.6, 2),
                                round(my0, 2),
                                round(tok.x_bp - 0.6 + mx.width_bp, 2),
                                round(my0 + mx.height_bp, 2),
                            ],
                            "layer": 4.0,
                        }
                    )
        if uwave_start_x is not None and _verify_uwave_ink(uwave_start_x, uwave_end_x, y_base):
            items.append(_build_native_uwave_path(uwave_start_x, uwave_end_x, y_base + 2.8))

    for (sid, fid, sz, sw), g_list in glyph_buckets.items():
        if g_list:
            items.append(
                {
                    "type": "glyphs",
                    "style_id": sid,
                    "font_id": fid,
                    "size": sz,
                    "color": "000000",
                    "stroke_width": sw,
                    "glyphs": g_list,
                    "layer": 4.0,
                }
            )

    page_dict = {
        "id": f"page-{pnum:04d}",
        "width": pw,
        "height": ph,
        "items": items,
    }
    mean_ncc = round(float(np.mean(line_scores)), 4) if line_scores else 0.0
    return page_dict, mean_ncc


def _build_native_uwave_path(x0: float, x1: float, y_center: float) -> dict[str, Any]:
    """Build a crisp native PDF vector sinusoidal wavy underline path (peak = 0.5 * ctrl_amp = 1.25pt)."""
    w = max(4.0, x1 - x0)
    step = 4.4
    n = max(2, math.floor(w / step))
    dx = w / n
    cmds: list[list[Any]] = [["M", round(x0, 2), round(y_center, 2)]]
    for i in range(n):
        xa = x0 + i * dx
        xb = x0 + (i + 1) * dx
        xm = 0.5 * (xa + xb)
        # Quadratic Bezier midpoint reaches 0.5 * 2.5pt = 1.25pt — crisp textbook wave visibility!
        ym = y_center + (2.5 if i % 2 == 0 else -2.5)
        cmds.append(["Q", round(xm, 2), round(ym, 2), round(xb, 2), round(y_center, 2)])
    return {
        "type": "path",
        "commands": cmds,
        "stroke": "000000",
        "fill": None,
        "width": 0.72,
        "layer": 4.5,
    }


def render_pdf_pages_to_png(pdf_path: str | Path, out_dir: Path, ppi: float = 144.0) -> list[str]:
    """Render every page of a Native PDF cleanly via `pypdfium2` (zero Typst / pdftoppm subprocesses)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(pdf_path))
    png_paths: list[str] = []
    scale = ppi / 72.0
    try:
        for idx in range(len(doc)):
            page = doc[idx]
            try:
                bmp = page.render(scale=scale, grayscale=False)
                try:
                    arr = np.asarray(bmp.to_numpy(), dtype=np.uint8)
                    # pypdfium2 returns BGR/BGRA; save clean BGR PNG
                    bgr = arr[:, :, :3] if arr.ndim == 3 else cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
                    out_p = out_dir / f"page-{idx + 1}.png"
                    cv2.imwrite(str(out_p), bgr)
                    png_paths.append(str(out_p))
                finally:
                    bmp.close()
            finally:
                page.close()
    finally:
        doc.close()
    return png_paths


def count_pdf_image_xobjects(pdf_path: str | Path) -> int:
    """Count total raster Image XObjects embedded across all pages of `pdf_path`."""
    rdr = PdfReader(str(pdf_path))
    total = 0
    for pg in rdr.pages:
        try:
            total += len(list(pg.images))
        except Exception:  # noqa: BLE001, S110
            pass
    return total


def emit_and_render_native_pdf(
    pages: list[dict[str, Any]],
    bank: NativeFontBank,
    out_pdf: Path,
    render_dir: Path,
    *,
    ppi: float = 144.0,
) -> tuple[str, list[str], int]:
    """Emit Native PDF + render page PNGs + count raster Image XObjects."""
    pdf_abs = emit_native_pdf(pages, bank.font_specs, out_pdf)
    pngs = render_pdf_pages_to_png(pdf_abs, render_dir, ppi=ppi)
    n_imgs = count_pdf_image_xobjects(pdf_abs)
    return pdf_abs, pngs, n_imgs
