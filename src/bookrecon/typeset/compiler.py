"""S6 compiler: BookProgram -> NativeDocument -> verified zero-raster vector PDF."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pdfplumber
from pydantic import BaseModel, Field

from ..glyphs.retrieve import CandidateFont
from ..math_validate import validate_math
from ..models import FontSpec
from ..native_engine import render_native
from ..native_formula_adapter import compile_local_formula
from ..native_layout import compose_line
from ..native_models import (
    GapSpec,
    MathAtom,
    MathNode,
    NativeDocument,
    NativeLineSpec,
    NativePage,
    NativeTextStyle,
    PathCommand,
    PathSpec,
    TextAtom,
)
from ..program import BookProgram
from ..util import file_hash, write_json
from .clreq import CLOSE_PUNCT_CHARS, COMMA_PAUSE_CHARS, FULL_STOP_CHARS, OPEN_PUNCT_CHARS

_CIRCLED_MARKERS = frozenset("①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳")
_RIGHT_SQUEEZE_PUNCT = CLOSE_PUNCT_CHARS | COMMA_PAUSE_CHARS | FULL_STOP_CHARS
_LEFT_SQUEEZE_PUNCT = OPEN_PUNCT_CHARS
_RE_MATH_SPAN = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$", re.DOTALL)
_RE_CJK_TEXT_IN_MATH = re.compile(r"\\text\{([^}]*[\u4e00-\u9fff][^}]*)\}")
_UNICODE_TO_LATEX = {
    "→": r"\to ",
    "←": r"\leftarrow ",
    "↔": r"\leftrightarrow ",
    "⇒": r"\Rightarrow ",
    "⇔": r"\Leftrightarrow ",
    "∈": r"\in ",
    "∉": r"\notin ",
    "⊂": r"\subset ",
    "⊃": r"\supset ",
    "⊆": r"\subseteq ",
    "⊇": r"\supseteq ",
    "∪": r"\cup ",
    "∩": r"\cap ",
    "∅": r"\emptyset ",
    "∀": r"\forall ",
    "∃": r"\exists ",
    "≤": r"\le ",
    "≥": r"\ge ",
    "≠": r"\ne ",
    "≈": r"\approx ",
    "≡": r"\equiv ",
    "±": r"\pm ",
    "×": r"\times ",
    "÷": r"\div ",
    "∞": r"\infty ",
    "·": r"\cdot ",
    "π": r"\pi ",
    "α": r"\alpha ",
    "β": r"\beta ",
    "γ": r"\gamma ",
    "δ": r"\delta ",
    "ε": r"\varepsilon ",
    "θ": r"\theta ",
    "λ": r"\lambda ",
    "μ": r"\mu ",
    "σ": r"\sigma ",
    "φ": r"\varphi ",
    "ω": r"\omega ",
    "Δ": r"\Delta ",
    "Σ": r"\Sigma ",
    "Ω": r"\Omega ",
    "，": ",",
    "；": ";",
    "：": ":",
    "（": "(",
    "）": ")",
}


class CompileVerification(BaseModel):
    """Independent post-PDF verification (re-opened with pdfplumber/pypdf)."""

    pdf_path: str
    pdf_sha256: str
    page_count: int
    total_chars_extracted: int
    total_image_xobjects: int
    text_area_raster_ratio: float
    lines_compiled: int
    layout_constraints_satisfied: bool
    page_texts: list[str] = Field(default_factory=list)


def _find_default_latin_font() -> tuple[str, int]:
    """Locate a reliable static (non-variable) serif Latin/math font on host."""
    from fontTools.ttLib import TTFont

    candidates = [
        ("/System/Library/Fonts/Supplemental/STIXGeneral.otf", 0),
        ("/Library/TeX/Root/texmf-dist/fonts/opentype/public/stix2-otf/STIXTwoMath-Regular.otf", 0),
        ("/System/Library/Fonts/Supplemental/Times New Roman.ttf", 0),
        ("/Library/TeX/Root/texmf-dist/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf", 0),
        ("/System/Library/Fonts/Times.ttc", 0),
    ]
    for path, idx in candidates:
        p = Path(path)
        if not p.is_file():
            continue
        try:
            tt = TTFont(str(p), fontNumber=idx if p.suffix == ".ttc" else -1, lazy=True)
            is_var = "fvar" in tt
            tt.close()
            if not is_var:
                return path, idx
        except (OSError, ValueError):
            continue
    raise FileNotFoundError("No static Latin serif font found for BookProgram compilation")


def _find_default_heiti_font() -> tuple[str, int] | None:
    """Locate a static Chinese Heiti/Sans font for headings and headers when available."""
    from fontTools.ttLib import TTFont

    candidates = [
        (str(Path.home() / "Library/Fonts/FangZhengHeiTi-GBK-1.ttf"), 0),
        (str(Path.home() / "Library/Fonts/SourceHanSansCN-Medium.otf"), 0),
        (str(Path.home() / "Library/Fonts/SourceHanSansCN-Regular.otf"), 0),
        ("/System/Library/Fonts/STHeiti Medium.ttc", 1),
    ]
    for path, idx in candidates:
        p = Path(path)
        if not p.is_file():
            continue
        try:
            tt = TTFont(str(p), fontNumber=idx if p.suffix == ".ttc" else -1, lazy=True)
            is_var = "fvar" in tt
            tt.close()
            if not is_var:
                return path, idx
        except (OSError, ValueError):
            continue
    return None


def _find_default_math_font() -> tuple[str, int]:
    """Locate a static OpenType Math font (non-variable, with MATH table) for LaTeX compilation."""
    from fontTools.ttLib import TTFont

    candidates = [
        ("/Library/TeX/Root/texmf-dist/fonts/opentype/public/stix2-otf/STIXTwoMath-Regular.otf", 0),
        ("/Library/TeX/Root/texmf-dist/fonts/opentype/public/lm-math/latinmodern-math.otf", 0),
        ("/Library/TeX/Root/texmf-dist/fonts/opentype/public/tex-gyre-math/texgyretermes-math.otf", 0),
        ("/Library/TeX/Root/texmf-dist/fonts/opentype/public/xits/XITSMath-Regular.otf", 0),
    ]
    for path, idx in candidates:
        p = Path(path)
        if not p.is_file():
            continue
        try:
            tt = TTFont(str(p), fontNumber=idx if p.suffix == ".ttc" else -1, lazy=True)
            ok = ("fvar" not in tt) and ("MATH" in tt)
            tt.close()
            if ok:
                return path, idx
        except (OSError, ValueError):
            continue
    return _find_default_latin_font()


def _has_cjk_char(text: str) -> bool:
    return any(0x4E00 <= ord(c) <= 0x9FFF or 0x3400 <= ord(c) <= 0x4DBF for c in text)


def _sanitize_latex_math(src: str) -> str:
    """Normalize common VLM LaTeX idioms into restricted unicode-math-safe LaTeX."""
    s = src.strip()
    # Unwrap trivial 1x1 \begin{array}{l}{x}\end{array} (no \\ row break and no & col separator)
    def _unwrap_1x1_array(m: re.Match[str]) -> str:
        body = m.group(1).strip()
        if r"\\" in body or "&" in body:
            return m.group(0)
        if body.startswith("{") and body.endswith("}"):
            body = body[1:-1].strip()
        return body

    s = re.sub(r"\\begin\{array\}\{[lcr]\}(.+?)\\end\{array\}", _unwrap_1x1_array, s, flags=re.DOTALL)
    # Convert legacy {\rm ...}, {\bf ...}, {\it ...} to modern commands
    s = re.sub(r"\{\\rm\s+([^{}]+)\}", r"\\mathrm{\1}", s)
    s = re.sub(r"\{\\bf\s+([^{}]+)\}", r"\\mathbf{\1}", s)
    s = re.sub(r"\{\\it\s+([^{}]+)\}", r"\\mathit{\1}", s)
    s = re.sub(r"\\rm\b", r"\\mathrm", s)
    s = re.sub(r"\\bf\b", r"\\mathbf", s)
    s = re.sub(r"\\it\b", r"\\mathit", s)
    for uni, cmd in _UNICODE_TO_LATEX.items():
        if uni in s:
            s = s.replace(uni, cmd)
    return s.strip()


def _split_text_and_math(text: str) -> list[tuple[str, str]]:
    """Split a BookProgram line into interleaved ('text' | 'inline_math' | 'display_math', content) chunks."""
    if "$" not in text:
        return [("text", text)]
    chunks: list[tuple[str, str]] = []
    pos = 0
    for m in _RE_MATH_SPAN.finditer(text):
        if m.start() > pos:
            chunks.append(("text", text[pos : m.start()]))
        if m.group(1) is not None:
            kind, inner = "display_math", m.group(1).strip()
        else:
            kind, inner = "inline_math", m.group(2).strip()

        # If VLM embedded Chinese prose inside \text{...} inside math, split cleanly back to CJK text
        if _RE_CJK_TEXT_IN_MATH.search(inner):
            sub_pos = 0
            for tm in _RE_CJK_TEXT_IN_MATH.finditer(inner):
                before = inner[sub_pos : tm.start()].strip()
                if before:
                    chunks.append((kind, before))
                chunks.append(("text", tm.group(1)))
                sub_pos = tm.end()
            after = inner[sub_pos:].strip()
            if after:
                chunks.append((kind, after))
        elif _has_cjk_char(inner):
            # Math fonts lack CJK glyphs; degrade unsafe CJK-bearing math chunk cleanly to text
            chunks.append(("text", inner))
        elif inner:
            chunks.append((kind, inner))
        pos = m.end()
    if pos < len(text):
        chunks.append(("text", text[pos:]))
    return chunks or [("text", text)]


def _build_line_atoms_and_gaps(
    line_id: str,
    text: str,
    size_bp: float,
    *,
    is_body: bool = True,
    explicit_gaps: list[tuple[int, float]] | None = None,
    enable_punct_squeeze: bool = False,
    math_font: FontSpec | None = None,
    asset_dir: Path | None = None,
) -> tuple[list[TextAtom | MathAtom], list[GapSpec]]:
    """Build semantic TextAtoms/MathAtoms and bounded GapSpecs while preserving Latin kerning/ligatures.

    - Inline `$...$` and display `$$...$$` compile to vector `MathAtom(MathNode(kind="latex"))`.
    - Inline circled note markers (①-⑳) inside body lines become raised superscript atoms.
    - Explicit structural gaps (e.g. \\quad, header/page-number splits) become bounded GapSpecs.
    - When `enable_punct_squeeze` is True, inserts bounded negative clreq GapSpecs ONLY at
      fullwidth Chinese punctuation boundaries (never breaking Latin shaping spans).
    """
    gap_at = dict(explicit_gaps or [])
    atoms: list[TextAtom | MathAtom] = []
    gaps: list[GapSpec] = []
    buf: list[str] = []

    def flush_buf(after_gap: tuple[float, float, float] | None = None) -> None:
        nonlocal buf
        if buf:
            aid = f"{line_id}:a{len(atoms)}"
            atoms.append(TextAtom(id=aid, text="".join(buf)))
            buf = []
            if after_gap is not None:
                gaps.append(
                    GapSpec(
                        after_atom_id=aid,
                        min_bp=round(after_gap[0], 3),
                        natural_bp=round(after_gap[1], 3),
                        max_bp=round(after_gap[2], 3),
                    )
                )

    def emit_text_chunk(chunk: str, base_offset: int, *, is_last_chunk: bool) -> None:
        n_c = len(chunk)
        for j, ch in enumerate(chunk):
            abs_i = base_offset + j
            if abs_i in gap_at and buf:
                g_bp = gap_at[abs_i]
                flush_buf((max(0.0, g_bp - 0.5 * size_bp), g_bp, g_bp + 0.5 * size_bp))

            if is_body and ch in _CIRCLED_MARKERS:
                flush_buf()
                aid = f"{line_id}:a{len(atoms)}"
                atoms.append(
                    TextAtom(
                        id=aid,
                        text=ch,
                        style_id="superscript",
                        raise_bp=round(0.36 * size_bp, 3),
                    )
                )
                continue

            if enable_punct_squeeze and ch in _LEFT_SQUEEZE_PUNCT and buf:
                flush_buf((-0.44 * size_bp, 0.0, 0.04 * size_bp))
                buf.append(ch)
                continue

            buf.append(ch)

            if enable_punct_squeeze and ch in _RIGHT_SQUEEZE_PUNCT and (j + 1 < n_c or not is_last_chunk):
                flush_buf((-0.44 * size_bp, 0.0, 0.04 * size_bp))

    if "$" not in text:
        emit_text_chunk(text, 0, is_last_chunk=True)
        flush_buf()
    else:
        chunks = _split_text_and_math(text)
        for c_idx, (kind, content) in enumerate(chunks):
            is_last = c_idx == len(chunks) - 1
            if kind == "text":
                emit_text_chunk(content, -1_000_000, is_last_chunk=is_last)
                continue
            flush_buf()
            opt = "display" if kind == "display_math" else "text"
            sanitized = _sanitize_latex_math(content)
            compiled_ok = False
            try:
                validated = validate_math(sanitized)
                if asset_dir is not None and math_font is not None:
                    compile_local_formula(validated, math_font, size_bp, asset_dir, optical_style=opt)
                compiled_ok = True
            except (OSError, RuntimeError, ValueError):
                compiled_ok = False
            if compiled_ok:
                aid = f"{line_id}:a{len(atoms)}"
                atoms.append(
                    MathAtom(
                        id=aid,
                        expression=MathNode(kind="latex", text=validated),
                        optical_style=opt,
                    )
                )
            else:
                # Safe fallback: never crash whole-book compilation on malformed VLM LaTeX
                emit_text_chunk(content, -1_000_000, is_last_chunk=is_last)
        flush_buf()

    if not atoms:
        atoms = [TextAtom(id=f"{line_id}:a0", text=text)]
    return atoms, gaps


def _justify_line_exact(
    line: NativeLineSpec,
    text: str,
    size_bp: float,
    target_width_bp: float,
    probe_doc: NativeDocument,
    *,
    is_body: bool = True,
    math_font: FontSpec | None = None,
    asset_dir: Path | None = None,
) -> NativeLineSpec:
    """Measure exact HarfBuzz + compiled LaTeX advance and justify via clreq squeeze + bounded tracking."""
    has_math = any(isinstance(a, MathAtom) for a in line.atoms)
    if has_math and asset_dir is None:
        return line

    # 1. Measure exact natural advance (with superscripts & inline LaTeX formulas already applied)
    _items, m0 = compose_line(line, probe_doc, asset_dir=asset_dir)
    nat_w = float(m0["width"])
    diff_bp = target_width_bp - nat_w
    if abs(diff_bp) <= 0.25:
        return line

    text_chars = sum(len(a.text) for a in line.atoms if isinstance(a, TextAtom))
    n_gaps = max(1, text_chars - 1)

    # 2. If overflowing (diff_bp < 0), first unlock bounded negative clreq punctuation GapSpecs!
    cur = line
    if diff_bp < -0.25:
        p_atoms, p_gaps = _build_line_atoms_and_gaps(
            line.id,
            text,
            size_bp,
            is_body=is_body,
            enable_punct_squeeze=True,
            math_font=math_font,
            asset_dir=asset_dir,
        )
        if p_gaps:
            cand = line.model_copy(
                update={"atoms": p_atoms, "gaps": p_gaps, "target_width": round(target_width_bp, 3)}
            )
            _it2, m2 = compose_line(cand, probe_doc, asset_dir=asset_dir)
            rem_bp = target_width_bp - float(m2["width"])
            if abs(rem_bp) <= 0.35:
                return cand
            adj = max(-0.08, min(0.08, rem_bp / (n_gaps * size_bp)))
            return cand.model_copy(update={"cjk_tracking_adjust_em": round(adj, 5)})

    # 3. Calibrate exact uniform tracking via HarfBuzz (secant step accounts for exact text vs math span)
    adj1 = max(-0.08, min(0.08, diff_bp / (n_gaps * size_bp)))
    cand1 = cur.model_copy(update={"cjk_tracking_adjust_em": round(adj1, 5)})
    _it1, m1 = compose_line(cand1, probe_doc, asset_dir=asset_dir)
    w1 = float(m1["width"])
    if abs(w1 - nat_w) > 1e-4 and abs(target_width_bp - w1) > 0.25:
        slope = (w1 - nat_w) / adj1
        adj2 = max(-0.08, min(0.08, (target_width_bp - nat_w) / slope))
        return cur.model_copy(update={"cjk_tracking_adjust_em": round(adj2, 5)})
    return cand1


def compile_book_program(
    program: BookProgram,
    cjk_font: CandidateFont,
    *,
    secondary_cjk_font: CandidateFont | None = None,
    heading_cjk_font: CandidateFont | None = None,
    latin_font_path: str | None = None,
    math_font_path: str | None = None,
    asset_dir: str | Path | None = None,
    doc_id: str = "bookrecon-v2",
) -> NativeDocument:
    """Compile a `BookProgram` into a zero-raster `NativeDocument` using S6 clreq + LaTeX math rules."""
    latin_path, latin_idx = (
        (latin_font_path, 0) if latin_font_path else _find_default_latin_font()
    )
    math_path, math_idx = (
        (math_font_path, 0) if math_font_path else _find_default_math_font()
    )
    resolved_asset_dir = Path(asset_dir).resolve() if asset_dir is not None else None

    fonts: dict[str, FontSpec] = {
        "cjk_body": FontSpec(
            id="cjk_body",
            path=cjk_font.path,
            sha256=cjk_font.sha256 or file_hash(cjk_font.path),
            face_index=cjk_font.face_index,
            family=cjk_font.family,
            role="cjk",
        ),
        "latin_body": FontSpec(
            id="latin_body",
            path=latin_path,
            sha256=file_hash(latin_path),
            face_index=latin_idx,
            family=Path(latin_path).stem,
            role="latin",
        ),
        "math_body": FontSpec(
            id="math_body",
            path=math_path,
            sha256=file_hash(math_path),
            face_index=math_idx,
            family=Path(math_path).stem,
            role="math",
        ),
    }
    if secondary_cjk_font is not None:
        fonts["cjk_secondary"] = FontSpec(
            id="cjk_secondary",
            path=secondary_cjk_font.path,
            sha256=secondary_cjk_font.sha256 or file_hash(secondary_cjk_font.path),
            face_index=secondary_cjk_font.face_index,
            family=secondary_cjk_font.family,
            role="cjk",
        )
    if heading_cjk_font is not None:
        fonts["cjk_heading"] = FontSpec(
            id="cjk_heading",
            path=heading_cjk_font.path,
            sha256=heading_cjk_font.sha256 or file_hash(heading_cjk_font.path),
            face_index=heading_cjk_font.face_index,
            family=heading_cjk_font.family,
            role="cjk",
        )
    else:
        heiti = _find_default_heiti_font()
        if heiti is not None:
            h_path, h_idx = heiti
            fonts["cjk_heading"] = FontSpec(
                id="cjk_heading",
                path=h_path,
                sha256=file_hash(h_path),
                face_index=h_idx,
                family=Path(h_path).stem,
                role="cjk",
            )

    # Build NativeTextStyles from BookSpecV2 styles
    styles: dict[str, NativeTextStyle] = {}
    for style_key, st in program.spec.styles.items():
        if st.role == "heading" and "cjk_heading" in fonts:
            fid = "cjk_heading"
        elif st.role in ("footnote", "secondary") and "cjk_secondary" in fonts:
            fid = "cjk_secondary"
        else:
            fid = "cjk_body"
        styles[style_key] = NativeTextStyle(
            id=style_key,
            font_id=fid,
            latin_font_id="latin_body",
            math_font_id="math_body",
            size_bp=round(st.size.size_pt, 4),
            tracking_em=round(st.tracking_em, 5),
            cjk_latin_gap_em=0.20,
            math_gap_em=0.20,
        )

    if "body" not in styles:
        raise ValueError("BookProgram.spec.styles must define 'body'")

    body_sz = styles["body"].size_bp
    # Ensure secondary, header, folio, heading, and superscript styles exist cleanly
    smaller_keys = sorted(
        [k for k, st in styles.items() if k != "body" and st.size_bp < 0.92 * body_sz],
        key=lambda k: styles[k].size_bp,
    )
    if "secondary" not in styles:
        if smaller_keys:
            styles["secondary"] = styles[smaller_keys[0]].model_copy(update={"id": "secondary"})
        else:
            styles["secondary"] = styles["body"].model_copy(
                update={"id": "secondary", "size_bp": round(body_sz * 0.857, 3)}
            )

    if "header" not in styles:
        hdr_sz = styles[smaller_keys[0]].size_bp if smaller_keys else round(body_sz * 0.80, 3)
        styles["header"] = styles["body"].model_copy(
            update={
                "id": "header",
                "font_id": "cjk_heading" if "cjk_heading" in fonts else "cjk_body",
                "size_bp": hdr_sz,
            }
        )

    if "folio" not in styles:
        fol_sz = styles[smaller_keys[-1]].size_bp if smaller_keys else round(body_sz * 0.857, 3)
        styles["folio"] = styles["body"].model_copy(update={"id": "folio", "size_bp": fol_sz})

    if "heading" not in styles:
        styles["heading"] = styles["body"].model_copy(
            update={
                "id": "heading",
                "font_id": "cjk_heading" if "cjk_heading" in fonts else "cjk_body",
                "size_bp": round(body_sz * 1.25, 3),
            }
        )

    if "superscript" not in styles:
        styles["superscript"] = styles["body"].model_copy(
            update={"id": "superscript", "size_bp": round(body_sz * 0.58, 3)}
        )

    # Lightweight probe document for exact HarfBuzz line width measurement during justification
    probe_doc = NativeDocument(
        id=f"{doc_id}-probe",
        fonts=fonts,
        styles=styles,
        pages=[NativePage(id="probe", width=600.0, height=800.0, items=[])],
    )

    pages_in = program.content.get("pages", [])
    if not pages_in:
        raise ValueError("BookProgram.content['pages'] is empty")

    native_pages: list[NativePage] = []
    for p_entry in pages_in:
        pnum = int(p_entry["page_number"])
        pw = float(p_entry["width_bp"])
        ph = float(p_entry["height_bp"])
        items: list[NativeLineSpec | PathSpec] = []

        for r_idx, rule in enumerate(p_entry.get("rules", [])):
            rx0 = float(rule["x0_bp"])
            ry = float(rule["y_bp"])
            rx1 = float(rule["x1_bp"])
            sw = max(0.3, float(rule.get("stroke_width_bp", 0.45)))
            items.append(
                PathSpec(
                    id=f"p{pnum:04d}:rule{r_idx:03d}",
                    commands=[
                        PathCommand(op="M", points=[(round(rx0, 3), round(ry, 3))]),
                        PathCommand(op="L", points=[(round(rx1, 3), round(ry, 3))]),
                    ],
                    stroke="000000",
                    fill=None,
                    stroke_width=round(sw, 3),
                    layer=-1,
                )
            )

        for l_idx, line in enumerate(p_entry.get("lines", [])):
            text = re.sub(r"\\uwave\{([^{}]+)\}", r"\1", str(line["text"])).strip()
            if not text:
                continue
            style_id = str(line.get("style_id", "body"))
            if style_id not in styles:
                style_id = "body"
            st = styles[style_id]
            x_bp = float(line["x_bp"])
            y_bp = float(line["baseline_y_bp"])
            target_w = line.get("target_width_bp")
            is_justified = bool(line.get("justified", False))
            explicit_gaps = [
                (int(g[0]), float(g[1])) for g in line.get("explicit_gaps", [])
            ]

            lid = f"p{pnum:04d}:l{l_idx:04d}"
            is_body_line = style_id == "body"
            atoms, gaps = _build_line_atoms_and_gaps(
                lid,
                text,
                st.size_bp,
                is_body=is_body_line,
                explicit_gaps=explicit_gaps,
                math_font=fonts["math_body"],
                asset_dir=resolved_asset_dir,
            )

            src_box = line.get("source_bbox_bp")
            line_spec = NativeLineSpec(
                id=lid,
                origin=(round(x_bp, 3), round(y_bp, 3)),
                vertical_anchor="baseline",
                source_bbox=(
                    tuple(round(float(v), 3) for v in src_box) if src_box else None  # type: ignore[arg-type]
                ),
                style_id=style_id,
                atoms=atoms,
                gaps=gaps,
            )

            # Exact HarfBuzz-measured clreq justification (punctuation squeeze first, then tracking)
            if is_justified and target_w is not None and not explicit_gaps:
                line_spec = _justify_line_exact(
                    line_spec,
                    text=text,
                    size_bp=st.size_bp,
                    target_width_bp=float(target_w),
                    probe_doc=probe_doc,
                    is_body=is_body_line,
                    math_font=fonts["math_body"],
                    asset_dir=resolved_asset_dir,
                )

            items.append(line_spec)

        native_pages.append(
            NativePage(
                id=f"page-{pnum:04d}",
                width=round(pw, 3),
                height=round(ph, 3),
                items=items,
            )
        )

    return NativeDocument(
        id=doc_id,
        fonts=fonts,
        styles=styles,
        pages=native_pages,
        metadata={
            "source_sha256": program.source_sha256,
            "book_spec_v2": program.spec.model_dump(),
            "raster_policy": "zero_text_raster",
        },
    )


def compile_and_render_book_program(
    program: BookProgram,
    cjk_font: CandidateFont,
    output_dir: str | Path,
    *,
    secondary_cjk_font: CandidateFont | None = None,
    heading_cjk_font: CandidateFont | None = None,
    dpi: int = 144,
    doc_id: str = "bookrecon-v2",
) -> tuple[dict[str, Any], CompileVerification]:
    """Compile BookProgram -> NativeDocument -> vector PDF, then independently verify via pdfplumber."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "book.program.json", program.model_dump())

    doc = compile_book_program(
        program,
        cjk_font,
        secondary_cjk_font=secondary_cjk_font,
        heading_cjk_font=heading_cjk_font,
        asset_dir=out / "formula-assets",
        doc_id=doc_id,
    )
    render_res = render_native(doc, out, dpi=dpi, pdf_name="reconstruction.pdf")
    pdf_path = Path(render_res["pdf_path"])

    # Independent re-open verification (never trust in-memory IR alone)
    page_texts: list[str] = []
    total_chars = 0
    total_images = 0
    with pdfplumber.open(str(pdf_path)) as pdf:
        for p in pdf.pages:
            txt = p.extract_text() or ""
            page_texts.append(txt)
            total_chars += len(p.chars)
            total_images += len(p.images)

    lines_compiled = sum(len(p.items) for p in doc.pages)
    ver = CompileVerification(
        pdf_path=str(pdf_path),
        pdf_sha256=file_hash(pdf_path),
        page_count=len(page_texts),
        total_chars_extracted=total_chars,
        total_image_xobjects=total_images,
        text_area_raster_ratio=0.0 if total_images == 0 else 1.0,
        lines_compiled=lines_compiled,
        layout_constraints_satisfied=bool(render_res["layout_constraints_satisfied"]),
        page_texts=page_texts,
    )
    write_json(out / "compile-verification.json", ver.model_dump())
    return render_res, ver
