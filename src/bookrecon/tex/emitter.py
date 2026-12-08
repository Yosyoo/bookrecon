"""Emit an elegant, globally parameterized, human-readable `book.tex` and compile via XeLaTeX."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pdfplumber
from pydantic import BaseModel, Field

from ..math_validate import validate_math
from ..typeset.compiler import _has_cjk_char, _sanitize_latex_math
from ..util import executable, file_hash, write_json
from .semantic import FootnoteItem, SemanticBook
from .template import BookTemplate

_CIRCLED_SET = frozenset("①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳")
_RE_TOKEN = re.compile(r"\\uwave\{([^{}]+)\}|\$([^$]+)\$")
_RE_LEADIN = re.compile(r"^((?:例|定理|定义|推论|引理|注)\s*\d*(?:\.\d+)?)([\s　]*)")


class TexCompileResult(BaseModel):
    tex_path: str
    pdf_path: str
    pdf_sha256: str
    page_count: int
    total_chars_extracted: int
    total_image_xobjects: int
    page_images: list[str] = Field(default_factory=list)
    source_page_map: dict[int, list[int]] = Field(default_factory=dict)


def _fontspec_args(font_path: str, face_index: int = 0) -> tuple[str, str]:
    p = Path(font_path).resolve()
    opts = f"Path={p.parent}/"
    if p.suffix.lower() == ".ttc" or face_index > 0:
        opts += f",FontIndex={face_index}"
    return opts, p.name


def _escape_plain_tex(text: str, *, preserve_wide_gaps: bool = False) -> str:
    """Escape plain prose text for XeLaTeX while mapping rare missing glyphs and explicit gaps cleanly."""
    if preserve_wide_gaps and "  " in text:
        parts = re.split(r" {2,}", text)
        return r"\hspace{1\ccwd}".join(_escape_plain_tex(p, preserve_wide_gaps=False) for p in parts)
    out: list[str] = []
    for ch in text:
        if ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch == "{":
            out.append(r"\{")
        elif ch == "}":
            out.append(r"\}")
        elif ch == "$":
            out.append(r"\$")
        elif ch == "&":
            out.append(r"\&")
        elif ch == "%":
            out.append(r"\%")
        elif ch == "#":
            out.append(r"\#")
        elif ch == "_":
            out.append(r"\_")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch == "□":
            out.append(r"$\square$")
        else:
            out.append(ch)
    return "".join(out)


def _format_prose_segment(
    segment: str,
    template: BookTemplate | None = None,
    fn_map: dict[str, list[FootnoteItem]] | None = None,
) -> str:
    """Escape a plain prose segment and attach inline `①–⑳` footnotes via `\\bookfn`."""
    if not fn_map:
        return _escape_plain_tex(segment)
    out: list[str] = []
    for ch in segment:
        if ch in _CIRCLED_SET and fn_map.get(ch):
            item = fn_map[ch].pop(0)
            fn_body = (
                _format_rich_paragraph(item.text, template, fn_map=None)
                if template is not None
                else _escape_plain_tex(item.text)
            )
            out.append(rf"\bookfn{{{ch}}}{{{fn_body}}}")
        elif ch in _CIRCLED_SET:
            out.append(rf"\textsuperscript{{{ch}}}")
        else:
            out.append(_escape_plain_tex(ch))
    return "".join(out)


def _format_rich_paragraph(
    text: str,
    template: BookTemplate,
    fn_map: dict[str, list[FootnoteItem]] | None = None,
) -> str:
    """Format a semantic paragraph preserving validated inline `$...$`, `\\uwave{...}`, lead-ins, and footnotes."""
    prefix_tex = ""
    rest = text
    if template.inline_leadin_bold:
        m_lead = _RE_LEADIN.match(rest)
        if m_lead:
            lead = _escape_plain_tex(m_lead.group(1).strip())
            prefix_tex = rf"\bookleadin{{{lead}}}\hspace{{0.6em}}"
            rest = rest[m_lead.end() :]

    parts: list[str] = [prefix_tex] if prefix_tex else []
    pos = 0
    for m in _RE_TOKEN.finditer(rest):
        if m.start() > pos:
            parts.append(_format_prose_segment(rest[pos : m.start()], template, fn_map))
        if m.group(1) is not None:
            inner_uw = _format_prose_segment(m.group(1), template, fn_map)
            if template.inline_emphasis_style == "uwave":
                parts.append(rf"\uwave{{{inner_uw}}}")
            elif template.inline_emphasis_style == "underline":
                parts.append(rf"\uline{{{inner_uw}}}")
            else:
                parts.append(inner_uw)
        else:
            raw_math = m.group(2).strip()
            sanitized = _sanitize_latex_math(raw_math)
            if not _has_cjk_char(sanitized):
                try:
                    valid = validate_math(sanitized)
                    parts.append(f"${valid}$")
                except (OSError, RuntimeError, ValueError):
                    parts.append(_escape_plain_tex(raw_math))
            else:
                parts.append(_escape_plain_tex(raw_math))
        pos = m.end()
    if pos < len(rest):
        parts.append(_format_prose_segment(rest[pos:], template, fn_map))
    return "".join(parts)


def _parse_folio_int(folio_text: str, fallback: int) -> int:
    digits = re.findall(r"\d+", folio_text)
    return int(digits[0]) if digits else fallback


def emit_book_tex(
    semantic_book: SemanticBook,
    template: BookTemplate,
    *,
    page_sync: bool = True,
    asset_staging_dir: str | Path | None = None,
) -> str:
    """Generate a clean, globally parameterized, compilable XeLaTeX `book.tex`."""
    stage_assets = Path(asset_staging_dir).resolve() if asset_staging_dir is not None else None
    if stage_assets is not None:
        stage_assets.mkdir(parents=True, exist_ok=True)

    def _stage_asset(ap: str) -> str:
        p = Path(ap)
        if stage_assets is not None and p.is_file():
            dst = stage_assets / p.name
            if dst.resolve() != p.resolve():
                shutil.copy2(p, dst)
            return f"assets/{p.name}"
        return str(p)
    cjk_opts, cjk_name = _fontspec_args(template.body_font_path, template.body_font_face_index)
    heiti_opts, heiti_name = (
        _fontspec_args(template.heiti_font_path, template.heiti_font_face_index)
        if template.heiti_font_path
        else (cjk_opts, cjk_name)
    )
    lat_opts, lat_name = _fontspec_args(template.latin_font_path, template.latin_font_face_index)
    math_opts, math_name = _fontspec_args(template.math_font_path, template.math_font_face_index)

    # Per-level retrieved CJK fonts from Stage-A BookHierarchy (zero hardcoded font assumptions!)
    hdr_fp = template.header.font_path or template.heiti_font_path or template.body_font_path
    hdr_fi = (
        template.header.font_face_index
        if template.header.font_path
        else (template.heiti_font_face_index if template.heiti_font_path else template.body_font_face_index)
    )
    hdr_f_opts, hdr_f_name = _fontspec_args(hdr_fp, hdr_fi)

    fn_fp = template.footnote.font_path or template.body_font_path
    fn_fi = template.footnote.font_face_index if template.footnote.font_path else template.body_font_face_index
    fn_f_opts, fn_f_name = _fontspec_args(fn_fp, fn_fi)

    qt_fp = template.quote.font_path or template.body_font_path
    qt_fi = template.quote.font_face_index if template.quote.font_path else template.body_font_face_index
    qt_f_opts, qt_f_name = _fontspec_args(qt_fp, qt_fi)

    sb_fp = template.small_body.font_path or template.body_font_path
    sb_fi = template.small_body.font_face_index if template.small_body.font_path else template.body_font_face_index
    sb_f_opts, sb_f_name = _fontspec_args(sb_fp, sb_fi)

    level_font_defs: list[str] = [
        rf"\newCJKfontfamily\BookHeaderFont[{hdr_f_opts}]{{{hdr_f_name}}}",
        rf"\newCJKfontfamily\BookFootnoteFont[{fn_f_opts}]{{{fn_f_name}}}",
        rf"\newCJKfontfamily\BookQuoteFont[{qt_f_opts}]{{{qt_f_name}}}",
        rf"\newCJKfontfamily\BookSmallBodyFont[{sb_f_opts}]{{{sb_f_name}}}",
    ]
    heading_macro_defs: list[str] = []
    heading_cmd_map = {
        "chapter_heading": ("BookChapterFont", "bookchapter"),
        "section_heading": ("BookSectionFont", "booksection"),
        "subsection_heading": ("BookSubsectionFont", "booksubsection"),
        "subsubsection_heading": ("BookSubsubsectionFont", "booksubsubsection"),
    }
    for h_key, (font_cmd, macro_name) in heading_cmd_map.items():
        if h_key in template.heading_levels:
            hl = template.heading_levels[h_key]
            h_opts, h_name = _fontspec_args(hl.font_path, hl.font_face_index)
            level_font_defs.append(rf"\newCJKfontfamily\{font_cmd}[{h_opts}]{{{h_name}}}")
            align_tex = (
                r"\centering"
                if hl.alignment == "center"
                else rf"\noindent\hspace{{{hl.indent_em:.1f}\ccwd}}"
            )
            heading_macro_defs.append(
                rf"\newcommand{{\{macro_name}}}[1]{{"
                rf"\par\vspace{{{hl.space_before_pt:.2f}bp}}"
                rf"{{{align_tex}\{font_cmd}\fontsize{{{hl.size_pt:.2f}bp}}{{{hl.size_pt * 1.3:.2f}bp}}\selectfont #1\par}}"
                rf"\vspace{{{hl.space_after_pt:.2f}bp}}}}"
            )
        else:
            heading_macro_defs.append(rf"\newcommand{{\{macro_name}}}[1]{{\bookheading{{#1}}}}")

    # Folio formatting macro
    if template.folio.format == "zero_padded_3":
        folio_macro = r"\ifnum\value{page}<10 00\else\ifnum\value{page}<100 0\fi\fi\arabic{page}"
    elif template.folio.format == "dotted":
        folio_macro = r"$\cdot$\,\arabic{page}\,$\cdot$"
    else:
        folio_macro = r"\arabic{page}"

    hdr_sz = template.header.size_pt
    fol_sz = template.folio.size_pt

    # Header decoration macro (uses Stage-A retrieved \BookHeaderFont!)
    if template.header.style == "flanking_rules":
        hdr_render = (
            rf"{{\fontsize{{{hdr_sz:.2f}bp}}{{{hdr_sz * 1.2:.2f}bp}}\selectfont\BookHeaderFont"
            r"\leavevmode\leaders\hrule height 0.45ex depth -0.37ex\hfill\hspace{0.6em}"
            r"\BookRunningHeader\hspace{0.6em}"
            r"\leaders\hrule height 0.45ex depth -0.37ex\hfill\null}"
        )
        headrule_w = "0bp"
        hdr_slot_e = rf"\fancyhead[CE]{{{hdr_render}}}"
        hdr_slot_o = rf"\fancyhead[CO]{{{hdr_render}}}"
    elif template.header.style == "full_underline":
        hdr_render = (
            rf"{{\fontsize{{{hdr_sz:.2f}bp}}{{{hdr_sz * 1.2:.2f}bp}}\selectfont\BookHeaderFont"
            r"\BookRunningHeader}"
        )
        headrule_w = f"{template.header.rule_thickness_bp:.2f}bp"
        if template.header.alignment == "center":
            hdr_slot_e = rf"\fancyhead[CE]{{{hdr_render}}}"
            hdr_slot_o = rf"\fancyhead[CO]{{{hdr_render}}}"
        elif template.header.alignment == "outer":
            hdr_slot_e = rf"\fancyhead[LE]{{{hdr_render}}}"
            hdr_slot_o = rf"\fancyhead[RO]{{{hdr_render}}}"
        else:
            hdr_slot_e = rf"\fancyhead[RE]{{{hdr_render}}}"
            hdr_slot_o = rf"\fancyhead[LO]{{{hdr_render}}}"
    elif template.header.style == "plain":
        hdr_render = (
            rf"{{\fontsize{{{hdr_sz:.2f}bp}}{{{hdr_sz * 1.2:.2f}bp}}\selectfont\BookHeaderFont"
            r"\BookRunningHeader}"
        )
        headrule_w = "0bp"
        hdr_slot_e = rf"\fancyhead[CE]{{{hdr_render}}}"
        hdr_slot_o = rf"\fancyhead[CO]{{{hdr_render}}}"
    else:
        headrule_w = "0bp"
        hdr_slot_e = ""
        hdr_slot_o = ""

    # Folio slot in fancyhdr
    fol_render = rf"{{\fontsize{{{fol_sz:.2f}bp}}{{{fol_sz * 1.2:.2f}bp}}\selectfont {folio_macro}}}"
    if template.folio.position == "bottom_outer":
        fol_slots = [rf"\fancyfoot[LE]{{{fol_render}}}", rf"\fancyfoot[RO]{{{fol_render}}}"]
    elif template.folio.position == "bottom_inner":
        fol_slots = [rf"\fancyfoot[RE]{{{fol_render}}}", rf"\fancyfoot[LO]{{{fol_render}}}"]
    elif template.folio.position == "bottom_center":
        fol_slots = [rf"\fancyfoot[C]{{{fol_render}}}"]
    else:
        fol_slots = []

    fn_sz = template.footnote.size_pt
    fn_lead = template.footnote.leading_pt
    fn_w = template.footnote.rule_width_frac
    hdg_sz = template.heading_size_pt
    qt_sz = template.quote.size_pt if template.quote.enabled else template.body_size_pt
    qt_lead = template.quote.leading_pt if template.quote.enabled else template.body_leading_pt
    qt_l_em = template.quote.left_indent_em
    qt_r_em = template.quote.right_indent_em
    sb_sz = template.small_body.size_pt if template.small_body.enabled else round(max(8.0, template.body_size_pt * 0.86), 2)
    sb_lead = template.small_body.leading_pt if template.small_body.enabled else round(max(11.5, template.body_leading_pt * 0.84), 2)
    tbl_note_font = (
        r"\BookQuoteFont"
        if (template.quote.enabled and template.quote.typeface_class in {"kaiti", "fangsong"})
        else r"\BookFootnoteFont"
    )

    lines: list[str] = [
        "% =============================================================================",
        "% BookRecon v2 Declarative Publisher Master (XeLaTeX + ctex)",
        f"% Template Source : {template.template_source} | Genre: {template.book_genre}",
        f"% Body Spec       : {template.body_size_pt:.2f}bp / {template.body_leading_pt:.2f}bp leading",
        (
            f"% Trim & Margins  : {template.trim_width_bp:.2f}x{template.trim_height_bp:.2f}bp "
            f"(inner={template.margin_inner_bp:.2f}, outer={template.margin_outer_bp:.2f}, "
            f"top={template.margin_top_bp:.2f}, bottom={template.margin_bottom_bp:.2f})"
        ),
        "% =============================================================================",
        r"\documentclass[UTF8,twoside,openany,fontset=none,linespread=1]{ctexbook}",
        r"\usepackage{geometry}",
        r"\usepackage{fancyhdr}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{fontspec}",
        r"\usepackage{unicode-math}",
        r"\usepackage[normalem]{ulem}",
        r"\usepackage{booktabs,tabularx,multirow,array,graphicx}",
        r"\usepackage{multicol,enumitem,xcolor,wrapfig,makecell,tcolorbox,tikz}",
        "",
        "% --- 1. Global Page Geometry (Identical Across Every Page of the Book) ---",
        r"\geometry{",
        f"  paperwidth={template.trim_width_bp:.2f}bp,",
        f"  paperheight={template.trim_height_bp:.2f}bp,",
        f"  inner={template.margin_inner_bp:.2f}bp,",
        f"  outer={template.margin_outer_bp:.2f}bp,",
        f"  top={template.margin_top_bp:.2f}bp,",
        f"  bottom={template.margin_bottom_bp:.2f}bp,",
        f"  headheight={template.headheight_bp:.2f}bp,",
        f"  headsep={template.headsep_bp:.2f}bp,",
        f"  footskip={template.footskip_bp:.2f}bp,",
        r"}",
        "",
        "% --- 2. Global & Per-Level Fonts (Retrieved by Stage-A Hierarchy + S4 Glyph Atlas) ---",
        rf"\setCJKmainfont[{cjk_opts},AutoFakeBold=1.8]{{{cjk_name}}}",
        rf"\setCJKsansfont[{heiti_opts}]{{{heiti_name}}}",
        rf"\setmainfont[{lat_opts}]{{{lat_name}}}",
        rf"\setmathfont[{math_opts}]{{{math_name}}}",
        *level_font_defs,
        r"\xeCJKsetup{CJKecglue={\hskip 0.18em plus 0.06em minus 0.04em},PunctStyle=quanjiao}",
        "",
        "% --- 3. Global Running Header & Folio Master ---",
        r"\newcommand{\BookRunningHeader}{}",
        r"\pagestyle{fancy}",
        r"\fancyhf{}",
        rf"\renewcommand{{\headrulewidth}}{{{headrule_w}}}",
        r"\renewcommand{\footrulewidth}{0bp}",
        hdr_slot_e,
        hdr_slot_o,
        *fol_slots,
        "",
        "% --- 4. Global Semantic Block, Leading & Footnote Macros ---",
        r"\raggedbottom",
        r"\makeatletter",
        r"\renewcommand{\normalsize}{%",
        rf"  \@setfontsize\normalsize{{{template.body_size_pt:.2f}bp}}{{{template.body_leading_pt:.2f}bp}}%",
        rf"  \abovedisplayskip={min(3.5, template.display_math_skip_pt):.2f}bp plus 1.5bp minus 1bp",
        rf"  \belowdisplayskip={min(3.5, template.display_math_skip_pt):.2f}bp plus 1.5bp minus 1bp",
        r"  \abovedisplayshortskip=1.5bp plus 1bp minus 0.5bp",
        r"  \belowdisplayshortskip=2.0bp plus 1bp minus 0.5bp",
        r"  \let\@listi\@listI",
        r"}",
        r"\makeatother",
        r"\normalsize",
        r"\setlength{\lineskiplimit}{1.5bp}",
        r"\setlength{\lineskip}{2.5bp}",
        rf"\setlength{{\parindent}}{{{template.parindent_em:.2f}\ccwd}}",
        r"\setlength{\parskip}{0bp}",
        r"\setlength{\skip\footins}{8bp plus 3bp minus 2bp}",
        r"\setlength{\footnotesep}{0bp}",
        r"\renewcommand{\footnoterule}{%",
        rf"  \kern-3bp\hrule width {fn_w:.3f}\textwidth height {template.footnote.rule_thickness_bp:.2f}bp\kern 4.5bp%",
        r"}",
        r"\newcommand{\bookfn}[2]{%",
        r"  \nobreak\textsuperscript{#1}%",
        r"  \begingroup\renewcommand{\thefootnote}{}%",
        rf"  \footnotetext{{\linespread{{1.0}}\BookFootnoteFont\fontsize{{{fn_sz:.2f}bp}}{{{fn_lead:.2f}bp}}\selectfont\hspace{{1.5\ccwd}}#1\hspace{{0.4em}}#2}}%",
        r"  \endgroup%",
        r"}",
        r"\newcommand{\bookheading}[1]{%",
        rf"  \par\vspace{{{template.heading_beforeskip_pt:.2f}bp}}%",
        (
            rf"  {{\centering\sffamily\fontsize{{{hdg_sz:.2f}bp}}{{{hdg_sz * 1.3:.2f}bp}}\selectfont #1\par}}%"
            if template.heading_style == "center_heiti"
            else rf"  {{\noindent\hspace{{2\ccwd}}\sffamily\fontsize{{{hdg_sz:.2f}bp}}{{{hdg_sz * 1.3:.2f}bp}}\selectfont #1\par}}%"
        ),
        rf"  \vspace{{{template.heading_afterskip_pt:.2f}bp}}%",
        r"}",
        *heading_macro_defs,
        r"\newcommand{\bookleadin}[1]{\par\vspace{3.5bp}{\sffamily #1}}",
        (
            rf"\newenvironment{{bookquote}}{{\par\vspace{{4bp}}\begingroup\linespread{{1.0}}\BookQuoteFont"
            rf"\fontsize{{{qt_sz:.2f}bp}}{{{qt_lead:.2f}bp}}\selectfont"
            rf"\leftskip={qt_l_em:.1f}\ccwd\rightskip={qt_r_em:.1f}\ccwd\parindent=2\ccwd}}"
            r"{\par\endgroup\vspace{4bp}}"
        ),
        (
            rf"\newenvironment{{booksmallbody}}{{\par\begingroup\linespread{{1.0}}\BookSmallBodyFont"
            rf"\fontsize{{{sb_sz:.2f}bp}}{{{sb_lead:.2f}bp}}\selectfont"
            r"\setlength{\abovedisplayskip}{3.0bp plus 1bp minus 0.5bp}"
            r"\setlength{\belowdisplayskip}{3.0bp plus 1bp minus 0.5bp}}"
            r"{\par\endgroup}"
        ),
        r"\newtcolorbox{bookbox}[1][]{colback=black!3,colframe=black!65,boxrule=0.5pt,arc=1pt,left=6bp,right=6bp,top=4bp,bottom=4bp,#1}",
        r"\newenvironment{bookgrid}[1]{\par\vspace{2bp}\begingroup\setlength{\extrarowheight}{1.5bp}\renewcommand{\arraystretch}{1.30}\noindent\tabularx{\textwidth}{#1}}{\endtabularx\par\endgroup\vspace{2bp}}",
        r"\newcommand{\BookRightAlign}[1]{{\par\raggedleft #1\par}}",
        r"\newcolumntype{Y}{>{\centering\arraybackslash}X}",
        r"\newcolumntype{L}{>{\raggedright\arraybackslash}X}",
        r"\newcolumntype{R}{>{\raggedleft\arraybackslash}X}",
        (
            rf"\newcommand{{\BookTableStyle}}{{\linespread{{1.0}}"
            rf"\fontsize{{{max(7.5, template.body_size_pt * 0.88):.2f}bp}}"
            rf"{{{max(9.5, template.body_size_pt * 1.15):.2f}bp}}\selectfont"
            r"\renewcommand{\arraystretch}{1.30}}"
        ),
        (
            rf"\newcommand{{\BookTableCaption}}[1]{{\par\vspace{{4bp}}"
            rf"{{\centering\sffamily\fontsize{{{max(8.0, template.body_size_pt * 0.88):.2f}bp}}"
            rf"{{{max(10.0, template.body_size_pt * 1.15):.2f}bp}}\selectfont #1\par}}\vspace{{3bp}}}}"
        ),
        (
            rf"\newcommand{{\BookTableNote}}[1]{{\par\vspace{{3bp}}"
            rf"{{\noindent\linespread{{1.0}}{tbl_note_font}\fontsize{{{fn_sz:.2f}bp}}{{{fn_lead:.2f}bp}}\selectfont"
            r"\hspace{2\ccwd}#1\par}\vspace{4bp}}"
        ),
        (
            rf"\newcommand{{\BookFigureCaption}}[1]{{\par\vspace{{3bp}}"
            rf"{{\centering\sffamily\fontsize{{{max(8.0, template.body_size_pt * 0.86):.2f}bp}}"
            rf"{{{max(10.0, template.body_size_pt * 1.10):.2f}bp}}\selectfont #1\par}}}}"
        ),
        r"\setlength{\ULdepth}{2.2bp}",
        r"\AddToHook{shipout/after}{\typeout{@@BOOKRECON_SHIPOUT@@}}",
        "",
        r"\begin{document}",
        r"\normalsize",
        "",
    ]

    for p_idx, page in enumerate(semantic_book.pages):
        if p_idx > 0 and page_sync:
            lines.append(r"\clearpage")
        if page_sync:
            folio_num = _parse_folio_int(page.folio_text, page.page_number)
            # Keep exact odd/even parity of the scanned page when syncing non-consecutive sample pages
            lines.append(f"% --- Source Page {page.page_number} (folio: {page.folio_text or folio_num}) ---")
            lines.append(rf"\typeout{{@@BOOKRECON_SRC:{page.page_number}@@}}")
            lines.append(rf"\setcounter{{page}}{{{folio_num}}}")
        if page.header_text:
            lines.append(
                rf"\renewcommand{{\BookRunningHeader}}{{{_escape_plain_tex(page.header_text, preserve_wide_gaps=True)}}}"
            )

        # If this page was structurally composed by the MLLM open-structure composer (and passed
        # safety + fidelity gates), emit its custom body directly inside the locked book preamble!
        if page.custom_tex_body is not None:
            # Stage any figure assets that belong to this page so `assets/fig-...` resolves cleanly
            for blk in page.blocks:
                for fg in blk.figures:
                    ap = str(fg.get("asset_path", ""))
                    if ap:
                        _stage_asset(ap)
            lines.append("% --- MLLM Open-Structure Composed Page Body (Locked Book Master) ---")
            lines.append(page.custom_tex_body.strip())
            lines.append("")
            continue

        # Build consumable footnote queue keyed by circled marker
        fn_map: dict[str, list[FootnoteItem]] = {}
        for fn in page.footnotes:
            fn_map.setdefault(fn.marker, []).append(fn.model_copy())

        def _format_grid_cell(
            cell_txt: str,
            cur_fn_map: dict[str, list[FootnoteItem]] = fn_map,
        ) -> str:
            c = cell_txt.strip()
            if c.startswith("$$") and c.endswith("$$") and len(c) > 4:
                san = _sanitize_latex_math(c[2:-2].strip())
                if not _has_cjk_char(san):
                    try:
                        return rf"$\displaystyle {validate_math(san)}$"
                    except (OSError, RuntimeError, ValueError):
                        return _escape_plain_tex(c[2:-2].strip())
                return _escape_plain_tex(c[2:-2].strip())
            return _format_rich_paragraph(c, template, cur_fn_map)

        b_idx = 0
        n_blks = len(page.blocks)
        while b_idx < n_blks:
            blk = page.blocks[b_idx]
            next_is_display = (
                b_idx + 1 < n_blks and page.blocks[b_idx + 1].kind == "display_math"
            )
            if blk.kind == "grid_row" and blk.columns:
                # Merge consecutive grid_row blocks sharing the same column count & level into ONE bookgrid!
                k_cols = len(blk.columns)
                grid_lvl = blk.level_id
                grid_rows_tex: list[str] = [" & ".join(_format_grid_cell(c) for c in blk.columns) + r" \\"]
                b_idx += 1
                while (
                    b_idx < n_blks
                    and page.blocks[b_idx].kind == "grid_row"
                    and len(page.blocks[b_idx].columns) == k_cols
                    and page.blocks[b_idx].level_id == grid_lvl
                ):
                    grid_rows_tex.append(
                        " & ".join(_format_grid_cell(c) for c in page.blocks[b_idx].columns) + r" \\"
                    )
                    b_idx += 1
                col_spec = "@{}" + "@{\\hspace{0.03\\textwidth}}".join(["L"] * k_cols) + "@{}"
                grid_block = (
                    rf"\begin{{bookgrid}}{{{col_spec}}}"
                    + "\n"
                    + "\n".join(grid_rows_tex)
                    + "\n"
                    + r"\end{bookgrid}"
                )
                if grid_lvl == "small_body":
                    lines.append(rf"\begin{{booksmallbody}}{grid_block}\end{{booksmallbody}}")
                else:
                    lines.append(grid_block)
                continue

            if blk.kind == "heading":
                macro = {
                    "chapter_heading": "bookchapter",
                    "section_heading": "booksection",
                    "subsection_heading": "booksubsection",
                    "subsubsection_heading": "booksubsubsection",
                }.get(blk.level_id, "bookheading")
                lines.append(rf"\{macro}{{{_escape_plain_tex(blk.text, preserve_wide_gaps=True)}}}")
            elif blk.kind == "display_math":
                sanitized = _sanitize_latex_math(blk.text)
                try:
                    valid = validate_math(sanitized)
                    math_tex = rf"\[ {valid} \]"
                except (OSError, RuntimeError, ValueError):
                    math_tex = rf"{{\par\centering {_escape_plain_tex(blk.text)}\par}}"
                if blk.level_id == "small_body":
                    lines.append(rf"\begin{{booksmallbody}}{math_tex}\end{{booksmallbody}}")
                else:
                    lines.append(math_tex)
            elif blk.kind == "table" and blk.table_latex:
                lines.append(blk.table_latex)
                lines.append("")
            elif blk.kind == "figure_row" and blk.figures:
                text_w_bp = max(120.0, template.trim_width_bp - template.margin_inner_bp - template.margin_outer_bp)
                lines.append(r"\par\vspace{4bp}")
                lines.append(r"{\centering")
                if len(blk.figures) == 1:
                    fg = blk.figures[0]
                    ap = str(fg.get("asset_path", ""))
                    if ap:
                        w_bp = min(float(fg.get("width_bp", text_w_bp * 0.8)), text_w_bp * 0.94)
                        lines.append(rf"\includegraphics[width={w_bp:.2f}bp]{{{_stage_asset(ap)}}}")
                    cap = str(fg.get("caption", "")).strip()
                    if cap:
                        lines.append(
                            rf"\BookFigureCaption{{{_escape_plain_tex(cap, preserve_wide_gaps=True)}}}"
                        )
                else:
                    col_frac = round(0.94 / len(blk.figures), 3)
                    for idx_f, fg in enumerate(blk.figures):
                        if idx_f > 0:
                            lines.append(r"\hfill")
                        lines.append(rf"\begin{{minipage}}[b]{{{col_frac:.3f}\textwidth}}")
                        lines.append(r"\centering")
                        ap = str(fg.get("asset_path", ""))
                        if ap:
                            w_bp = min(float(fg.get("width_bp", text_w_bp * col_frac)), text_w_bp * col_frac)
                            lines.append(rf"\includegraphics[width={w_bp:.2f}bp]{{{_stage_asset(ap)}}}")
                        cap = str(fg.get("caption", "")).strip()
                        if cap:
                            lines.append(rf"\BookFigureCaption{{{_escape_plain_tex(cap)}}}")
                        lines.append(r"\end{minipage}")
                lines.append(r"\par}\vspace{4bp}")
                lines.append("")
            elif blk.kind == "quote":
                body_tex = _format_rich_paragraph(blk.text, template, fn_map)
                lines.append(rf"\begin{{bookquote}}{body_tex}\end{{bookquote}}")
            elif blk.level_id == "small_body":
                body_tex = _format_rich_paragraph(blk.text, template, fn_map)
                prefix = "" if blk.indent else r"\noindent "
                lines.append(rf"\begin{{booksmallbody}}{prefix}{body_tex}\end{{booksmallbody}}")
            else:
                body_tex = _format_rich_paragraph(blk.text, template, fn_map)
                prefix = "" if blk.indent else r"\noindent "
                # CRITICAL LaTeX rule: NEVER emit a blank line directly before `\[ ... \]`
                # (a blank line starts a bogus empty paragraph, adding +1 full baselineskip!)
                lines.append(f"{prefix}{body_tex}" if next_is_display else f"{prefix}{body_tex}\n")
            b_idx += 1

        # Flush any unreferenced footnotes (e.g., if OCR misread the inline circled marker in body)
        for rem_list in fn_map.values():
            for fn in rem_list:
                fn_body = _format_rich_paragraph(fn.text, template, fn_map=None)
                lines.append(
                    r"\begingroup\renewcommand{\thefootnote}{}"
                    rf"\footnotetext{{\fontsize{{{fn_sz:.2f}bp}}{{{fn_lead:.2f}bp}}\selectfont\hspace{{1.5\ccwd}}{fn.marker}\hspace{{0.4em}}{fn_body}}}"
                    r"\endgroup"
                )
        lines.append("")

    lines.append(r"\end{document}")
    return "\n".join(line for line in lines if line is not None)


def compile_book_tex(
    tex_source: str,
    output_dir: str | Path,
    *,
    dpi: int = 144,
    tex_name: str = "book.tex",
) -> TexCompileResult:
    """Write `book.tex`, compile via XeLaTeX, render page PNGs, and independently verify via pdfplumber."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tex_path = out / tex_name
    tex_path.write_text(tex_source, encoding="utf-8")

    # Run xelatex (2 passes only if needed; 1 pass suffices for standalone declarative pages)
    cmd = [
        executable("xelatex"),
        "-no-shell-escape",
        "-interaction=nonstopmode",
        "-halt-on-error",
        tex_name,
    ]
    proc = subprocess.run(cmd, cwd=out, capture_output=True, text=True, timeout=180, check=False)
    (out / "xelatex.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    pdf_path = out / f"{tex_path.stem}.pdf"
    if proc.returncode != 0 or not pdf_path.is_file():
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-30:])
        raise RuntimeError(f"XeLaTeX compilation failed ({proc.returncode}):\n{tail}")

    # Render PNG previews with pdftoppm
    for old in out.glob("page-*.png"):
        old.unlink()
    subprocess.run(
        [executable("pdftoppm"), "-png", "-r", str(dpi), str(pdf_path), str(out / "page")],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    page_images = [str(p) for p in sorted(out.glob("page-*.png"))]

    total_chars = 0
    total_images = 0
    with pdfplumber.open(str(pdf_path)) as pdf:
        pcount = len(pdf.pages)
        for p in pdf.pages:
            total_chars += len(p.chars)
            total_images += len(p.images)

    # Parse exact source-page -> physical PDF page index map from XeLaTeX shipout markers
    source_page_map: dict[int, list[int]] = {}
    cur_src_page: int | None = None
    phys_idx = 0
    for log_line in (proc.stdout + "\n" + proc.stderr).splitlines():
        m_src = re.search(r"@@BOOKRECON_SRC:(\d+)@@", log_line)
        if m_src:
            cur_src_page = int(m_src.group(1))
            source_page_map.setdefault(cur_src_page, [])
        elif "@@BOOKRECON_SHIPOUT@@" in log_line:
            if cur_src_page is not None:
                source_page_map.setdefault(cur_src_page, []).append(phys_idx)
            phys_idx += 1

    res = TexCompileResult(
        tex_path=str(tex_path),
        pdf_path=str(pdf_path),
        pdf_sha256=file_hash(pdf_path),
        page_count=pcount,
        total_chars_extracted=total_chars,
        total_image_xobjects=total_images,
        page_images=page_images,
        source_page_map=source_page_map,
    )
    write_json(out / "tex-compile-verification.json", res.model_dump())
    return res
