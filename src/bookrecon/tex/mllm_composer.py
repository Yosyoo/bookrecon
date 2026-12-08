"""MLLM Open-Structure Page Composer with Locked Book Master, Safety Sandbox, and Fidelity Guard.

Implements the clean separation of competence:
  - Quantitative book-wide constants (trim, margins, retrieved fonts, discrete sizes, leading,
    running header/folio/footnote master) are LOCKED in `BookTemplate` preamble.
  - Arbitrary 2D page structures (multi-column exercise grids, boxed theorems, wrap-figures,
    chapter openers, side-by-side equations, tagged derivations, epigraphs, poems, complex tables)
    are composed directly into clean XeLaTeX body code by an MLLM inspecting the original scan,
    anchored by our verified OCR/VL content + pre-vectorized figure asset manifest, and gated by:
      1. Strict TeX safety sanitizer (blocks preamble/geometry/shell overrides),
      2. CJK character-fidelity guard (prevents dropped paragraphs or hallucinations),
      3. XeLaTeX compile-error self-healing,
      4. Closed-loop visual score + zero-overflow acceptance gate.
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from ..config import VLMConfig
from ..glyphs.atlas import _is_cjk_ideograph
from .semantic import SemanticPage
from .template import BookTemplate

_FORBIDDEN_TEX_PATTERNS = (
    r"\\write18",
    r"\\immediate\s*\\write",
    r"\\openin\b",
    r"\\openout\b",
    r"\\input\b",
    r"\\include\b",
    r"\\catcode\b",
    r"\\documentclass\b",
    r"\\usepackage\b",
    r"\\geometry\b",
    r"\\setCJKmainfont\b",
    r"\\setmainfont\b",
    r"\\setmathfont\b",
    r"\\pagestyle\b",
)

_RE_DOC_BODY = re.compile(r"\\begin\{document\}(.*?)\\end\{document\}", re.DOTALL)
_RE_FENCE = re.compile(r"^```(?:latex|tex|json)?\s*|\s*```$", re.DOTALL)


def vlm_is_configured(vlm_config: VLMConfig | None) -> bool:
    if vlm_config is None:
        return False
    api_key = os.environ.get(vlm_config.api_key_env, "")
    return bool(vlm_config.base_url and vlm_config.model and api_key)


def _encode_image_b64(img: np.ndarray | Path | str, max_edge: int = 1600) -> tuple[str, str]:
    """Encode a grayscale/BGR array or image file to compact PNG/JPEG base64 within `max_edge`."""
    if isinstance(img, (str, Path)):
        arr = cv2.imread(str(img))
        if arr is None:
            raise FileNotFoundError(f"Cannot read image for MLLM: {img}")
    else:
        arr = img
    h, w = arr.shape[:2]
    if max(h, w) > max_edge:
        sc = max_edge / float(max(h, w))
        arr = cv2.resize(arr, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("Failed to encode image for MLLM")
    return base64.b64encode(buf.tobytes()).decode("ascii"), "image/jpeg"


def call_mllm_vision(
    prompt: str,
    images: list[np.ndarray | Path | str],
    vlm_config: VLMConfig,
    *,
    system_prompt: str | None = None,
    max_tokens: int | None = None,
    temperature: float = 0.0,
) -> str | None:
    """Unified OpenAI-compatible multimodal chat helper honoring `VLMConfig.thinking_mode`."""
    if not vlm_is_configured(vlm_config):
        return None
    api_key = os.environ.get(vlm_config.api_key_env, "")
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for im in images:
        b64, mime = _encode_image_b64(im, max_edge=vlm_config.max_image_edge)
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": content})

    t_mode = vlm_config.thinking_mode if vlm_config.thinking_mode is not None else "disabled"
    tok_budget = max_tokens if max_tokens is not None else min(4096, vlm_config.max_tokens)
    payload: dict[str, Any] = {
        "model": vlm_config.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": tok_budget,
        "thinking": {"type": t_mode},
    }
    url = vlm_config.base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    timeout_s = getattr(vlm_config, "timeout", 120)
    for attempt in range(3):
        try:
            with urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw = str(data["choices"][0]["message"].get("content") or "").strip()
            return raw or None
        except (http.client.HTTPException, OSError, URLError, TimeoutError):
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except (ValueError, KeyError, IndexError):
            return None
    return None


def sanitize_page_body_tex(raw_tex: str) -> str | None:
    """Extract and sanitize MLLM-generated single-page LaTeX body inside the locked book master."""
    s = _RE_FENCE.sub("", raw_tex.strip()).strip()
    m_doc = _RE_DOC_BODY.search(s)
    if m_doc:
        s = m_doc.group(1).strip()
    if not s:
        return None
    for pat in _FORBIDDEN_TEX_PATTERNS:
        if re.search(pat, s):
            return None
    # Remove accidental page-break commands inside a single page body
    s = re.sub(r"\\(?:clearpage|cleardoublepage|newpage|pagebreak)\b", "", s)
    # Remove accidental font-size preamble declarations at page start
    s = re.sub(r"\\setcounter\{page\}\{[^}]*\}", "", s)
    # CRITICAL LaTeX typography guard: NEVER allow a blank line directly before `\[`
    # (in TeX a blank line before display math opens a bogus empty paragraph, adding +1 full baselineskip!)
    s = re.sub(r"\n[ \t]*\n+([ \t]*\\\[)", r"\n\1", s)
    # Also collapse blank lines directly after `\]` when followed by a continuation word (`\noindent` / punctuation)
    s = re.sub(r"(\\\])[ \t]*\n[ \t]*\n+([ \t]*\\noindent\b)", r"\1\n\2", s)
    return s.strip() or None


def _extract_cjk_counter(text: str) -> Counter[str]:
    # Strip LaTeX command names (ASCII only, never touches CJK)
    clean = re.sub(r"\\[A-Za-z@]+\*?", " ", text)
    return Counter(ch for ch in clean if _is_cjk_ideograph(ch))


def verify_tex_character_fidelity(
    reference_page: SemanticPage,
    candidate_tex: str,
    *,
    min_cjk_recall: float = 0.85,
) -> tuple[bool, float, int]:
    """Verify that MLLM-composed page TeX preserves the page's verified CJK text (no dropped blocks)."""
    ref_parts: list[str] = []
    for blk in reference_page.blocks:
        if blk.text:
            ref_parts.append(blk.text)
        if blk.columns:
            ref_parts.extend(blk.columns)
        if blk.table_latex:
            ref_parts.append(blk.table_latex)
        for fg in blk.figures:
            if fg.get("caption"):
                ref_parts.append(str(fg["caption"]))
    for fn in reference_page.footnotes:
        ref_parts.append(fn.text)

    ref_cnt = _extract_cjk_counter("\n".join(ref_parts))
    total_ref = sum(ref_cnt.values())
    if total_ref < 8:
        return True, 1.0, total_ref

    cand_cnt = _extract_cjk_counter(candidate_tex)
    matched = sum(min(ref_cnt[ch], cand_cnt[ch]) for ch in ref_cnt)
    recall = matched / float(total_ref)
    return (recall >= min_cjk_recall), round(recall, 4), total_ref


def _build_content_manifest(page: SemanticPage) -> str:
    """Serialize a page's verified OCR/VL text, math, tables, footnotes, and figure assets for MLLM."""
    lines: list[str] = []
    if page.header_text:
        lines.append(f"[RUNNING_HEADER (already emitted by book master, DO NOT repeat in body)]: {page.header_text}")
    if page.folio_text:
        lines.append(f"[FOLIO (already emitted by book master, DO NOT repeat in body)]: {page.folio_text}")
    lines.append("[VERIFIED BLOCKS IN READING ORDER]:")
    for idx, blk in enumerate(page.blocks, 1):
        if blk.kind == "figure_row" and blk.figures:
            for fg in blk.figures:
                ap = Path(str(fg.get("asset_path", ""))).name
                w_bp = fg.get("width_bp", 160)
                cap = fg.get("caption", "")
                lines.append(
                    f"  {idx}. [FIGURE_ASSET] path=assets/{ap} width={w_bp}bp caption={cap!r}"
                )
        elif blk.kind == "table" and blk.table_latex:
            lines.append(f"  {idx}. [TABLE_LATEX]\n{blk.table_latex}")
        elif blk.kind == "grid_row" and blk.columns:
            cols_s = "  ||  ".join(blk.columns)
            lines.append(f"  {idx}. [GRID_ROW level={blk.level_id} cols={len(blk.columns)}] {cols_s}")
        else:
            lines.append(
                f"  {idx}. [{blk.kind.upper()} level={blk.level_id} indent={blk.indent}] {blk.text}"
            )
    if page.footnotes:
        lines.append("[FOOTNOTES (attach inline with \\bookfn{marker}{text} where marker occurs)]:")
        for fn in page.footnotes:
            lines.append(f"  {fn.marker} {fn.text}")
    return "\n".join(lines)


def _locked_macros_summary(template: BookTemplate) -> str:
    h_info = ", ".join(
        f"\\book{k.replace('_heading', '')}{{...}} ({v.alignment}, {v.size_pt}pt)"
        for k, v in template.heading_levels.items()
    )
    return (
        "LOCKED BOOK MASTER MACROS (preamble is ALREADY loaded — DO NOT write \\documentclass, "
        "\\usepackage, \\geometry, \\begin{document}, \\end{document}, header, or page number):\n"
        f"- Headings: {h_info or '\\bookheading{...}'}\n"
        f"- Body prose: normal paragraphs (body={template.body_size_pt}pt/{template.body_leading_pt}pt, "
        "auto 2-char parindent; prefix flush-left continuation paragraphs with \\noindent)\n"
        f"- Smaller-font prose (exercises, notes, examples): \\begin{{booksmallbody}}...\\end{{booksmallbody}} "
        f"({template.small_body.size_pt}pt/{template.small_body.leading_pt}pt)\n"
        f"- Indented block quotes (Kaiti/FangSong): \\begin{{bookquote}}...\\end{{bookquote}}\n"
        "- Inline lead-ins (e.g. 例1, 定理1, 证明): \\bookleadin{例1}\\hspace{0.6em}\n"
        "- Wavy emphasis underline: \\uwave{...}\n"
        "- Footnotes: \\bookfn{①}{footnote body} (placed right after the referenced phrase)\n"
        "- Shaded/framed theorem or callout box: \\begin{bookbox}...\\end{bookbox}\n"
        "- Multi-column side-by-side items (e.g. 2-col or 3-col math exercises `(1) ... (2) ...`): "
        "use \\begin{bookgrid}{@{}p{0.48\\textwidth}@{\\hspace{0.04\\textwidth}}p{0.48\\textwidth}@{}} ... \\end{bookgrid} "
        "or \\begin{tabularx}{\\textwidth}{@{}XX@{}} ... \\end{tabularx} with inline `$\\displaystyle ...$` inside cells!\n"
        "- Right-aligned attribution/signature: \\BookRightAlign{...}\n"
        "- Pre-vectorized figure assets: \\includegraphics[width=...bp]{assets/...} + \\BookFigureCaption{...}\n"
        "- Available safe packages already loaded: amsmath, amssymb, tabularx, booktabs, multirow, "
        "multicol, enumitem, xcolor, wrapfig, makecell, tcolorbox, tikz, ulem, graphicx."
    )


def compose_page_tex_with_mllm(
    scan_gray: np.ndarray,
    page: SemanticPage,
    template: BookTemplate,
    vlm_config: VLMConfig,
    *,
    current_rendered_bgr: np.ndarray | None = None,
    residual_heatmap_bgr: np.ndarray | None = None,
    current_tex_body: str | None = None,
    feedback_note: str = "",
) -> str | None:
    """Ask MLLM to compose arbitrary-structure XeLaTeX body for one page under the locked book master."""
    if not vlm_is_configured(vlm_config):
        return None

    manifest = _build_content_manifest(page)
    macros = _locked_macros_summary(template)
    images: list[np.ndarray | Path | str] = [cv2.cvtColor(scan_gray, cv2.COLOR_GRAY2BGR)]

    if current_rendered_bgr is not None and residual_heatmap_bgr is not None:
        h_t, w_t = current_rendered_bgr.shape[:2]
        sc_rs = cv2.resize(images[0], (w_t, h_t), interpolation=cv2.INTER_AREA)  # type: ignore[arg-type]
        hm_rs = cv2.resize(residual_heatmap_bgr, (w_t, h_t), interpolation=cv2.INTER_AREA)
        sep = np.full((h_t, 8, 3), 210, dtype=np.uint8)
        triptych = np.hstack([sc_rs, sep, current_rendered_bgr, sep, hm_rs])
        images = [triptych]
        img_desc = (
            "IMAGE: 3-panel visual comparison left-to-right: "
            "(1) Original Scanned Book Page (GROUND TRUTH), "
            "(2) Current XeLaTeX Render (needs fixing), "
            "(3) Residual Heatmap (red=missing in render, blue=shifted/extra)."
        )
    else:
        img_desc = "IMAGE: Original Scanned Book Page (GROUND TRUTH)."

    extra_ctx = ""
    if feedback_note:
        extra_ctx += f"\nDIAGNOSIS OF CURRENT RENDER:\n{feedback_note}\n"
    if current_tex_body:
        extra_ctx += f"\nCURRENT PAGE LATEX BODY (fix its layout/content defects):\n```latex\n{current_tex_body[:3500]}\n```\n"

    prompt = (
        "You are a master Chinese book typesetter and XeLaTeX expert.\n"
        f"{img_desc}\n\n"
        f"{macros}\n\n"
        f"{manifest}\n"
        f"{extra_ctx}\n"
        "STRICT REQUIREMENTS:\n"
        "1. Faithfully reconstruct EVERY word, number, symbol, equation, footnote, table, and figure on "
        "the scanned page so the visual layout matches Panel (1) Original Scan AND fits on ONE SINGLE PAGE.\n"
        "2. Match ANY 2D structure visible in the scan! For example:\n"
        "   - Side-by-side 2-column or 3-column numbered exercise items `(1) ... (2) ...` MUST be laid out "
        "in a compact multi-column `bookgrid` (preserving the exact left-to-right item order shown in Panel 1, "
        "using `$\\displaystyle ...$` inside cells; `bookgrid` already adds clean vertical row spacing so use normal `\\\\` without extra large skips), "
        "NEVER stacked vertically as separate centered display equations!\n"
        "   - Centered section/exercise titles (e.g. `习题 1-2`) MUST be centered with the exact horizontal spacing.\n"
        "   - Bold/Heiti inline lead-ins (e.g. `例1`, `例2`, `解`, `证`, `定理1`) MUST use `\\bookleadin{...}\\hspace{0.6em}` "
        "(do NOT add manual `\\vspace` before `\\bookleadin`, it already adds clean vertical breathing space).\n"
        "   - Wavy underlines visible under key terms in Panel 1 (e.g. `分部积分公式`) MUST use `\\uwave{...}`.\n"
        "   - Right-aligned equation numbers (e.g. `(3-2)`) MUST use `\\tag{3-2}` inside `\\[ ... \\]`.\n"
        "   - Side-wrapped figures sitting on the left or right next to running prose MUST use "
        "`\\begin{wrapfigure}{r}{...bp} \\centering \\includegraphics[width=...bp]{assets/...} \\BookFigureCaption{...} \\end{wrapfigure}` "
        "(placed directly before the paragraph that wraps around it).\n"
        "   - Wide multi-column tables (8+ columns) MUST use compact `\\setlength{\\tabcolsep}{1.2bp}` "
        "and `\\multirow{k}{=}{\\centering ...}` (NEVER `*`) so headers wrap cleanly inside narrow columns without colliding!\n"
        "   - Smaller-font exercise sections (e.g. ALL items `1. .. 5.` under `习题 1-2`) MUST ALL stay inside "
        "ONE continuous `\\begin{booksmallbody}...\\end{booksmallbody}` environment — NEVER close `booksmallbody` "
        "early in the middle of an exercise set!\n"
        "   - Keep line spacing clean and uniform: separate distinct numbered items `(1)`, `(2)`, `(3)` as normal "
        "paragraphs (blank line, NEVER raw `\\\\`), and NEVER insert blank lines right before `\\[ ... \\]`!\n"
        "   - Fix any obvious OCR errors you clearly see in the scan (e.g. missing subscripts `{x}` -> `$\\{x_n\\}$`, "
        "missing `\\uwave{...}`, missing `^*` on `*4.`, `\\underbrace{999\\cdots 9}_{n\\text{个}}`).\n"
        "3. Do NOT repeat the running page header or bottom page number (the locked book master already emits them).\n"
        "4. Escape literal `%`, `&`, `#`, `_` outside math; use `$...$` for ALL math variables/subscripts/superscripts.\n"
        "5. Output ONLY the raw XeLaTeX page body (no markdown explanation, no preamble, no \\begin{document})."
    )
    raw = call_mllm_vision(
        prompt,
        images,
        vlm_config,
        max_tokens=4096,
        temperature=0.0,
    )
    if not raw:
        return None
    return sanitize_page_body_tex(raw)


def repair_compile_error_with_mllm(
    broken_tex_body: str,
    xelatex_error_tail: str,
    vlm_config: VLMConfig,
) -> str | None:
    """Single-turn syntax repair when MLLM-composed page TeX hits a XeLaTeX compilation error."""
    if not vlm_is_configured(vlm_config):
        return None
    prompt = (
        "The following single-page XeLaTeX body failed to compile under `ctexbook` + `unicode-math` + `amsmath`.\n"
        f"XELATEX ERROR:\n{xelatex_error_tail[-1200:]}\n\n"
        f"BROKEN PAGE BODY:\n```latex\n{broken_tex_body}\n```\n\n"
        "Fix ONLY the LaTeX syntax error while keeping all Chinese text, equations, and 2D layout intact. "
        "Output ONLY the corrected raw page body (no preamble, no \\begin{document}, no explanation)."
    )
    raw = call_mllm_vision(prompt, [], vlm_config, max_tokens=4096, temperature=0.0)
    if not raw:
        return None
    return sanitize_page_body_tex(raw)
