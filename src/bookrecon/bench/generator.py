"""BRB v0 generator: third-party XeLaTeX+ctex ground-truth books + print-scan synthesis."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pdfplumber
import pypdfium2 as pdfium
from PIL import Image
from pydantic import BaseModel, Field

from ..forward import apply_degradation, random_geometry_field, warp_ideal_image
from ..program import DegradationParams, GeometryField
from ..util import executable, file_hash, write_json

MM_PER_PT = 25.4 / 72.0
PT_PER_MM = 72.0 / 25.4


class BenchmarkBookSpec(BaseModel):
    """Ground-truth publisher specification for one synthetic BRB book."""

    book_id: str
    genre: Literal["prose", "math", "social"]
    split: Literal["dev", "test"] = "test"
    cjk_font: str = "FZShuSong-Z01"
    cjk_bold_font: str = "FZHei-B01"
    latin_font: str = "STIX Two Text"
    body_size_pt: float = 10.5
    body_leading_pt: float = 15.75
    secondary_size_pt: float = 9.0
    secondary_leading_pt: float = 13.0
    n_chars_target: int = 33
    trim_width_mm: float = 160.0
    trim_height_mm: float = 220.0
    inner_margin_mm: float = 20.0
    outer_margin_mm: float = 17.0
    top_margin_mm: float = 22.0
    bottom_margin_mm: float = 22.0
    scan_dpi: float = 300.0
    degradation: DegradationParams = Field(default_factory=DegradationParams)
    max_angle_deg: float = 0.7
    max_scale_jitter: float = 0.012
    max_curl_px: float = 4.0
    seed: int = 100


# 6 diverse books for BRB v0 (2 prose, 2 math, 2 social), using real installed fonts
BRB_V0_SPECS: list[BenchmarkBookSpec] = [
    BenchmarkBookSpec(
        book_id="prose_fz_hao5",
        genre="prose",
        split="dev",
        cjk_font="FZShuSong-Z01",
        cjk_bold_font="FZHei-B01",
        body_size_pt=10.5,
        body_leading_pt=15.75,
        secondary_size_pt=9.0,
        secondary_leading_pt=13.5,
        n_chars_target=33,
        trim_width_mm=160.0,
        trim_height_mm=220.0,
        degradation=DegradationParams(
            sigma_px=0.75, delta_px=0.10, ink_level=28.0, paper_level=244.0, noise_sigma=3.0
        ),
        seed=101,
    ),
    BenchmarkBookSpec(
        book_id="prose_shs_10pt",
        genre="prose",
        split="test",
        cjk_font="Source Han Serif CN",
        cjk_bold_font="Source Han Sans CN",
        body_size_pt=10.0,
        body_leading_pt=16.0,
        secondary_size_pt=8.5,
        secondary_leading_pt=13.0,
        n_chars_target=30,
        trim_width_mm=140.0,
        trim_height_mm=203.0,
        inner_margin_mm=18.0,
        outer_margin_mm=16.0,
        top_margin_mm=20.0,
        bottom_margin_mm=20.0,
        degradation=DegradationParams(
            sigma_px=1.15, delta_px=0.25, ink_level=32.0, paper_level=240.0, noise_sigma=4.5
        ),
        seed=102,
    ),
    BenchmarkBookSpec(
        book_id="math_fz_hao5",
        genre="math",
        split="dev",
        cjk_font="FZShuSong-Z01",
        cjk_bold_font="FZHei-B01",
        body_size_pt=10.5,
        body_leading_pt=15.5,
        secondary_size_pt=9.0,
        secondary_leading_pt=13.5,
        n_chars_target=33,
        trim_width_mm=160.0,
        trim_height_mm=220.0,
        degradation=DegradationParams(
            sigma_px=0.85, delta_px=0.15, ink_level=26.0, paper_level=246.0, noise_sigma=3.5
        ),
        seed=103,
    ),
    BenchmarkBookSpec(
        book_id="math_songti_10pt",
        genre="math",
        split="test",
        cjk_font="Songti SC",
        cjk_bold_font="Heiti SC",
        body_size_pt=10.0,
        body_leading_pt=15.0,
        secondary_size_pt=8.0,
        secondary_leading_pt=12.0,
        n_chars_target=37,
        trim_width_mm=170.0,
        trim_height_mm=240.0,
        inner_margin_mm=20.0,
        outer_margin_mm=18.0,
        degradation=DegradationParams(
            sigma_px=0.95,
            delta_px=0.20,
            ink_level=30.0,
            paper_level=242.0,
            noise_sigma=4.0,
            jpeg_quality=88,
        ),
        seed=104,
    ),
    BenchmarkBookSpec(
        book_id="social_fz_hao5",
        genre="social",
        split="test",
        cjk_font="FZShuSong-Z01",
        cjk_bold_font="FZHei-B01",
        body_size_pt=10.5,
        body_leading_pt=17.5,
        secondary_size_pt=9.0,
        secondary_leading_pt=14.0,
        n_chars_target=34,
        trim_width_mm=165.0,
        trim_height_mm=235.0,
        inner_margin_mm=20.0,
        outer_margin_mm=18.0,
        degradation=DegradationParams(
            sigma_px=0.80, delta_px=0.12, ink_level=24.0, paper_level=245.0, noise_sigma=3.2
        ),
        seed=105,
    ),
    BenchmarkBookSpec(
        book_id="social_shs_11pt",
        genre="social",
        split="test",
        cjk_font="Source Han Serif CN",
        cjk_bold_font="Source Han Sans CN",
        body_size_pt=11.0,
        body_leading_pt=18.0,
        secondary_size_pt=9.0,
        secondary_leading_pt=13.5,
        n_chars_target=36,
        trim_width_mm=185.0,
        trim_height_mm=260.0,
        inner_margin_mm=23.0,
        outer_margin_mm=21.0,
        top_margin_mm=25.0,
        bottom_margin_mm=24.0,
        degradation=DegradationParams(
            sigma_px=1.20, delta_px=0.28, ink_level=34.0, paper_level=238.0, noise_sigma=5.0
        ),
        seed=106,
    ),
]


# ---------------------------------------------------------------------------
# Rich deterministic Chinese corpora (original synthetic academic text, zero copyright risk)
# ---------------------------------------------------------------------------

_PROSE_PARAGRAPHS = [
    "在传统活字与照相排字工艺演进的过程中，书籍版式始终遵循一套高度凝练的几何与美学规范。每一页的版心大小、天头地脚留白、每行字数与行间距离，均在装帧设计阶段由出版编辑与排版技师共同确定，并在全书数百页中保持高度一致的视觉节奏。",
    "读者翻阅一部制作精良的中文典籍时，目光在字里行间平稳移动，几乎不会察觉标点挤压、避头尾规则与齐行调整的精细计算。然而正是这些隐藏在字面背后的确定性排版规则，赋予了整部著作清晰的结构层次与端庄的阅读韵律。",
    "当纸质书籍经过光学扫描转化为光栅图像后，原本精确的矢量轮廓与坐标网格便被采样、模糊、墨迹扩散和纸张微弯所掩盖。若仅逐页独立识别字符位置，难免在退化区域引入偏差，难以重现原书统一的出版面貌。",
    "因此，从全书尺度的重复观测中反演出全局版式规格，不仅能够显著压缩单页排版参数的搜索空间，更能将不符合全书规律的局部残差转化为可靠信号，用以区分内容识别差错、字形字重差异与真实的特殊排版意图。",
    "在中文排版实践中，正文、引文、脚注与各级标题通常依照标准号数阶梯配置，彼此之间存在稳定的比例关系。跨页统计所呈现的周期特征，使得我们能够在未知物理扫描倍率的前提下，借助多重约束联合锁定真实的出版字号与行距。",
    "此外，纸张在装订与压平过程中往往产生低频连续弯曲，使页面边缘的文字基线呈现平缓的弧度。将理想版心网格作为结构先验，并与低自由度样条形变场交替估计，可以在避免吸收识别错误的同时恢复整洁平直的页面几何。",
]

_QUOTE_PARAGRAPHS = [
    "引文说明：依据中文排版通用惯例，长段引文通常较正文缩小一号至半号，并配合略微缩进的左右版心边界，以便读者在连续阅读过程中迅速分辨正文论述与文献摘录。",
    "文献摘录：书籍版式之稳固，系于全书统一之网格与字级秩序；凡脚注、表注与补白小字，虽独立成段，其字号与行距仍依正文阶梯严格推演，未尝随意更改。",
]

_MATH_PARAGRAPHS = [
    "设函数 $f(x)$ 在闭区间 $[a, b]$ 上连续，在开区间 $(a, b)$ 内可导。若端点处满足条件 $f(a) = f(b)$，则至少存在一点 $\\xi \\in (a, b)$，使得导数值满足 $f'(\\xi) = 0$。这一结论揭示了光滑曲线在区间内部必然存在水平切线的几何特征。",
    "进一步考察数列极限与函数连续性之间的内在联系。对于任意给定的正数 $\\varepsilon > 0$，总存在正整数 $N$，当指标 $n > N$ 时恒有 $|x_n - A| < \\varepsilon$。由此可见，收敛数列的全部后续项都紧密聚集在极限值 $A$ 的任意小邻域之内。",
    "在实际计算过程中，常常需要借助等价无穷小替换与泰勒展开式化简复杂分式。例如，当自变量 $x \\to 0$ 时，有关系 $\\sin x \\sim x$ 以及 $\\ln(1+x) \\sim x - \\frac{1}{2}x^2$，合理运用这些局部近似公式能够有效降低代数运算的复杂度。",
    "为了刻画多元函数在某点沿不同方向的变化速率，引入方向导数与梯度向量。若函数 $u = f(x, y, z)$ 在点 $P_0$ 处可微，则梯度向量指向函数值增长最快的方向，且其模长恰好等于该点处的最大方向导数值。",
]

_MATH_DISPLAY = [
    r"\[\int_{a}^{b} f(x)\,\mathrm{d}x = \lim_{\lambda \to 0} \sum_{i=1}^{n} f(\xi_i)\,\Delta x_i.\]",
    r"\[f(x) = \sum_{k=0}^{n} \frac{f^{(k)}(x_0)}{k!}(x - x_0)^k + R_n(x).\]",
    r"\[\lim_{n \to \infty} \left(1 + \frac{1}{n}\right)^n = \mathrm{e}, \qquad \sum_{k=1}^{\infty} \frac{1}{k^2} = \frac{\pi^2}{6}.\]",
]

_MATH_REMARKS = [
    "注记：上述定理中的闭区间连续性条件不可随意削弱。若函数在区间端点出现间断或无界情形，则即使内部处处可导，结论亦可能不再成立；读者可结合分段函数实例加以验证。",
    "附注：在数值近似与误差估计中，余项 $R_n(x)$ 的上界往往决定级数截断项数的选取，实际工程计算需同时兼顾截断误差与舍入误差的平衡。",
]

_SOCIAL_PARAGRAPHS = [
    "二十世纪上半叶华北乡村社会的动员机制，并非单一行政命令自上而下的简单传递，而是植根于地方宗族网络、村落公共议事传统与基层组织重构之间的长期互动。通过梳理各县档案与口述史料，可以清晰地看到普通农民在生计考量与集体认同之间的多重权衡。",
    "在土地改革与互助合作逐步推开的背景下，村庄内部的权力结构经历了深刻改组。原本边缘化的青年群体通过参与农会、民兵与识字班获得了新的社会角色，而基层干部的动员方式也随之从粗放号召转向更具针对性的日常协商。",
    "值得注意的是，不同地理单元的资源禀赋与交通条件，显著塑造了地方动员的节奏与形态。山区根据地因地形隐蔽、外部冲击相对缓和，得以建立较为稳定的后勤补给与冬学教育体系；平原游击区则更依赖灵活机动的联络网络与邻村协作。",
    "结合地方志记载与亲历者回忆，可以发现家户内部的代际分工同样影响着青壮年离乡参军的决策过程。当村落互助组有效分担了农忙时节的耕作压力后，家庭成员对长期服役的顾虑明显减轻，社会支持网络从而转化为持续的组织韧性。",
]

_SOCIAL_FOOTNOTES = [
    "参见相关地方档案馆藏《基层组织工作汇报汇编》，第 114—118 页，该卷详细记录了冬学动员与村级议事会议的原始纪要。",
    "关于华北平原与太行山区基层动员模式的比较研究，亦可参考区域社会史专题论文集中的田野调查数据与统计表。",
    "此处所引口述访谈整理自地方史料编纂委员会档案，访谈时间集中于二十世纪八十年代中期，均经过交叉核对。",
]


def _render_latex_source(spec: BenchmarkBookSpec, target_pages: int) -> str:
    """Build a self-contained XeLaTeX + ctex document with exact discrete typography."""
    # Exact textwidth = n_chars_target * body_size_pt (in mm) so grid width matches n_chars!
    text_width_pt = spec.n_chars_target * spec.body_size_pt
    text_width_mm = text_width_pt * MM_PER_PT
    # Ensure margins fit nicely inside trim width
    avail_margin = spec.trim_width_mm - text_width_mm
    if avail_margin >= 24.0:
        inner_mm = round(avail_margin * 0.54, 2)
        outer_mm = round(avail_margin - inner_mm, 2)
    else:
        inner_mm = spec.inner_margin_mm
        outer_mm = spec.outer_margin_mm

    header = rf"""\documentclass[UTF8,twoside,openany,linespread=1]{{ctexbook}}
\usepackage[paperwidth={spec.trim_width_mm}mm,paperheight={spec.trim_height_mm}mm,
  inner={inner_mm}mm,outer={outer_mm}mm,
  top={spec.top_margin_mm}mm,bottom={spec.bottom_margin_mm}mm]{{geometry}}
\usepackage{{amsmath,amssymb,fancyhdr}}
\setCJKmainfont{{{spec.cjk_font}}}
\setCJKsansfont{{{spec.cjk_bold_font}}}
\setmainfont{{{spec.latin_font}}}
\linespread{{1.0}}\selectfont
\pagestyle{{fancy}}
\fancyhf{{}}
\fancyhead[CE]{{\fontsize{{{spec.secondary_size_pt}bp}}{{{spec.secondary_leading_pt}bp}}\selectfont 第一章 专题研究与分析}}
\fancyhead[CO]{{\fontsize{{{spec.secondary_size_pt}bp}}{{{spec.secondary_leading_pt}bp}}\selectfont 排版规格与实证考察}}
\fancyhead[LE,RO]{{\fontsize{{{spec.secondary_size_pt}bp}}{{{spec.secondary_leading_pt}bp}}\selectfont \thepage}}
\renewcommand{{\headrulewidth}}{{0.4pt}}
\setlength{{\parindent}}{{2em}}
\setlength{{\parskip}}{{0pt}}
\renewcommand{{\footnotesize}}{{\fontsize{{{spec.secondary_size_pt}bp}}{{{spec.secondary_leading_pt}bp}}\selectfont}}
\begin{{document}}
\fontsize{{{spec.body_size_pt}bp}}{{{spec.body_leading_pt}bp}}\selectfont
"""

    body_parts: list[str] = []
    # Roughly ~5-6 paragraphs per page; generate slightly more and trim via target_pages in compile
    n_sections = max(2, target_pages // 2)
    for sec in range(1, n_sections + 1):
        body_parts.append(
            rf"\section*{{\sffamily 第{sec}节\quad 理论探讨与实证材料}}"
        )
        if spec.genre == "prose":
            for k in range(5):
                p = _PROSE_PARAGRAPHS[(sec * 3 + k) % len(_PROSE_PARAGRAPHS)]
                p2 = _PROSE_PARAGRAPHS[(sec * 3 + k + 2) % len(_PROSE_PARAGRAPHS)]
                body_parts.append(p + p2 + "\n")
                if k == 2:
                    q = _QUOTE_PARAGRAPHS[(sec + k) % len(_QUOTE_PARAGRAPHS)]
                    q2 = _QUOTE_PARAGRAPHS[(sec + k + 1) % len(_QUOTE_PARAGRAPHS)]
                    body_parts.append(
                        rf"\begin{{quote}}\fontsize{{{spec.secondary_size_pt}bp}}{{{spec.secondary_leading_pt}bp}}\selectfont "
                        + q
                        + q2
                        + r"\end{quote}"
                    )
        elif spec.genre == "math":
            for k in range(4):
                p = _MATH_PARAGRAPHS[(sec * 2 + k) % len(_MATH_PARAGRAPHS)]
                p2 = _MATH_PARAGRAPHS[(sec * 2 + k + 1) % len(_MATH_PARAGRAPHS)]
                body_parts.append(p + p2 + "\n")
                if k in (1, 3):
                    body_parts.append(_MATH_DISPLAY[(sec + k) % len(_MATH_DISPLAY)])
                if k == 2:
                    rem = _MATH_REMARKS[(sec + k) % len(_MATH_REMARKS)]
                    rem2 = _MATH_REMARKS[(sec + k + 1) % len(_MATH_REMARKS)]
                    body_parts.append(
                        rf"\begin{{quote}}\fontsize{{{spec.secondary_size_pt}bp}}{{{spec.secondary_leading_pt}bp}}\selectfont "
                        + rem
                        + rem2
                        + r"\end{quote}"
                    )
        else:  # social
            for k in range(5):
                p = _SOCIAL_PARAGRAPHS[(sec * 2 + k) % len(_SOCIAL_PARAGRAPHS)]
                p2 = _SOCIAL_PARAGRAPHS[(sec * 2 + k + 1) % len(_SOCIAL_PARAGRAPHS)]
                fn = ""
                if k in (1, 3):
                    fn_text = _SOCIAL_FOOTNOTES[(sec + k) % len(_SOCIAL_FOOTNOTES)]
                    fn = rf"\footnote{{{fn_text}}}"
                body_parts.append(p + fn + p2 + "\n")

    return header + "\n\n".join(body_parts) + "\n\\end{document}\n"


def compile_xelatex(tex_source: str, out_pdf: Path) -> Path:
    """Compile XeLaTeX source into a native PDF (third-party engine)."""
    xelatex = executable("xelatex")
    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        tex_path = tmp_dir / "book.tex"
        tex_path.write_text(tex_source, encoding="utf-8")
        cmd = [xelatex, "-interaction=nonstopmode", "-halt-on-error", tex_path.name]
        res = subprocess.run(
            cmd, check=False, cwd=tmp_dir, capture_output=True, text=True, timeout=120
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"XeLaTeX compilation failed (rc={res.returncode}):\n{res.stdout[-1500:]}"
            )
        built = tmp_dir / "book.pdf"
        out_pdf.write_bytes(built.read_bytes())
    return out_pdf


def extract_native_truth(pdf_path: Path, max_pages: int | None = None) -> dict[str, Any]:
    """Extract exact character-level ground truth and line breaks from a native PDF."""
    pages_truth: list[dict[str, Any]] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        limit = min(len(pdf.pages), max_pages) if max_pages else len(pdf.pages)
        for idx in range(limit):
            page = pdf.pages[idx]
            chars = []
            for ch in page.chars:
                chars.append(
                    {
                        "text": ch["text"],
                        "x0": round(float(ch["x0"]), 4),
                        "top": round(float(ch["top"]), 4),
                        "x1": round(float(ch["x1"]), 4),
                        "bottom": round(float(ch["bottom"]), 4),
                        "size": round(float(ch["size"]), 4),
                        "fontname": str(ch.get("fontname", "")),
                    }
                )
            # Group into physical lines by vertical overlap
            lines: list[dict[str, Any]] = []
            for ch in sorted(chars, key=lambda c: (round(c["top"] / 3.0), c["x0"])):
                placed = False
                for line in lines:
                    if abs(ch["top"] - line["top"]) <= 0.45 * max(ch["size"], 6.0):
                        line["chars"].append(ch)
                        placed = True
                        break
                if not placed:
                    lines.append({"top": ch["top"], "chars": [ch]})
            line_summaries = []
            for line in sorted(lines, key=lambda l: l["top"]):
                cs = sorted(line["chars"], key=lambda c: c["x0"])
                txt = "".join(c["text"] for c in cs).strip()
                if not txt:
                    continue
                line_summaries.append(
                    {
                        "text": txt,
                        "x0": round(min(c["x0"] for c in cs), 4),
                        "x1": round(max(c["x1"] for c in cs), 4),
                        "top": round(min(c["top"] for c in cs), 4),
                        "bottom": round(max(c["bottom"] for c in cs), 4),
                        "median_size": round(float(np.median([c["size"] for c in cs])), 4),
                        "n_chars": len(cs),
                    }
                )
            pages_truth.append(
                {
                    "page_number": idx + 1,
                    "width_pt": round(float(page.width), 4),
                    "height_pt": round(float(page.height), 4),
                    "n_chars": len(chars),
                    "lines": line_summaries,
                    "chars": chars,
                }
            )
    return {
        "native_pdf": str(pdf_path),
        "native_sha256": file_hash(pdf_path),
        "page_count": len(pages_truth),
        "pages": pages_truth,
    }


def build_benchmark_book(
    spec: BenchmarkBookSpec,
    output_dir: str | Path,
    *,
    num_pages: int = 12,
    supersample: int = 2,
) -> dict[str, Any]:
    """Generate one complete BRB benchmark book: native PDF, ground truth, and scanned PDF."""
    out = Path(output_dir) / spec.book_id
    out.mkdir(parents=True, exist_ok=True)

    # 1. Compile native ground-truth PDF via third-party XeLaTeX + ctex
    tex_src = _render_latex_source(spec, target_pages=max(num_pages + 2, 6))
    (out / "source.tex").write_text(tex_src, encoding="utf-8")
    native_pdf = compile_xelatex(tex_src, out / "native.pdf")

    # 2. Extract exact character & line ground truth
    truth = extract_native_truth(native_pdf, max_pages=num_pages)
    truth["spec"] = spec.model_dump()
    write_json(out / "truth.json", truth)

    # 3. Synthesize print-scan pages via forward warp + degradation
    rng = np.random.default_rng(spec.seed)
    # Book-wide scanner calibration scale offset (+-max_scale_jitter), plus tiny per-page stretch
    book_scale_factor = 1.0 + float(rng.uniform(-spec.max_scale_jitter, spec.max_scale_jitter))
    effective_scan_dpi = spec.scan_dpi * book_scale_factor
    scan_pil_pages: list[Image.Image] = []
    warp_fields: list[dict[str, Any]] = []
    scan_dir = out / "scan_pages"
    scan_dir.mkdir(exist_ok=True)

    render_dpi = spec.scan_dpi * supersample
    with pdfium.PdfDocument(native_pdf) as pdf:
        actual_pages = min(len(pdf), num_pages)
        for idx in range(actual_pages):
            page = pdf[idx]
            try:
                w_bp, h_bp = page.get_size()
                bmp = page.render(scale=render_dpi / 72.0, grayscale=True)
                try:
                    clean_hi = np.asarray(bmp.to_numpy(), dtype=np.uint8)
                    if clean_hi.ndim == 3:
                        clean_hi = clean_hi[:, :, 0]
                finally:
                    bmp.close()
            finally:
                page.close()

            # Build per-page realistic geometric warp at supersampled resolution, then degrade
            field = random_geometry_field(
                page_width_bp=float(w_bp),
                page_height_bp=float(h_bp),
                scan_dpi=effective_scan_dpi,
                rng=rng,
                max_angle_deg=spec.max_angle_deg,
                max_scale_jitter=0.0025,
                max_curl_px=spec.max_curl_px,
            )
            # Warp at supersample*scan_dpi so ink spread & PSF happen on warped subpixel edges
            field_hi = GeometryField(
                page_width_bp=field.page_width_bp,
                page_height_bp=field.page_height_bp,
                scan_width_px=field.scan_width_px * supersample,
                scan_height_px=field.scan_height_px * supersample,
                similarity=field.similarity.model_copy(
                    update={
                        "scale_px_per_pt": field.similarity.scale_px_per_pt * supersample,
                        "tx_px": field.similarity.tx_px * supersample,
                        "ty_px": field.similarity.ty_px * supersample,
                    }
                ),
                bspline=(
                    field.bspline.model_copy(
                        update={
                            "dx_px": [
                                [v * supersample for v in row] for row in field.bspline.dx_px
                            ],
                            "dy_px": [
                                [v * supersample for v in row] for row in field.bspline.dy_px
                            ],
                            "max_amplitude_px": field.bspline.max_amplitude_px * supersample,
                        }
                    )
                    if field.bspline is not None
                    else None
                ),
            )
            warped_hi = warp_ideal_image(clean_hi, field_hi, border_value=255)
            degraded = apply_degradation(
                warped_hi,
                spec.degradation,
                rng=rng,
                supersample=supersample,
            )

            pil_img = Image.fromarray(degraded, mode="L")
            pil_img.save(scan_dir / f"page-{idx + 1:04d}.png")
            scan_pil_pages.append(pil_img)
            warp_fields.append({"page_number": idx + 1, "geometry": field.model_dump()})

    # Assemble pure image-only scanned PDF (no text layer!) at nominal scan_dpi
    scanned_pdf = out / "scanned.pdf"
    if scan_pil_pages:
        scan_pil_pages[0].save(
            scanned_pdf,
            "PDF",
            resolution=spec.scan_dpi,
            save_all=True,
            append_images=scan_pil_pages[1:],
        )

    warp_record = {
        "book_id": spec.book_id,
        "scan_dpi": spec.scan_dpi,
        "scanned_pdf": str(scanned_pdf),
        "scanned_sha256": file_hash(scanned_pdf),
        "degradation_truth": spec.degradation.model_dump(),
        "pages": warp_fields,
    }
    write_json(out / "warp_truth.json", warp_record)

    manifest = {
        "book_id": spec.book_id,
        "genre": spec.genre,
        "split": spec.split,
        "page_count": len(scan_pil_pages),
        "native_pdf": str(native_pdf),
        "scanned_pdf": str(scanned_pdf),
        "truth_json": str(out / "truth.json"),
        "warp_truth_json": str(out / "warp_truth.json"),
        "spec": spec.model_dump(),
    }
    write_json(out / "manifest.json", manifest)
    return manifest


def build_brb_v0(
    output_dir: str | Path,
    *,
    num_pages: int = 12,
    specs: list[BenchmarkBookSpec] | None = None,
) -> dict[str, Any]:
    """Build the complete BRB v0 benchmark suite (default: 6 books across 3 genres)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    book_specs = specs if specs is not None else BRB_V0_SPECS
    books = []
    for sp in book_specs:
        books.append(build_benchmark_book(sp, out, num_pages=num_pages))
    index = {
        "benchmark": "BRB-v0",
        "book_count": len(books),
        "books": books,
    }
    write_json(out / "index.json", index)
    return index
