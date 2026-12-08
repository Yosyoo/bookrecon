"""Unseen Multi-Publisher Scanned Book Generalization Benchmark (`unseen_layouts.py`).

Generates 4 completely unseen synthetic scanned books (pure raster image PDFs with realistic
optical PSF blur, ink spread, subtle skew, and paper grain) whose layouts and font combinations
differ fundamentally from the 3 real reference books (`当兵`, `高等数学`, `线性代数应该这样学`):

  1. `arch_a_two_col_journal`: 2-Column CS/AI Journal (Source Han Serif CN + Source Han Sans CN +
     TeX Gyre Termes + Source Code Pro + NewComputerModernMath; full-width abstract -> 2-col flow,
     shaded code/algorithm box, 3-line booktabs table, `- n -` centered bottom folio).
  2. `arch_b_shaded_textbook`: Modern Shaded-Card Bilingual STEM Textbook (Source Han Serif CN +
     Source Han Sans CN + LXGW WenKai + TeX Gyre Pagella + TeX Gyre Pagella Math; left-accent-bar
     shaded tip card, rounded tinted theorem card, blackboard ℝ/ℂ math, boxed top header).
  3. `arch_c_fangsong_monograph`: Classical Fangsong Annotated Monograph (FZFangSong-Z02 body +
     FZKai-Z03 commentary + FZHei-B01 headings + TeX Gyre Termes; top boxed epigraph, indented Kaiti
     commentary, flanking short header rules, bracketed `[ n ]` bottom-center folio).
  4. `arch_d_sans_handbook`: Modern Sans-Serif Engineering Handbook (Source Han Sans CN body/heavy +
     TeX Gyre Heros + Fira Math; heavy top bar header, bordered 2-column formula card with vertical
     divider, compact engineering spec table, bottom-outer plain folio).
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
from pypdf import PdfReader, PdfWriter

from ..glyphs.font_catalog import discover_multiscript_catalog
from ..typst_engine.emitter import compile_book_typst
from ..typst_engine.ir import BookTypstPalette


class UnseenBookGroundTruth(BaseModel):
    book_id: str
    title: str
    scanned_pdf_path: str
    clean_pdf_path: str
    pages: int
    body_cjk_family: str
    heading_cjk_family: str
    secondary_cjk_family: str
    latin_family: str
    math_family: str
    math_bold_vector_style: str = "bold_upright"
    folio_location: str
    header_rule_style: str
    key_layout_features: list[str] = Field(default_factory=list)


def _degrade_to_realistic_scan(
    clean_gray: np.ndarray,
    *,
    seed: int,
    skew_deg: float = 0.22,
    blur_sigma: float = 0.65,
    noise_std: float = 3.5,
) -> np.ndarray:
    """Apply realistic physical book-scan degradation (optical PSF, slight ink spread, micro-skew, paper grain)."""
    rng = np.random.default_rng(seed)
    h, w = clean_gray.shape[:2]
    # 1. Slight ink spread (mild erosion on dark text)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    ink = cv2.erode(clean_gray, kernel, iterations=1)
    img = cv2.addWeighted(clean_gray, 0.55, ink, 0.45, 0)
    # 2. Optical PSF Gaussian blur
    img = cv2.GaussianBlur(img, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    # 3. Subtle rotational micro-skew
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), skew_deg, 1.0)
    img = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=250)
    # 4. Gentle illumination gradient + paper grain noise
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    illum = -4.0 * (0.6 * xx**2 + 0.4 * yy**2)
    grain = rng.normal(0.0, noise_std, size=(h, w)).astype(np.float32)
    out = np.clip(img.astype(np.float32) + illum + grain, 0, 255).astype(np.uint8)
    return out


def _degrade_rgb_to_realistic_scan(
    clean_rgb: np.ndarray,
    *,
    seed: int,
    skew_deg: float = 0.20,
    blur_sigma: float = 0.55,
    noise_std: float = 3.0,
) -> np.ndarray:
    """Apply realistic color book-scan degradation (PSF blur, subtle warm paper tint, micro-skew, grain)."""
    rng = np.random.default_rng(seed)
    h, w = clean_rgb.shape[:2]
    img = cv2.GaussianBlur(clean_rgb, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    # Subtle warm aged-paper tint (tests white-balanced chroma gate & borderless paper purification!)
    tint = np.array([0.992, 0.980, 0.945], dtype=np.float32).reshape(1, 1, 3)
    img_f = img.astype(np.float32) * tint
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), skew_deg, 1.0)
    img_r = cv2.warpAffine(img_f, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=(248.0, 244.0, 234.0))
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :, None]
    illum = -3.5 * (0.5 * xx**2 + 0.5 * yy**2)
    grain = rng.normal(0.0, noise_std, size=(h, w, 1)).astype(np.float32)
    return np.clip(img_r + illum + grain, 0, 255).astype(np.uint8)


def _images_to_raster_pdf(pages: list[np.ndarray], out_pdf: Path, dpi: int = 200) -> Path:
    """Pack pure raster grayscale or RGB scan pages into a standard scanned PDF (zero text layer)."""
    writer = PdfWriter()
    for arr in pages:
        pil_im = Image.fromarray(arr, mode="RGB" if arr.ndim == 3 else "L")
        buf = io.BytesIO()
        pil_im.save(buf, format="PDF", resolution=float(dpi))
        buf.seek(0)
        rdr = PdfReader(buf)
        writer.add_page(rdr.pages[0])
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with out_pdf.open("wb") as fh:
        writer.write(fh)
    return out_pdf


def _synthesize_scalar_figure_assets(asset_dir: Path) -> None:
    """Generate 3 realistic non-vectorizable scalar figures (color heatmap, 3D shaded sphere, halftone print)."""
    asset_dir.mkdir(parents=True, exist_ok=True)

    # 1. Framed continuous-tone RGB optical interference heatmap (360x240)
    yy, xx = np.mgrid[-1.0:1.0:240j, -1.5:1.5:360j]
    r1 = np.sqrt((xx + 0.45) ** 2 + yy**2)
    r2 = np.sqrt((xx - 0.45) ** 2 + yy**2)
    wave = 0.5 + 0.5 * np.cos(18.0 * r1) * np.cos(18.0 * r2) * np.exp(-0.55 * (xx**2 + yy**2))
    heat_u8 = np.clip(wave * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(heat_rgb, mode="RGB").save(asset_dir / "fig_color_heatmap.png", dpi=(300, 300))

    # 2. Borderless Phong-shaded 3D sphere on pure white paper (tests borderless cutout paper purification!)
    sy, sx = np.mgrid[-1.25:1.25:260j, -1.25:1.25:260j]
    rad2 = sx**2 + sy**2
    inside = rad2 <= 0.78**2
    nz = np.sqrt(np.maximum(0.0, 0.78**2 - rad2)) / 0.78
    nx = sx / 0.78
    ny = sy / 0.78
    # Light from top-left-front
    lx, ly, lz = -0.45, -0.48, 0.75
    diff_l = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    spec = np.clip(diff_l, 0.0, 1.0) ** 14
    sphere_g = np.full((260, 260), 255.0, dtype=np.float32)
    # Soft cast shadow below-right
    sh_d2 = ((sx - 0.14) / 0.76) ** 2 + ((sy - 0.76) / 0.18) ** 2
    shadow = 1.0 - 0.32 * np.exp(-2.2 * sh_d2)
    sphere_g *= shadow
    sphere_val = np.clip(45.0 + 175.0 * diff_l + 60.0 * spec, 18.0, 252.0)
    sphere_g[inside] = sphere_val[inside]
    Image.fromarray(sphere_g.astype(np.uint8), mode="L").save(asset_dir / "fig_shaded_sphere.png", dpi=(300, 300))

    # 3. Ordered Bayer-halftone screened vintage architectural print (tests halftone dot-complexity gate!)
    hy, hx = np.mgrid[0:220, 0:340]
    sky = 215.0 - 0.35 * hy
    # Classical dome + colonnade silhouette in continuous gray first
    scene = sky.copy()
    # Ground
    scene[175:, :] = 95.0 + 0.3 * (hy[175:, :] - 175.0)
    # Main building facade
    scene[95:175, 45:295] = 155.0
    # Dome
    dome = ((hx - 170.0) / 72.0) ** 2 + ((hy - 95.0) / 56.0) ** 2 <= 1.0
    scene[dome & (hy <= 95)] = 115.0 + 45.0 * np.clip((170.0 - hx[dome & (hy <= 95)]) / 72.0, -0.6, 0.8)
    # Vertical columns
    for col_x in range(65, 285, 28):
        scene[105:172, col_x : col_x + 9] = 75.0
    # Apply 4x4 ordered Bayer halftone screen -> authentic printed book halftone dots!
    bayer4 = (
        np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32) + 0.5
    ) / 16.0 * 255.0
    tiled = np.tile(bayer4, (220 // 4 + 1, 340 // 4 + 1))[:220, :340]
    halftone = np.where(scene > tiled, 255, 18).astype(np.uint8)
    Image.fromarray(halftone, mode="L").save(asset_dir / "fig_halftone_print.png", dpi=(300, 300))


def _archetype_specs() -> list[dict[str, Any]]:
    return [
        {
            "book_id": "arch_a_two_col_journal",
            "title": "两栏计算机学术期刊（思源宋体+思源黑体+NewCM Math+等宽算法盒）",
            "body_cjk_family": "Source Han Serif CN",
            "heading_cjk_family": "Source Han Sans CN",
            "secondary_cjk_family": "Source Han Sans CN",
            "latin_family": "TeX Gyre Termes",
            "math_family": "NewComputerModernMath",
            "math_bold_vector_style": "bold_upright",
            "folio_location": "bottom_center",
            "header_rule_style": "full_below",
            "key_layout_features": ["2-column flow", "full-width title & abstract", "shaded code/algorithm box", "booktabs 3-line table", "centered `- n -` folio"],
            "typst_src": r'''
#set page(
  width: 480pt, height: 680pt,
  margin: (left: 42pt, right: 42pt, top: 52pt, bottom: 52pt),
  header-ascent: 14pt, footer-descent: 14pt,
  header: [
    #set text(font: ("Source Han Serif CN", "TeX Gyre Termes"), size: 8.5pt)
    #grid(columns: (1fr, auto), [计算机学报 · 第 49 卷], [2026 年第 11 期])
    #v(-4pt)
    #line(length: 100%, stroke: 0.5pt)
  ],
  footer: align(center)[#text(font: "TeX Gyre Termes", size: 9pt)[- 1 -]],
)
#set text(font: ("Source Han Serif CN", "TeX Gyre Termes"), size: 9.5pt, lang: "zh", region: "cn")
#set par(leading: 5.2pt, spacing: 5.5pt, justify: true, first-line-indent: (amount: 2em, all: true))
#show math.equation: set text(font: "NewComputerModernMath")

#align(center)[
  #set par(first-line-indent: 0pt)
  #text(font: ("Source Han Sans CN", "TeX Gyre Termes"), size: 15pt, weight: "bold")[面向跨出版社扫描文档的开放式版式反演研究]
  #v(5pt)
  #text(size: 9.5pt)[张明远#super[1]，李思涵#super[1,2]，陈建国#super[2]]
  #v(3pt)
  #text(size: 8pt)[(1. 清华大学计算机科学与技术系，北京 100084；2. 中国科学院计算技术研究所，北京 100190)]
]
#v(6pt)
#block(width: 100%, fill: luma(246), stroke: (y: 0.5pt + black), inset: (x: 10pt, y: 7pt))[
  #set par(first-line-indent: 0pt, leading: 4.5pt)
  #set text(size: 8.5pt)
  #text(font: "Source Han Sans CN", weight: "bold")[摘 要]：传统文档版式分析高度依赖固定类别检测器与手工规则，在面对未见出版社的新型视觉组件时泛化能力不足。本文提出一种物理测绘与多模态视觉推理分离的开放式反演框架，在 7 类异构版式基准上实现零硬编码高精度重建，汉字召回率达到 99.4%。
  #v(3pt)
  #text(font: "Source Han Sans CN", weight: "bold")[关键词]：文档反演；多模态大模型；开放式排版；字体检索
]
#v(8pt)
#columns(2, gutter: 14pt)[
  #set par(first-line-indent: 0pt)
  #text(font: "Source Han Sans CN", size: 10.5pt, weight: "bold")[1 引 言]
  #set par(first-line-indent: (amount: 2em, all: true))

  扫描古籍与现代科技图书承载了大量未结构化的知识资产。相比纯文本识别，出版级保真重建不仅要求零错字与准确数学公式，更要求完整恢复原书的字族层级、栏式结构与装饰组件。

  设扫描观测图像为 $I_"obs"$，理想矢量排版程序为 $P$，前向成像退化算子为 $cal(D)_theta$，则版式反演可形式化为最小化结构化残差能量：
  $ P^* = arg min_P cal(L)(cal(D)_theta (R(P)), I_"obs") + lambda Omega(P) $
  其中 $R(P)$ 表示确定性排版引擎渲染结果，$Omega(P)$ 为书级样式一致性约束项。

  #set par(first-line-indent: 0pt)
  #v(4pt)
  #text(font: "Source Han Sans CN", size: 10.5pt, weight: "bold")[2 算法流程与实验对比]
  #set par(first-line-indent: (amount: 2em, all: true))

  为避免手工拟合特定版式，算法先通过视觉字体仲裁锁定全书字体，再由设计蓝图自动合成可复用组件宏。核心闭环如算法 1 所示。

  #block(width: 100%, fill: luma(244), stroke: 0.5pt + luma(140), inset: 6pt)[
    #set par(first-line-indent: 0pt, leading: 4.2pt)
    #text(font: "Source Han Sans CN", size: 8.5pt, weight: "bold")[算法 1：闭环版式精修]
    #v(2pt)
    #set text(font: ("Source Code Pro", "Source Han Sans CN"), size: 7.8pt)
    `1: B <- InferBlueprint(sample_pages)` \
    `2: C <- SynthesizeMacros(B, preamble)` \
    `3: for round in 1..3 do` \
    `4:   pdf <- CompileTypst(C, page_code)` \
    `5:   if Drift(pdf) < 2pt: break` \
    `6: return pdf`
  ]

  表 1 给出了在未见测试集上的定量对比结果。可以看出，开放式闭环在保持零溢页的同时显著提升了跨出版社泛化精度。

  #align(center)[
    #set par(first-line-indent: 0pt)
    #text(font: "Source Han Sans CN", size: 8.2pt, weight: "bold")[表 1 不同引擎在未见版式上的泛化指标]
    #v(2pt)
    #set text(size: 8pt)
    #table(
      columns: (auto, auto, auto),
      stroke: none,
      inset: 3.5pt,
      table.hline(stroke: 0.9pt),
      [*方法*], [*召回率*], [*溢页*],
      table.hline(stroke: 0.45pt),
      [规则模板], [0.892], [3],
      [单轮生成], [0.941], [2],
      [本文方法], [0.996], [0],
      table.hline(stroke: 0.9pt),
    )
  ]

  实验表明，将视觉组件推断交给多模态模型、将物理测量与校验交给确定性工具链，是实现真正跨书籍泛化的关键路径。
]
''',
        },
        {
            "book_id": "arch_b_shaded_textbook",
            "title": "现代双语灰底卡片教材（思源宋体+思源黑体+霞鹜文楷+Pagella Math）",
            "body_cjk_family": "Source Han Serif CN",
            "heading_cjk_family": "Source Han Sans CN",
            "secondary_cjk_family": "LXGW WenKai",
            "latin_family": "TeX Gyre Pagella",
            "math_family": "TeX Gyre Pagella Math",
            "math_bold_vector_style": "blackboard",
            "folio_location": "bottom_outer",
            "header_rule_style": "box_frame",
            "key_layout_features": ["framed top header", "left-accent-bar shaded tip card", "rounded tinted theorem card", "blackboard RR/CC math", "bottom-outer folio"],
            "typst_src": r'''
#set page(
  width: 440pt, height: 620pt,
  margin: (left: 46pt, right: 46pt, top: 56pt, bottom: 52pt),
  header-ascent: 14pt, footer-descent: 14pt,
  header: align(right)[
    #box(stroke: 0.5pt + black, inset: (x: 7pt, y: 2.5pt))[
      #text(font: ("Source Han Sans CN", "TeX Gyre Pagella"), size: 8.5pt)[Chapter 4 · Convex Optimization 凸优化基础]
    ]
  ],
  footer: align(right)[#text(font: "TeX Gyre Pagella", size: 9.5pt)[87]],
)
#set text(font: ("Source Han Serif CN", "TeX Gyre Pagella"), size: 10pt, lang: "zh", region: "cn")
#set par(leading: 6pt, spacing: 6pt, justify: true, first-line-indent: (amount: 2em, all: true))
#show math.equation: set text(font: "TeX Gyre Pagella Math")

#set par(first-line-indent: 0pt)
#text(font: ("Source Han Sans CN", "TeX Gyre Pagella"), size: 13pt, weight: "bold")[4.2 凸集与支撑超平面 (Convex Sets)]
#v(6pt)
#set par(first-line-indent: (amount: 2em, all: true))

在现代机器学习与数值优化中，判断目标函数与可行域是否具备凸性，决定了局部最优解是否等价于全局最优解。下面给出欧氏空间 $RR^n$ 中凸集的标准定义。

#block(width: 100%, fill: luma(242), radius: 5pt, stroke: 0.6pt + luma(110), inset: (x: 10pt, y: 8pt))[
  #set par(first-line-indent: 0pt, leading: 5.5pt)
  #text(font: ("Source Han Sans CN", "TeX Gyre Pagella"), size: 10pt, weight: "bold")[定义 4.3（凸集 / Convex Set）]
  #v(3pt)
  设集合 $C subset.eq RR^n$。如果对任意两点 $x, y in C$ 以及任意标量 $theta in [0, 1]$，均有
  $ theta x + (1 - theta) y in C, $
  则称 $C$ 为 $RR^n$ 中的凸集。同理可在复空间 $CC^n$ 上定义仿射包与凸包。
]

几何上，上述条件意味着连接集合内任意两点的闭线段完全落在集合内部。例如，所有满足线性不等式组 $A x <= b$ 的多面体均构成凸集。

#block(width: 100%, fill: luma(247), stroke: (left: 3pt + black, rest: none), inset: (left: 10pt, right: 8pt, y: 7pt))[
  #set par(first-line-indent: 0pt, leading: 5.5pt)
  #set text(font: ("LXGW WenKai", "TeX Gyre Pagella"), size: 9.5pt)
  #text(font: "Source Han Sans CN", weight: "bold")[【要点提示】] 检验一个集合是否为凸集，最常用的技巧是利用“保凸运算”：任意多个凸集的交集仍为凸集，但两个凸集的并集一般不再是凸集！
]

进一步地，对于定义在凸集 $C$ 上的可微函数 $f: RR^n -> RR$，其一阶凸性充要条件可写为：
$ f(y) >= f(x) + nabla f(x)^top (y - x), quad forall x, y in C. $

该不等式说明凸函数的一阶泰勒展开始终构成原函数的全局下界估计。在实际工程计算中，这一性质直接保证了梯度下降法在合适步长下的全局收敛性。
''',
        },
        {
            "book_id": "arch_c_fangsong_monograph",
            "title": "经典仿宋评注人文专著（方正仿宋正文+方正楷体评注+短线页眉+方括号页码）",
            "body_cjk_family": "FZFangSong-Z02",
            "heading_cjk_family": "FZHei-B01",
            "secondary_cjk_family": "FZKai-Z03",
            "latin_family": "TeX Gyre Termes",
            "math_family": "TeX Gyre Termes Math",
            "math_bold_vector_style": "bold_upright",
            "folio_location": "bottom_center",
            "header_rule_style": "flanking_short",
            "key_layout_features": ["Fangsong body typeface", "boxed chapter epigraph", "indented Kaiti commentary", "flanking short header rules", "bracketed `[ 12 ]` bottom-center folio"],
            "typst_src": r'''
#set page(
  width: 420pt, height: 600pt,
  margin: (left: 48pt, right: 48pt, top: 56pt, bottom: 52pt),
  header-ascent: 14pt, footer-descent: 14pt,
  header: align(center)[
    #set text(font: "FZFangSong-Z02", size: 8.5pt)
    #box(baseline: -2.5pt, line(length: 26pt, stroke: 0.45pt)) #h(6pt) 江南书院与明清刻书考略 #h(6pt) #box(baseline: -2.5pt, line(length: 26pt, stroke: 0.45pt))
  ],
  footer: align(center)[#text(font: "TeX Gyre Termes", size: 9pt)[\[ 12 \]]],
)
#set text(font: ("FZFangSong-Z02", "TeX Gyre Termes"), size: 10.5pt, lang: "zh", region: "cn")
#set par(leading: 6.8pt, spacing: 6.5pt, justify: true, first-line-indent: (amount: 2em, all: true))

#block(width: 100%, stroke: (top: 0.8pt + black, bottom: 0.8pt + black), inset: (x: 10pt, y: 7pt))[
  #set par(first-line-indent: 0pt, leading: 5.8pt)
  #align(center)[#text(font: "FZHei-B01", size: 11.5pt)[题 记]]
  #v(3pt)
  #text(font: "FZKai-Z03", size: 9.5pt)[“凡刻书者，首重校勘，次重版式，行格疏密得宜，字画清朗不滞，乃可流传百世。”——清·叶德辉《书林清话》]
]
#v(6pt)

明代中叶以后，江南地区雕版印刷业日趋兴盛，书坊刻工在字体风格与版面疏密之间逐步形成了极为稳定的工艺规范。与宋元时期偏重颜柳欧楷的写刻风貌不同，嘉靖、万历间盛行的匠体字（即后世所谓宋体与仿宋体之源流）横细竖粗、结构端庄，既便于大批刻工协同操作，又大幅提升了长篇阅读的清晰度。

#block(inset: (left: 2em, right: 1em), above: 7pt, below: 7pt)[
  #set text(font: ("FZKai-Z03", "TeX Gyre Termes"), size: 9.8pt)
  #set par(leading: 6pt, first-line-indent: (amount: 2em, all: true))
  【按语】此段论述与《天工开物·杀青》所记“凡刻书以梨木、枣木为上，刀法宜利而矩度必齐”相互印证。近代铅活字传入后，铅铸仿宋体仍刻意保留了手写笔意与细劲折笔，故民国时期学术专著多以仿宋排印正文。
]

在版心布局方面，旧刻本多以黑口、白口与鱼尾标示折页位置，并借此安置书名与卷次；而现代铅排及照排学术专著则将这一传统转化为对称页眉与页底居中页码。无论载体如何更替，版心比例、行距留白与评注层次的秩序感始终是汉语书籍装帧的核心美学。

考察晚清至民国初期商务印书馆与中华书局的排印样本，可以清晰地观察到同一页内仿宋正文、楷体按语与黑体小标题的配合关系：正文保持从容舒展的行距，按语则微缩半号并整体右移两字，使读者不待细看便能一目了然地分辨原典与校注。
''',
        },
        {
            "book_id": "arch_d_sans_handbook",
            "title": "现代无衬线工程物理速查手册（思源黑体正文+Heros+Fira Math+双栏分隔公式卡）",
            "body_cjk_family": "Source Han Sans CN",
            "heading_cjk_family": "Source Han Sans CN",
            "secondary_cjk_family": "Source Han Sans CN",
            "latin_family": "TeX Gyre Heros",
            "math_family": "Fira Math",
            "math_bold_vector_style": "bold_upright",
            "folio_location": "bottom_outer",
            "header_rule_style": "double_below",
            "key_layout_features": ["sans-serif Chinese body font", "double-rule top header", "bordered 2-column split formula reference card with vertical divider", "compact engineering table", "bottom-outer plain folio"],
            "typst_src": r'''
#set page(
  width: 440pt, height: 620pt,
  margin: (left: 42pt, right: 42pt, top: 54pt, bottom: 48pt),
  header-ascent: 14pt, footer-descent: 14pt,
  header: [
    #set text(font: ("Source Han Sans CN", "TeX Gyre Heros"), size: 8.5pt, weight: "medium")
    #grid(columns: (1fr, auto), [第 7 章 电磁场与波动光学速查], [ENGINEERING HANDBOOK])
    #v(-4pt)
    #stack(spacing: 1.5pt, line(length: 100%, stroke: 1.0pt), line(length: 100%, stroke: 0.4pt))
  ],
  footer: align(right)[#text(font: "TeX Gyre Heros", size: 9pt, weight: "bold")[214]],
)
#set text(font: ("Source Han Sans CN", "TeX Gyre Heros"), size: 9.5pt, lang: "zh", region: "cn")
#set par(leading: 5.8pt, spacing: 6pt, justify: true, first-line-indent: (amount: 0em, all: false))
#show math.equation: set text(font: "Fira Math")

#text(size: 13pt, weight: "bold")[7.1 麦克斯韦方程组与真空波速]
#v(4pt)

在无源自由空间及线性各向同性介质中，电场强度 $bold(upright(E))$ 与磁感应强度 $bold(upright(B))$ 满足如下微分形式与积分形式核心关系（卡片 7-1）。

#block(width: 100%, stroke: 0.8pt + black, inset: 8pt)[
  #text(size: 9pt, weight: "bold")[速查卡 7-1 · 麦克斯韦核心公式]
  #v(3pt)
  #line(length: 100%, stroke: 0.4pt)
  #v(4pt)
  #grid(
    columns: (1fr, 1pt, 1fr),
    column-gutter: 8pt,
    [
      *微分形式* \
      $nabla dot.c bold(upright(E)) = frac(rho, epsilon_0)$ \
      $nabla dot.c bold(upright(B)) = 0$ \
      $nabla times bold(upright(E)) = -frac(partial bold(upright(B)), partial t)$
    ],
    line(start: (0pt, 0pt), end: (0pt, 78pt), stroke: 0.45pt + luma(120)),
    [
      *波速与折射率* \
      $c = frac(1, sqrt(epsilon_0 mu_0))$ \
      $n = sqrt(epsilon_r mu_r)$ \
      $v = frac(c, n)$
    ],
  )
]

#v(5pt)
#text(size: 11pt, weight: "bold")[7.2 常用物理常数参考表]
#v(3pt)

工程估算中常采用国际单位制（SI）2019 修订精确值，如表 7-2 所示：

#table(
  columns: (1.6fr, 0.7fr, 1.5fr),
  stroke: 0.45pt + black,
  inset: 4.5pt,
  fill: (_, y) => if y == 0 { luma(236) } else { none },
  [*物理量*], [*符号*], [*标准数值 (SI)*],
  [真空光速], [$c$], [2.9979 × 10#super[8] m/s],
  [真空介电常数], [$epsilon_0$], [8.8542 × 10#super[-12] F/m],
  [真空磁导率], [$mu_0$], [1.2566 × 10#super[-6] N/A#super[2]],
  [普朗克常数], [$h$], [6.6261 × 10#super[-34] J·s],
)

#v(4pt)
*使用注意*：
- 高频微波波段（$f > 10$ GHz）必须计入介质复介电常数的虚部损耗项。
- 在各向异性晶体中，介电常数退化为二阶对称张量，群速度与相速度方向不再重合。
''',
        },
        {
            "book_id": "arch_e_illustrated_monograph",
            "title": "图文混排科学专著（彩色实测图+无边框灰度3D球+半色调版画+纯矢量几何图）",
            "body_cjk_family": "Source Han Serif CN",
            "heading_cjk_family": "Source Han Sans CN",
            "secondary_cjk_family": "LXGW WenKai",
            "latin_family": "TeX Gyre Termes",
            "math_family": "STIX Two Math",
            "math_bold_vector_style": "bold_upright",
            "folio_location": "bottom_center",
            "header_rule_style": "full_below",
            "is_color_scan": True,
            "key_layout_features": [
                "framed RGB color heatmap",
                "borderless 3D shaded grayscale cutout",
                "halftone screened print",
                "pure vector line-art diagram",
                "mixed captions & prose",
            ],
            "typst_src": r'''
#set page(
  width: 460pt, height: 660pt,
  margin: (left: 44pt, right: 44pt, top: 50pt, bottom: 48pt),
  header-ascent: 14pt, footer-descent: 14pt,
  header: [
    #set text(font: ("Source Han Sans CN", "TeX Gyre Termes"), size: 8.5pt)
    #grid(columns: (1fr, auto), [第五章 光学成像与历史文献图版], [ILLUSTRATED MONOGRAPH])
    #v(-4pt)
    #line(length: 100%, stroke: 0.5pt)
  ],
  footer: align(center)[#text(font: "TeX Gyre Termes", size: 9pt)[— 108 —]],
)
#set text(font: ("Source Han Serif CN", "TeX Gyre Termes"), size: 9.8pt, lang: "zh", region: "cn")
#set par(leading: 5.5pt, spacing: 6pt, justify: true, first-line-indent: (amount: 2em, all: true))
#show math.equation: set text(font: "STIX Two Math")

#set par(first-line-indent: 0pt)
#text(font: "Source Han Sans CN", size: 12.5pt, weight: "bold")[5.1 无法矢量化的标量图与纯矢量线图混合排版]
#v(4pt)
#set par(first-line-indent: (amount: 2em, all: true))

在实际出版物中，彩色热力图、连续色调立体渲染图与半色调网点历史版画无法直接进行黑白轮廓矢量化，必须按出版分辨率与去底规范嵌入；而几何示意图则应保持纯矢量重建。

#v(4pt)
#grid(
  columns: (1fr, 1fr),
  gutter: 16pt,
  align(center)[
    #box(stroke: 0.6pt + black, inset: 0pt)[#image("fig_color_heatmap.png", width: 165pt)]
    #v(3pt)
    #text(font: "Source Han Sans CN", size: 8.2pt)[图 5-1 光学干涉彩色实测图]
  ],
  align(center)[
    #image("fig_shaded_sphere.png", width: 112pt)
    #v(3pt)
    #text(font: "Source Han Sans CN", size: 8.2pt)[图 5-2 无边框灰度光照球体]
  ],
)

#v(6pt)
如图 5-1 所示，双源相干波在焦平面处形成连续色彩分布；图 5-2 为无外框的柔和阴影球体，要求版面背景平滑漂白至纯白以消除矩形灰底贴片。

#v(4pt)
#grid(
  columns: (1fr, 1fr),
  gutter: 16pt,
  align(center)[
    #box(stroke: 0.5pt + black, inset: 0pt)[#image("fig_halftone_print.png", width: 165pt)]
    #v(3pt)
    #text(font: "Source Han Sans CN", size: 8.2pt)[图 5-3 半色调网点历史版画]
  ],
  align(center)[
    #box(width: 155pt, height: 108pt)[
      #place(top + left, dx: 15pt, dy: 90pt, line(length: 128pt, stroke: 0.8pt + black))
      #place(top + left, dx: 25pt, dy: 12pt, line(start: (0pt, 0pt), end: (0pt, 86pt), stroke: 0.8pt + black))
      #place(top + left, dx: 25pt, dy: 90pt, line(start: (0pt, 0pt), end: (92pt, -66pt), stroke: 1.0pt + black))
      #place(top + left, dx: 117pt, dy: 24pt, line(start: (0pt, 0pt), end: (0pt, 66pt), stroke: (paint: black, thickness: 0.7pt, dash: "dashed")))
      #place(top + left, dx: 122pt, dy: 14pt)[#text(size: 8.5pt)[$P(x, y)$]]
      #place(top + left, dx: 132pt, dy: 92pt)[#text(size: 8.5pt)[$x$]]
      #place(top + left, dx: 13pt, dy: 8pt)[#text(size: 8.5pt)[$y$]]
      #place(top + left, dx: 15pt, dy: 92pt)[#text(size: 8.5pt)[$O$]]
    ]
    #v(3pt)
    #text(font: "Source Han Sans CN", size: 8.2pt)[图 5-4 纯矢量几何关系示意]
  ],
)

#v(6pt)
综上所述，基于物理色度、连续色调与网点复杂度的门控机制可在同一页内自动分流标量图与纯矢量图，同时保持精确纵横比与 300 DPI 以上印刷规格。
''',
        },
    ]


def build_unseen_layout_benchmark(output_dir: str | Path, dpi: int = 200) -> list[UnseenBookGroundTruth]:
    """Compile all 5 unseen book archetypes into realistic degraded scanned PDFs + ground truth JSON."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    catalog = discover_multiscript_catalog()
    gts: list[UnseenBookGroundTruth] = []

    for idx, spec in enumerate(_archetype_specs()):
        bid = str(spec["book_id"])
        bdir = out / bid
        bdir.mkdir(parents=True, exist_ok=True)
        clean_dir = bdir / "clean"
        if spec.get("is_color_scan"):
            _synthesize_scalar_figure_assets(clean_dir)
        # Resolve catalog family names into exact Typst 0.15 family strings so Source Han Serif/Sans & LXGW WenKai truly embed!
        typ_src = str(spec["typst_src"])
        for orig_fam in ("Source Han Serif CN", "Source Han Sans CN", "LXGW WenKai", "FandolFang"):
            typ_src = typ_src.replace(f'"{orig_fam}"', f'"{catalog.typst_name(orig_fam)}"')
        pal = BookTypstPalette(
            songti_family=catalog.typst_name(str(spec["body_cjk_family"])),
            heiti_family=catalog.typst_name(str(spec["heading_cjk_family"])),
            kaiti_family=catalog.typst_name(str(spec["secondary_cjk_family"])),
            latin_family=str(spec["latin_family"]),
            math_family=str(spec["math_family"]),
            font_dirs=catalog.font_dirs,
        )
        comp = compile_book_typst(typ_src, pal, clean_dir, ppi=float(dpi))
        scan_pages: list[np.ndarray] = []
        is_color = bool(spec.get("is_color_scan"))
        for p_i, img_path in enumerate(comp.page_images):
            if is_color:
                bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                deg = _degrade_rgb_to_realistic_scan(
                    rgb,
                    seed=2026 + idx * 100 + p_i,
                    skew_deg=0.16 if p_i % 2 == 0 else -0.14,
                    blur_sigma=0.50,
                    noise_std=2.8,
                )
                scan_pages.append(deg)
                cv2.imwrite(str(bdir / f"scan-p{p_i + 1:04d}.png"), cv2.cvtColor(deg, cv2.COLOR_RGB2BGR))
            else:
                g = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if g is None:
                    continue
                deg_g = _degrade_to_realistic_scan(
                    g,
                    seed=2026 + idx * 100 + p_i,
                    skew_deg=0.18 if p_i % 2 == 0 else -0.15,
                    blur_sigma=0.60,
                    noise_std=3.2,
                )
                scan_pages.append(deg_g)
                cv2.imwrite(str(bdir / f"scan-p{p_i + 1:04d}.png"), deg_g)

        scan_pdf = _images_to_raster_pdf(scan_pages, bdir / f"{bid}_scanned.pdf", dpi=dpi)
        gt = UnseenBookGroundTruth(
            book_id=bid,
            title=str(spec["title"]),
            scanned_pdf_path=str(scan_pdf),
            clean_pdf_path=comp.pdf_path,
            pages=len(scan_pages),
            body_cjk_family=str(spec["body_cjk_family"]),
            heading_cjk_family=str(spec["heading_cjk_family"]),
            secondary_cjk_family=str(spec["secondary_cjk_family"]),
            latin_family=str(spec["latin_family"]),
            math_family=str(spec["math_family"]),
            math_bold_vector_style=str(spec["math_bold_vector_style"]),
            folio_location=str(spec["folio_location"]),
            header_rule_style=str(spec["header_rule_style"]),
            key_layout_features=list(spec["key_layout_features"]),
        )
        (bdir / "ground_truth.json").write_text(gt.model_dump_json(indent=2), encoding="utf-8")
        gts.append(gt)

    (out / "benchmark_manifest.json").write_text(
        json.dumps([g.model_dump() for g in gts], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return gts
