# 固定物理行的扫描书页版式反演

扫描书页中的文字位置、印刷字体、扫描模糊和 OCR 错误会共同改变墨迹轮廓。只拟合行宽时，同一个端点可以由偏小字号加大字距、偏大字号减小字距等多组参数产生。社科第 12 页的五条脚注和正文在 OCR 行框高度上大幅重叠，实际试排所需字位宽度却相差约 2.5 pt。数学第 20 页另有从 `=0` 开始的残缺候选行。它的长度不足来自识别内容，放宽排版参数会掩盖这一问题。

## 可检验的论文贡献

在固定校正图、原书分页、物理行和识别文字的条件下，研究如何从单行源墨迹恢复字号、字距及基线，以及何时需要暂缓采用反演结果。跨度给出总体约束，跨行的样式证据限制参数变化，行内墨迹区分具有相近尺寸的候选。以实际 PDF 为测量对象，同时保存每条候选的几何约束、复核结果和文字提取状态。

生成模型解码、扫描字体恢复和从栅格图优化字体参数均已有先例。本项目将可检验的差异落在固定物理行的反演协议上，分开度量参数恢复、固定坐标视觉相似度、阅读顺序及保留源图的范围。当前实验只验证单行反演以及独立的残余墨迹裁剪。[Kopec 与 Chou 的文档图像解码](https://doi.org/10.1109/34.295905) · [Cutter 等的扫描字体重建](https://www.dfki.de/en/web/research/projects-and-publications/publication/4946) · [Differentiable Variable Fonts](https://arxiv.org/abs/2510.07638)

## 行内墨迹与实际 PDF

1. 从 OCR 行框内测量主墨迹包络。对固定文字和字体提出一组字号，用原生字形度量估计有界字距及光学起点、基线。候选字距修正限制在 ±0.08 em，起点和基线修正限制在 ±4 pt。使用原生 PDF 写入器和 Poppler 渲染到 216 dpi 的试排条带。
2. 把固定位置的单行区域等分成九个纵向小区，交错分配到选参、复核和最终测量，每组三区。跨度与高度仍来自整行。各小区独立计算双向、截断于 3 pt 的墨迹距离。源图到试排图与反向各占一半，显式惩罚漏墨与多墨。
3. 冻结文字和候选空间，生成四份 PDF。初排沿用输入参数。行端组以端点和墨迹高度残差选参。行内组选取选参区墨迹残差最低的候选。复核组另用复核区比较初排、行端与行内候选。复核区须至少改善 0.035 pt 且选参区不退化，两组残差均须低于 0.95 pt，才采用相应候选。
4. 实际整页 PDF 保存后重新读取。四组的实际 PDF 字符流及物理页顺序必须一致，再以同样的坐标测最终测量区，并单独报告 Poppler 的阅读顺序是否与初排一致。条带试排仅包含该行字形，因此裁剪背景不会影响选参。整页测量会包含区域中实际出现的邻行、公式或裁剪。

目前支持没有行宽锁定、显式行内间隔或局部样式的水平纯文字行。已有字体作为条件输入。公式、图形和不满足约束的行仍可在原页面上对照查看。各组三份改写后的场景保留原内容指纹和可继续使用的排版描述。

### 真实页结果

指标是实际 PDF 中最终测量区的平均双向墨迹距离，单位 pt，越小越好。固定各页已有识别内容、几何、字体及裁剪图。所有合格行都计入表中，复核后保留初排的行也计入平均值。

| 书页 | 参评行 | 初排 | 行端 | 行内 | 复核后 | 复核采用行 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 数学开发页 20 | 29 | 1.259 | 0.909 | 0.961 | 1.091 | 14 |
| 数学留出页 19、40、70 | 31 | 0.789 | 0.583 | 0.564 | 0.660 | 11 |
| 社科开发页 12 | 32 | 1.074 | 0.515 | 0.503 | 0.623 | 24 |
| 社科留出页 9、50、100 | 84 | 0.705 | 0.544 | 0.525 | 0.548 | 49 |

六个留出页各自的平均误差均有下降，单页降幅为 0.004 至 0.036 pt，115 条行合计平均改善约 0.019 pt。增益小，页面数也少。数学开发页在该指标上出现反向结果。严格复核后，更多行回到初排，四组真实页的均值都高于单用行端拟合。论文需在全体行上继续验证候选复核的覆盖率与错误风险。[数学留出逐行记录](../results/layout/ink-fit/math-heldout/comparison.json) · [社科留出逐行记录](../results/layout/ink-fit/social-heldout/comparison.json)

社科脚注示例中，原设 10 pt，行端组取 7.73 pt，行内组选 8.64 pt。这一行的完整区域墨迹距离从初排约 0.88 pt 降至行端约 0.61 pt、行内约 0.58 pt。新旧输出的 PDF 字符流一致。数学开发页和两组社科页在 Poppler 重建阅读顺序后出现与初排不同的提取结果。现有实验缺少这些行的人工顺序与文字金标准，对顺序优劣和 OCR 准确率暂不作定论。[脚注的实际 PDF](../results/layout/ink-fit/social-dev/fit/reconstructed.pdf)

![校正图、初排、行端拟合、行内拟合和复核结果，固定坐标裁剪](../results/layout/ink-fit/social-dev/footnote-comparison.png)

### 已知参数的受控实验

用原生排版器生成含标题、正文和脚注的真值 PDF，保留八条物理行的字号、字距和位置。沿用固定文字和字体，以有偏移的行框和排版初值重新试排。每条行分别经历清晰、轻度和强模糊三种图像条件，共 24 行。几何映射固定。

| 参数平均绝对误差 | 初排 | 行端 | 行内 | 复核后 |
| --- | ---: | ---: | ---: | ---: |
| 字号，pt | 1.088 | 0.405 | 0.297 | 0.298 |
| 中文字距，em | 0.0250 | 0.0352 | 0.0311 | 0.0252 |
| 横向起点，pt | 0.918 | 0.231 | 0.227 | 0.249 |
| 基线，pt | 0.594 | 0.510 | 0.428 | 0.434 |

在清晰和轻度条件下，复核后的字号误差相对行端组由 0.333 pt 降到 0.206 pt，字距误差由 0.033 em 降到 0.020 em。强模糊下有反例。真值为 10.6 pt、+0.045 em 的重复字行，被估计为 11.299 pt、−0.039 em。更接近的渲染观感不能保证分别恢复字距与字号。这正是需要多页重复字形和扫描模糊模型的原因。[参数恢复结果](../results/layout/ink-fit/synthetic/parameter-errors.json) · [真值 PDF](../results/layout/ink-fit/synthetic/truth/reconstructed.pdf)

## 残余墨迹的源图保留

冻结同一份识别描述和校正图，在扣除现有文字与图形占位后，以同一灰度阈值测量剩余墨迹。旧方法按水平条带取剩余像素的包络。新方法先用连通区域归并邻近笔画，再用实际墨迹确定紧包络，切分时避开已重建区域，并将裁剪轮廓映射回原始扫描。整个试验复用同一套排版器。

| 开发页 | 完整保留的未分配墨迹像素 | 保留区域面积，旧 → 新 | 裁剪对象数量，旧 → 新 |
| --- | ---: | ---: | ---: |
| 数学第 20 页 | 16,821 | 16,910.25 → 8,776.76 pt²，减少 48.1% | 62 → 89 |
| 社科第 12 页 | 1,660 | 1,039.21 → 98.49 pt²，减少 90.5% | 12 → 18 |

两页均无重复覆盖，也无裁剪覆盖已重建文字占位。实际 PDF 的 pypdf 与 Poppler 各自给出相同的新旧文字。裁剪对象数上升，社科 PDF 增加 201 字节。这组结果支持缩小保留面积，范围限于这两张开发页和指定灰度阈值下的未分配墨迹。[裁剪对照与提取检查](../results/ocr/residual-study/comparison.json) · [数学原页局部](../results/ocr/residual-study/math20-source-detail.png)

## 复现

在项目根目录运行。

```bash
uv run --locked bookrecon fit-lines results/ocr/paddle-local/math/recognized.book.json --output results/runs/math20-ink-fit
uv run --locked bookrecon fit-lines results/ocr/paddle-local/social/recognized.book.json --output results/runs/social12-ink-fit
uv run --locked bookrecon fit-lines results/layout/layout-study/math/heldout/input.book.json --output results/runs/math-ink-fit
uv run --locked bookrecon fit-lines results/layout/layout-study/social/heldout/input.book.json --output results/runs/social-ink-fit
uv run --locked python scripts/experiments/validate_ink_fit.py --output results/runs/synthetic-ink-fit
uv run --locked python scripts/experiments/validate_residual_crops.py --output results/runs/residual-crops
```

目前这些数据支持把字号和字距的可辨识性、几何和墨迹的不同测量结论，以及拒绝候选的成本写成明确的论文问题。下一组独立实验应在冻结协议后增加整书与新书样本，以扫描中可观测的线条或孤立笔画估计模糊强度，并以跨页共享的正文、脚注等样式限制单行解空间。人工标注的原书文字和阅读顺序，以及公式和多栏页的评价，仍是整书验收所需的证据。[UVDoc](https://igl.ethz.ch/projects/uvdoc/UVDoc-siggraphasia-2023-compressed-Verhoeven-et-al.pdf) · [OmniDocBench](https://openaccess.thecvf.com/content/CVPR2025/papers/Ouyang_OmniDocBench_Benchmarking_Diverse_PDF_Document_Parsing_with_Comprehensive_Annotations_CVPR_2025_paper.pdf) · [阅读顺序评价](https://www.primaresearch.org/publications/ICDAR2013_Clausner_ReadingOrder)
