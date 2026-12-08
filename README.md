# BookRecon

基于多模态视觉反馈的扫描书籍版式反演与保真重建系统（**v5 帧锚定 Typst 精密排版 + 单块视觉手术闭环版**）：从原始扫描 PDF 反演全书统一出版规格、44 款书刊字体与逐行/行内字族物理（书宋/黑体/楷体/仿宋），自动重建文字、数学公式、精确行列宽比例表与图文分离纯矢量插图，默认通过 **Typst 0.15 帧锚定精密引擎（~120ms/页，支持可选 `--engine tex` 导出 XeLaTeX）+ 单块级 Render-and-Compare 视觉手术闭环** 输出零栅格、可搜索、1:1 高保真版式还原的 `book.typ` / `book.pdf`。

## 文档入口

| 文档 | 内容 |
| :--- | :--- |
| **[技术架构与交接迭代文档](docs/ARCHITECTURE_AND_HANDOFF.md)** | **主入口**：v5 帧锚定富视觉样式 IR + Typst 精密引擎 + 单块视觉手术架构、模块地图、44 字库检索、v5 vs v4 实书评测表与迭代路线 |
| [专利/核心方法说明 (v2)](docs/PATENT_DISCLOSURE_V2.md) | S2–S9 亚像素测绘、离散出版规格与退化域字形反演方法 |
| [合成基准与消融报告 (v2)](docs/V2_BENCHMARK_AND_ABLATION.md) | BRB-v0 第三方真值合成基准与 A1–A6 消融实验 |

## 快速开始

需要 Python 3.12（`.venv`，已内置 `typst==0.15.2`）、本地 `models/PaddleOCR-VL-1.6/` 权重；如需 `--engine tex` 或跑 BRB 基准则需 TeX Live 2026（`xelatex` / `pdftoppm`）。

```bash
# 1. 环境、Typst 版本与本地字库/模型体检
.venv/bin/bookrecon doctor

# 2. 纯本地离线重建指定书页（默认 Typst v5 引擎，输出 book.typ / book.pdf / compare-p*.png）
.venv/bin/bookrecon v2-run "data/books/当兵_华北根据地农民如何走向战场.pdf" \
  --output results/runs/demo-social \
  --pages 155,188,310

# 3. 接入外部 MLLM API（单块级视觉手术闭环，原子验收）
export BOOKRECON_VLM_API_KEY="<your-key>"
.venv/bin/bookrecon v2-run "data/books/高等数学·上册 第七版 (同济大学数学系).pdf" \
  --config configs/vision-probe.yaml \
  --output results/runs/demo-math \
  --pages 41,145,172,198,224

# 4. 如需同时导出可编辑 XeLaTeX 源码，加 --also-tex 或 --engine tex
.venv/bin/bookrecon v2-run "data/books/当兵_华北根据地农民如何走向战场.pdf" \
  --engine tex --output results/runs/demo-tex --pages 155

# 5. 代码检查与单元测试
.venv/bin/ruff check src/ tests/
.venv/bin/pytest tests/ -q
```

## 核心目录

- `src/bookrecon/`：主代码库（`typst_engine/`、`v2_pipeline.py`、`measure/`、`spec/`、`glyphs/`、`content/`、`nontext/`、`tex/`、`forward/`、`loop/`、`typeset/`、`bench/`）
- `fonts/`：项目扩展书刊字库目录（优先扫描，放入 `.ttf/.otf/.ttc` 自动生效）
- `configs/`：运行与外接 MLLM 配置（[vision-probe.yaml](configs/vision-probe.yaml)）
- `tests/`：14 个全量自动化测试套件（含 `test_typst_engine.py`）
- `results/runs/`：实书与未见盲抽页重建对比结果（`v5-typst/`、`v4-holdout/`、`v3-closedloop/` 等）
