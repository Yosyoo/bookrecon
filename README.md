# BookRecon

基于多模态视觉反馈的扫描书籍版式反演与保真重建系统（**v14 全局层级约束 VLM + Typst 0.15 纯矢量引擎**）。

核心分工原则：
1. **Stage 0（客观物理测绘 + 高召回内容提取）**：由确定性算法与本地 PaddleOCR / PaddleOCR-VL-1.6 完成裁切开本、奇偶页边距、亚像素字号/行距、多脚本字库候选、二维句号拓扑（`．` vs `。`）、非文本纯矢量 PDF 重建与文字/公式转录。
2. **Stage 1（跨页全书层级反演 → 锁定 `book_theme.typ`）**：VLM 跨多页统一识别全书出版样式层级（页眉奇偶镜像、页脚、标题、定理框、例题块、证明 QED、绕排侧栏、脚注等），确定性编译为全书锁定的 Typst 0.15 版式主题，并提供 1:1 图文混排原语（`#wrap-box` / `#side-figure` / `#two-col` / `#uwave` / `#fn`）。
3. **Stage 2–3（硬约束单页排版 + 零红蓝图空间关系质检）**：代码围栏禁止单页修改全局样式，VLM 专注字符落位、绕排折行点与插图相对位置；建后仅用干净 `[原扫描 | 当前渲染]` 双联图做关系质检（彻底废弃红蓝像素差异图），同时保留 `--engine facsimile`（v12 离线离散样式表描摹）作为离线基线，并以 300-DPI 零膨胀 `strict_eval` 统一评测。

## 快速开始

需要 Python 3.12（`.venv`，已内置 `typst==0.15.2`）、本地 `models/PaddleOCR-VL-1.6/` 权重。

```bash
# 1. 本地工具链与字库/VLM 体检
.venv/bin/bookrecon doctor

# 2. v14 全局层级约束 VLM 重建（默认 --engine hierarchy，零红蓝差异图）
export BOOKRECON_VLM_API_KEY="<your-key>"
.venv/bin/bookrecon run "data/books/线性代数应该这样学（第3版）.pdf" \
  --config configs/vision-probe.yaml \
  --output results/runs/demo-linalg \
  --pages 30,85,225

# 3. v12 纯离线基线重建（--engine facsimile）
.venv/bin/bookrecon run "data/books/当兵_华北根据地农民如何走向战场.pdf" \
  --engine facsimile \
  --output results/runs/demo-social-offline \
  --pages 50,450

# 4. 300-DPI 零膨胀严格评测
.venv/bin/bookrecon eval \
  "data/books/线性代数应该这样学（第3版）.pdf" \
  results/runs/demo-linalg/book.pdf \
  --pages 30,85,225

# 5. 代码规范与单元测试
.venv/bin/ruff check src/ tests/
.venv/bin/pytest tests/ -q
```

## 精简后的核心架构

```text
src/bookrecon/
├── cli.py                 # CLI: doctor / measure / spec / fonts / decode / run / eval
├── v2_pipeline.py         # 统一双引擎主流水线 (hierarchy 默认 / facsimile 离线基线)
├── vlm_client.py          # OpenAI 兼容多模态 VLM 统一客户端
├── measure/               # S2 亚像素字距/行距/奇偶页版心测绘
├── spec/                  # S3 离散出版规格、层级样条与全书模板 (invert / hierarchy / template)
├── glyphs/                # S4 4x 超分字形图谱、字体检索与多脚本字体目录
├── forward/               # S8 扫描光学/墨迹退化估计
├── nontext/               # 版面区域检测与纯矢量图表/表格重建
├── content/               # S5 OCR/VL 解码、像素级下划线与 CLReq 标点规范
├── typst_engine/          # Typst 0.15 运行时 (compiler / palette / math_conv)
├── harness/               # [主引擎 v14] page_metrology + hierarchical_vlm (全局层级约束)
├── facsimile/             # [离线基线 v12] 离散样式表 + 纯矢量 PDF 描摹
├── bench/                 # strict_eval (300-DPI 零膨胀评测) + visual_metrics
└── native_pdf.py / native_text.py  # 底层纯矢量 PDF 与 HarfBuzz 字形写入器
```

## 文档与配置

- [docs/ARCHITECTURE_AND_HANDOFF.md](docs/ARCHITECTURE_AND_HANDOFF.md)：历史演进与架构交接记录
- [configs/vision-probe.yaml](configs/vision-probe.yaml)：外接多模态 VLM 端点配置
- [configs/sample-splits.json](configs/sample-splits.json)：冻结评测页划分
- `results/runs/`：保留 `v12` / `v13` / `v14` 对比基线与 `vl-probe-cache`
