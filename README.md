# BookRecon

基于多模态视觉反馈的扫描书籍版式反演与保真重建系统（**v15 全书版式普查 + 全局层级约束 VLM + Typst 0.15 纯矢量引擎**）。

核心分工原则：
1. **Stage 0（全书版式普查 + 客观物理测绘 + 高召回内容提取）**：
   - `spec/book_census.py` 在 2–4 秒内跨整本 450 页扫描书做纯 CV 奇偶页对开抽样，提取全书共识（真实扉页偏移后的奇偶页眉/页脚镜像、页眉线型、页码装饰符、脚注圆圈标号、2D 句号拓扑 `．`/`。` 与全书结构原型分布），自动精选 6 张跨原型代表页并生成三联视觉展板（全书原型总览、奇偶页眉页脚放大图、表格/脚注/引文/定理原生细部图）。
   - 配合确定性 S2–S5 物理测绘与本地 PaddleOCR / PaddleOCR-VL-1.6 完成裁切开本、奇偶页边距、亚像素字号/行距、多脚本字库检索与带边界保护/图注剥离的纯矢量图重建。
2. **Stage 1（全书级层级反演 → 锁定 `book_theme.typ` 与跨章缓存 `--spec-cache`）**：VLM 基于整本书三联视觉展板与全书统计共识一次性反演并锁定 `BookHierarchySpec`（支持通过 `--spec-cache` 在同一本书的不同章节间零漂移复用），确定性编译为全局锁定的 Typst 0.15 主题（含 `#wrap-box` / `#side-figure` / `#figure-row` / `#indent-quote` / `#table-block` / `#vcell` / `#eq-tag` / `#uwave` / `#fn`）。
3. **Stage 1.5–3（300-DPI 复杂表格子检查器 + 硬约束单页排版 + 零红蓝图空间关系质检）**：对复杂多列/多层合并/竖排表头表格自动裁剪 300-DPI 高清图并叠加纯 CV 网格标尺 + 确定性二维占位矩阵校验；代码围栏禁止单页修改全局样式并自动修复 Typst 数学紧邻变量语法；建后仅用干净 `[原扫描 | 当前渲染]` 双联图做关系质检（彻底废弃红蓝像素差异图），同时保留 `--engine facsimile`（v12 离线基线）与 300-DPI 零膨胀 `strict_eval`。

## 快速开始

需要 Python 3.12（`.venv`，已内置 `typst==0.15.2`）、本地 `models/PaddleOCR-VL-1.6/` 权重。

```bash
# 1. 本地工具链与字库/VLM 体检
.venv/bin/bookrecon doctor

# 2. v15 3秒全书版式普查（输出全书共识 JSON + 三联视觉展板）
.venv/bin/bookrecon census "data/books/高等数学·上册 第七版 (同济大学数学系).pdf" \
  --output results/runs/census-math

# 3. v15 全书层级约束 VLM 重建（默认 --engine hierarchy，支持 --spec-cache 跨章零漂移复用）
export BOOKRECON_VLM_API_KEY="<your-key>"
.venv/bin/bookrecon run "data/books/高等数学·上册 第七版 (同济大学数学系).pdf" \
  --config configs/vision-probe.yaml \
  --spec-cache results/runs/cache-math \
  --output results/runs/demo-math-ch6 \
  --pages 298-302

# 4. v12 纯离线基线重建（--engine facsimile）
.venv/bin/bookrecon run "data/books/当兵_华北根据地农民如何走向战场.pdf" \
  --engine facsimile \
  --output results/runs/demo-social-offline \
  --pages 50,450

# 5. 300-DPI 零膨胀严格评测
.venv/bin/bookrecon eval \
  "data/books/高等数学·上册 第七版 (同济大学数学系).pdf" \
  results/runs/demo-math-ch6/book.pdf \
  --pages 298-302

# 6. 代码规范与单元测试
.venv/bin/ruff check src/ tests/
.venv/bin/pytest tests/ -q
```

## 精简后的核心架构

```text
src/bookrecon/
├── cli.py                 # CLI: doctor / census / measure / spec / fonts / decode / run / eval
├── v2_pipeline.py         # 统一双引擎主流水线 (hierarchy v15 默认 / facsimile 离线基线)
├── vlm_client.py          # OpenAI 兼容多模态 VLM 统一客户端
├── measure/               # S2 亚像素字距/行距/奇偶页版心测绘
├── spec/                  # S3 离散出版规格、全书版式普查 (book_census) 与全书模板
├── glyphs/                # S4 4x 超分字形图谱、字体检索与多脚本字体目录
├── forward/               # S8 扫描光学/墨迹退化估计
├── nontext/               # 版面区域检测、边界保护与图注剥离纯矢量图表重建
├── content/               # S5 OCR/VL 解码、像素级下划线与 CLReq 标点规范
├── typst_engine/          # Typst 0.15 运行时 (compiler / palette / math_conv)
├── harness/               # [主引擎 v15] page_metrology + table_builder + hierarchical_vlm
├── facsimile/             # [离线基线 v12] 离散样式表 + 纯矢量 PDF 描摹
├── bench/                 # strict_eval (300-DPI 零膨胀评测) + visual_metrics
└── native_pdf.py / native_text.py  # 底层纯矢量 PDF 与 HarfBuzz 字形写入器
```

## 文档与配置

- [docs/ARCHITECTURE_AND_HANDOFF.md](docs/ARCHITECTURE_AND_HANDOFF.md)：历史演进与架构交接记录
- [configs/vision-probe.yaml](configs/vision-probe.yaml)：外接多模态 VLM 端点配置
- [configs/sample-splits.json](configs/sample-splits.json)：冻结评测页划分
- `results/runs/`：保留 `v12`–`v15` 对比基线、全书消融实验与连续章节评测结果
