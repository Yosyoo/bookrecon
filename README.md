# BookRecon

基于多模态视觉反馈的扫描书籍版式反演与保真重建系统（**全书版式普查 + 全局层级约束 VLM + Typst 0.15 纯矢量引擎**）。

核心分工原则：
1. **Stage 0（全书版式普查 + 客观物理测绘 + 高召回内容提取）**：
   - `spec/book_census.py` 在 2–4 秒内跨整本 450 页扫描书做纯 CV 奇偶页对开抽样，提取全书共识（真实扉页偏移后的奇偶页眉/页脚镜像、页眉线型、页码装饰符、脚注圆圈标号、2D 句号拓扑 `．`/`。` 与全书结构原型分布），自动精选 6 张跨原型代表页并生成三联视觉展板（全书原型总览、奇偶页眉页脚放大图、表格/脚注/引文/定理原生细部图）。
   - 配合确定性 S2–S5 物理测绘与本地 PaddleOCR / PaddleOCR-VL-1.6 完成裁切开本、奇偶页边距、亚像素字号/行距、多脚本字库检索与带边界保护/图注剥离的纯矢量图重建。
2. **Stage 1（全书级层级反演 → 锁定 `book_theme.typ` 与跨章缓存 `--spec-cache`）**：VLM 基于整本书三联视觉展板与全书统计共识一次性反演并锁定 `BookHierarchySpec`（支持通过 `--spec-cache` 在同一本书的不同章节间锁定主题复用），确定性编译为全局锁定的 Typst 0.15 主题（含 `#wrap-box` / `#side-figure` / `#figure-row` / `#indent-quote` / `#table-block` / `#vcell` / `#eq-tag` / `#uwave` / `#fn`）。
3. **Stage 1.5–3（300-DPI 复杂表格子检查器 + 硬约束单页排版 + 零红蓝图空间关系质检）**：对复杂多列/多层合并/竖排表头表格自动裁剪 300-DPI 高清图并叠加纯 CV 网格标尺 + 确定性二维占位矩阵校验；代码围栏禁止单页修改全局样式并自动修复 Typst 数学紧邻变量语法；建后仅用干净 `[原扫描 | 当前渲染]` 双联图做关系质检（彻底废弃红蓝像素差异图），同时保留 `--engine facsimile`（v12 离线基线）与 300-DPI 零膨胀 `strict_eval`。

VLM 负责阅读顺序、层级、习题分栏和图文关系。程序将页面计划中的资产编号绑定到实测图形，编译后把扫描与渲染交给模型复核，按块或单个公式修订。交付前先查看 `quality.json`。有兜底页、溢出或缺图的 PDF 仅用于诊断。流程、限制与冻结评测见 [多模态重建与验收](./docs/SEMANTIC_RECONSTRUCTION.md)。

生产路径通过 PageIR 和 Typst 求解器生成页面。历史对照入口及维护风险见[代码审查](docs/LEGACY_AUDIT.md)。[纯 Typst 绕排实验](examples/typst-layout/demo.typ)使用合成文本和已知轮廓，尚未接入扫描反演。

## 本地可视化工作台

在项目根目录运行 `.venv/bin/bookrecon studio`，然后打开 [BookRecon 工作台](http://127.0.0.1:8765/)。端口被占用时可加 `--port 8766` 并使用对应地址。服务仅监听本机，按 Ctrl+C 关闭服务会停止正在运行的任务。

从 `data/books/` 选择书籍，或导入不超过 1 GB 的 PDF 到该目录。左右方向键翻页，点击「使用当前页」同步起止页码，页码从 PDF 第 1 页开始。工作台只提供多模态重建和版式普查。重建需要 VLM，版式普查可在本地抽样分析全书。在「模型设置」中可查看原 DeepSeek 地址和模型。工作台会沿用启动环境中的 `BOOKRECON_VLM_API_KEY`，也可以在界面中填写密钥并应用，密钥只保留在本次工作台进程中。「测试连接」只请求模型列表。运行多模态重建时，书页图像和文字会发送到所选服务。

工作台默认从第一页预览。重建时自动复用同一来源、同一模型和相同 MiTeX 模式的书级主题。工作台一次运行一个任务。关闭浏览器不会中断任务。在「运行记录」中查看结果，文件保存在 `results/runs/studio/<任务编号>/`。

## 快速开始

需要 Python 3.12 项目环境和 Typst。正式重建还需要配置支持图像输入的 VLM。本地视觉和 ONNX 权重按需启用。

```bash
# 1. 本地工具链与字库/VLM 体检
.venv/bin/bookrecon doctor

# 2. 全书版式普查（输出全书共识 JSON + 三联视觉展板）
.venv/bin/bookrecon census "data/books/高等数学·上册 第七版 (同济大学数学系).pdf" \
  --output results/runs/census-math

# 3. 全书层级约束 VLM 重建（默认 --engine hierarchy，支持 --spec-cache 跨章锁定主题复用）
export BOOKRECON_VLM_API_KEY="<your-key>"
.venv/bin/bookrecon run "data/books/高等数学·上册 第七版 (同济大学数学系).pdf" \
  --config configs/vision-probe.yaml \
  --spec-cache results/runs/cache-math \
  --output results/runs/demo-math-ch6 \
  --pages 298-302

# 4. 仅供研究对照的 v12 离线基线（--engine facsimile）
.venv/bin/bookrecon run "data/books/当兵_华北根据地农民如何走向战场.pdf" \
  --engine facsimile \
  --output results/runs/demo-social-offline \
  --pages 50,450

# 5. 300-DPI 零膨胀严格评测
.venv/bin/bookrecon eval \
  "data/books/高等数学·上册 第七版 (同济大学数学系).pdf" \
  results/runs/demo-math-ch6/book.pdf \
  --pages 298-302

# 6. 离线核验合订 PDF 的区域偏差与中文断行，无需 VLM
.venv/bin/bookrecon layout-audit "data/books/高等数学·上册 第七版 (同济大学数学系).pdf" \
  results/runs/demo-math-ch6/book.pdf \
  --program results/runs/demo-math-ch6/book.program.json \
  --output results/runs/demo-math-ch6/layout-audit.json

# 7. 代码规范与单元测试
.venv/bin/ruff check src/ tests/
.venv/bin/pytest tests/ -q
```

## 精简后的核心架构

```text
src/bookrecon/
├── cli.py                 # CLI: doctor / census / measure / spec / fonts / decode / run / eval
├── v2_pipeline.py         # 主流水线 (hierarchy 默认 / hierarchy_v16 与 facsimile 对照)
├── vlm_client.py          # OpenAI 兼容多模态 VLM 统一客户端
├── measure/               # S2 亚像素字距/行距/奇偶页版心测绘
├── spec/                  # S3 离散出版规格、全书版式普查 (book_census) 与全书模板
├── glyphs/                # S4 4x 超分字形图谱、字体检索与多脚本字体目录
├── forward/               # S8 扫描光学/墨迹退化估计
├── nontext/               # 版面区域检测、边界保护与图注剥离纯矢量图表重建
├── content/               # S5 OCR/VL 解码、像素级下划线与 CLReq 标点规范
├── typst_engine/          # Typst 0.15 运行时 (compiler / palette / math_conv)
├── harness/               # [主引擎] page_metrology + table_builder + hierarchical_vlm
├── facsimile/             # [离线基线 v12] 离散样式表 + 纯矢量 PDF 描摹
├── bench/                 # strict_eval (300-DPI 零膨胀评测) + visual_metrics
└── native_pdf.py / native_text.py  # 底层纯矢量 PDF 与 HarfBuzz 字形写入器
```

## 版式复核

每次 `hierarchy` 重建后，先看 `hierarchy_typst/hierarchy_report.json` 的 `layout_review_pages` 和 `overflow_pages`，再按原 PDF 物理页号核对 `compare-p*.png`。离线命令 `layout-audit` 适用于源页与输出页一一对应的结果。指标定义、试排保护和已知局限见 [版式复核说明](./docs/LAYOUT_AUDIT.md)。

## 文档与配置

- [docs/ARCHITECTURE_AND_HANDOFF.md](docs/ARCHITECTURE_AND_HANDOFF.md)：历史演进与架构交接记录
- [configs/vision-probe.yaml](configs/vision-probe.yaml)：外接多模态 VLM 端点配置
- [configs/sample-splits.json](configs/sample-splits.json)：冻结评测页划分
- `results/runs/`：保留 `v12`–`v15` 对比基线、全书消融实验与连续章节评测结果
