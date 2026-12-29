# 循墨成章——基于分析-合成范式与多模态视觉反馈的扫描件版式反演与保真重建

BookRecon 从扫描书页反推整本书的版式，生成可编辑的 Typst 源码和 PDF。唯一生产路径 `hierarchy` 使用真实多模态模型理解页面结构，使用 Typst 0.15 排版。当前主要面向横排简体中文书籍，复杂版面仍处于实验阶段。

## 交付条件

运行前用 `.venv/bin/bookrecon auth --show` 检查配置，用 `.venv/bin/bookrecon vision-check` 核实图像输入。每次重建还会自动进行图片验证。请为每次实验指定新目录。模型不可用、无有效计划、合订失败或质量未达标时，命令返回非零。仅当 `quality.json` 的 `accepted` 为真时，顶层才有 `book.pdf` 与 `book.typ`。有合订稿时，`hierarchy_typst/` 保留逐页诊断，含全部溢出页。参见[运行指南](docs/USAGE.md)。

## 重建流程

1. **测量全书与目标页**。全书抽样估计奇偶页版心、页眉页脚和标题层级。OCR、版面检测和字体识别提供文字、图表和几何证据。
2. **建立书级主题**。VLM 结合代表页、局部图和测量结果生成 `BookHierarchySpec`，程序将共享样式编译到 `book_theme.typ`。同一输入和模型范围内可以用 `--spec-cache` 复用主题。
3. **组织内容并排版**。VLM 通过 `PagePlan` 描述语义分块、阅读顺序和图文关系。程序绑定资产与区域，转换成 `PageIR`，用 Typst 实际试排。求解器比较内容保留、分页、碰撞与位置偏差。
4. **复核成品**。模型检查扫描与渲染对照图及续页。程序在合订 PDF 中按原页对应的输出范围复核文字与图形。先看 `quality.json` 和 `verification.json`，再看逐页图像。严格矢量模式下保留的位图会阻止验收。

详见[多模态重建与验收](docs/SEMANTIC_RECONSTRUCTION.md)、[历史引擎与维护风险](docs/LEGACY_AUDIT.md)。[纯 Typst 绕排示例](examples/typst-layout/demo.typ)与生产引擎共用[文字分配函数](src/bookrecon/typst_engine/flow.typ)。在仓库根目录执行 `typst compile --root . --font-path fonts examples/typst-layout/demo.typ` 可查看合成示例。

### 局部图文布局

在 `hierarchy` 路径中，模型用 `side-left` 或 `side-right` 把独立图文组织为顶端对齐的区域。单段中文纯文本可以通过 `wrap-left` 或 `wrap-right` 引用一幅图，Typst 根据实际排版高度分配正文，图下余文恢复通栏。带透明通道的 PNG 可提供分带轮廓，其他图形使用矩形边界。带图注、富文本或多段的绕排请求退回并排布局。该能力不会将位图自动转换成矢量。

同一侧栏里有多段说明和一张图时，模型可以给出主栏、侧栏及图在侧栏中的顺序。编译器把它们组织成嵌套网格。系统保留 OCR 合行前的文字框，以便模型核对侧栏、标题和图注。内容检查覆盖同一原页对应的全部续页。

在 `columns` 中，模型可在栏内独占一行写 `{{figure F<id>}}`，显式指定插图在可编辑段落中的先后位置。对于 `columns`，优先使用与各栏唯一匹配且几何并列的文字区域。如果 OCR 把多栏合成一行，程序还会检查多行中反复出现的空隙。只有各段文字能唯一对应到模型选定的栏，且存在共同的栏间空白时，才用这些行估计比例。证据不足时保留等宽分栏。可对照最终 `page_ir/` 的 `track_weights`、`evidence_refs` 和 `plan-p*.json` 的 `compiled_body` 核实实际渲染路径。

候选选择保护已找回的图和文字。补齐内容后若仍有溢出，保留续页并标为诊断稿。检查 `hierarchy_typst/trace.jsonl` 的 `selection_reason` 和 `verification.json`，并按 `output_page_start` 和 `page_count` 查看所有输出页。

## 当前开发集复测

[真实视觉推理、合订审计和失败记录](docs/GENERALIZATION_REVIEW.md#真实视觉复测)包含基线、修订版和未合订任务。当前页边区使用独立实测窄列，可保留可编辑的直立中文和横排数字。模型选择、几何净空与出版效果需分别验证。

## 历史真实模型回归

使用 `deepseek-flash`、144 DPI、两轮重建和 `strict-vector`。三本书首轮各测三页。随后复测生物和唐诗，最后的引用类型与嵌套网格修改只复测了生物。表中列出每组最后一次运行，页码均为 PDF 物理页码。

| 测试集 | 物理页 | 输出页数 | 全项通过 | 主要观察 |
| --- | --- | ---: | ---: | --- |
| 高中生物 | 35、70、105 | 4 | 0/3 | 6 个已检测 PNG 均保留。第 70 页使用异宽网格并保持单页，第 35 页图文错位并溢出，第 105 页缺少侧栏和图注。 |
| 唐诗辞典 | 133、266、399 | 3 | 0/3 | 第 266 页重读后仍仅生成首段，OCR 文字召回约 15%。竖排边栏恢复不完整。 |
| 英文线性代数 | 205、411、617 | 3 | 0/3 | 英文 OCR 连写影响单词召回，另有公式语法泄漏和字距偏差。 |

生物三页相较改动前，已检测图片保留数从 4 增至 6，平均 OCR 文字召回从 97.31% 降至 93.71%。第 105 页同时入选书级代表页。这些是已知页面回归结果，不能据此推断盲测表现。每轮独立生成，差异可能来自模型输出和代码变化。书籍、模型权重与生成产物留在本地。

本轮修改的[跨书诊断与离线回放](docs/GENERALIZATION_REVIEW.md#2026-12-28-跨书诊断与离线回放)单列 OCR、排版与模型重试的证据，保留上表的真实模型结果。

### 留出页复测

运行 `.venv/bin/bookrecon heldout --help` 查看用法。指定互不重叠的校准页和目标页，程序会验证图片输入、隔离采样、冻结主题，再调用模型重建目标页。该命令会产生模型费用。详见[校准与留出页复测](docs/SEMANTIC_RECONSTRUCTION.md#自动留出页复测)。完成复测、通过质量验收和证明跨书泛化需要分别判断。

## 本地可视化工作台

在项目根目录运行 `.venv/bin/bookrecon studio`，然后打开 [BookRecon 工作台](http://127.0.0.1:8765/)。端口被占用时可加 `--port 8766` 并使用对应地址。服务仅监听本机，按 Ctrl+C 关闭服务会停止正在运行的任务。

从 `data/books/` 选择书籍，或导入不超过 1 GB 的 PDF 到该目录。左右方向键翻页，点击「使用当前页」同步起止页码，页码从 PDF 第 1 页开始。工作台只提供多模态重建和版式普查。重建需要 VLM，版式普查可在本地抽样分析全书。在「模型设置」中可查看原 DeepSeek 地址和模型。工作台会优先沿用启动环境中的 `BOOKRECON_VLM_API_KEY`，其次自动加载项目根目录 `.env` 中保存的配置；在界面中填写密钥并应用时，默认长期保存到本地 `.env`（已被 Git 忽略，权限 `600`），也可取消勾选仅在本次会话生效。「测试连接」只请求模型列表。运行多模态重建时，书页图像和文字会发送到所选服务。

工作台默认从第一页预览。重建时自动复用同一来源、同一模型和相同 MiTeX 模式的书级主题。工作台一次运行一个任务。关闭浏览器不会中断任务。在「运行记录」中查看结果，文件保存在 `results/runs/studio/<任务编号>/`。

## 快速开始

需要 Python 3.12 项目环境和 Typst。正式重建还需要配置支持图像输入的 VLM。本地视觉和 ONNX 权重按需启用。

```bash
# 1. 本地工具链与字库/VLM 体检
.venv/bin/bookrecon doctor

# 2. 全书版式普查（输出全书共识 JSON + 三联视觉展板）
.venv/bin/bookrecon census "data/books/高等数学·上册 第七版 (同济大学数学系).pdf" \
  --output results/runs/census-math

# 3. 全书层级约束 VLM 重建（支持 --spec-cache 跨章锁定主题复用）
# 一次性长期保存 API 配置到本地 .env（已忽略 Git，权限 600）；也可临时 export BOOKRECON_VLM_API_KEY
.venv/bin/bookrecon auth
.venv/bin/bookrecon run "data/books/高等数学·上册 第七版 (同济大学数学系).pdf" \
  --config configs/vision-probe.yaml \
  --spec-cache results/runs/cache-math \
  --output results/runs/demo-math-ch6 \
  --pages 298-302

# 4. 300-DPI 零膨胀严格评测
.venv/bin/bookrecon eval \
  "data/books/高等数学·上册 第七版 (同济大学数学系).pdf" \
  results/runs/demo-math-ch6/book.pdf \
  --pages 298-302

# 5. 离线核验合订 PDF 的区域偏差与中文断行，无需 VLM
.venv/bin/bookrecon layout-audit "data/books/高等数学·上册 第七版 (同济大学数学系).pdf" \
  results/runs/demo-math-ch6/book.pdf \
  --program results/runs/demo-math-ch6/book.program.json \
  --output results/runs/demo-math-ch6/layout-audit.json

# 6. 代码规范与单元测试
.venv/bin/ruff check src/ tests/
.venv/bin/pytest tests/ -q
```

## 核心模块

```text
src/bookrecon/
├── cli.py                 # CLI: doctor / census / measure / spec / fonts / decode / run / eval
├── v2_pipeline.py         # 真实 VLM、Typst 合订与交付验收
├── vlm_client.py          # OpenAI 兼容多模态 VLM 统一客户端
├── measure/               # S2 亚像素字距/行距/奇偶页版心测绘
├── spec/                  # S3 离散出版规格、全书版式普查 (book_census) 与全书模板
├── glyphs/                # S4 4x 超分字形图谱、字体检索与多脚本字体目录
├── forward/               # S8 扫描光学/墨迹退化估计
├── nontext/               # 版面区域检测、边界保护与图注剥离纯矢量图表重建
├── content/               # S5 OCR/VL 解码、像素级下划线与 CLReq 标点规范
├── ir/                    # PagePlan 转换、空间证据、PageIR 节点
├── typst_engine/          # PageIR 编译、Typst 运行时与 flow.typ
├── solver/                # 真实试排、内容保护、分页与几何约束
├── verification/          # 反馈修复与分项验收
├── harness/               # [主引擎] page_metrology + table_builder + hierarchical_vlm
├── bench/                 # strict_eval (300-DPI 零膨胀评测) + visual_metrics
└── native_pdf.py / native_text.py  # 插图矢量绘制与文字标签
```

## 版式复核

每次 `hierarchy` 重建后，先看 `hierarchy_typst/hierarchy_report.json` 的 `layout_review_pages` 和 `overflow_pages`，再按原 PDF 物理页号核对 `compare-p*.png`。离线命令 `layout-audit` 适用于源页与输出页一一对应的结果。指标定义、试排保护和已知局限见 [版式复核说明](./docs/LAYOUT_AUDIT.md)。

## 文档与配置

- [docs/ARCHITECTURE_AND_HANDOFF.md](docs/ARCHITECTURE_AND_HANDOFF.md)：历史演进与架构交接记录
- [configs/vision-probe.yaml](configs/vision-probe.yaml)：外接多模态 VLM 端点配置
- [configs/sample-splits.json](configs/sample-splits.json)：冻结评测页划分
- `results/runs/`：本地运行目录，生成结果不随仓库分发
