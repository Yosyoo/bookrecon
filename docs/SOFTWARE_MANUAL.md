# BookRecon 软件技术说明书

> 历史版本记录。当前工作台、重建入口和评测分组见 [多模态重建与验收](./SEMANTIC_RECONSTRUCTION.md)。

扫描书籍版式反演与保真重建系统

| 文档属性 | 内容 |
| --- | --- |
| 文档编号 | BR-MAN-001 |
| 文档版本 | 1.1 |
| 对应软件版本 | BookRecon 0.1.0 |
| 对应数据契约 | BookSpec 1.0、Proposal 1.0、NativeDocument 2.0、FigureScene 0.1 |
| 编制日期 | 2026-11-17 |
| 修订日期 | 2026-11-18 |
| 软件阶段 | 研究原型 |
| 适用对象 | 系统开发、测试、维护及实验操作人员 |

本文说明当前程序的架构、数据契约、安装配置、操作方法、验证结果和已知限制。主页面排版已由项目自研内核负责，LaTeX作为局部复杂公式适配器保留。现有程序能够生成可见文字、矢量路径、图片和局部PDF资产组成的页面，但尚未完成原书内容、版式和整书视觉一致性的验收。

本文中的“已实现”表示对应代码及入口存在；“已验证”仅指明确列出的测试或实际实验范围。工程测试通过、PDF可提取文字、服务返回成功和原书保真验收是不同结论。

## 目录

1. [系统概述](#1-系统概述)
2. [当前能力与验证状态](#2-当前能力与验证状态)
3. [总体架构](#3-总体架构)
4. [运行环境与安装](#4-运行环境与安装)
5. [配置与凭据](#5-配置与凭据)
6. [命令行操作](#6-命令行操作)
7. [数据契约与坐标](#7-数据契约与坐标)
8. [自研排版器](#8-自研排版器)
9. [OCR与多模态AI流程](#9-ocr与多模态ai流程)
10. [几何校正与参数优化](#10-几何校正与参数优化)
11. [结果目录与复核](#11-结果目录与复核)
12. [测试与验收口径](#12-测试与验收口径)
13. [缓存恢复与费用控制](#13-缓存恢复与费用控制)
14. [异常处理](#14-异常处理)
15. [维护与后续工作](#15-维护与后续工作)
16. [参考文件与术语](#16-参考文件与术语)

## 1 系统概述

### 1.1 建设目标

BookRecon将扫描书页视为内容、样式、页面模板和局部布局共同生成的结果，通过OCR观测、程序测量、字体试排及多模态视觉比较，逐步建立可重建的页面描述。

目标输出在保留原书内容、分页、每行断点及图文关系的基础上，尽量接近出版社原生电子版的整体观感。正文使用可选择、复制和搜索的可见PDF文字对象；公式与适合重建的图形优先采用矢量表示；难以可靠还原的局部区域允许保留原图，并记录来源、范围和原因。

### 1.2 当前使用范围

当前版本适用于以下工作：

- 准备指定扫描页，保存原图、几何校正图及坐标映射。
- 获取OCR及多模态模型的真实观测，保存原始响应、缓存和费用记录。
- 在已有内容约束下试排字体、字号、间距、基线与图形位置。
- 使用自研内核组合文字、数学盒、路径、图片及局部PDF。
- 生成本地HTML对照报告，通过结构化文件提出或应用修订。
- 进行局部原型验证、已知参数控制实验和工程可靠性测试。

当前版本尚不适合作为已验收的全自动整书生产工具。识别结果进入重建描述时仍可能出现漏项、错误物理行归属、错误样式跨度和公式结构缺失，需要按原图核验。

### 1.3 基本约束

1. 扫描几何与排版几何分开处理，排版阶段不通过改变扫描映射补偿字体或布局错误。
2. 确认后的内容、分页、行成员和阅读顺序构成重建约束。
3. 内容修订与版式调整分别记录，内容修订需要原值和原图证据。
4. 同样式连续文字的语义切分不得自行改变字偶调整、连字和字距。
5. 默认保持自然字形比例，通过字体选择、字号、间距及局部位置拟合页面。
6. AI提案必须经过契约校验、实际试排与程序检查；停止迭代不等于质量验收通过。

这些约束中，程序能够检查当前描述中的引用、内容指纹和部分几何条件；它不能仅凭已有OCR描述确认“已经正确恢复原书物理行”。

## 2 当前能力与验证状态

| 能力 | 当前实现 | 已有验证与边界 |
| --- | --- | --- |
| PDF页面准备 | 指定物理页渲染、扫描页分类、映射保存 | 已在两本真实书籍样页及控制样本上使用 |
| 几何校正 | 倾斜、透视及有界水平族校正；UVDoc适配 | 已有局部和可控样本实验；严重弯曲恢复尚未全面验收 |
| 本地 Paddle OCR | PP-OCRv6 检测文字行，PaddleOCR-VL-1.6 复读局部 | 已执行真实接口探针；不能保证物理行与行内结构正确 |
| PaddleOCR接口 | 官方异步服务协议、响应解析、轮询与恢复 | 协议代码和回放测试存在；未完成真实线上调用验收 |
| 运行时多模态AI | `infer`、`rank`、`review`三类任务 | 已验证真实看图与部分反馈；未证明完整三阶段闭环带来质量提升 |
| 跨页样式与模板 | 共享样式、模板偏移、代表页选择、冻结机制 | 已有工程实现；跨页贡献和独立测试尚未完成 |
| 自研文字排版 | HarfBuzz塑形、固定行组合、可见PDF文字、字体嵌入与映射 | 已验证中文、Latin、圈码、连字及分段一致性等具体用例 |
| 原生公式树 | 分数、根号、上下标、方括号、横排与叶节点 | 直接v2场景可使用；旧OCR流程不会自动生成完整原生公式树 |
| 图形与图片 | 路径、受限SVG、多图片、变换、复合裁切、稳定绘制顺序 | 六图诊断页通过实际PDF检查；教材两幅图有矢量重绘候选 |
| 图形像素反演 | 已知结构的轴、线、箭头、开闭点与标签测量；黑白轮廓基线 | 两个开发区域已实际重建；拓扑、标签内容和搜索窗仍给定，不是自动语义识别 |
| HTML与修订 | 对照、缩放、覆盖范围、问题与修订文件 | v1流程已接通；v2场景可编辑，但没有同等完整的通用AI修订入口 |
| 批量与消融 | 请求预算、检查点、缓存、实验调度代码 | 36页、在线四组消融及两本整书均未验收 |

当前工程回归记录为250项测试通过，耗时40.75秒。该记录属于工程可靠性验证，不能替代扫描书保真验收。详细结果见第12章。

## 3 总体架构

### 3.1 两条输入路径

当前程序同时保留实验编排契约和原生页面场景契约。

```mermaid
flowchart TD
    A[扫描PDF] --> B[页面准备与几何校正]
    B --> C[OCR观测及多模态提案]
    C --> D[BookSpec 1.0]
    D --> E[内容与版式校验及候选试排]
    E --> F[native_adapter]
    F --> G[NativeDocument 2.0]
    H[直接编写或生成v2场景] --> G
    G --> I[自研文字塑形与固定行组合]
    I --> J[统一页面绘制列表]
    J --> K[PDF与Poppler渲染]
    K --> L[提取检查 几何测量 视觉比较]
    L --> E
    M[可选局部LaTeX公式框] --> J
```

**现有OCR／AI主流程仍操作`BookSpec 1.0`与`Proposal 1.0`。** 默认渲染时，迁移适配器将其转换为`NativeDocument 2.0`，随后使用自研页面内核。

直接调用`native-render`或Python原生接口时，可以提交v2场景，使用原生公式AST及更直接的页面组合能力。两条路径的场景表达和评估入口尚未完全统一。

### 3.2 模块职责

| 模块 | 职责 |
| --- | --- |
| `cli.py`、`config.py` | 命令行、配置载入和环境变量解析 |
| `geometry.py`、`rules.py`、`upright.py` | 页面映射、校正、水平规则和已有观测重投影 |
| `providers.py`、`paddle_lines.py` | 远端服务、本地OCR、原始响应、缓存和运行账本 |
| `models.py`、`proposals.py` | v1内容描述、提案协议、修订权限和事务校验 |
| `pipeline.py`、`optimize.py`、`experiments.py` | 处理编排、候选优化、反馈接受与实验调度 |
| `render_backend.py` | 渲染后端分发，默认选择`native` |
| `native_adapter.py` | v1到v2迁移、原图裁剪资产生成和旧输出接口兼容 |
| `native_models.py` | v2页面、样式、行、原子、数学树和图元契约 |
| `native_text.py` | 指定物理字体的OpenType塑形及字形度量 |
| `native_layout.py`、`native_math.py` | 固定行组合、有界间距求解和原生数学盒 |
| `native_graphics.py` | 受限SVG解析及教材图形候选 |
| `native_engine.py`、`native_pdf.py` | 场景编译、绘制列表、PDF文字／图形／资产输出 |
| `native_formula_adapter.py` | 受限LaTeX表达式生成局部、实测的矢量PDF框 |
| `evaluate.py`、`report.py` | v1流程的实际PDF检查与HTML报告 |
| `native_demo.py`、`native_fixtures.py`、`native_verify.py` | 原生内核示例、六图压力页及独立PDF检查 |
| `figure_*.py` | 已知结构图形的源像素拟合、标签测量、轮廓矢量化、编译及独立检查 |
| `renderer.py`、`synthetic.py` | 历史整页XeLaTeX后端及既有控制实验 |

### 3.3 LaTeX的边界

默认页面后端为`renderer_backend: native`。页面位置、正文、图形、图片、裁切及绘制顺序由项目内核控制。局部公式适配器只返回指定公式的PDF及宽、高、深度，不决定段落、分页或图片布局。

迁移v1描述时，旧`RunSpec.kind=math`会转换为`MathNode.kind=latex`。因此，**既有书页即使使用原生页面后端，其中的旧数学run仍可能逐个调用局部LaTeX适配器**。原生分数和根号AST的直接使用，需要v2场景明确表达这些结构。

`legacy-xelatex`保留作旧结果比较。`synthetic`仍使用历史后端生成既有控制样本，其结果应与`native-demo`的自研内核验证分开解读。

## 4 运行环境与安装

### 4.1 依赖要求

| 类别 | 要求 |
| --- | --- |
| Python | 3.12或以上；当前验证环境使用3.12 |
| 依赖管理 | `uv`，依赖解析锁定于`uv.lock` |
| 页面渲染与提取 | Poppler工具，包括`pdftoppm`、`pdftotext`、`pdffonts` |
| 字体 | 可读取、允许嵌入并覆盖所需字符的本地字体文件 |
| 局部公式与历史后端 | 使用这些功能时安装XeLaTeX／TeX Live |
| 本地 OCR | 依赖`rapidocr==3.10.0`、`onnxruntime==1.32.0`，以及实际本地模型 |
| UVDoc | 可选PyTorch、UVDoc代码与检查点路径 |

Python主依赖包括Pydantic、NumPy、Pillow、OpenCV、SciPy、pypdf、pdfplumber、fontTools、HTTPX、Typer、PyYAML和uharfbuzz。

字体默认发现优先使用本机思源系列，另查找Fandol、TeX Gyre等字体。字体可用性受本机安装影响。场景记录字体文件、face index及SHA-256，不应只根据字体家族名复现结果。

当前主要实测环境为Apple Silicon／macOS。其他系统需自行提供相应工具、字体和模型，不保证默认字体发现路径直接适用。

### 4.2 安装与检查

在项目根目录执行：

```bash
uv sync --locked --extra dev
uv run bookrecon doctor
uv run pytest -q
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv lock --check
```

启用本地 VL 时：

```bash
uv sync --locked --extra dev --extra local-vl
```

使用UVDoc适配时，增加`--extra dewarp`，并配置仓库及检查点路径。安装PyTorch并不等同于已准备好UVDoc模型。

`doctor`读取本地工具、字体和配置状态，不进行收费推理。它显示某个工具缺失时，应结合实际使用路径判断：不使用局部LaTeX公式或历史后端的原生页面组合，不需要XeLaTeX排版。

### 4.3 路径与环境

原生命令通过`util.executable()`查找PATH及已知本机工具路径。历史`renderer.py`另支持`BOOKRECON_XELATEX`等覆盖变量；不要假定这些覆盖变量对所有原生工具调用都生效。跨机器运行时，应优先设置正确的PATH并执行本地检查。

若`uv`缓存目录不可写，可将`UV_CACHE_DIR`设为允许写入的目录。此设置只影响依赖缓存，不改变程序的书籍数据目录。

## 5 配置与凭据

### 5.1 配置载入

多数实验命令通过各自的`--config`或`-c`选项载入YAML。`--config`不是CLI全局选项；`native-render`和`native-demo`没有该选项。

服务凭据从环境变量读取，程序不自动加载`.env`。本说明书和示例不包含真实凭据。

| 项目 | 配置或环境变量 | 说明 |
| --- | --- | --- |
| 多模态地址 | `vlm.base_url`、`BOOKRECON_VLM_BASE_URL` | 环境变量优先；也兼容`OPENAI_BASE_URL` |
| 多模态模型 | `vlm.model`、`BOOKRECON_VLM_MODEL` | 环境变量优先；也兼容`OPENAI_MODEL` |
| 多模态凭据 | `vlm.api_key_env` | 默认读取`BOOKRECON_VLM_API_KEY`；VLM可回退到`OPENAI_API_KEY` |
| PaddleOCR凭据 | `ocr.token_env` | 默认读取`PADDLEOCR_ACCESS_TOKEN` |

`scripts/private_runtime.py`是现有DeepSeek实验辅助脚本，包含该服务的默认地址和模型处理逻辑，不是任意OpenAI兼容服务的通用配置工具。

### 5.2 主要默认参数

以下为`config.py`默认值，具体YAML可以覆盖。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `dpi` | 300 | 扫描页准备分辨率，范围100至600 |
| `render_dpi` | 150 | v1编排路径的渲染分辨率，范围72至600 |
| `renderer_backend` | `native` | 页面后端；另可选`legacy-xelatex` |
| `max_rounds` | 3 | 反馈轮数上限 |
| `no_improvement_limit` | 2 | 无改善停止参数 |
| `candidate_limit` | 4 | 初始候选数量参数，不是完整反馈过程的试排总额 |
| `max_render_calls` | 16 | 每次`run_book`的试排上限；两书探针分别计算 |
| `geometry_tolerance_bp` | 1 | v1评估几何容差 |
| `minimum_text_fraction` | 0.95 | 当前内容约束的文字对象覆盖阈值 |
| `shared_styles` | `true` | 是否使用跨页共享样式 |
| `visual_feedback` | `true` | 是否执行视觉反馈；关闭它不等于关闭初始AI推断 |
| `vlm.timeout` | 180秒 | 多模态请求超时 |
| `vlm.max_tokens` | 8192 | 输出token上限 |
| `vlm.structured_output` | `false` | `true`使用`json_schema`，`false`默认使用`json_object` |
| `vlm.contract_attempts` | 2 | 契约尝试次数，允许1或2 |
| `vlm.max_image_edge` | 1600 | 模型输入图像长边限制 |
| `ocr.provider` | `paddle_local` | 本地识别，或显式选择托管服务 `paddle` |
| `ocr.timeout` | 180秒 | Paddle 托管服务超时 |
| `ocr.poll_interval` | 2秒 | 异步OCR轮询间隔 |
| `ocr.max_poll_seconds` | 600秒 | 异步作业最长轮询时间 |
| `ocr.rapidocr_threads` | 2 | 本地RapidOCR线程数 |
| `ocr.upright_scan_refinement` | `true` | 本地识别中的受限几何细化 |
| `budget.amount` | `null` | 未设置批量金额预算；`run`要求明确填写 |
| `budget.currency` | `CNY` | 费用币种 |
| `budget.max_vlm_calls` | 6 | 远端多模态调用上限 |
| `budget.max_ocr_calls` | 4 | 远端OCR调用上限 |
| `budget.allow_unknown_cost` | `false` | 金额预算下是否容许未知费用 |

`native-render --dpi`独立默认值为144，不读取`render_dpi`。该命令的分辨率支持36至600。

`work_dir`与`output_dir`虽在配置模型中存在，当前CLI实际输出位置主要由各命令的`--output`及其默认值决定，修改这两个YAML字段不能统一重定向所有命令输出。

### 5.3 配置示例

以下配置用于说明字段，服务地址、模型和报价必须按实际账户填写。保持`budget.amount: null`时不能启动`run`批量命令。

```yaml
renderer_backend: native
dpi: 300
render_dpi: 150
max_rounds: 3
max_render_calls: 16
candidate_limit: 4
shared_styles: true
visual_feedback: true

vlm:
  base_url: ""
  model: ""
  api_key_env: BOOKRECON_VLM_API_KEY
  structured_output: false
  max_tokens: 8192
  contract_attempts: 1
  input_price_per_million: null
  output_price_per_million: null

ocr:
  provider: paddle_local
  local_vl_model: models/PaddleOCR-VL-1.6
  rapidocr_threads: 2
  upright_scan_refinement: true

budget:
  amount: null
  currency: CNY
  max_vlm_calls: 6
  max_ocr_calls: 4
  allow_unknown_cost: false
```

仓库中的`configs/vision-probe.yaml`保存既有探针参数，报价对应历史核验日期，不应作为当前供应商报价或未来稳定单页成本。PaddleOCR 托管服务端点见`config.py`，实际可用性需要运行时探测。

## 6 命令行操作

### 6.1 命令总览

| 命令 | 输入与用途 | 远端调用 |
| --- | --- | --- |
| `doctor` | 检查本地工具、字体、服务配置是否齐备 | 无收费推理 |
| `prepare INPUT_PDF` | 准备指定物理页及几何资产 | 无 |
| `probe` | 两本既定开发样页的受限真实接口探针 | 执行模式可能有；`--check`不推理 |
| `vision-check SPEC...` | 验证真实图像输入与Proposal返回 | 有VLM；不运行OCR |
| `run [INPUT_PDF]` | 预算内运行识别、推断、试排、反馈及报告 | 视配置、输入及缓存而定 |
| `render SPEC` | 从v1描述本地排版并生成评估和报告 | 无 |
| `book-layout SPEC --output DIR` | 从输入全书估计正文规则，在给定页面试排和选择 PDF | 本地 |
| `phrase-fit SPEC --output DIR` | 从校正图自动识别词组与波浪线并复测 PDF。可加 `--vl-model 目录` 核验行内公式 | 本地 OCR |
| `upright SPEC` | 重投影、水平族与版心修正、本地重建 | 无远端请求；可能运行本地OCR |
| `evaluate SPEC ARTIFACT` | 重新读取PDF，检查v1内容及布局 | 无 |
| `report SPEC ARTIFACT EVALUATION` | 从已有结果生成HTML | 无 |
| `apply-corrections SPEC CORRECTIONS` | 应用v1人工提案并生成新描述 | 无；不自动重新排版 |
| `synthetic` | 生成历史6页控制样本及24个退化样本 | 无；使用历史排版后端 |
| `ablate SPEC` | 运行共享规则与视觉反馈的四组实验 | 可能有；需检查实验配置与预算 |
| `native-render SPEC` | 直接渲染v2场景 | 无OCR／VLM；局部公式可能调用本地LaTeX |
| `native-demo` | 运行原生内核局部与六图诊断 | 无远端；默认不调用LaTeX排版 |
| `figure-demo` | 数学20页两图的已知结构拟合、轮廓、故障注入及整页候选 | 无远端；独立图形不用LaTeX，整页原有公式可用局部LaTeX |
| `figure-trace IMAGE` | 一般黑白图像的多边形轮廓矢量基线 | 无OCR／VLM；源图文字会变为不可搜索轮廓 |

### 6.2 页号规则

- `prepare --pages`和`run --pages`使用从1开始的PDF物理页号，支持`20`、`16-20,30`和`all`。
- 印刷页码单独记录，不能代替物理页号。
- `native-render --pages`使用逗号分隔的页面稳定ID，如`p1,p2`，不解析物理页范围；省略时输出全部场景页。
- v2选择页后仍按文档原有页面顺序输出，不根据参数书写顺序重排。

### 6.3 完全本地的最小运行

```bash
uv run bookrecon native-demo --output results/runs/native-check
```

在当前实验工作区，该命令生成8页：中文与英文分段一致性页面、真实教材公式局部、两幅教材图候选及六图组合诊断页。缺少`results/audits/route-audit/canonical-anchors.json`时，教材局部页会被省略；锚点文件存在而对应原图缺失时，仍生成局部候选，但跳过原图对照。干净源码环境不能假定始终得到相同页数及对照资产。

显式增加局部LaTeX适配器验证：

```bash
uv run bookrecon native-demo --output results/runs/native-check-latex --include-latex
```

直接重渲染或导出某一页：

```bash
uv run bookrecon native-render results/runs/native-check/document.json \
  --output results/runs/native-rerender --dpi 144

uv run bookrecon native-render results/runs/native-check/document.json \
  --pages native-composition-pressure-diagnostic \
  --output results/runs/native-pressure-only
```

### 6.4 准备书页

```bash
uv run bookrecon prepare \
  'data/books/高等数学·上册 第七版 (同济大学数学系).pdf' \
  --pages 20 --output results/geometry/prepared/math --resume
```

`prepare`生成页面图、校正和映射以及`prepared.book.json`，不产生虚构OCR行。只有准备描述时，尚不能据此得到内容重建质量结论。

### 6.5 运行服务探针

先检查配置：

```bash
uv run bookrecon probe --check --config configs/vision-probe.yaml
```

凭据和配置齐备、调用额度允许时，才执行真实探针：

```bash
uv run bookrecon probe \
  --config configs/vision-probe.yaml \
  --output results/runs/probe-new --resume
```

探针固定使用数学第20页与社科第12页，默认配置限制全局最多6次VLM及4次远端OCR尝试。重试及兼容回退也占额度，不能保证每页三个AI阶段都成功。探针最多执行一轮`review`，不能根据一般配置的`max_rounds: 3`推断会执行三轮。

`--feedback-only`跳过初始推断与候选排序，但不会自动关闭OCR。`--resume`不保证零新请求或零费用。复用既有实验目录会继续读取该目录的账本，不能通过重启重置已使用额度。

### 6.6 本地重建与检查已有描述

```bash
uv run bookrecon render results/geometry/upright-rebuild/math/book.json \
  --config configs/vision-probe.yaml \
  --output results/runs/manual-render

uv run bookrecon evaluate results/geometry/upright-rebuild/math/book.json \
  results/runs/manual-render/artifact.json \
  --output results/runs/manual-render/recheck.json
```

以上样例依赖当前实验工作区已有文件。`render`和`evaluate`接收v1描述；不要向它们传入v2的`document.json`。v2使用`native-render`，目前没有同等通用的一键`evaluate`命令。

### 6.7 批量与独立测试

`run`要求`budget.amount`为正数，配置应另行明确价格、请求和渲染上限。以下为操作格式，并不表示已有批量预算或验收结果：

```bash
uv run bookrecon run input.pdf --pages 1-10 \
  --config configs/batch.local.yaml --output results/runs/book-run --resume
```

使用已有观测、冻结共享规则运行测试集合：

```bash
uv run bookrecon run --spec calibrated.book.json --pages 11,19,40 \
  --freeze-shared --config configs/batch.local.yaml \
  --output results/runs/test-run
```

`configs/batch.local.yaml`是用户按实际服务及预算创建的配置文件，不是仓库预置文件。`--spec`复用已有行观测和种子参数，不强制所有行已经人工确认。独立测试前仍需检查内容状态及共享样式校准来源。

### 6.8 图形重建实验

图形实验的独立运行方法如下；它不要求远端凭据或新增依赖：

```bash
uv run bookrecon figure-demo --output results/graphics/figure-reconstruction
uv run bookrecon figure-demo --no-include-book --no-faults \
  --output results/runs/figure-local-only
uv run bookrecon figure-trace path/to/line-art.png \
  --dpi 300 --minimum-area-px 0 --simplify-px 0.35 \
  --output results/runs/figure-trace
```

`figure-demo --spec`默认读取`results/geometry/upright-rebuild/math/book.json`，限定现有数学20页冻结源图。它给定结构、文字及宽松搜索窗，程序测量几何，不自动发现任意书籍中的图形；当前也拒绝稠密坐标映射。默认生成两幅拟合图、两幅轮廓基线、四个错误候选和放回原页的候选。`--no-include-book`与`--no-faults`可分别关闭后两项。

`figure-trace`不需要既有场景或字体，默认按300 dpi解释输入物理尺寸。它将黑白前景追踪为实际矢量路径，默认保留小组件，简化容差单位为输入像素。该入口不做文字识别、颜色恢复、平滑Bézier推断或语义拓扑重建，不可将其文字轮廓计为可搜索文字。

两个入口在开始时覆盖写入未完成摘要，避免失败后沿用旧的通过状态。图形实验及方法边界详见[图形重建验证记录](FIGURE_RECONSTRUCTION_VALIDATION.md)。

## 7 数据契约与坐标

### 7.1 契约分工

| 契约 | 主要用途 | 关键内容 |
| --- | --- | --- |
| `BookSpec 1.0` | OCR、AI、内容状态、候选与实验编排 | 输入散列、物理页、几何、字体、样式、模板、行、元素、问题及待核验内容 |
| `Proposal 1.0` | AI及人工结构化修改 | 基础revision、任务类型、问题、有限操作及证据 |
| `RenderArtifact` | v1流程的渲染结果接口 | PDF、页面图、逐行度量、后端、场景及绘制列表路径、告警与约束标志 |
| `NativeDocument 2.0` | 自研排版器输入 | 字体、共享样式、固定页面及其文字／行／路径／图片／PDF／公式元素 |
| `FigureScene 0.1` | 独立图形实验子文档 | 对象、关系、来源、搜索窗、测得参数、字体、样式及诊断；尚未接入通用AI提案 |
| `display-list.json` | 实际页面绘制描述 | 字形ID及位置、路径命令、图像或局部PDF、变换、裁切及绘制顺序 |

主要Pydantic模型拒绝未知字段、非有限数值和错误引用。稳定ID用于把观测、提案、页面元素和结果关联起来。

### 7.2 坐标规范

- 页面布局统一采用左上角原点，x向右、y向下，单位为PDF point，即bp；72 bp等于1英寸。
- 页面源证据通常保留原图像素多边形，不能与校正后的bp坐标混用。
- 几何层保存源像素到校正像素的矩阵及逆矩阵；必要时保存稠密采样网格、有效域和诊断。
- `native_text`内部使用HarfBuzz基线相对的y向上坐标，布局层转换为页面y向下坐标。
- 仿射矩阵为`[a,b,c,d,e,f]`，满足`x'=a*x+c*y+e`、`y'=b*x+d*y+f`。
- 复合裁切保存页面坐标变换，PDF输出先应用页面裁切，再应用绘制对象的变换，避免重复移动。

### 7.3 v1内容状态

行状态包括`candidate`、`review`和`confirmed`。OCR结果最初是候选，确认需明确来源和证据。`BookSpec.content_fingerprint()`约束页ID、行ID、run类型及文字和阅读顺序。

内容指纹保持只表示当前描述的内容没有改变，不能证明描述已经覆盖原书全部文字，也不能证明检测片段正确对应原书物理行。

### 7.4 v2页面元素

| 模型 | 用途 |
| --- | --- |
| `NativeLineSpec` | 固定原书行、基线、语义原子、显式间距、内部锚点和宽度目标 |
| `TextAtom`、`MathAtom` | 行内文字与数学结构；可指定局部样式和抬高量 |
| `AbsoluteTextSpec` | 图形标注、独立标题等绝对位置文字 |
| `PathSpec`、`PathCommand` | 矢量路径、填充、描边、变换和裁切 |
| `ImageSpec` | 位图及原图保留区域，含放置框、适配方式、来源与替代记录 |
| `LocalPDFSpec` | 原生源页或已有局部矢量PDF资产 |
| `LocalFormulaSpec` | 显式局部LaTeX公式框及采用原因 |
| `ClipSpec` | 页面坐标中的非零或奇偶填充裁切路径 |

v2页面、元素及行内原子的ID必须唯一，样式与字体引用必须存在。图形的`layer`表示稳定绘制顺序，不是阅读器可切换的PDF可选内容组。

### 7.5 最小v2示例

以下Python示例可在已安装依赖和默认字体的环境中生成一个独立的v2描述，无需OCR或远端服务：

```python
from bookrecon.fonts import discover_fonts
from bookrecon.native_models import (
    NativeDocument, NativePage, NativeLineSpec,
    NativeTextStyle, TextAtom,
)

fonts = discover_fonts()
style = NativeTextStyle(
    id="body",
    font_id="cjk-serif",
    latin_font_id="latin-serif",
    size_bp=12,
)
line = NativeLineSpec(
    id="p1:l1",
    origin=(56, 80),
    style_id="body",
    atoms=[TextAtom(id="p1:l1:a1", text="扫描书籍版式重建示例")],
)
document = NativeDocument(
    id="example",
    fonts=fonts,
    styles={"body": style},
    pages=[NativePage(id="p1", width=595.276, height=841.89, items=[line])],
)
document.save("example.native.json")
```

随后执行：

```bash
uv run bookrecon native-render example.native.json --output results/runs/example
```

示例中的`cjk-serif`和`latin-serif`是字体发现器生成的注册ID。若本机没有对应字体，应提供实际可用字体并更新注册，不能直接替换成未经记录的系统字体名。

## 8 自研排版器

### 8.1 主接口

```python
def render_native(
    document, output, page_ids=None, *, dpi=144,
    pdf_name="reconstruction.pdf",
) -> dict:
    ...
```

接口读取确定的v2场景，生成PDF、页面PNG、`document.json`、`display-list.json`和`render.json`。`compose_document()`可生成绘制列表与度量，`emit_native_pdf()`负责最终PDF序列化。

v1兼容入口`render_legacy_book()`仍使用原生内核，名称中的`legacy`表示其接收旧契约。该入口保持`reconstructed.pdf`文件名和`RenderArtifact`接口，并将`tex_path`设为空字符串。

### 8.2 文字塑形与行组合

同字体、同有效样式、同抬高量的相邻文字原子合并塑形。仅改变样式ID但不改变有效样式，不应损失kerning。显式间距、真实样式差异等形成排版边界。

程序保留字形ID、Unicode cluster、advance、offset和墨迹边界。cluster按Python Unicode码点索引记录。连字内部不能随意放置独立字符锚点；无法可靠定位时明确拒绝该约束。

当前v2样式固定为从左到右，尚未提供通用竖排或双向段落排版。一个cluster对应多个输出字形、且无法可靠建立文字映射时，PDF写入器会拒绝，不能据此宣称任意复杂文字系统均受支持。

### 8.3 约束求解与度量

排版器不自动重排段落或改变行成员。可求解参数主要是显式声明的有界间距。行宽和内部锚点参与约束，字形横纵比例默认保持为1。

| 度量 | 含义 |
| --- | --- |
| `width` | 文字及盒的排版advance宽度 |
| `ink_bounds`、`ink_width` | 字形使用字体轮廓边界，路径使用控制点与笔画的保守包络，不是统一的像素实测值 |
| `origin` | 行的实际起点与基线 |
| `top`、`bottom` | 组合盒占位的上下界 |
| `atoms` | 语义原子的advance起止和基线，含共享cluster诊断，不是每字符的墨迹边缘 |
| `gaps_bp` | 实际采用的间距 |
| `constraints` | 声明约束的误差、容差与满足状态 |

`target_width_kind`区分`advance`与`ink`。OCR墨迹框不能直接当作advance目标。局部LaTeX资产当前只提供实测盒边界，不提供独立的原生墨迹边界，因此含此类资产的行会拒绝`ink`宽度约束。

`layout_constraints_satisfied`只汇总已声明的行宽和锚点约束。没有声明约束时，它也可能为`true`，不代表内容正确、全部对象未越界或视觉质量达标。

### 8.4 数学表示

原生数学节点支持：

| 节点 | 行为 |
| --- | --- |
| `text` | 按字面内容绘制，不猜测数学语法 |
| `identifier` | 变量叶节点，默认选择支持的数学斜体Latin字形 |
| `operator` | 运算符或正体内容叶节点 |
| `row` | 子盒横向组合 |
| `fraction` | 分子、分母与矢量分数线 |
| `sqrt` | 根号路径、上横线与被开方内容 |
| `scripts` | 主体、上标及可选下标 |
| `delimited` | 当前原生实现为方括号 |
| `latex` | 受限表达式转局部LaTeX PDF框 |

光学参数与语义结构分开，分数可以在行内位置使用接近正文大小的数字。字体、数学轴、分子／分母间距、括号范围和线宽分别设置。

当前数学树是范围有限的结构排版器，不是完整数学语言解析器。局部LaTeX适配器执行语法限制、编译返回码与盒尺寸检查；它尚没有与历史后端完全相同的缺字日志检查，因此不能宣称所有TeX缺字均已被强制拦截。二维公式的符号、结构和语义复制需要单独核验。

原生数学采用首版几何组合规则，尚不是完整OpenType MATH排版器；数学轴、脚本比例和根号形状等由可调规则确定。`identifier`当前的数学斜体映射主要限于Latin A至Z及a至z，不应外推为全部数学文字系统的自动字形选择。

### 8.5 路径图片与局部PDF

路径命令支持`M`、`L`、`C`、`Q`和`Z`，其中二次曲线`Q`精确转换为三次曲线。描边使用完整变换矩阵，保留非均匀变换对笔画的影响。

图片支持：

- `contain`：保持比例完整放入目标框，允许留白。
- `cover`：保持比例覆盖目标框，并裁掉溢出部分。
- `stretch`：显式按目标框拉伸；不应作为默认字形或图片拟合手段。

局部PDF以Form XObject嵌入，保留绘制内容、矢量与字体资源，不承诺保留源PDF的批注、链接、书签、签名或标签结构。原图保留区域需保留采用原因、来源与替代关系；v1迁移器处理替代闭包，避免旧文字和裁剪重复绘制。

当前行内原子仅有文字和数学，原图裁剪尚不是可参加行内求解的独立原子。因此，既有识别流程遇到困难公式时仍可能保留整行或段落原图。公开PathSpec和SVG接口当前只承诺默认butt端点及miter连接，v1带虚线的primitive迁移会被拒绝。

受限SVG支持基本形状、已支持的路径、仿射变换及部分本地clipPath。脚本、DTD、实体、外部资源、CSS资源等被拒绝。`use`、SVG文字、滤镜、任意CSS、`objectBoundingBox`裁切及多形状裁切并集等不作为当前通用能力。无法表达的特性会报错。

### 8.6 PDF文字输出

PDF写入器支持已验证的TTF和CFF1字体路径，子集嵌入字体程序，并保留原字形轮廓与字符映射。CFF通过语义CID重索引复用原始charstrings；正文不统一转为轮廓，也不通过隐藏OCR层冒充可见文字。CFF2及未实例化的可变字体不在当前支持范围内。

直接v2样式默认开启`kern/liga`；v1迁移器默认关闭`liga/clig`以保持旧连字策略。行求解器不靠字形缩放拟合，但低层绝对文字元素允许显式仿射变换，应记录其用途，不能将此接口理解为完全禁止文字变换。

已验证的具体用例包括中文、圈码共享字形对应不同Unicode、Latin连字及部分组合字符。字体缺字、`.notdef`、不允许嵌入和未支持的字形／cluster情形会明确拒绝。Tagged PDF、完整无障碍结构树和通用复杂文字语义阅读顺序不在当前保证范围内。

## 9 OCR与多模态AI流程

### 9.1 识别观测

混合识别会核对图片区域内的文字证据，并在行内公式回退时检查段首、段末可保留的物理行。中文字体候选现在使用扫描字对取样，并随有界拟合候选实际试排。适用条件、实际 PDF 对照和运行命令见[文字回退与中文字体试排](TEXT_AND_FONT_VALIDATION.md)。

本地路线用 Paddle 文字模型提供检测框和文字候选，可用本地 PaddleOCR-VL-1.6 复读局部，再归一化到v1结构。Paddle路线保存异步服务的原始结构化结果并解析物理位置，不只依赖Markdown。

检测框和语义表达式都是观测。数学第20页已经发现同一原书行的中文前缀与后续等式进入不同LineSpec，中间分数在局部检测中缺失。更换排版后端不会自动修复该问题。

当前正确使用方式是保留原始响应、对照原图核验候选结构，再对确定内容进行排版。无法可靠定位的局部可保留原图，但必须计入保留范围和待复核项。

### 9.2 三类AI任务

| 任务 | 主要输入 | 主要输出 | 程序处理 |
| --- | --- | --- | --- |
| `infer` | 原页、行框、区域、样式与跨页上下文 | 结构观察、样式和布局提案 | 验证引用、参数与内容权限，形成候选 |
| `rank` | 原图与实际渲染候选、度量及上下文 | 选择候选及理由 | 检查候选存在、合格性及版本 |
| `review` | 原页、当前渲染及局部差异 | 定位问题与修改提案 | 隔离试排、检查、后续视觉裁决或回退 |

请求保存模型配置、输入资产、原始响应、提案和用量。结构化输出不可用时，本地仍进行严格JSON与Pydantic校验。JSON返回成功不等于操作合法或视觉改善。

### 9.3 提案操作与内容权限

`Proposal 1.0`支持的操作包括样式修改、样式指派、模板字段修改、行局部布局、候选选择、内容修订建议、内容确认、原图保留和矢量图元。

基本提案格式如下，目标ID和数值仅用于说明结构：

```json
{
  "schema_version": "1.0",
  "base_revision": 0,
  "task_kind": "manual",
  "observations": [],
  "operations": [
    {
      "kind": "set_local_layout",
      "target_id": "p1:l1",
      "values": {"dx": 0.2},
      "evidence": []
    }
  ]
}
```

`base_revision`必须匹配当前描述。局部修改受到步长和页面范围限制，样式修改也受字体注册及参数边界限制。内容确认或修订另需匹配`before`和覆盖目标的原图证据；直接改字只允许明确的人工修订权限。

使用报告生成的修订模板，通常比手写内容提案更可靠：

```bash
uv run bookrecon apply-corrections book.json corrections.json \
  --output corrected.book.json
uv run bookrecon render corrected.book.json --output results/runs/corrected
```

当前协议不能完整表达冻结前物理行的合并、拆分和丰富的行内拓扑重建，v2也没有直接对等的通用Proposal接口。这是识别到重建描述转换中的主要待完善部分。

### 9.4 接受与停止

候选须经过实际渲染、内容和几何检查。通常，样式、字体、矢量或裁剪等视觉修改需要后续候选比较看到该次新渲染；预算不足时可保持待裁决状态。共享参数修改影响的代表页需重新检查，测试页的共享规则可通过`--freeze-shared`冻结。

另有有界的原图保留分支：在末轮或无改善停止时，如果操作全部为原图保留、目标均未确认、受影响页新增原图面积不超过页面的5%，且试排未失败，可保留该局部并继续标记`needs_review`及`unresolved_source_retention`。此分支不表示已完成后续视觉排序，也不计为视觉改善。

程序按配置的轮数、无改善条件、请求及渲染预算停止。停止后仍有未确认内容或未解决偏差时，应保留待复核结果，不能自动记为整书验收通过。

## 10 几何校正与参数优化

全书准备入口现在先根据 PDF 页框和代表页建立开本、奇偶页版心，再逐页拟合并切割。数学第 20 页另提供“整数部分”的三组真实 PDF 对照、逐页几何清单和复现方法，见[开本、版心与波浪线对齐实验](BOOK_FRAME_AND_UNDERLINE.md)。

自动词组约束从整页寻找强调线，再将源图字符与可见 PDF 文字对应。当前留出页中，四处中文词组匹配原图，一处通过排版复测，另三处保留原行待复核。[运行方法、逐页结果和局部对照](PHRASE_CONSTRAINT_VALIDATION.md)

### 10.1 参数分层

| 参数层 | 主要内容 | 修改边界 |
| --- | --- | --- |
| 扫描几何 | 倾斜、透视、稠密网格、有效区域 | 内容识别和排版前确定，排版优化期间冻结 |
| 共享样式 | 物理字体、字号、字距、词间距、数学与标点规则 | 使用开发或校准页估计，修改后检查相关代表页 |
| 页面模板 | 奇偶页版心、页眉页脚及角色锚点 | 有界修改，独立测试时冻结共享规则 |
| 局部参数 | 行位移、基线残差、数学盒间距、图片锚点 | 不改变确认后的内容和行成员 |

### 10.2 校正与重投影

受限水平族校正使用长文字行的实际像素方向、拟合行与保留检查行，并检查位移、网格或Jacobian及前景裁切。扫描斜率不作为出版社应有的排版样式。

对已有描述，`upright`按“旧校正坐标→原图像素→新校正坐标”转移对象。原图证据保留，旧OCR响应不会被改称为新图上的识别。UVDoc候选也需要通过有效性和内容保留检查，不能仅因模型生成了展平图就采纳。

### 10.3 优化范围

当前有跨页初值统计、小规模候选和有界参数拟合；原生行内求解主要调整声明的间距。基线、字号与字体身份仍受观测质量影响。

不能用整行宽度吻合证明公式占位、字形和局部关系正确。后续需要增加源图核验锚点、独立字形比较及跨页样式回归，避免字体或间距吸收漏字和漏公式误差。

## 11 结果目录与复核

图形实验另输出`results/graphics/figure-reconstruction/index.html`、`summary.json`、`scenes/`、`references/`、`observations/`、`evaluation/`及`faults/`。四页图形PDF为`native/figures.pdf`，整页候选为`book-candidate/reconstruction.pdf`。来源图与旧手工fixture分开保存；标签内容、字体和整页正文仍保留待复核范围。

### 11.1 原生场景输出

```text
results/runs/native-check/
├── reconstruction.pdf
├── document.json
├── display-list.json
├── render.json
├── page-*.png
├── index.html                  # native-demo额外生成
├── checks.json                 # native-demo额外生成
├── extracted-poppler.txt
├── extracted-pypdf.json
├── pressure.qa.json
├── qa/                         # 独立PDF快照与重渲染
├── assets/                     # 六图诊断资产
└── formula-assets/             # 使用局部LaTeX时生成
```

`native-render`生成基础渲染产物；HTML、提取检查和压力页QA属于`native-demo`附加流程，不应认为任意v2场景都会自动获得同样的完整报告。

### 11.2 v1编排输出

典型实验目录保存：

- `prepared.book.json`、`recognized.book.json`、`initial.book.json`及最终`book.json`。
- 初次、候选及反馈试排目录中的PDF、页面图与度量。
- `artifact.json`、`evaluation.json`、检查点、提案和事件记录。
- `report/index.html`及所需本地资产、问题与修订模板。
- `usage.jsonl`、`usage-reservations.json`、原始响应及请求缓存。

主流程迁移到原生后端后，PDF通常仍名为`reconstructed.pdf`；直接v2接口默认名为`reconstruction.pdf`。读取实际路径应以产物JSON为准。

### 11.3 当前工作区入口

| 入口 | 内容 |
| --- | --- |
| `results/rendering/native-engine/index.html` | 自研内核及真实局部对照总入口 |
| `results/rendering/native-engine/native-only/` | 当前工作区的8页无LaTeX排版输出 |
| `results/rendering/native-engine/reconstruction.pdf` | 含一个显式局部LaTeX框的9页输出 |
| `results/rendering/native-engine/books/reconstructed-samples.pdf` | 新内核生成的两本书样页合并PDF |
| `results/rendering/native-engine/books/{math,social}/report/` | 两页各自的原图、重建和问题报告 |
| `results/audits/route-audit/` | 原书行、墨迹锚点和旧g契约反例 |
| `results/validation/probe-hybrid/` | 真实接口探针、失败与费用记录 |

这些`results/`文件属于本工作区实验资产，干净源码包不保证全部包含。场景中的字体和资产可能使用主机绝对路径，迁移机器时需重新注册或映射。HTML查看包可携带相对资源，重新运行排版还需要匹配的字体与工具。

## 12 测试与验收口径

### 12.1 工程验证

2026-11-18图形局部反演阶段的记录为：全量250项测试通过，耗时40.75秒；Ruff静态与格式检查通过。此前2026-11-17自研内核阶段为216项，属于历史快照；新增定向验证不与全量数量相加。依赖未新增，锁文件检查仍单独执行。

覆盖内容包括字体与字符映射、坐标和几何、OCR响应解析、提案事务、预算停止、缓存恢复、固定行、分段塑形一致性、数学盒、SVG边界、图片与路径、复合裁切、局部PDF及后端兼容等。

协议回放或替身测试只证明接口与异常处理实现，不计作真实线上模型调用。

### 12.2 自研组合诊断

六图压力页为612×792 bp，使用6个不同的本地生成RGB资产及可见文字、曲线、填充和复合裁切。它是自编组合诊断，不是扫描书页恢复结果。

独立验证器按稳定页ID定位实际PDF页，读取当前字节并保存散列与快照，再调用Poppler重渲染；不信任旧页面PNG。开始检查时写入未完成状态，完成时再次核对源PDF散列，避免沿用旧的通过结果。

| 检查项 | 当前记录 |
| --- | --- |
| 绘制顺序与裁切色值探针 | 8／8通过 |
| contain／cover附加检查 | 3／3通过 |
| 图片资源 | 6个不同Image XObject、6次绘制 |
| 图片实际放置框 | 最大误差小于0.001 bp |
| 图片内容 | 解码RGB与源资产一致 |
| 字体 | 检查嵌入与ToUnicode |
| pdfplumber及Poppler提取 | 期望标签原始精确出现 |
| pypdf提取 | 部分字体边界有重复空格；仅折叠空白重复后无缺失，保留原始差异 |

这些结果证明所列组合用例能够生成符合预期的实际PDF对象，不证明任意SVG或任意书页已经可还原。

### 12.3 真实书页现状

图形新实验在数学20页两个主体区域测得15个几何对象及10个已知标签，独立PDF验证确认路径、点型、箭头、连接及文字提取。四个故意错误的实际PDF均被拒绝；源像素参考下，V交点误差约0.180 bp、符号函数支线端点约0.224／0.388 bp。参考来自独立源图观察，不是人工认证的出版社参数真值。图注不在本轮局部范围内，标签字体／字重没有完成保真验收。

新整页候选替换两块原图为矢量，但仍有4个其他图像对象及既有OCR／样式问题，状态为`needs_review`。下面两书表格是前一阶段的原生迁移结果，不是新图形候选重新计算的覆盖率。

数学样本为《高等数学·上册》第七版物理第20页；社科样本为《当兵：华北根据地农民如何走向战场》物理第12页。两页均已用于开发，不能作为独立测试页。

| 指标 | 数学第20页 | 社科第12页 |
| --- | ---: | ---: |
| 当前页面后端 | native-v2 | native-v2 |
| 文字对象覆盖 | 54.1114% | 100% |
| 原图保留面积占比 | 19.6368% | 0% |
| 已确认／待确认行 | 1／34 | 0／33 |
| 结果状态 | needs_review | needs_review |

文字对象覆盖的分母是当前IR中的非数学文字约束。未进入IR的漏字和公式不会自然计入该分母，因此不能把社科100%覆盖写成100%OCR准确率或原书内容正确率。字符比例与页面面积比例分母不同，也不能相加。

真实公式小区在固定坐标、无自由配准下，记录前景距离P95为1 bp、墨迹IoU约0.255742。它是人工观察锚点辅助的候选，字形、字重、括号与根号仍有差异；该数值不是正文基线／行端点P95验收通过的证据。

### 12.4 线上反馈现状

历史主探针执行6次VLM和3次远端OCR，费用保守估算约CNY 0.774282。4次初始推断因输出截断未形成可执行提案；后续部分反馈返回有效JSON，但未完成预定的推断、排序、反馈三阶段，也未证明AI视觉反馈改善了重建质量。

上述金额来自历史配置与账本，包含失败尝试，不是供应商最终账单或当前稳定单页成本。自研内核阶段没有新增远端OCR／VLM调用。

### 12.5 数据划分与目标验收

固定分组保存在`configs/sample-splits.json`，所有数字均为从1开始的PDF物理页号。

| 集合 | 数学教材 | 社科书籍 |
| --- | --- | --- |
| 开发 | 16、20、150、250 | 6、12、17、40 |
| 样式校准 | 17、18、30、50、100、200 | 7、8、18、19、30、70 |
| 独立测试 | 11、19、40、70、300、350、400、440 | 9、10、11、50、100、150、200、450 |

每书18页，共36页。社科末尾附加原生目录为第465页，处理时需保留物理位置，并与扫描重建指标分开。

目标验收仍需包括：源图核验内容及漏项、原书行成员保持、图位与图注关系、正文基线及端点、字体字重与跨页一致性、可见文字覆盖、公式图形矢量比例、原图保留范围及人工修订量。原计划的正文位置P95不超过1 bp、文字重建比例不低于95%是目标，不是现阶段整书已达指标。

通用v1评估状态为`passed`、`needs_review`、`failed`；直接v2渲染的`quality_status`当前为`unverified_content`。只有明确范围的检查通过后，才能解释相应状态，不能单凭字段为真宣布原书保真恢复成功。

## 13 缓存恢复与费用控制

### 13.1 缓存原则

请求及观测按输入资产、图像字节、配置等内容散列关联。旧图与新校正图不能只因页号相同就复用同一OCR坐标。

`--resume`主要控制页面准备及签名匹配的识别结果复用，并不等同于从任意AI轮次检查点续执行。提供方请求缓存即使没有传入`--resume`也可能命中；输入变化、缓存缺失、提案阶段或配置变化仍可能发出新请求。当前主流程会重新测量候选，不能将“恢复运行”理解为完整结果原样返回。

各提供方的不确定请求处理不同：

| 路径 | 当前恢复语义 |
| --- | --- |
| PaddleOCR | 已保存job ID时继续轮询已知作业，沿用原预约 |
| VLM | 断联可按最大预留费用保守结算；之后手工重跑未缓存请求仍可能再次收费 |

局部LaTeX缓存记录规范表达、实际字体身份与尺寸等参数。跨机器复现还受TeX、字体和工具版本影响，应保留环境与日志。

### 13.2 费用账本

`RuntimeLedger`在发送请求前登记费用预约，完成后写入用量记录并释放预约；重启时会协调已结算记录和挂起预约。缓存命中与收费尝试分开统计。

| 记录 | 作用 |
| --- | --- |
| `usage.jsonl` | 已返回或已处理尝试的用量与费用信息 |
| `usage-reservations.json` | 尚未结算或状态不明的预约 |
| `reported` | 服务明确报告的费用口径 |
| `estimated` | 按配置价格估算 |
| `unknown` | 无法确定金额 |

账本中的请求`completed`表示请求返回和费用处理，不代表OCR内容正确或提案已经采纳。超时、格式兼容回退和契约重试也可能消耗请求额度及费用。

### 13.3 预算行为

金额未配置时，受限探针仍受请求次数上限控制。`run`批量入口另行要求明确金额预算。金额预算下，未知费用默认阻止继续请求，除非显式允许；允许未知费用后，不能宣称金额已被严格保证。

保守费用预约可能高于实际token结算，造成提前停止。估算应同时报告已知费用、未知请求、挂起预约、缓存命中和实际调用数。本地OCR与排版不产生相同远端API费，但耗时和硬件资源仍需记录。


## 14 异常处理

| 现象 | 常见原因 | 处理方法 |
| --- | --- | --- |
| 工具缺失 | PATH、Poppler或可选TeX未配置 | 运行`doctor`，按实际路径安装或配置工具 |
| 字体文件或散列错误 | 字体不存在、face不匹配或文件被替换 | 重新注册实际字体并记录散列 |
| 缺字或`.notdef` | 字体覆盖不足 | 更换已注册且覆盖字符的字体，检查源文字 |
| cluster映射被拒绝 | 多字形cluster暂不能可靠提取 | 保留问题，改用已支持表达或明确局部策略 |
| 提案过期 | `base_revision`与当前版本不同 | 基于当前版本重新生成提案，保留旧记录 |
| 内容修订失败 | `before`不匹配、无证据或权限不符 | 对照原图及报告模板重新提交人工修订 |
| 局部公式编译失败 | 受限命令不支持、表达错误或TeX环境缺失 | 查看公式资产目录的表达、尺寸和编译日志 |
| SVG或迁移失败 | 使用了当前不支持特性 | 转成可表达的路径，或保留明确原图范围 |
| API超时或异步未完成 | 网络、服务或作业状态问题 | 检查保存作业、原始响应、账本和恢复条件 |
| 预算停止 | 次数、金额或未知费用限制 | 核对实际消耗及挂起预约后决定后续实验范围 |
| PDF已生成但仍待复核 | 内容未确认、覆盖不足或几何视觉偏差 | 按目标ID定位问题，修订后重新排版与比较 |

程序尚未为所有异常建立统一稳定的错误码。自动化任务必须读取结果JSON和评估状态：普通`render`、`evaluate`或`run`即使返回`needs_review`或`failed`，也不保证进程非零退出。

`native-demo`的诊断检查出现明确失败时返回非零；`probe --check`则用于显示配置，即使发现配置缺失也可正常退出。不要仅以进程退出码代替质量判断。

## 15 维护与后续工作

### 15.1 维护要求

1. 更改数据契约时保留版本含义，检查v1迁移、已有缓存、修订文件和报告兼容性。
2. 更改字体、塑形边界、间距或字符映射时，验证自然字形、精确文字提取和分段一致性。
3. 更改裁切、变换、图片或局部PDF时，重新运行实际PDF及像素检查。
4. 更改共享样式及优化规则时，重验校准代表页，并保留独立测试边界。
5. 更改服务、价格、重试或账本时，分别验证请求协议、费用和真实视觉环节。
6. 保留未解决问题及来源，不以扩大原图保留面积掩盖文字或矢量重建不足。

可重复的基础检查为：

```bash
uv run pytest -q
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv lock --check
```

服务回放测试和本地诊断不替代真实线上闭环验收；真实实验也不能替代代码回归。

### 15.2 主要待完成工作

图形扩展见[图形矢量反演与重建设计](GRAPHICS_RECONSTRUCTION_DESIGN.md)。目前已实现已知结构的局部拟合及黑白轮廓基线，自动结构推断、通用提案与多图型独立验收仍待完成。

- 建立OCR观测到候选物理行、行内原子和脚注关系的可靠结构组装，支持冻结前的合并、拆分和不确定分支。
- 在原图依据上完成内容与公式核验，区分漏识别、错误结构和纯排版偏差。
- 校准字体、字重、标点、数学光学风格及图形标签，增加独立锚点与实际字形比较。
- 统一v2场景的内容状态、提案执行、通用评估及人工修订入口。
- 补齐更多数学结构、图形特性和复杂字体情况，同时保留明确的不支持边界。
- 在固定识别内容、几何、候选空间和渲染预算下验证跨页共享与视觉反馈的贡献。
- 完成36页代表样本、独立测试、四组在线消融及整书异常页和特殊页面验证。

这些工作完成前，系统状态维持研究原型。当前可以把自研排版器作为可测量的重建执行内核继续开发，尚不能将现有两页结果当作整书质量证明。

## 16 参考文件与术语

### 16.1 源码与记录

| 参考文件 | 内容 |
| --- | --- |
| [README](../README.md) | 项目入口与快速运行 |
| [原生内核说明](NATIVE_ENGINE.md) | 自研g接口、字形、数学及绘制能力 |
| [原生验证范围](NATIVE_ENGINE_VALIDATION.md) | 真实局部与六图诊断的验证边界 |
| [图形反演设计](GRAPHICS_RECONSTRUCTION_DESIGN.md) | 已实现原型与后续完整路线 |
| [图形验证记录](FIGURE_RECONSTRUCTION_VALIDATION.md) | 本轮源像素拟合、实际PDF与故障注入证据 |
| [架构记录](ARCHITECTURE.md) | 主流程及历史实现背景 |
| [路线复审](ROUTE_REVIEW.md) | 物理行、识别融合与旧g的反例 |
| [实验记录](EXPERIMENTS.md) | 分阶段真实调用、几何与费用记录 |
| [OCR替代方案](OCR_ALTERNATIVES.md) | 识别接口及混合路线记录 |
| [配置模型](../src/bookrecon/config.py) | 默认值和配置校验的代码依据 |
| [v1模型](../src/bookrecon/models.py) | 内容、提案与结果契约 |
| [v2模型](../src/bookrecon/native_models.py) | 原生页面场景契约 |
| [命令行](../src/bookrecon/cli.py) | 命令、参数和退出行为依据 |
| `results/rendering/native-engine/validation.json` | 当前自研内核阶段验证摘要 |
| `results/rendering/native-engine/pressure.qa.json` | 与实际PDF散列关联的独立组合诊断 |
| `results/rendering/native-engine/books/summary.json` | 两本书当前样页状态 |

代码和实验记录如在本文日期之后发生变化，应重新核对对应章节。历史文档中的测试数、后端说明及服务价格应按其记录日期理解。

### 16.2 术语

| 术语 | 定义 |
| --- | --- |
| bp | PDF排版单位，72 bp等于1英寸 |
| 物理页 | PDF文件从1开始的页面索引 |
| 印刷页码 | 书页上印出的页码标签，与物理页索引分开 |
| 物理行 | 原书已经形成的一条文字行，不等同于单个OCR检测框 |
| 语义原子 | 文字、数学等内容单元，可有独立ID和来源 |
| 塑形片段 | 采用同一字体和有效排版设置连续塑形的文字范围 |
| cluster | 塑形结果与一个或多个源Unicode码点的关联单元 |
| advance | 字形或排版盒推进到下一位置的距离 |
| ink bounds | 字形或线条实际墨迹范围，与advance不同 |
| Form XObject | 可在页面中复用的局部PDF绘制对象 |
| ToUnicode | PDF字符代码到Unicode的映射，用于提取等功能 |
| 原图保留 | 在明确范围内嵌回源图像，并保存原因和对应关系 |
| 待复核 | 尚有未确认内容或未解决偏差，不等同于验收通过 |

### 16.3 修订记录

| 文档版本 | 日期 | 修订内容 |
| --- | --- | --- |
| 1.0 | 2026-11-17 | 按当前源码和已有实验记录建立完整技术说明，明确自研内核、双契约路径及验证边界 |
| 1.1 | 2026-11-18 | 增加FigureScene、局部图形拟合与轮廓命令、250项回归及限定范围的真实PDF验证 |

本地 VL 的运行条件、识别缓存、候选内容与三页实测见[本地 VL 与自研排版器的正式入口](OCR_ALTERNATIVES.md#本地-vl-与自研排版器的正式入口)。

全书正文格式的输入、适用范围、冻结规则和六页对照见[全书版式推断验证](BOOK_LAYOUT_VALIDATION.md)。
