# BookRecon 运行指南与历次验证记录

> 历史版本记录。当前工作台、重建入口和评测分组见 [多模态重建与验收](./SEMANTIC_RECONSTRUCTION.md)。

命令默认从项目根目录运行。文中的测试数量、费用和覆盖率对应各次实验快照。按主题查找重建 PDF 和对照图可从[实验结果索引](../results/README.md)进入。

扫描书籍的逐行版式反演与保真重建原型。**主排版器是本项目自研的原生页面组合与PDF输出内核**，统一控制文字塑形、原书行、公式盒、路径、图片、裁切和绘制顺序；LaTeX仅作为可选的局部复杂公式适配器。Python 管理几何、内容约束、跨页样式和视觉反馈，Poppler 实际渲染，OCR和多模态API提供待核验观测与候选。

完整架构、安装配置、CLI、数据契约与验证边界见 [软件技术说明书](SOFTWARE_MANUAL.md)。

全书正文格式推断、六张留出页的对照 PDF、局部图和消融结果见[全书版式推断验证](BOOK_LAYOUT_VALIDATION.md)。

全书几何准备和数学第 20 页三组实测对照见[开本、版心与波浪线对齐实验](BOOK_FRAME_AND_UNDERLINE.md)。

数学混排行现在可启用本地 PaddleOCR-VL-1.6。程序根据原图字符框自动重读公式，生成可核验的数学片段，再用自研内核试排。[正式入口、配置和三页实测](OCR_ALTERNATIVES.md#本地-vl-与自研排版器的正式入口)

## 自研排版内核（v2）

`NativeDocument → 塑形片段 → 行内盒与有界间距求解 → 页面绘制列表 → PDF`。HarfBuzz负责OpenType塑形；本项目负责塑形边界、行内布局、公式树、页面组合和PDF文字/图形对象输出。页面不交给LaTeX排版。主流程配置默认 `renderer_backend: native`；`legacy-xelatex` 仅保留为旧实验比较后端。

```bash
uv run bookrecon native-demo --output results/rendering/native-engine
uv run bookrecon native-render results/rendering/native-engine/document.json --output results/runs/native-rerender
# 可选：额外检验一个由LaTeX生成的局部公式框，页面仍由原生引擎组合
uv run bookrecon native-demo --output results/rendering/native-engine --include-latex
```

`results/rendering/native-engine/index.html`、`reconstruction.pdf`、`document.json`、`display-list.json`、`render.json`和两种文字提取结果可直接检查。演示包括中文/英文内容分段不改变字形位置的契约检查、教材行内分数与根号局部、两幅用矢量路径及可选择标签重绘的教材图、六张不同图片与文字/路径/裁切混排。六图页是原生编写的组合诊断页；教材局部是有原图依据的候选，均不冒充整页还原验收。默认演示无远端调用、无LaTeX调用；只有显式启用的局部适配器才需要XeLaTeX。

当前回归250项通过（40.75秒，2026-11-18图形实验阶段），Ruff检查通过。此前自研内核快照为216项。`native-demo`额外重新打开实际PDF、独立Poppler渲染压力页，检查8个绘制/裁切探针、3个图片适配探针、6个图片资源的原始RGB、位置、字体和文字提取；诊断失败时CLI返回非零。`pressure.qa.json`绑定实际PDF散列。`results/rendering/native-engine/native-only/`保存完全不调用LaTeX的8页输出，主目录另有含1个可选局部公式框的9页输出。`books/`保存通过自研内核生成的数学20页、社科12页及合并PDF，两页继续为`needs_review`。

真实样页的旧 `BookSpec` 可经显式适配器进入自研内核，内容状态、原书行约束和原图保留记录继续保留。转换不会修复之前漏识别的行内分数、错误行成员或错误文字。新的结构化场景与OCR物理行核验需分别验证。具体接口与限制见 [自研内核说明](NATIVE_ENGINE.md)。

## 图形源像素重建实验

```bash
uv run bookrecon figure-demo --output results/graphics/figure-reconstruction
uv run bookrecon figure-trace path/to/line-art.png --output results/runs/figure-trace
```

`figure-demo`使用当前工作区数学第20页的冻结原图，给定对象类型、拓扑、文字候选及宽松搜索窗，由程序实际测量15个几何对象和10个标注位置／候选字号。输出两幅结构化矢量图、两幅保留已知文字的轮廓基线、四个被拒绝的错误PDF，以及替换原两块图像的整页候选。独立图形不调用OCR、VLM或LaTeX，整页原有复杂公式仍使用局部LaTeX。默认输入`results/geometry/upright-rebuild/math/book.json`需已存在，可通过`--spec`指定同一来源描述。

结果入口是 `results/graphics/figure-reconstruction/index.html`，图形PDF为 `native/figures.pdf`，整页候选为 `book-candidate/reconstruction.pdf`。这是已知结构的源像素拟合，尚未自动识别任意图形的拓扑或文字；字体、图注、正文和整页质量继续待复核。

`figure-trace`可单独处理一般黑白图像，按像素单元边界输出真实矢量路径，保留细线、孔洞和小岛。它不做OCR，原图文字会成为不可搜索的轮廓；不含颜色恢复或语义结构推断。设计与实际边界见 [图形反演设计](GRAPHICS_RECONSTRUCTION_DESIGN.md)、[图形验证记录](FIGURE_RECONSTRUCTION_VALIDATION.md)。

## 当前验证状态

**路线复审：当前v1尚未验证原书保真还原。** 真实样页已发现OCR检测碎片被当作原书行、行内结构缺失，以及语义run切分改变字体shaping等问题。工程回归与文本提取一致率不代表原书内容/断行/字形正确。下一步先以源图核验的小区域隔离验证识别前端和行内排版器，再进入批量；详见 `docs/ROUTE_REVIEW.md` 与 `results/audits/route-audit/`。下面的交付和指标保留为可复现的v1实验记录。

- 已实现 CLI、版本化重建描述、固定原书行排版、真实提取检查、提案试排与回退、缓存/恢复、费用预约和本地对照报告。
- 已完成两本真实书页的 **DeepSeek 视觉能力探测**：真实图像请求、结构化响应、token 和费用估算都在 `results/validation/vision-check/`。它没有使用 OCR，也没有声称完成扫描页重建。
- 旧`synthetic`使用历史XeLaTeX后端生成6页有参数真值的数字原生PDF、24张可控退化图和几何恢复实验；它是v1对照记录。自研g的独立验证使用上面的`native-demo`。
- 最新两页交付在 `results/geometry/upright-rebuild/index.html`，合并PDF为该目录的 `reconstructed.pdf`，另有可携带的改前/改后交互对照。已修正保留扫描斜率的页眉线、逐行左边界漂移和显示公式挤入下一行的问题；新PDF的长横线角度和同缩进正文左边界跨度均为0，完整横线端点与原图证据保持关联。
- 最新两页仍为 `needs_review`：数学文字覆盖54.11%、原图保留19.64%；社科文字覆盖100%、原图保留0%。数学页码用约占页面0.1163%的明确小范围原图保留数字与两侧点号，少3个可提取字符；正文内容和原书行成员未变。文字覆盖对照当前内容约束，不能称为OCR准确率，也未达到整书验收。
- 主探针实际6次VLM、3次远端OCR、3次缓存命中，费用保守估算 **¥0.774282**。其中4次推断因thinking输出截断而失败；修复配置后2次真实反馈返回有效JSON，但布局提案违反基线约束被拒绝，数学1条内容确认独立保留。没有完成预定的推断/排序/反馈三阶段，也没有证明反馈带来视觉改善。
- 本轮主工程回归143项测试通过，端正版式修正没有新增远端OCR/VLM调用或服务费用。36页验证、四组在线消融及整书结果尚未验收；数学20/社科12属于开发探针，不能当作独立测试。接口测试中的 `MockTransport` 只验证协议，不计作真实调用。

## 安装

需要 Python 3.12+、`uv`、Poppler和可嵌入的本地字体。依赖已锁定HarfBuzz Python绑定、fontTools、pypdf等。只有局部LaTeX适配器或旧对照后端需要XeLaTeX/TeX Live；局部适配器使用 `fontspec`、`unicode-math`，旧后端另需 `xeCJK`、`eso-pic`、`tikz`。默认字体优先思源宋体/黑体，另有 Fandol 和 TeX Gyre。系统记录实际字体文件、face index 和 SHA-256，不依赖未记录的系统回退。

```bash
uv sync --locked --extra dev
uv run bookrecon doctor
uv run pytest -q
uv run ruff check src tests scripts
```

启用本地 PaddleOCR-VL-1.6 时安装 `local-vl` 可选组。运行方法和样页验证见 [Paddle OCR 说明](OCR_ALTERNATIVES.md)。

若安装工具受沙箱缓存权限影响，可设置 `UV_CACHE_DIR` 指向允许写入的缓存目录。`doctor` 检查系统 PATH 和当前 Codex 已安装的本地运行库；其他机器使用自己的 TeX/Poppler 安装。可用 `BOOKRECON_XELATEX`、`BOOKRECON_PDFTOPPM` 指定排版/渲染二进制。

## 本地控制实验与报告

```bash
uv run bookrecon synthetic --output results/validation/synthetic
```

结果包括 `native/reconstructed.pdf`、`truth.book.json`、`experiments.json`、`degraded/` 和 `report/index.html`。HTML 可直接本地打开，支持缩放、同坐标叠加、表示方式覆盖、逐行内容与几何检查、原图裁剪、问题清单和修订模板。

真实输入也可先在本地准备，不发送网络请求：

```bash
uv run bookrecon prepare 'data/books/高等数学·上册 第七版 (同济大学数学系).pdf' \
  --pages 20 --output results/geometry/prepared/math --resume
uv run bookrecon prepare 'data/books/当兵_华北根据地农民如何走向战场.pdf' \
  --pages 12 --output results/geometry/prepared/social --resume
```

`prepare` 输出原图、校正图、有效域和映射，以及 `prepared.book.json`，不会生成虚构的 OCR 行。原生额外页面按图像实际占位识别，不因渲染 DPI 改变分类；社科末尾附加目录保留输入物理页位置。

已有两页真实探针的识别观测后，可以复现这次不收费的本地版式修正：

```bash
uv run python scripts/experiments/rebuild_local_samples.py
```

该脚本读取 `results/validation/probe-hybrid/{math,social}/book.json`，需要可用的本地文字模型。它在长文字行的像素证据上校正水平族几何，再归纳有界的共同左边界；显示公式使用实际TeX盒高/深度居中占位，横线保留完整来源端点后按理想页面水平绘制。它不会发起新的远端服务请求。新的入口、合并PDF、逐页报告、运行摘要和带本地资源的前后对照均位于 `results/geometry/upright-rebuild/`；原探针及全部付费失败记录仍保留。

单个已有描述也可使用本地CLI；本次两页脚本在此基础上额外应用了带证据的页码小范围原图保留：

```bash
uv run bookrecon upright results/validation/probe-hybrid/math/book.json \
  --config configs/vision-probe.yaml --output results/runs/upright-single
```

## 本地 OCR 与远端视觉反馈

新书用 Paddle 进行识别。单独执行 `bookrecon ocr` 可跳过视觉服务。

多模态客户端使用 Chat Completions 的 `image_url` 与文本消息。配置项：

| 配置 | 含义 |
|---|---|
| `BOOKRECON_VLM_BASE_URL` / `vlm.base_url` | OpenAI兼容接口地址，可含 `/v1` |
| `BOOKRECON_VLM_MODEL` / `vlm.model` | 实际多模态模型名 |
| `BOOKRECON_VLM_API_KEY` | 仅从环境读取的密钥 |
| `vlm.thinking_mode` | 可选服务参数；当前DeepSeek探针显式设为 `disabled`，防止思考占满输出额度 |
| `vlm.contract_attempts` | JSON契约尝试次数，1或2；当前探针设为1，失败不自动再花一次额度 |
| `ocr.provider` | 默认 `paddle_local`；官方服务使用 `paddle` |
| `PADDLEOCR_ACCESS_TOKEN` | 仅 Paddle 托管路线需要的独立服务令牌 |
| `vlm.*_price_per_million`、 `ocr.price_per_page` | 用于预算与估算的同币种价格 |


也兼容 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL` 环境变量。程序会按「当前终端环境变量 > 项目根目录 `.env`（已被 Git 忽略，权限 `600`）> YAML 配置文件」的优先级自动加载，且不在受跟踪的配置文件中保存密钥。可通过 `.venv/bin/bookrecon auth` 交互式保存、`.venv/bin/bookrecon auth --show` 查看状态、`.venv/bin/bookrecon auth --clear` 清除，也可在工作台「模型设置」中勾选长期保存。使用 DeepSeek 时，也可用无回显提示临时读取凭据：

```bash
uv run python scripts/private_runtime.py --check-provider
uv run python scripts/private_runtime.py vision-check \
  results/geometry/prepared/math/prepared.book.json results/geometry/prepared/social/prepared.book.json \
  --config configs/vision-probe.yaml --output results/validation/vision-check
```

`--check-provider` 查询模型列表，不发起收费推理。`vision-check` 验证实际图片输入和 Proposal 契约，输出单独报告，明确标记完整重建未验证。DeepSeek 配置中的价格为2026-11-16核验的高峰/未命中缓存保守单价；它们用于估算，实际折扣与缓存费用以供应商账单为准。

### 两页探针与反馈诊断

```bash
uv run bookrecon probe --check --config configs/vision-probe.yaml
uv run python scripts/private_runtime.py probe \
  --config configs/vision-probe.yaml --output results/runs/vision-probe --resume
```

默认处理数学PDF第20页和社科PDF第12页；两页属于开发集，不能作为独立测试结果。无重试时，每页依次执行三个 VLM 环节：看原图推断、对真实渲染候选排序、看选中页的实际渲染提出反馈。整个探针共享最多6次 VLM、4次远端 OCR 的请求账本，格式兼容回退与契约重试也计数；某环节重试可能使后续环节因额度耗尽而保持待复核，并不保证每页恰好3次成功调用。

通过约束校验的字体、共享样式、图形或裁剪反馈会真实试排。采纳这些视觉修改还需后续 `rank` 看过该次试排结果；两页探针不为此增加调用，候选会延后裁决。因此，完成三个环节可以证明实际图像与渲染已进入反馈路径，不能据此声称反馈造成了视觉提升。报告应结合 `visual_trial_deferred`、提案拒绝、候选选择和最终状态阅读。

需要跳过推断与候选排序、只对本地候选做反馈诊断时，可使用恢复模式：

```bash
uv run python scripts/private_runtime.py probe \
  --config configs/vision-probe.yaml --output results/runs/vision-probe \
  --resume --feedback-only
```

`--feedback-only` 明确跳过 `infer` 和 `rank`，不构成完整三阶段验证，也不清空原账本。只有缓存可复用或账本仍有额度时才能取得反馈；本次交付账本已用满6次VLM，重新运行不能增加新请求。下一轮实验需要明确预算并保留本轮证据。当前提示已强调 `baseline` 是页面中的绝对坐标，不能将相对增量或占位0填入；这项提示修复后的新一轮线上效果尚未验证。

首次请求前持久化费用预约；本地 OCR 按图像与模型摘要复用结果。PaddleOCR 路线保存作业ID，恢复时继续轮询已提交作业，其预签名结果下载不携带 API Bearer。失败、未知费用和缓存命中分别记账。缺少服务配置时输出 `preflight.json` 并退出，不悄悄切换到模拟识别。

`results/validation/probe-hybrid/index.html` 汇总两页状态，并链接合并的 `reconstructed.pdf` 和各页交互报告。`probe-summary.json`、`usage.jsonl` 记录实际请求、缓存复用、token、费用估算和线性整书代理值。缓存命中在本轮费用为零；历史识别花费、冷启动费用代理和本轮费用需要区分。两张开发页的均值不构成整书预算，详细估算方法和指标限制见 `docs/EXPERIMENTS.md`。

### 批量与36页验证

先检查 `probe-summary.json`，再复制 `configs/batch.example.yaml`，设置明确预算、当前同币种价格和调用上限，并保留探针实际使用的 `ocr.provider` 及其服务参数。批量配置另启用本地 PaddleOCR-VL-1.6。

```bash
uv run bookrecon run 'data/books/高等数学·上册 第七版 (同济大学数学系).pdf' \
  --pages 11,16-20,30,40,50,70,100,150,200,250,300,350,400,440 \
  --config configs/batch.yaml --output results/runs/math-representatives --resume
```

两书开发/校准/测试分组固定在 `configs/sample-splits.json`；所有页号都是从1开始的 **PDF物理页号**，印刷页码另存。共享推断仅使用校准页；未见书籍从非测试页中按位置、公式和图像特征选择最多6页。测试页的共享规则冻结，模型只能提交局部反馈。整书运行使用 `--pages all`，需按页数、异常量和已测成本相应提高请求及总渲染上限。

批量每次视觉改动先真实试排，再用实际受影响页面/局部对照请求视觉裁决。内容、字体与几何约束失败会拒绝；扩大裁剪范围不会被记为几何优化收益。达到调用或渲染上限时保留已经提交的较优描述和待复核状态。

## 人工修订、重排与独立检查

报告附 `corrections-template.json` 和 `book-spec.json`。人工修订需要正确 `base_revision`；内容确认必须指定 `before` 和原图像素证据。版式单位为左上角 PDF bp，证据单位为原始图像像素；这两种坐标不能混用。

```json
{
  "schema_version": "1.0",
  "base_revision": 0,
  "task_kind": "manual",
  "operations": [{
    "kind": "confirm_content",
    "target_id": "实际文字行ID",
    "values": {"before": "原候选文字", "text": "核验后的文字"},
    "evidence": [{"asset_id": "实际页面ID:original", "polygon": [[100,100],[600,100],[600,180],[100,180]]}]
  }]
}
```

```bash
uv run bookrecon apply-corrections results/runs/run/book.json corrections.json \
  --output results/runs/corrected.book.json
uv run bookrecon render results/runs/corrected.book.json --output results/runs/corrected
uv run bookrecon evaluate results/runs/corrected.book.json results/runs/corrected/artifact.json \
  --output results/runs/corrected/rechecked.json
```

内容修订、确认、共享样式、模板、局部位置、原图保留和矢量提案是独立操作。原始基线不因布局调整改写；目标基线转换为局部位移。运行时先校验原提案版本，再将内容决定与布局试排分成语义阶段；每阶段内原子执行，布局失败会回滚该阶段，不撤销已经通过证据校验的原文不变确认或待复核修订。布局阶段显式记录所基于的新版本，不盲目重用过期提案。裁剪及元素替换保留最初来源关系并抑制重复绘制；证据须匹配原图、位于有效范围并覆盖目标。

## 消融与指标

```bash
uv run bookrecon ablate results/runs/run/initial.book.json \
  --config configs/batch.yaml --output results/runs/ablation
```

从同一冻结描述运行共享规则×视觉反馈四组实验，复用内容、OCR、几何、字体和初始参数。无共享组使用页专属样式，禁止后续重新跨页绑定。四组有相同的实际总渲染上限，分别记录实际调用、耗时、费用及文本/矢量/裁剪比例；不会凭 AI 自评分宣布改善。

- `text_fraction`：实际可提取的可见文字对象覆盖；原图中的文字不能计入。
- `content_match_fraction`：已约束字符的内容匹配，标点与圈码保持精确；确认内容出错会失败。
- 几何误差：重新打开 PDF 测量行起止与基线；公式采用真实 TeX 盒度量。
- 字体：检查实际使用字体的嵌入和 ToUnicode；不接受隐藏文字或零透明文字。
- 视觉：前景F1、墨迹IoU及同坐标对照，不用大片白底抬高分数。
- 合成几何：真值映射只用于估计后的评估，绝不提供给几何估计器。

## 能力边界

这是可运行研究原型。真实书籍的质量仍需结合探针原图和人工核验确定，开发页成本只用于制定下一步预算；不承诺当前已恢复出版社原字体或达到整书95%文字目标。自动几何以投影测量和保守倾斜校正为主，`correct_image(..., perspective=矩阵)` 支持有依据的显式透视；强弯曲需要配置 UVDoc 仓库与权重并安装 `uv sync --extra dev --extra dewarp`。UVDoc 适配器保留采样网格，已真实验证 CPU 与官方权重推理；当前曲页样本的候选裁掉页码，已被生产检查拒绝，因此尚未证明强弯曲改善。

数学使用有限安全 LaTeX 子集；预检不支持的表达式时保留候选并将对应原书行局部裁剪。无法唯一锚定行内公式时，当前融合器可能保留整行或段落；尚无行内图片/裁剪run，不能在同一物理行仅裁剪公式并自动保留其余正文。通过语法预检但 TeX 编译失败的表达式仍会明确报错，需修订后重跑。公式的二维语义不由线性文字提取证明。图形支持线、矩形、折线、三次曲线、椭圆和可嵌入的 PDF 矢量资产；直接导入任意 SVG 尚未实现。复杂表格在未核验单元格前保留原图。

主要代码：`models.py`（契约）、`geometry.py`（坐标）、`providers.py`（视觉/Paddle服务与账本）、`paddle_lines.py`（本地 Paddle 识别与旧观测读取）、`proposals.py`（事务）、`renderer.py`（g）、`pipeline.py`（闭环）、`evaluate.py`/`report.py`（验收）、`synthetic.py`/`experiments.py`（实验）。
