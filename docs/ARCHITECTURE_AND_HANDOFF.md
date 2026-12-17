# BookRecon 技术架构与交接迭代文档（v12 离散书级样式表 L4 + 反拉伸原生 PDF 引擎）

> 历史版本记录。当前工作台、重建入口和评测分组见 [多模态重建与验收](./SEMANTIC_RECONSTRUCTION.md)。

> **最后更新**：2026-12-04  
> **适用对象**：接手本项目的算法/工程研发人员  
> **定位**：基于多模态视觉反馈的扫描书籍版式反演与 1:1 高保真重建系统（默认 `--engine facsimile` **v12 L4 离散书级样式表 + 反拉伸原生 PDF 引擎**：以 `BookStyleSheet` 锁定全书离散字号/字族/句号拓扑，彻底消除逐行字号漂移与缺字强拉伸；上游单行隔离 `LocalVL` 数学提升 + 2D `matchTemplate` 西文/数学字体检索 + **300-DPI 零膨胀严格评测与 `configs/sample-splits.json` 冻结测试集**）

---

## 1. 路线演进：v12 从“逐行描摹”转向真正 L4 离散样式表（`--engine facsimile`）

针对 v11 在 `results/runs/v11-residual-abs/linalg/` 暴露出的 6 项根因缺陷（无全书样式表导致正文 `7.14–11.98pt` 漂移、RapidOCR 缺 `$...$` 公式降级为 `U1++Um`、跨栏跨行 VL 裁剪产生重叠乱码、缺字拉伸掩盖内容错误、`lattice.py` 写死 `"." → "。"` 且西文硬编码 Termes、144-DPI 3×3 膨胀评测失敏与冻结测试集弃用），**v12 完成 6 项架构级重构**：

1. **真正 L4 离散书级样式表（`facsimile/stylesheet.py` + `book.stylesheet.json`）**：
   - 全书锁定 9 个离散命名样式（`body` / `heading_1` / `heading_2` / `theorem_head` / `caption` / `sidebar` / `footnote` / `header` / `mono`），字号严格吸附至标准中文离散字号阶梯（`DISCRETE_SIZE_LADDER`），全书正文唯一字号（`distinct_body_sizes = 1`、`body_size_cv = 0.0`），并在 `book.native.json` 每个字形桶强制标注 `style_id`（`style_token_coverage = 1.0`）；
   - `abs_font.py` 受样式表约束，仅允许在 `body` 行内做前导粗黑词或高置信度整行提权，禁止跨行随机跳字族。
2. **反拉伸自然排版与非重叠防撞守卫（`facsimile/native_renderer.py` + `line_fitter.py`）**：
   - 彻底删除 `ratio = target_w / span_now` 缺字拉伸；仅在真正满栏齐行（`0.88 <= nat_w/target_w <= 1.08` 且行宽 `>= 0.42 * pw`）允许微小字距微调 `[-0.04em, +0.08em]`，否则严格 `gap_delta = 0.0`；逐字水平 Viterbi 位移收紧至 `±1.2pt`；
   - `_tighten_bbox_to_ink` 在跨栏竖线切分后自动剥离邻行 1–2px 边缘串墨；`register_lines_subpixel` 垂直偏移上限 `±2.5pt` 并带邻行防碰撞拒绝守卫。
3. **上游单行隔离 `LocalVL` 公式提升与重复行去重（`facsimile/residual_healer.py`）**：
   - `_crop_single_row_isolated` 通过 1D 水平投影仅保留目标单行墨迹带、将其余上下行像素涂白，从源头杜绝跨行/跨栏 VL 幻觉；
   - 初始渲染前先执行 `deduplicate_overlapping_lines` 与 `promote_math_lines_via_local_vl`，将含未格式化数学表达式的正文行提前升格为纯矢量公式。
4. **纯 2D 句号拓扑反演与去硬编码（`content/lattice.py` + `stylesheet.py`）**：
   - 移除 `HALF_TO_FULL_PUNCT` 中写死的 `".": "。"`；通过 2D 连通域内洞拓扑（欧拉数 0 空心环 `。` vs 欧拉数 1 实心点 `．`）自动判定全书句号体系（理工科 `．` / 人文社科 `。`），并将误入 `$...$` 尾部的中文句号提取规范化，同时保留小数点 `3.14`。
5. **TeX Live `Latin Modern` / `NewComputerModern` 入库与正文 `matchTemplate` 字体检索（`glyphs/font_catalog.py` + `native_renderer.py`）**：
   - 纳入 TeX Live 2026 `lm` / `lm-math` 与 `NewComputerModern` 完整西文/数学配对；通过避开粗黑定理标题的正文数字/函数名 2D `matchTemplate` + 墨量密度匹配离线优选西文/数学字族；修复 `_find_static_otf_in_dirs` 屏蔽 `keyboard/initials/math/symbols` 专用字面（杜绝 `LibertinusKeyboard` 误匹配）。
6. **零容差 300-DPI 严格评测套件（`bench/strict_eval.py`）与冻结测试集回归**：
   - 新增 300-DPI 0-膨胀 `strict_ink_iou_300`、1px（`0.24pt`）`strict_f1_1px_300`、灰度 Huber 残差、`distinct_body_sizes`、`body_size_cv`、`style_token_coverage`、`max_cjk_body_gap_em`、`pdfplumber` 字符重叠碰撞（`IoU >= 0.22` 或小框覆盖 `>= 35%`）、裸 LaTeX 泄漏与句号统计；
   - 恢复 `configs/sample-splits.json` 冻结未见测试集评测，禁止仅在 dev 页自夸。

### v11 → v12 300-DPI 零容差严格评测实测（含 `configs/sample-splits.json` 冻结未见测试集）

| 评测集 / 版本 | 页码（冻结集来源） | `strict_iou@300` (0膨胀) | `strict_f1_1px@300` | `huber_loss` | `body字号数 / CV` | `max_gap(em)` | `字符碰撞` | `句号 (。 / ． / .)` | 西文/数学字族 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`linalg` v11 基线** | `p30,85,145,225` | `0.2883` | `0.6327` | `0.00450` | `25` (`7.14–11.98pt`, `CV 0.098`) | `1.426` | `24` | `31 / 1 / 29` | Termes (硬编码) |
| **`linalg` v12 实测** | `p30,85,145,225` | **`0.3218`** | **`0.6626`** | **`0.00415`** | **`1`** (`10.5pt`, **`CV 0.0`**) | **`1.099`** | **`3`** | **`0 / 58 / 2`** | `XITS / XITS Math` |
| **《当兵》冻结测试集 v12** | `p50,100,200,450` (`social.test`) | **`0.3674`** (`p450: 0.4592`) | **`0.7509`** (`p450: 0.8506`) | `0.00470` | **`1`** (`10.0pt`, **`CV 0.0`**) | **`1.100`** | `8` (`p450: 0`) | **`40 / 0 / 0`** | `XITS / XITS Math` |
| **《高等数学》冻结测试集 v12** | `p40,70,300,400` (`math.test`) | `0.2176` (`p40: 0.2626`) | `0.5160` (`p40: 0.5986`) | **`0.00334`** | **`1`** (`10.5pt`, **`CV 0.0`**) | `1.800` (`p40/300/400 <= 1.09`) | `27` (`p70: 18`) | **`0 / 21 / 1`** | `Libertinus Serif / Math` |

> **诚实局限标注（冻结未见测试集暴露出的待继续攻关点）**：
> - 所有 3 套评测均达成 `style_token_coverage = 1.0`、`distinct_body_sizes = 1`、`body_size_cv = 0.0`、`raw_latex_leaks = 0`、`garbled_math_hits = 0`、`image_xobjects = 0`；
> - 在高密度行内分式/极限页面（如《高等数学》冻结页 `p0070`）上，上游行检测与 `LocalVL` 仍会出现局部行内公式过宽右截断、行内分式与下一行碰撞（`p0070` 占全书 27 处碰撞中的 18 处）以及少量多行公式漏检（`p0300` 末尾行），这是下一阶段升级布局与多行公式检测的首要靶点。

| 引擎选项 | 架构定位 | 适用场景 | 优势与权衡 |
| :--- | :--- | :--- | :--- |
| `--engine facsimile` (**v11 Native PDF 默认主引擎**) | **Native PDF 逐字 Viterbi DP + Analysis-by-Synthesis 定字族 + 红蓝残差驱动本地 VL 自愈** | **任意未见出版社的灯箱叠放 1:1 高保真复刻**（真实书 `row 0.94–0.99`、`iou 0.74–0.87`、`ov=0`，100% 可搜索矢量 PDF + 300-DPI 规范标量图） | 从源头解决 OCR 崩公式、手工阈值猜字体与跨栏串行，零书目硬编码；保留 `backend="typst"` 供对比 |
| `--engine open` (**v8 开放版式流式模式**) | 多模态字体仲裁 + `BookDesignBlueprint` + 单参数 `components.typ` + 300-DPI 闭环精修 | 需要**流式段落级再编辑**且覆盖任意未见出版社/组件版式 | 真正跨出版社语义化可再编辑、99.8%+ 汉字召回、0 溢页；流式垂直坐标为近似对齐 |
| `--engine typst` (**v6 像素锚定 Harness**) | 帧锚定 Typst + `BookDesignSystem` + 独立 Critic 闭环 | 标准教材/人文专著的段级锚定复刻（`row_corr 0.90–0.97`、严格 0 溢页、可纯离线） | 段级可编辑 + 高垂直对齐；对未见装饰组件依赖通用 IR |
| `--engine tex` (**v4 XeLaTeX**) | 声明式 `ctexbook` + XeLaTeX 流式母版 | 需要交付传统 LaTeX 稿件再编辑出版 | 生态通用、易改稿；编译较慢（~3s/页） |

```mermaid
flowchart TD
    A["原扫描书籍 PDF"] --> B["S2/S3/S4 亚像素测绘 + 44款字库检索 (精准命中 FZSSK--GBK1-0)"]
    A --> C["S5 PaddleOCR/VL 初稿传感 + 真矢量图表重建 (nontext/)"]
    B --> D["① BookDesignSystem (harness/design_system.py)<br/>测绘离散字号 + 1次 MLLM Design Director (含300DPI角色样张)<br/>锁定全书唯一命名 Style Token 表，禁止单块漂移"]
    C --> E["RichBookIR + 全书强制 Token 绑定 + Typst 0.15 精密编译 (~120ms/页)"]
    D --> E
    E --> F["② Deterministic Verifier Suite (harness/verifiers.py, 10ms)<br/>pdfplumber 词框真实碰撞 / Style Purity / 编号跳号 / 裸LaTeX泄漏 / 红蓝像素Diff"]
    F --> G["③ Independent Visual QA Critic (harness/critic.py, Generator != Judge)<br/>审阅 [原扫 | 带[Fxx]标注渲染 | 红蓝Diff] 三联图 -> 输出 P0/P1/P2 DefectReport[]"]
    G --> H["④ Bounded Repair Agent (harness/agent.py, <=3轮)<br/>300-DPI 缺陷带主动放大 -> 类型化 AST Patch Ops -> 重绑 DesignSystem -> 多维原子门禁"]
    H -->|"存在P0/P1且未达预算"| F
    H --> I["⑤ 交付与可观测产物<br/>book.typ / book.pdf (images=0) / design_system.json / harness_report.json / trace.jsonl / compare-p*.png / diff-p*.png"]
```

---

## 2. 仓库目录与精简后的核心模块地图

本次交接已清理掉 **42 个废弃的 v1 原型源码文件与 23 个旧版单测（共 856 KB）**，当前 `src/bookrecon/` 仅保留清晰、正交的 v2/v3 活跃模块：

```text
src/bookrecon/
├── cli.py                     # 统一 CLI 入口 (doctor / measure / spec / fonts / decode / compile / refine / v2-run / bench / bench-ablation)
├── v2_pipeline.py             # 端到端一键总编排 (S0->S9 + Stage-A + Stage-B book.tex 视觉闭环)
├── config.py                  # ReconstructionConfig / VLMConfig / OCRConfig（凭据只从环境变量读取）
├── program.py                 # 核心 Pydantic 契约 (BookMeasurement / BookSpecV2 / DegradationParams / BookProgram / GeometryField)
├── local_vl.py                # 本地 PaddleOCR-VL-1.6 推理与内容哈希缓存封装
├── math_validate.py           # 独立 LaTeX 数学白名单/括号/环境静态校验器（无 TeX 执行）
├── util.py                    # 通用工具（哈希、JSON 读写、页码解析、外部工具探测）
│
├── measure/                   # [S2] 全分辨率亚像素测绘
│   ├── subpixel.py            # 纠偏、FFT/自相关字距周期、行距、奇偶页版心
│   └── cluster.py             # 多样式聚类（区分正文与次级字号簇）
│
├── spec/                      # [S3 & Stage-A] 离散出版规格与全书层级反演
│   ├── tables.py              # 中文标准字号表（初号~八号/pt）、开本表、先验权重
│   ├── invert.py              # 贝叶斯离散出版规格反演（字号/行距/网格/DPI）
│   └── hierarchy.py           # Stage-A 全书层级反演：4级标题 + 正文/小号正文(small_body)/引文(quote)/脚注/页眉，含笔画物理(fill, V/H, Sobel斜度)与粗精两段S4检索
│
├── glyphs/                    # [S4 + v8] 71族多语种字库目录、字形图谱与多模态视觉字体仲裁
│   ├── atlas.py               # 4x 多实例超分字形图谱（Huber 鲁棒对齐 + 离群字标记）
│   ├── retrieve.py            # 52 款简体中文书刊字体自动发现 + SDF/PSF 退化域联合打分
│   ├── font_catalog.py        # v8 71族多语种目录(CJK/Latin/12款OpenType Math) + 20pt对照样张 + MLLM视觉字体仲裁
│   └── reconstruct.py         # 缺库字形轮廓矢量化重建 .ttf 字体
│
├── content/                   # [S5] 物理行组装、行内视觉样式与解码
│   ├── decoder.py             # PP-DocLayoutV3 块级锚定 + PP-OCRv6 坐标 + PaddleOCR-VL-1.6 懒加载数学识别 + 块内均一性行距吸附
│   ├── inline_visual.py       # 像素级波浪线(\uwave)检测（去趋势质心振荡）+ 显式水平宽空距保留
│   └── lattice.py             # 退化域格位多候选打分与全半角标点上下文修正
│
├── nontext/                   # 通用非文本检测与真矢量重建
│   ├── layout.py              # PP-DocLayoutV3 (ONNX 25类版面检测，0.27s/页)
│   ├── detect.py              # 表格样式探测(full_grid/open_sides/booktabs)与矢量图/照片物理判别
│   └── reconstruct.py         # OTSL->比例列 tabularx + 连通域安全图文分离矢量PDF + 可选MLLM TikZ + 照片增强
│
├── facsimile/                 # [v12 Tier-B L4 离散样式表 + 反拉伸 Native PDF 引擎 (`--engine facsimile`)]
│   ├── stylesheet.py          # v12 核心：BookStyleSheet (9个离散命名样式) + 纯2D句号内洞拓扑(．/。) + 强制全书样式表绑定
│   ├── layers.py              # Layer 0 底纹矩形(含圆角) + Layer 1 参数化H/V矢量线(竖线脱离文字盒防抹除) + QED实心块 + 真表/公式卡物理判别
│   ├── line_fitter.py         # 1D投影空隙切分 + 竖线屏障主行带隔离 + 邻行防重叠注册守卫
│   ├── abs_font.py            # 纸面墨量增益自校准 + 受样式表约束的 Analysis-by-Synthesis 多态字体切换 Viterbi DP
│   ├── residual_healer.py     # v12 核心：单行隔离掩码裁剪 + 重复行去重 + 上游 LocalVL 公式提升 + 红蓝残差驱动自愈与逐行原子像素门禁
│   ├── native_renderer.py     # v12 核心：NativeFontBank(屏蔽Keyboard专用字面) + 反拉伸自然字距 + ±1.2pt Viterbi + style_id 标注 + 双层数学 Form XObject
│   └── engine.py              # Stage 0字体仲裁 -> BookStyleSheet 构建 -> Stage 1四层提取 -> 上游VL提升 -> Native PDF 渲染与交付
│
├── harness/                   # [v6/v8 Agent Harness 闭环] 样式契约 + 机械验证器 + 独立视觉评审 + 工具驱动修复代理 + v8 开放版式AI编排
│   ├── design_system.py       # BookDesignSystem / StyleToken：全书离散命名样式表 + 1次 MLLM Design Director + 强制 Token 绑定
│   ├── verifiers.py           # 10ms 机械验证器组：pdfplumber 词框物理重叠 / 样式纯度 / 编号跳号 / 裸LaTeX泄漏 / 红蓝Diff图
│   ├── critic.py              # 独立 Visual QA Critic（Generator != Judge）：三联差异评审输出结构化 P0/P1/P2 DefectReport[]
│   ├── agent.py               # v6 有界修复代理闭环（300-DPI 缺陷放大 -> AST Patch Ops -> 级联防碰撞推排 -> 多维门禁 + trace.jsonl）
│   └── open_composer.py       # v7 开放版式 AI Typst 编排器（--engine open）：书级 components.typ 自动合成 + 原生流式 Typst 迭代 + 漏行/裸$验证器
│
├── typst_engine/              # [Typst 0.15 精密渲染内核] 书级全局规则 + 帧锚定 IR + 零位图极速编译
│   ├── rules.py               # BookGlobalRules / BookFolioSpec：跨页等差页码反演 + 印刷页奇偶镜像 + 1次书级MLLM全局版式仲裁
│   ├── prose_norm.py          # 段级出版标点与行内数学规整（中文全角括号配对、OCR 笔误清理、理工科行内符号升格 $...$）
│   ├── ir.py                  # RichBookIR / RichFrame / 先合段后纯汉字方块物理定字族 / 绕排挖空 / 2D去重防碰撞
│   ├── math_conv.py           # 递归 LaTeX 数学 -> Typst 数学转换器（分式/cases/underbrace/汉字加引号/括号自配平）
│   ├── emitter.py             # 帧锚定 book.typ 发射器（显式 #par 首行缩进 + 0.85×行盒行距 / 基线齐平纯矢量 #uwave / 零位图极速编译）
│   └── surgery.py             # v5 兼容单块离线/视觉校准模块
│
├── tex/                       # [可选 XeLaTeX 后端] 声明式母版、MLLM 开放编排与视觉闭环（--engine tex）
│   ├── template.py            # BookTemplate（全书锁定几何、4级标题、页眉、页码、脚注、引文、小号正文）
│   ├── semantic.py            # BookProgram -> 零坐标 SemanticBook AST
│   ├── emitter.py             # 锁定导言区（重定义 \normalsize + \raggedbottom + 安全宏包池）-> book.tex & XeLaTeX 编译验证
│   ├── mllm_composer.py       # MLLM 开放式单页 LaTeX 编排器 + 安全清洗 + 汉字召回门禁 + 编译自愈
│   └── feedback.py            # 双层视觉反馈闭环（配准残差/溢出检测/三联图/模板修订/MLLM结构接管）
│
├── forward/                   # [S8 & S7] 前向退化与低频几何形变模型
├── loop/                      # [S9] MDL 门控残差归因（供兼容原生后端与消融实验）
├── typeset/                   # [S6] 兼容原生 HarfBuzz 排版后端 + clreq 标点挤压规则
├── native_*.py / fonts.py / models.py  # 底层嵌入式 OpenType PDF 写入与塑形原语（供图内真矢量文字与原生后端复用）
└── bench/                     # BRB-v0 第三方 XeLaTeX 真值合成基准与 A1-A6 消融矩阵
```

其他顶层目录：
- `fonts/`：项目本地扩充字库目录（优先扫描，放入任意静态 `.ttf/.otf/.ttc` 即自动加入候选池）。
- `configs/`：`vision-probe.yaml`（DeepSeek 多模态配置示例）、`probe.yaml`。
- `models/PaddleOCR-VL-1.6/`：本地 `PaddleOCR-VL-1.6` 权重（通过 `LocalVL` 懒加载，含磁盘缓存）。
- `tests/`：13 个全绿测试套件（覆盖 S2–S9、BRB、非文本、像素 `\uwave`、CLI、原生 PDF 写入与端到端闭环）。

---

## 3. 关键算法与工程细节（避坑指南）

### 3.1 44 款简体中文书刊候选字库与字体反演
- **自动扫描源**（[retrieve.py](file:///Users/ylvsfver/Code/基于多模态视觉反馈的扫描书籍版式反演与保真重建/src/bookrecon/glyphs/retrieve.py#L20-L60)）：`fonts/` → `~/Library/Fonts` → `/Library/Fonts` → TeX Live `fandol` / `lxgw-fonts` / `arphic-ttf` → macOS `/System/Library/AssetsV2/com_apple_MobileAsset_Font8` → 系统 `Songti.ttc` / `STHeiti`。
- **简体去噪**：以 19 个简体 GB2312 探针字（`的一是不了在人有我这为国华农军实经学顾虑`）自动剔除日文/韩文/Big5 繁体字体，跳过 `Arial`/`Screen`/`BiauKai`/艺术字，当前稳定发现 **44 款静态书刊字体**（宋体 14、黑体 16、楷体 10、仿宋 4）。
- **前向退化域匹配 + 物理 Em 尺度校准 + 正文字重先验（v4 重大升级）**：
  - 自动由观测字形墨迹高度与字心距比值 `obs_h_ratio = median(obs_ink_h) / pitch` 推断全书共享字距 `estimated_tracking_em`（解决方正书版常见 `+6%~+11%` 正向字距导致所有宋体渲染偏大、IoU 暴跌并误选小字面仿宋/楷体的根本物理缺陷），并结合 **2 阶段粗筛精排（Top-14）** 提速 3×；
  - 对连续正文层级（`body/quote/small_body/footnote`）施加非对称墨迹扩散物理先验（惩罚依赖负向 `delta_px` 腐蚀变瘦的粗体）+ Regular 字重先验 + 固有墨量过载惩罚（标题层级完全放开字重）。
  - **实测跃升**：两部真书（《当兵》与《高等数学》）均在零人工提示下精确命中国标正文字体 **`FZSSK--GBK1-0`（方正书宋 Regular）**，且 **`library_hit = True`**（`《高数》` IoU `0.526 → 0.762`, NCC `0.809 → 0.958`, margin `+0.036`；`《当兵》` IoU `0.631 → 0.777`, NCC `0.900 → 0.948`, margin `+0.053`）。
- **Stage-A 逐层级防混池与全书统一版心框（[hierarchy.py](file:///Users/ylvsfver/Code/基于多模态视觉反馈的扫描书籍版式反演与保真重建/src/bookrecon/spec/hierarchy.py)）**：
  - 标题拆为 4 级（`chapter` `第X章` / `section` `第X节` / `subsection` `一、二、` / `subsubsection` `1. (1)`），避免宋体节题与黑体一级标题混池；
  - 用 **汉字水平字心距（CJK horizontal pitch）** 无监督发现齐左小号正文 `small_body` 与真跨行缩进 `quote`（要求实际发生跨行折返缩进，避免将连续短单行段误判为引文）；
  - Stage-A 直接在多页采样上统计并锁死全书统一的垂直版心框（`margin_top_bp` / `margin_bottom_bp` / `headsep_bp` / `footskip_bp`，自动剔除半空白章首页与短尾页），确保单页抽测与整书导出拥有 **100% 一致的页边距**。

### 3.2 纯 PaddleOCR 识别、2D 离线行带排版与宽表/图文重构
- **版面与 2D 行带阅读顺序**：`PP-DocLayoutV3` 负责切分表格、插图、多行独立公式（`\begin{cases}` 整块送 VL）、标题与段落边界；[decoder.py](file:///Users/ylvsfver/Code/基于多模态视觉反馈的扫描书籍版式反演与保真重建/src/bookrecon/content/decoder.py) 与 [semantic.py](file:///Users/ylvsfver/Code/基于多模态视觉反馈的扫描书籍版式反演与保真重建/src/bookrecon/tex/semantic.py) 采用 **2D 行带聚类（Row-Banded Sorting）**（垂直重叠 `>= 35%` 或基线差 `<= 0.45*body_pt` 归入同行带并严格按 `x0` 从左到右排序），根治扫描微斜导致 `(1)/(2)` 左右颠倒问题。
- **离线 2D `grid_row` 与公式 `\tag{...}` 自动挂载**：无需任何外部 API，`semantic.py` + `emitter.py` 即可自动识别同行带右对齐公式编号 `(3-2)`/`(1-4)` 并挂载为 `\tag{...}`，将并排多栏小题/公式自动聚合为 `SemanticBlock(kind="grid_row")` 并合入 `bookgrid` 输出；同时无横线页仅在存在显式脚注标号（`①–⑳`）时才进入脚注区，且脚注正文支持行内 `$...$` 数学公式渲染。
- **宽表与列对齐反演**（[reconstruct.py](file:///Users/ylvsfver/Code/基于多模态视觉反馈的扫描书籍版式反演与保真重建/src/bookrecon/nontext/reconstruct.py)）：
  - 基于列框内墨迹左右留白自动推断每列对齐方式（`L` 左对齐 / `Y` 居中 / `R` 右对齐）；
  - 针对 8–20 列高密度统计宽表，按列数动态压缩 `\tabcolsep` 与表内字号，融合内容长度加权分配列宽，并将 `\multirow` 统一改为 `=` 列宽继承 + 竖排跨行表头自动行高撑开（`\\[<extra>bp]`），彻底消除多级竖排表头碰撞与溢页。
- **图文分离真矢量插图**：支持多字汉字标签与严格游离（零连通域突出）的多字符 ASCII/数学标签提取并重排为可搜索 OpenType 矢量文字，坐标轴与曲线零破坏。
- **像素级 `\uwave` 检测**（[inline_visual.py](file:///Users/ylvsfver/Code/基于多模态视觉反馈的扫描书籍版式反演与保真重建/src/bookrecon/content/inline_visual.py)）：直接截取每行基线下方 `[line_bot-1, line_bot+0.44*pitch]` 墨迹带，以去趋势垂向质心过零次数 `>= 3` 判定波浪线并跨行合并。

### 3.3 声明式 `book.tex` 的排版纪律（重要避坑记录！）
在 [emitter.py](file:///Users/ylvsfver/Code/基于多模态视觉反馈的扫描书籍版式反演与保真重建/src/bookrecon/tex/emitter.py#L356-L405) 中已经固化了 5 条血泪教训，后续迭代**切勿破坏**：
1. **必须用 `\renewcommand{\normalsize}` 锁死字号、行距与 `\abovedisplayskip/\belowdisplayskip`**：LaTeX 在 `\begin{document}` 或表格/公式环境调用 `\normalsize` 时会覆写导言区散落的 `\setlength{\abovedisplayskip}` 与 `\fontsize`，不重定义 `\normalsize` 会导致公式上下被拉成巨大的 `10pt` 且行距回弹。
2. **必须全局启用 `\raggedbottom`**：`ctexbook` 在 `twoside` 模式下默认 `\flushbottom`，会随机拉伸公式与段间弹性胶水，破坏全页均匀行距。
3. **禁止在 `\[ ... \]` 前输出空行**：LaTeX 会把空行解析为额外空段，凭空多加一整行 `\baselineskip`。
4. **必须设置 `\lineskiplimit=1.5bp` 与 `\lineskip=2.5bp`**，且 `bookgrid` 保持 `\extrarowheight=1.5bp` + `\arraystretch=1.30`，防止行内积分/分式或双栏小题垂直碰撞。
5. **脚注标号前必须加 `\nobreak`**：防止 `①` 在行末单独折成孤行。

### 3.4 MLLM 开放式编排、精准页码追踪与容错闭环
- `deepseek-flash` 默认开启 reasoning mode，若 `max_tokens` 较小会全部消耗在 `reasoning_content` 导致 `content` 为空；项目中所有 VLM 调用已统一发送 `"thinking": {"type": vlm_config.thinking_mode or "disabled"}`（见 [mllm_composer.py](file:///Users/ylvsfver/Code/基于多模态视觉反馈的扫描书籍版式反演与保真重建/src/bookrecon/tex/mllm_composer.py#L97-L108)）。
- **XeLaTeX 精确页码映射（`@@BOOKRECON_SRC` / `@@BOOKRECON_SHIPOUT`）**：通过 LaTeX2e `\AddToHook{shipout/after}` 在编译日志中精确记录每个源页对应的物理 PDF 页索引列表 `source_page_map`（[emitter.py](file:///Users/ylvsfver/Code/基于多模态视觉反馈的扫描书籍版式反演与保真重建/src/bookrecon/tex/emitter.py)），彻底杜绝多页编译中某页溢出导致后续所有页图像错位比对的问题，并精准定位唯一溢页源页。
- **5 道安全/保真/容错门禁**：
  1. 危险指令清洗 + 自动剥离 `\[ ... \]` 前误插空行（防止 LLM 习惯性空行凭空引入 `+15bp` 空段）；
  2. CJK 字符召回率 `>= 0.85`（覆盖正文、表格、图题、`grid_row` 与脚注）；
  3. XeLaTeX `-no-shell-escape` 编译 + 单轮语法自愈 + **逐页故障隔离（Fault-Isolated Commit）**（单页编译异常仅回滚该页，绝不丢弃同批次其它已成功的 MLLM 页）；
  4. 多维视觉诊断指标（`row_corr` / `col_corr` / `ink_iou` / 自相关行距比 `leading_ratio` / 墨量字重比 `ink_mass_ratio` / 最差水平带相关 `worst_band_corr` / 单页溢出数 `page_overflow`）；
  5. 客观目标函数 `J = 0.45*row_corr + 0.25*col_corr + 0.30*ink_iou - 0.55*overflow` 门控验收。

---

## 4. 环境配置、CLI 用法与外部 API 接入

### 4.1 依赖与环境检查
- 环境要求：Python 3.12（`.venv`）、TeX Live 2026（`/Library/TeX/texbin/xelatex` + `pdftoppm`）、本地权重 `models/PaddleOCR-VL-1.6/model.safetensors`。
- 一键体检：
  ```bash
  .venv/bin/bookrecon doctor
  ```

### 4.2 端到端命令行运行
```bash
# 1. 纯本地离线全流程（零外部 API 费用，常规页与图/表/公式全自动）
.venv/bin/bookrecon v2-run "data/books/当兵_华北根据地农民如何走向战场.pdf" \
  --output results/runs/my-book \
  --pages 28,66

# 2. 启用外部 MLLM + v6 像素锚定 Harness（默认 --engine typst，API Key 仅通过环境变量传入）
export BOOKRECON_VLM_API_KEY="<your-key>"
.venv/bin/bookrecon v2-run "data/books/高等数学·上册 第七版 (同济大学数学系).pdf" \
  --config configs/vision-probe.yaml \
  --output results/runs/my-math \
  --pages 20,33,41,224

# 3. 启用 v9 Tier-B 物理四层灯箱 1:1 复刻引擎（--engine facsimile，零硬编码跨任意出版社 1:1 纯矢量复刻；可纯离线或配 --config 启用 MLLM 逐行精校）
.venv/bin/bookrecon v2-run "/path/to/any-new-book.pdf" \
  --engine facsimile \
  --output results/runs/my-facsimile-book \
  --pages 30,85,145,225

# 4. 启用 v8 开放版式 AI 流式 Typst 编排（--engine open，适合流式段落级再编辑）
.venv/bin/bookrecon v2-run "/path/to/any-new-book.pdf" \
  --engine open \
  --config configs/vision-probe.yaml \
  --output results/runs/my-open-book \
  --pages 30,85,115,145,225,265

# 5. 完整单元测试与代码静态检查
.venv/bin/ruff check src/ tests/
.venv/bin/pytest tests/ -q
```

---

## 5. 跨 7 类出版物验证基准（4 类全新未见模拟扫描版式 + 3 家真实扫描出版社）

### 5.0 BookRecon v9.5 Tier-B（`--engine facsimile`）全量 8 书 15 页零拟合灯箱 1:1 + 字体识别基准

使用**同一套零书目特判代码**在 **5 类全新未见版式（含真 `Source Han Serif/Sans` 与 4 图型混排专著 `arch_e`）+ 3 家真实扫描出版社（共 15 页）** 上纯离线运行（零外部 API）：**5/5 未见书目 100% 离线精准命中真实正文字体**，**15/15 页 `ov = 0`**，除 `arch_e` 主动按出版规范嵌入 3 张 300-DPI 不可矢量化标量图外其余 14 页全部 `images = 0`：

| 书目与类型 | 真实字体 → S4 离线识别 | `ov / vfig / rfig` | `row_corr` | `col_corr` | `ink_iou` | 嵌入字族与视觉亮点 | 对比图 / PDF |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `arch_a_two_col_journal`（**未见**双栏期刊） | `Source Han Serif CN` → **`Source Han Serif CN`** | `0 / 0 / 0` | **`0.8832`** | **`0.9905`** | **`0.8687`** | 真 `SourceHanSerifCN` + `SourceHanSansCN-Bold`（15pt 题名+节题）+ `SourceCodePro` | [compare](../results/runs/v9.5-fonts/unseen/arch_a_two_col_journal/facsimile_final/compare-p0001.png) · [pdf](../results/runs/v9.5-fonts/unseen/arch_a_two_col_journal/facsimile_final/book.pdf) |
| `arch_b_shaded_textbook`（**未见**灰底卡片教材） | `Source Han Serif CN` → **`Source Han Serif CN`** | `0 / 0 / 0` | **`0.9724`** | **`0.9824`** | **`0.8228`** | 真 `SourceHanSerifCN` + 13pt `SourceHanSansCN-Bold` + 行内粗黑 `【要点提示】` | [compare](../results/runs/v9.5-fonts/unseen/arch_b_shaded_textbook/facsimile_final/compare-p0001.png) · [pdf](../results/runs/v9.5-fonts/unseen/arch_b_shaded_textbook/facsimile_final/book.pdf) |
| `arch_c_fangsong_monograph`（**未见**仿宋专著） | `FZFangSong-Z02` → **`FZFangSong-Z02`** | `0 / 0 / 0` | **`0.9570`** | **`0.9898`** | **`0.9519`** | 真 `FZFSK--GBK1-0` 仿宋正文 + `SourceHanSansCN-Bold` 题记 | [compare](../results/runs/v9.5-fonts/unseen/arch_c_fangsong_monograph/facsimile_final/compare-p0001.png) · [pdf](../results/runs/v9.5-fonts/unseen/arch_c_fangsong_monograph/facsimile_final/book.pdf) |
| `arch_d_sans_handbook`（**未见**无衬线手册） | `Source Han Sans CN` → **`Source Han Sans CN`** | `0 / 0 / 0` | **`0.9119`** | **`0.9570`** | **`0.8419`** | 真 `SourceHanSansCN-Regular` 正文 + `Bold` 标题 + 页眉拆分 + $\varepsilon_0/\mu_0$ 零泄漏 | [compare](../results/runs/v9.5-fonts/unseen/arch_d_sans_handbook/facsimile_final/compare-p0001.png) · [pdf](../results/runs/v9.5-fonts/unseen/arch_d_sans_handbook/facsimile_final/book.pdf) |
| `arch_e_illustrated_monograph`（**未见**图文专著） | `Source Han Serif CN` → **`Source Han Serif CN`** | `0 / 1 / 3` | **`0.9802`** | **`0.9985`** | **`0.9397`** | 真 `SourceHanSerifCN` + 12.5pt 粗黑标题 + **4/4 图型精准分流**（RGB 热力图/去底 3D 球/半色调/纯矢量） | [compare](../results/runs/v9.5-fonts/unseen/arch_e_illustrated_monograph/facsimile_final/compare-p0001.png) · [pdf](../results/runs/v9.5-fonts/unseen/arch_e_illustrated_monograph/facsimile_final/book.pdf) |
| **社科文献**《当兵》（3 页 `p155/188/310`） | 方正书宋 → **`FZShuSong-Z01`** | `0 / 0 / 0` | **`0.9533`** | **`0.9795`** | **`0.7902`** | `p155: 0.996/0.806`, `p310: 0.997/0.826`, `p188: 0.867/0.739`；34 行真楷体（`注明`/引文）+ 粗黑表题 | [p155](../results/runs/v9.5-fonts/real/dangbing/facsimile_final/compare-p0155.png) · [p188](../results/runs/v9.5-fonts/real/dangbing/facsimile_final/compare-p0188.png) · [p310](../results/runs/v9.5-fonts/real/dangbing/facsimile_final/compare-p0310.png) |
| **图灵·人民邮电**《线性代数应该这样学》（4 页） | 方正书宋 → **`FZShuSong-Z01`** | `0 / 1 / 0` | **`0.9496`** | **`0.9490`** | **`0.7208`** | 12 处粗黑定理/节题 + 4 处行内粗黑 `证明` + 9 行楷体 + 零 `lbrace`/`\|u\|` 泄漏 | [p30](../results/runs/v9.5-fonts/real/linalg/facsimile_final/compare-p0030.png) · [p85](../results/runs/v9.5-fonts/real/linalg/facsimile_final/compare-p0085.png) · [p145](../results/runs/v9.5-fonts/real/linalg/facsimile_final/compare-p0145.png) · [p225](../results/runs/v9.5-fonts/real/linalg/facsimile_final/compare-p0225.png) |
| **高教社**《高等数学》（3 页 `p145/172/224`） | 方正书宋 → **`FZShuSong-Z01`** | `0 / 1 / 0` | **`0.9342`** | **`0.9753`** | **`0.7096`** | 粗黑 `柯西中值定理` + 楷体分析 + 4 处行内粗黑 `例1`/`例2` + `p224: 0.978/0.766` | [p145](../results/runs/v9.5-fonts/real/gaoshu/facsimile_final/compare-p0145.png) · [p172](../results/runs/v9.5-fonts/real/gaoshu/facsimile_final/compare-p0172.png) · [p224](../results/runs/v9.5-fonts/real/gaoshu/facsimile_final/compare-p0224.png) |

### 5.0a BookRecon v8（`--engine open`）零拟合泛化验证：4 类全新未见版式 + 3 家真实出版社

为严格证明不是对 3 本真书的过拟合，我们在 [unseen_layouts.py](../src/bookrecon/bench/unseen_layouts.py) 构建了 **4 类与三本真书截然不同的全新扫描出版物原型**（真实光学模糊 + 墨迹扩散 + 微倾斜 + 纸纹纯栅格扫描 PDF），与 3 家真实出版社一起运行**完全相同的 v8 代码（零书目特判）**：

#### A. 4 类全新未见版式原型（零拟合盲测）

| 未见原型 | 真实字体与陌生版式挑战 | `pgs / ov` | `cjk / bg` | `col / lit$` | AI 推断字体与蓝图亮点 | 对比图 |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `arch_a_two_col_journal` | 计算机期刊：通栏题名+灰底摘要+等宽算法盒+三线表+`- 1 -` 页码 | `1 / 0` (单页) | **`1.000 / 0.996`** | `0 / 0` | 准确识出 `bottom_center` + `full_below` + `abstract-box` + `algorithm-block` + `booktabs-table` | [compare-p0001.png](../results/runs/v8-unseen-bench/outputs/arch_a_two_col_journal/open_typst_v8_3/compare-p0001.png) |
| `arch_b_shaded_textbook` | 现代双语卡片教材：方框页眉+圆角灰底定义卡+粗左竖条 `【要点提示】`+右下页码 `87` | **`1 / 0`** | **`1.000 / 1.000`** | **`0 / 0`** | **`row=0.839, col_c=0.964, iou=0.571, vfill=0.995`**！精准还原方框页眉、圆角灰底卡与粗左竖条 | [compare-p0001.png](../results/runs/v8-unseen-bench/outputs/arch_b_shaded_textbook/open_typst_v8_2/compare-p0001.png) |
| `arch_c_fangsong_monograph` | 仿宋人文评注专著：**方正仿宋正文**+双横线题记+楷体缩进按语+短线页眉+`[ 12 ]` 页码 | **`1 / 0`** | **`1.000 / 1.000`** | **`0 / 0`** | **100% 命中 `FZFangSong-Z02` 正文** + `FZHei-B01` 标题 + `flanking_short` 页眉 + `[ 12 ]` 居中页码 | [compare-p0001.png](../results/runs/v8-unseen-bench/outputs/arch_c_fangsong_monograph/open_typst_v8_2/compare-p0001.png) |
| `arch_d_sans_handbook` | 无衬线工程手册：**思源黑体正文**+双线页眉+双栏分隔公式速查卡+灰底表头表格+`214` | **`1 / 0`** | **`1.000 / 0.981`** | **`0 / 0`** | **100% 命中 `Source Han Sans CN` 正文与标题**！原生 `#grid` 还原双栏速查卡与工程表，`ret=0` | [compare-p0001.png](../results/runs/v8-unseen-bench/outputs/arch_d_sans_handbook/open_typst_v8_3/compare-p0001.png) |

#### B. 3 家真实扫描出版社 v7 → v8.4 质变对比（全部 `images = 0, lit$ = 0, bm = 0`）

| 出版社与书目 | v7 痛点 | **v8.4 实测指标（零硬编码）** | 核心质变点 | 代表对比图 |
| :--- | :--- | :--- | :--- | :--- |
| **图灵·人民邮电**《线性代数应该这样学》（4 页 `p30/85/145/225`） | `p30`/`p85` 漏要点与公式（`cjk=0.884/0.781`），误用黑板体 `ℝ` | **`pgs=4, ov=0`, `cjk=0.999`, `bg=0.991`, `miss=0`, `lit$=0`, `bm=0`** | 识别 `TeX Gyre Termes Math + bold_upright`（实心正体 **`R/F/C`**），`p30/p85` 漏字与漏公式全部清零，`p225` `row 0.278→0.472` | [p30](../results/runs/v8-real-books-v84/linalg_v2/compare-p0030.png) · [p85(v8.3)](../results/runs/v8-real-books/linalg/compare-p0085.png) · [p145](../results/runs/v8-real-books-v84/linalg_v2/compare-p0145.png) · [p225](../results/runs/v8-real-books-v84/linalg_v2/compare-p0225.png) |
| **社科文献**《当兵》（3 页 `p155/188/310`） | 页码误放顶部页眉，碰撞误报 35 处 | **`cjk=0.998`, `col=0`（35→0）, `p155/p310 pgs=1, vfill=0.999/1.038`** | 真实印刷页奇偶性将 `150` 精准放回左下角，顶部还原短线夹居中页眉，8 条脚注完整零溢页 | [p155](../results/runs/v8-real-books-v84/dangbing/compare-p0155.png) |
| **高教社**《高等数学》（3 页 `p145/172/224`） | `components.typ` 失败，`p145/p172` 溢页为 2 页，页码误放页眉 | **`pgs=3, ov=0`（2→0）, `col=0`, `lit$=0`, `bm=0`**, `p145 row=0.455, col_c=0.942, vfill=1.008` | `components.typ` 一次编译通过，全页零溢页，自动纠正 `\(...\)` 为 Times 斜体数学，左下角 `· 130 ·` 归位 | [p145](../results/runs/v8-real-books-v84/gaoshu/compare-p0145.png) |

### 5.0b BookRecon v7 历史基线记录（`--engine open` 初版）

在不写任何单书或单版式 Python 检测代码的前提下，同一套 `open_composer.py` 在 **3 家截然不同的出版社**（人民邮电出版社·图灵数学丛书、社会科学文献出版社、高等教育出版社）共 **12 个高难度代表页** 上全自动合成各书专属 `components.typ` 并端到端生成零栅格矢量 PDF（12/12 页 `images = 0`、`lit$ = 0`）：

| 出版社与书目 | 页码与版式挑战 | `pgs` | `lit$` | `recall` | `vfill` | `ret` | 零硬编码 AI 自主还原亮点 | 对比图产物 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **图灵·人民邮电**《线性代数应该这样学》 | p30 左侧投影楷体旁注 + 双定理框 `1.39/1.40` + QED `■` + `⊕` | `1` | `0` | `0.884` | `0.83` | `0` | 自主合成左侧投影楷体盒与 `证明` 并排、`■`、$\mathbf{F}^3 = U \oplus W$（注：`1.40` 漏 2 条要点） | [compare-p0030.png](../results/runs/v7-open-ai/linalg/compare-p0030.png) |
| 《线性代数应该这样学》 | p85 3 个四边框 + 右侧预矢量化插图 | `1` | `0` | `0.781` | `0.84` | `0` | 原样复用 `#image("assets/fig-*.pdf")` 纯矢量插图 + 3 框留白 | [compare-p0085.png](../results/runs/v7-open-ai/linalg/compare-p0085.png) |
| 《线性代数应该这样学》 | **p115（未见）右侧投影楷体旁注** + `5.5 定义` + `5.4 例` | **`1`** | **`0`** | **`1.000`** | **`0.93`** | **`0`** | **1:1 惊艳还原！** 右侧投影楷体盒自然并排正文、`5.5 定义` 四边框、单行页眉 `5.A 不变子空间 103` | [compare-p0115.png](../results/runs/v7-open-ai/linalg/compare-p0115.png) |
| 《线性代数应该这样学》 | p145 顶部对话方框 + 双线 `习题 6.A` + 悬挂缩进 `1–10` | **`1`** | **`0`** | **`1.000`** | **`0.95`** | **`0`** | 顶部对话方框、双线 `习题 6.A`、1–10 悬挂缩进完整零重叠 | [compare-p0145.png](../results/runs/v7-open-ai/linalg/compare-p0145.png) |
| 《线性代数应该这样学》 | p225 双定理框 `9.16/9.17` + 3 处 QED `■` + 3×3 矩阵 | **`1`** | **`0`** | **`1.000`** | **`1.01`** | **`0`** | **1:1 惊艳还原！** 标题行内数学 `$T_{\mathbf{C}}$` / `$\lambda$` 零泄漏、3 处 `■` 与 3×3 矩阵齐整 | [compare-p0225.png](../results/runs/v7-open-ai/linalg/compare-p0225.png) |
| 《线性代数应该这样学》 | **p265（未见）双栏索引** + 子条目缩进 | **`1`** | **`0`** | **`1.000`** | **`1.00`** | **`0`** | 自主调用 `#columns(2)` 还原完整双栏索引及二级缩进，零碰撞 | [compare-p0265.png](../results/runs/v7-open-ai/linalg/compare-p0265.png) |
| **社科文献**《当兵》 | p155 密集长段 + 楷体引句 + 8 条脚注 `①–⑧` | **`1`** | **`0`** | **`0.999`** | **`1.01`** | **`0`** | `row=0.748, col_c=0.921`，完整 2em 首行缩进与 8 条脚注（注：页码落于顶部页眉） | [compare-p0155.png](../results/runs/v7-open-ai/dangbing/compare-p0155.png) |
| 《当兵》 | p188 同页 3 大统计宽表（6/13/19 列）+ 楷体注明/资料来源 | **`1`** | **`0`** | **`0.996`** | **`1.03`** | **`0`** | 原样复用全部 3 张预构建 6/13/19 列 `#table` + 楷体 `注明：` 与两处 `资料来源：`，零重叠 | [compare-p0188.png](../results/runs/v7-open-ai/dangbing/compare-p0188.png) |
| 《当兵》 | p310 密集引文段落 + 7 条脚注 `①–⑦` | **`1`** | **`0`** | **`1.000`** | **`1.02`** | **`0`** | `row=0.827, col_c=0.967, iou=0.598`，全页零漏字零溢页 | [compare-p0310.png](../results/runs/v7-open-ai/dangbing/compare-p0310.png) |
| **高教社**《高等数学》 | p224 `#uwave[分部积分公式]` + 6 组独立积分 + `例1`/`例2`/`解` | **`1`** | **`0`** | **`1.000`** | **`0.94`** | `1` | **1:1 惊艳还原！** 纯矢量波浪线、`例1`/`解`/`例2`/`解` 粗黑体、`· 209 ·` 右下角页码 | [compare-p0224.png](../results/runs/v7-open-ai/gaoshu/compare-p0224.png) |
| 《高等数学》 | p145 柯西中值定理 + 7 组推导公式 + 楷体分析 | `2` | `0` | **`1.000`** | `0.98` | `0` | 全部定理黑体与楷体分析准确，因 7 组大公式纯流式略溢出 1–2 行 | [compare-p0145.png](../results/runs/v7-open-ai/gaoshu/compare-p0145.png) |
| 《高等数学》 | p172 双分段 `cases` + 右侧绕排矢量图 `图 3-14` | `2` | `0` | **`0.993`** | `0.99` | `1` | 双 `cases` 与矢量图清晰，因图高与公式块略溢出 1 行 | [compare-p0172.png](../results/runs/v7-open-ai/gaoshu/compare-p0172.png) |

> **v7 Open-AI 交付源码、合成组件库与矢量 PDF**：
> - 《线性代数应该这样学》：[components.typ](../results/runs/v7-open-ai/linalg/components.typ) / [book.typ](../results/runs/v7-open-ai/linalg/book.typ) / [book.pdf](../results/runs/v7-open-ai/linalg/book.pdf) / [trace.jsonl](../results/runs/v7-open-ai/linalg/trace.jsonl)
> - 《当兵》：[components.typ](../results/runs/v7-open-ai/dangbing/components.typ) / [book.typ](../results/runs/v7-open-ai/dangbing/book.typ) / [book.pdf](../results/runs/v7-open-ai/dangbing/book.pdf)
> - 《高等数学》：[components.typ](../results/runs/v7-open-ai/gaoshu/components.typ) / [book.typ](../results/runs/v7-open-ai/gaoshu/book.typ) / [book.pdf](../results/runs/v7-open-ai/gaoshu/book.pdf)

### 5.1 BookRecon v6.2 Agent Harness（`--engine typst`）12 页真书全量实测（8 页核心基准 + 4 页未见盲测）

全部 **12/12 页** 均达成 **`lintP0 = 0`、`collisions = 0`、`style_purity = 1.00`、`ov = 0`、`images = 0`（100% 纯矢量可搜索 PDF）**，所有缺陷追踪与每轮修改均落盘至 `trace.jsonl` 与 `harness_report.json`：

| 书目与页码 | 页型与难点 | `lintP0` | `col` | `purity` | `criticP0 (前→后)` | `row / col_c / iou` | v6 Harness 核心修复亮点 | 对比图产物 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| 《当兵》p155 | 密集长段 + 楷体引句 + 8 脚注 | **`0`** | **`0`** | **`1.00`** | `0 → 0` (B) | `0.939 / 0.934 / 0.590` | 补全漏掉单引号 `'...'`、修 OCR 错字 `木板`/`游街`、全段与脚注统一 2em 缩进 | [compare-p0155.png](../results/runs/v6-harness/dangbing/compare-p0155.png) |
| 《当兵》p188 | 同页 3 大统计表（6/13/19 列）+ 注明/资料来源 | **`0`** | **`0`** | **`1.00`** | `3 → 4` (C) | **`0.921 / 0.956 / 0.696`** | **69.6% 像素 IoU**！`table_note` 锁定 8.0pt 统一字号与 2em 缩进，6 行注明与资料来源零碰撞 | [compare-p0188.png](../results/runs/v6-harness/dangbing/compare-p0188.png) |
| 《当兵》p310 | 密集引文段落 + 7 脚注 | **`0`** | **`0`** | **`1.00`** | `3 → 2` (C) | **`0.944 / 0.950 / 0.613`** | 修 `一二〇师`、`（地）` 全角配平，全页 `lintP0=0, lintP1=0` | [compare-p0310.png](../results/runs/v6-harness/dangbing/compare-p0310.png) |
| 《高数》p41 | 双栏习题 `(1)~(8)` + `(1)~(4)` | **`0`** (`3→0`) | **`0`** | **`1.00`** | **`5 → 2`** (C) | **`0.903 / 0.950 / 0.552`** | 自动补回缺失 `(2)`、纠偏 `(6)` 归位、`习题 1-2` 升格黑体、`{x_n}` 补下标、消除 `n↑9`、合并第 4 题 | [compare-p0041.png](../results/runs/v6-harness/gaoshu/compare-p0041.png) |
| 《高数》p145 | 柯西中值定理 + 楷体分析 + `\tag{1-4}` | **`0`** | **`0`** | **`1.00`** | `1 → 3` (C) | **`0.971 / 0.960 / 0.618`** | **5 行定理全黑体 + 7 行分析全 10.5pt 楷体**，行内变量全部斜体数学 | [compare-p0145.png](../results/runs/v6-harness/gaoshu/compare-p0145.png) |
| 《高数》p172 | 双分段 `cases` + 绕排矢量图 `图 3-14` | **`0`** (`2→0`) | **`0`** | **`1.00`** | **`3 → 2`** (C) | `0.718 / 0.887 / 0.470` | `图 3-14` 从正文剥离居中于图下、双 `cases` 零裸语法泄漏、两处 `解` 均黑体加宽距 | [compare-p0172.png](../results/runs/v6-harness/gaoshu/compare-p0172.png) |
| 《高数》p198 | `总习题三` 13.–20. + 极限分式 | **`0`** | **`0`** | **`1.00`** | `2 → 2` (C) | **`0.941 / 0.905 / 0.611`** | 全页习题统一 `exercise` Token 字号、修复 `*18. 设 f''(x_0)`、全变量斜体数学 | [compare-p0198.png](../results/runs/v6-harness/gaoshu/compare-p0198.png) |
| 《高数》p224 | `#uwave` + 分部积分 + `例1`/`例2`/`解` | **`0`** | **`0`** | **`1.00`** | **`3 → 1`** (C) | **`0.961 / 0.962 / 0.597`** | 补回 `$\int u'v\mathrm{d}x$`、两处 `解` 黑体加宽距、`$u$/$\mathrm{d}v$` 全斜体、`(2)` 从 `display_math` 升格 `prose` | [compare-p0224.png](../results/runs/v6-harness/gaoshu/compare-p0224.png) |
| 《当兵》p220（盲测） | 宋体正文 + 3 段缩进楷体引文 + 3 脚注 | **`0`** (`1→0`) | **`0`** | **`1.00`** | **`2 → 0` (B)** | **`0.834 / 0.884 / 0.558`** | 全页 `lintP0=0, lintP1=0, criticP0=0`！3 段 `kaiti_quote` 精确 2em+2em 缩进 | [compare-p0220.png](../results/runs/v6-harness/blind_dangbing/compare-p0220.png) |
| 《当兵》p360（盲测） | 整页 4 列密集长段落 `续表` + 资料来源 | **`0`** | **`0`** | **`1.00`** | `2 → 2` (C) | `0.382 / 0.913 / 0.384` | `table_note` 锁定 8.0pt 使底部 7 行 `资料来源` 与页码 `355` 彻底零碰撞 | [compare-p0360.png](../results/runs/v6-harness/blind_dangbing/compare-p0360.png) |
| 《高数》p95（盲测） | 6 处 `#uwave` + 黑体节题 + 绕排图 `图 2-3` | **`0`** (`4→0`) | **`0`** (`4→0`) | **`1.00`** | **`3 → 1`** (C) | `0.780 / 0.965 / 0.519` | 6 处纯矢量波浪线 + `三、导数的几何意义` 黑体 + `图 2-3` 居中 + 4 处重叠全部清零 | [compare-p0095.png](../results/runs/v6-harness/blind_gaoshu/compare-p0095.png) |
| 《高数》p280（盲测） | 7 组反常积分 + 3 组 `例`/`解` | **`0`** | **`0`** | **`1.00`** | **`2 → 1`** (C) | **`0.897 / 0.957 / 0.588`** | 主动补回漏检积分 `$\int_a^{+\infty} f(x)\mathrm{d}x$`、三处 `解 由于` 全部黑体加宽距 | [compare-p0280.png](../results/runs/v6-harness/blind_gaoshu/compare-p0280.png) |

> **v6.2 交付源码、矢量 PDF 与 Harness 可观测日志**：
> - 《当兵》：[book.typ](../results/runs/v6-harness/dangbing/book.typ) / [book.pdf](../results/runs/v6-harness/dangbing/book.pdf) / [trace.jsonl](../results/runs/v6-harness/dangbing/trace.jsonl)（盲测：[blind_dangbing/book.pdf](../results/runs/v6-harness/blind_dangbing/book.pdf)）
> - 《高数》：[book.typ](../results/runs/v6-harness/gaoshu/book.typ) / [book.pdf](../results/runs/v6-harness/gaoshu/book.pdf) / [trace.jsonl](../results/runs/v6-harness/gaoshu/trace.jsonl)（盲测：[blind_gaoshu/book.pdf](../results/runs/v6-harness/blind_gaoshu/book.pdf)）

### 5.2 v5.5 历史对比（无 Agent Harness 基线）

全部 **12/12 页（8 页核心基准 + 4 页全新未见盲测）** 均达成 **`ov = 0`、`images = 0`（100% 纯矢量可搜索 PDF）**；《当兵》3 页核心均值从 v5.4 `row=0.809 / iou=0.541` 跃升至 **`row=0.926 / iou=0.654`**，《高等数学》5 页核心均值从 v5.4 `row=0.873 / iou=0.553` 跃升至 **`row=0.927 / iou=0.584`**：

| 书目与测试页 | 页型与结构难点 | v5.4 (`row / iou`) | **v5.5 最终 (`row / col / iou`)** | `vfill / lead_r` | 核心视觉突破 | 对比图产物 |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| 《当兵》p155 | 密集人文长段 + 楷体引句 + 8 条脚注 `①–⑧` | `0.752 / 0.494` | **`0.938 / 0.947 / 0.637`** | `0.93 / 0.97` | 显式 `#par` 全段/脚注 2em 首行缩进恢复 + `150` 印刷页奇偶左下角页码 | [compare-p0155.png](../results/runs/v5-typst/dangbing_v5/surgery/compare-p0155.png) |
| 《当兵》p188 | 同页 3 大统计表（6/13/19 列多级竖排表头）+ 楷体表注 | `0.824 / 0.611` | **`0.895 / 0.950 / 0.686`** | **`1.00 / 1.03`** | **68.6% 像素 IoU**！6/13/19 列精确比例表 + 楷体注明/资料来源 2em 首行缩进 + `183` 右下角页码 | [compare-p0188.png](../results/runs/v5-typst/dangbing_v5/surgery/compare-p0188.png) |
| 《当兵》p310 | 密集引文段落 + 7 条页底脚注 `①–⑦` | `0.852 / 0.517` | **`0.946 / 0.960 / 0.639`** | **`0.98 / 1.03`** | 全段与 7 条脚注精准 2em 首行缩进 + 解耦两轮校准 + `305` 右下角页码 | [compare-p0310.png](../results/runs/v5-typst/dangbing_v5/surgery/compare-p0310.png) |
| 《高数》p41 | 双栏并排习题 `(1)~(8)` + `(1)~(4)` + `\underbrace` | `0.851 / 0.499` | **`0.907 / 0.917 / 0.525`** | **`1.00 / 1.03`** | `· 26 ·` 印刷页偶页左下角对称页码 + 消除 `(3)` 误翻楷体 + `习题 1-2` 12pt 黑体 | [compare-p0041.png](../results/runs/v5-typst/gaoshu_v5/surgery/compare-p0041.png) |
| 《高数》p145 | 7 组参数方程/柯西中值定理 + `\tag{1-4}` + 楷体分析 | `0.918 / 0.586` | **`0.974 / 0.971 / 0.645`** | **`0.99 / 1.00`** | **97.4% 行相关 / 64.5% IoU**！全段 6 行黑体定理 + 零误翻楷体 + 短尾行 `成立。` 保护 + `· 130 ·` 左下角页码 | [compare-p0145.png](../results/runs/v5-typst/gaoshu_v5/surgery/compare-p0145.png) |
| 《高数》p172 | 双分段函数 `cases` + 右侧绕排纯矢量图 `图3-14` + 脚注 | `0.721 / 0.490` | **`0.848 / 0.960 / 0.560`** | **`1.00 / 1.00`** | 消除 `例4` 误翻楷体 + 裸露行内符号 `x=1,2`/`x=-3`/`3k` 统一升格斜体数学 + `· 157 ·` 右下角页码 | [compare-p0172.png](../results/runs/v5-typst/gaoshu_v5/surgery/compare-p0172.png) |
| 《高数》p198 | `总习题三` 齐左小号 `small_body` 13.–20. + 极限分式 | `0.971 / 0.638` | **`0.952 / 0.894 / 0.601`** | **`0.99 / —`** | 转义 `#par[13\. ...]` 恢复全部题号 + 修复 `*18. 设 f''(x_0)` + `· 183 ·` 对称页码 | [compare-p0198.png](../results/runs/v5-typst/gaoshu_v5/surgery/compare-p0198.png) |
| 《高数》p224 | 纯矢量 `\uwave{分部积分公式}` + 行内积分 + `\tag{3-2}` + `例1`/`例2`/`解` | `0.906 / 0.551` | **`0.954 / 0.964 / 0.586`** | **`1.00 / —`** | 全段精确 2em 首行缩进 + 基线齐平纯矢量波浪线 + `· 209 ·` 对称页码 | [compare-p0224.png](../results/runs/v5-typst/gaoshu_v5/surgery/compare-p0224.png) |

### 5.2 全新未见盲测（4 页零先验泛化验证，全部 `ov = 0, images = 0`）

| 未见盲测页 | 页型与结构难点 | v5.4 (`row / iou`) | **v5.5 最终 (`row / col / iou`)** | `vfill / lead_r` | 泛化验证亮点 | 对比图产物 |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| 《当兵》p220（未见） | 宋体正文 + 3 段缩进楷体史料引文 + 3 条页底脚注 | `0.603 / 0.457` | **`0.772 / 0.974 / 0.565`** | `1.02 / 0.97` | 3 段缩进楷体引文与 3 条脚注均精准恢复 2em 首行缩进 + 中文全角括号 `（扛）` 自动配平 + `215` 右下角页码 | [compare-p0220.png](../results/runs/v5-typst/blind_dangbing/surgery/compare-p0220.png) |
| 《当兵》p360（未见） | 整页 4 列密集长段落政策 `续表`（单格 17 行正文）+ 资料来源 | `0.457 / 0.373` | **`0.352 / 0.902 / 0.359`** | `1.04 / 0.95` | 全边框 `full_grid` 零溢出 + 底部 `资料来源` 精准 2em 首行缩进 + `355` 右下角页码 | [compare-p0360.png](../results/runs/v5-typst/blind_dangbing/surgery/compare-p0360.png) |
| 《高数》p95（未见） | 6 处像素波浪线 + 黑体节题 + 右侧绕排纯矢量图 `图2-3` | `0.925 / 0.573` | **`0.925 / 0.967 / 0.601`** | **`1.00 / —`** | `三、导数的几何意义` 12pt 粗黑体 + `点斜式方程` 不跨段切断 + 行内 `f(x)`/`x=0`/`x轴`/`M` 全斜体数学 + `· 80 ·` 左下角对称页码 | [compare-p0095.png](../results/runs/v5-typst/blind_gaoshu/surgery/compare-p0095.png) |
| 《高数》p280（未见） | 7 组反常积分 + 连续 `例2`/`例3`/`例4` 与 `解` 黑体引导 | `0.783 / 0.470` | **`0.827 / 0.961 / 0.520`** | **`1.00 / 1.00`** | 全段 2em 首行缩进恢复 + `· 265 ·` 对称右下角页码 + 7 组反常积分 1.00× 精确行距 | [compare-p0280.png](../results/runs/v5-typst/blind_gaoshu/surgery/compare-p0280.png) |

> **v5.5 交付源码与矢量 PDF**：
> - 《当兵》：[book.typ](../results/runs/v5-typst/dangbing_v5/surgery/book.typ) / [book.pdf](../results/runs/v5-typst/dangbing_v5/surgery/book.pdf)（盲测：[blind_dangbing/book.pdf](../results/runs/v5-typst/blind_dangbing/surgery/book.pdf)）
> - 《高数》：[book.typ](../results/runs/v5-typst/gaoshu_v5/surgery/book.typ) / [book.pdf](../results/runs/v5-typst/gaoshu_v5/surgery/book.pdf)（盲测：[blind_gaoshu/book.pdf](../results/runs/v5-typst/blind_gaoshu/surgery/book.pdf)）

### 5.3 v4 跨学科未见盲测（XeLaTeX 流式引擎基线）

| 书目与测试页 | 页型与结构难点 | 模式 | 行距比 / 墨量比 | 溢出 / 栅格图 | 对比图产物 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| 《当兵》p155（未见） | 密集人文长段 + 8 条页底脚注 `①–⑧` | MLLM 闭环 | `0.97 / 0.82` | **`0 / 0`** | [compare-p0155.png](../results/runs/v4-holdout/dangbing_unseen/mllm/compare-p0155.png) |
| 《当兵》p188（未见） | 同页 3 大统计表（含 13 列 `表3-13`、19 列多级竖排表头 `表3-14`）+ 楷体注明 | **纯离线** | `— / 0.62` | **`0 / 0`** | [compare-p0188.png](../results/runs/v4-holdout/dangbing_unseen/offline/compare-p0188.png) |
| 《当兵》p310（未见） | 密集引文段落 + 7 条页底脚注 `①–⑦`（`row=0.889, iou=0.606`） | **纯离线** | `1.00 / 0.80` | **`0 / 0`** | [compare-p0310.png](../results/runs/v4-holdout/dangbing_unseen/offline/compare-p0310.png) |
| 《高数》p41（回归） | 双栏并排习题网格 `(1)~(8)` + `(1)~(4)` + `\underbrace`（纯离线亦已 `ov=0`） | 离线 / MLLM | `0.90 / 0.82` | **`0 / 0`** | [compare-p0041.png](../results/runs/v4-holdout/gaoshu_unseen/mllm/compare-p0041.png) |
| 《高数》p145（未见） | 7 组参数方程/柯西中值定理推导 + 离线自动 `\tag{1-4}`（`row=0.522, col=0.906`） | MLLM 闭环 | `0.93 / 0.86` | **`0 / 0`** | [compare-p0145.png](../results/runs/v4-holdout/gaoshu_unseen/mllm/compare-p0145.png) |
| 《高数》p172（未见） | 分段函数 + 右侧文字绕排纯矢量图 `图3-14`（`wrapfigure`）+ 含公式脚注 `①` | MLLM 闭环 | `0.94 / 0.73` | **`0 / 0`** | [compare-p0172.png](../results/runs/v4-holdout/gaoshu_unseen/mllm/compare-p0172.png) |
| 《高数》p198（未见） | `总习题三` 齐左小号 `small_body` + 极限分式与证明题 | **纯离线** | `— / 0.85` | **`0 / 0`** | [compare-p0198.png](../results/runs/v4-holdout/gaoshu_unseen/mllm/compare-p0198.png) |
| 《高数》p224（回归） | 7 组积分公式 + 离线自动 `\tag{3-2}` + 例1/例2（纯离线 `row=0.741, col=0.918`） | **纯离线** | `0.83 / 0.81` | **`0 / 0`** | [compare-p0224.png](../results/runs/v4-holdout/gaoshu_unseen/mllm/compare-p0224.png) |

### 5.2 v3 历史验证页记录

| 书目与测试页 | 页型与难点 | 最终综合视觉得分 | 溢出 / 栅格图 | 对比图产物 |
| :--- | :--- | :---: | :---: | :--- |
| 《当兵》p28 | 全格线表 + 比例列宽 + 楷体表注 + 4 脚注 + 数字纠错 | `0.545` | `0 / 0` | [compare-p0028.png](../results/runs/v3-closedloop/social/tex/compare-p0028.png) |
| 《当兵》p66 | 图文分离真矢量流程图（含竖排可搜索汉字）+ 楷体缩进引文 | `0.545` | `0 / 0` | [compare-p0066.png](../results/runs/v3-leading-fix/social/tex/compare-p0066.png) |
| 《当兵》p114（盲抽） | 新章页眉 + 14行长楷体引文 + 缺字方框 `□□` + 3脚注 | **`0.735`** | `0 / 0` | [compare-p0114.png](../results/runs/v3-holdout/social/tex/compare-p0114.png) |
| 《高数》p20 | 3 组多行分段大括号公式 + 双并排矢量函数图 + 像素级 `\uwave` | `0.578` | `0 / 0` | [compare-p0020.png](../results/runs/v3-closedloop/math/tex/compare-p0020.png) |
| 《高数》p33 | 无监督 `small_body` 小号习题 + 开口比例列三线表 + 居中节题 | `0.578` | `0 / 0` | [compare-p0033.png](../results/runs/v3-closedloop/math/tex/compare-p0033.png) |

---

## 6. 残余局限与后续迭代方向

1. **多行嵌套分段函数 (`cases`) 的块级合并与视觉手术**（优先级 P1）：
   - 经 v5 升级后 7/8 页已达到极高的 1:1 视觉还原度，但如 `p172` `例3` 那样上下紧贴的两组分段大括号 `f(x)` 与 `f'(x)` 在 `PP-DocLayoutV3` 与 `RapidOCR` 边界处偶发被切为重叠碎片，且固定 `height_bp` 的 `display_math` 框在渲染 2 行 `cases` 时会纵向触碰相邻块；下一步可在 `decoder.py` 对相邻垂距 `< 1.2*body_pt` 的多行 `cases` 块合并整块送 VL 识别，并在 `emitter.py` 允许 `display_math` 按内容自然高度伸展。
2. **局部 OCR 细微误字与单字黑体 `解`/`证` 的像素触发率**（优先级 P1）：
   - 极少数高相似字（如 `p198` `18. 投 f"(x0)` 中的 `设→投`、`p41` `n个9` 中的 `个→uparrow`）在离线模式下偶发漏修；可在单块视觉手术 Pass 2 对含异常低频 ASCII 词或低置信 OCR 槽强制加入待修队列。
3. **整书多页并发解码与双引擎协同**（优先级 P2）：
   - 面向 400+ 页整书生产导出时，可为 `v2-run` 增加多进程页面解码并发，并在默认 Typst 帧锚定模式（1:1 高保真复刻）与 `--engine tex` XeLaTeX 流式母版模式（适合后续大幅改稿再版）间一键切换。
