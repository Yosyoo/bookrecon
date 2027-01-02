# A10.6–A10.7：多段多框联合光学反演、去偏视觉仲裁、次级角色拟合与公式邻区联合修订

本记录承接 [BOOK_IR_A104.md](BOOK_IR_A104.md) 与提交 `f52bbb5`，总结 A10.6 与 A10.7 阶段在**真实复杂多段多框扫描版式**上的架构升级、算法实现、三轮真实多模态对照实验（DeepSeek Flash）以及严格高分辨率局部视觉复核结果。

所有实验产物与合订诊断 PDF 仅属研究诊断证据，不冒充生产验收；所有合订稿均维持 `accepted=false`。

---

## 1. 核心架构与算法进展

### 1.1 A10.6：多段、多框、跨页联合光学反演
- **多段块光学测量 (`BlockOptics`)**（[paragraph_optics.py](../src/bookrecon/solver/paragraph_optics.py)）：
  - 在保持原单段 `ParagraphOptics.measure()` 兼容的前提下，新增 `ParagraphOptics.measure_block()`：通过行间宽隙与非满行末行识别自动切分块内多段，输出每段 `ParagraphOptics`、所有孤立首行缩进 `indented_offsets`、齐头段数 `flush_count`、总行数 `total_bands`、`justified_ratio` 与 `wrap_shifted`（连续多行左移判为绕图/块缩进，避免误判为首行缩进）。
  - 在冻结 D+ 实扫稿上的覆盖验证（[optical_coverage.py](../scripts/audits/a10/optical_coverage.py)）中，可稳定测量的正文流由原单框单段前提的 **5/17** 提升至 **12/17（覆盖全部 12/12 条真实正文散文流）**，并检出全部 **8/8** 处 `plain` 样式阻断缩进的结构问题（0 误报）。
- **结构阻断诊断回传模型**（[paragraph_optics.py](../src/bookrecon/solver/paragraph_optics.py)、[agent.py](../scripts/audits/a10/agent.py)、[prompts.py](../src/bookrecon/harness/prompts.py)）：
  - 新增 `diagnose_stream_optics()`，在 `compose`/`refit`/`fit` 试排后自动对比扫描与试排块光学特征，诊断 `plain_blocks_indent`、`opening_over_indented`、`fewer_paragraphs_than_scan` 并通过 `optical_diagnostics` 回传代理，由真实多模态模型自主决定是否修订 `style`/`starts`（无硬编码覆盖）。
- **多框跨页联合参数提案**（[optical_fit.py](../scripts/audits/a10/optical_fit.py)、[joint.py](../scripts/audits/a10/joint.py)）：
  - 修正原 `optical_fit.py` 中 `0.90..1.10` 字号缩放截断缺陷（放宽至 `[0.80, 1.25]` 且保持 `< 0.99 * pitch`，补充 `ink_area` 与补偿字距提案）。
  - 新增 `multi_frame_corrections()`：仅汇总两端对齐散文框（`justified_ratio >= 0.50` 且 `width_fill_ratio >= 0.72`），过滤短诗/列表框干扰；引入**零中位跨框容器宽偏置**（`frame_width_offsets`）分离单页切分留白与全书共享栏宽；引入**等容量 `(width, pt)` 耦合缩放**与**行数守恒平均步进提案**，在不逐行复刻、不插强制换行的前提下消除紧框缩栏溢页与长段纵向漂移。
- **空白纸面防越界光晕与非标点真实碰撞守门**（[inverse.py](../scripts/audits/a10/inverse.py)、[render.py](../scripts/audits/a93/render.py)）：
  - 定位并消除了导致旧版在多本书上拒绝 45%–70% 合法宋体/仿宋探针的两类伪拒绝：
    1. Typst `top-edge:0.85em` 造成的 `1–4 px`（`<= 2.67 pt`）升部/右悬挂标点在纯白纸面或已声明底色面板上的微越界：通过一次隐藏目标流控制渲染 `control_other` + `protect_with_halo(..., halo_px=4, surfaces=...)` + `_other_char_signature` 非目标字符全量精确不变校验，在保持非目标墨迹/线条/标题/图注 **0 像素改动**的前提下允许合法字形光晕。
    2. `pdfplumber` 将 Typst 合法 GB/T 15834 同基线中文全角标点挤压（如 `，人`、`。卢`、`(《`）记作包围盒碰撞：在求解器内部探针守门采用 `_true_layout_collisions()`，同时**保持外部评测 `strict_eval._count_char_overlap_collisions()` 原封不动**，确保跨轮 `comparison.json` 指标完全可比。

### 1.2 A10.7：去偏视觉损失、Pareto 字体档案与自标注双盲视觉仲裁
- **去偏墨迹损失 `debiased_loss`**（[imprint.py](../src/bookrecon/solver/imprint.py)）：
  - 在保留原 `loss` 兼容的同时，新增 Sobel 梯度方向边缘相似度 `edge_sim`、模拟扫描 PSF 模糊细节 `blurred_detail`、墨量覆盖比 `density_ratio` 与几何损失 `geometry_loss`，缓解原像素 Dice 损失对粗黑体的系统性偏好。
- **证据优先字体族轮换与 Pareto 档案**（[joint.py](../scripts/audits/a10/joint.py)）：
  - 在 96 次试排预算内确保默认族、匿名初票胜出族及 YuzuMarker ONNX 头部脚本族（`priority_families`）在 Phase 1/2 均获得独立光学跳跃与几何粗搜，防止错误字体族耗尽搜索预算；输出 `pareto.json` 汇总每个 `(family, weight)` 的去偏损失、几何损失、墨量比、短条形状、ONNX 一致率、初票标记与 PDF 实际嵌入字体。
- **自标注顺序反转高分辨率盲评仲裁**（[ballot.py](../scripts/audits/a10/ballot.py)、[prompts.py](../src/bookrecon/harness/prompts.py)）：
  - `arbitrate_candidates()` 对几何竞争区间内各候选族的**最优字重渲染**（2.5x 原生高分辨率裁片）执行正反两轮双盲多模态评审（必须两轮一致才采纳，分歧则弃权）。
  - 第二轮实测发现多图无标题输入易引发 VLM 槽位索引错绑；第三轮起在每轮裁片顶部动态绘制中性横幅（`SCAN`、`CANDIDATE 1..3`，随正反序动态重编号），在保持 100% 匿名与顺序反转的同时显著提升双盲一致性。
- **次级角色独立排版拟合 (`H25`)**（[roles.py](../scripts/audits/a10/roles.py)）：
  - 冻结 `H20` 全书共享正文样式后，对页眉、页脚、标题、图注、侧栏与强调正文独立测量单行带高（`measure_line_band_height`）并拟合字号、行距、字体族/字重（含标题黑体/宋体加粗候选）与字距，配合 `control_other` 光晕守门与 `verify_scope` 验证写入 `H25`。

### 1.3 第 12 节：公式邻区旧墨迹结构化暴露与联合预授权清除
- [agent.py](../scripts/audits/a10/agent.py)、[ownership.py](../scripts/audits/a10/ownership.py)、[prompts.py](../src/bookrecon/harness/prompts.py)：
  - 保持零降标预授权原则：未在修订前显式声明的邻区一律禁止改动，任何新增越界、控制探针变化或非白纸像素变化一律拒收。
  - 将 `inspect()` 返回的 `formula_overhang_into_neighbors` 从易混淆的 `{id: px}` 改为结构化列表 `[{"neighbor_region": nid, "overhang_pixels": px}]`；支持合并流区域 ID 到渲染槽位映射（`_resolve_neighbor_slots`），并在误传无关邻区时精确回报含旧越界的合法邻区 ID。

---

## 2. 受控单段光学反演复测（已知字体族、纯净栅格）

> **边界声明**：本节为已知字体族、同一 Typst 引擎、无扫描退化条件下的受控单段实验，严禁等同于真实扫描重建能力。

修复 `optical_fit.py` 字号缩放截断与面积/补偿字距提案后，在相同每例 96 次试排预算下重测三组种子（811 固定原稿、104/105 随机参数与文本）、两种语言、三种反事实干预（原稿、追加、缩栏）共 **18 个条件**：

|种子及语言|原稿 P50 / Max (pt)|追加 P50 / Max (pt)|缩栏 P50 / P95 / Max (pt)|缩栏行尾一致|有序字符对齐|
|---|---:|---:|---:|---:|---:|
|811 英文|0.052 / 0.229|0.053 / 0.361|0.053 / 0.174 / 0.226|9/9|333/333|
|811 中文|0.048 / 0.185|0.071 / 0.155|0.071 / 0.120 / 0.134|11/11|172/172|
|104 英文|0.074 / 0.380|0.075 / 0.828|0.084 / 0.300 / 0.672|11/11|373/373|
|104 中文|0.163 / 0.526|0.245 / 0.594|0.164 / 0.408 / 0.525|10/10|172/172|
|105 英文|0.132 / 0.498|0.138 / 0.641|0.133 / 0.338 / 0.508|10/10|361/361|
|105 中文|0.023 / 0.127|0.024 / 0.592|0.022 / 0.042 / 0.169|11/11|172/172|

- **18/18 条件全部优于基线 P50**（此前为 15/18；104 英文三项退步全部消除，缩栏 P50 由 `0.485 pt` 降至 **`0.084 pt`**，811 英文缩栏最大误差由 `0.450 pt` 降至 **`0.226 pt`**）。
- 全部 18 条件行尾一致 **185/185**，有序对齐字符 **5,116/5,116**；仍无单条件满足 `Max <= 0.1 pt`。

---

## 3. 真实扫描四书七页对照实验（DeepSeek Flash）

所有实扫实验均使用 `results/audits/seed` 四书七页冻结原始输入与 `results/audits/a106-live-1/library` 经 SHA-256 校验的 43 物理字体字样库；所有 `A`、`B` 代理结构调用、`D`/`DB` 视觉初票与高分辨率仲裁、`review` 独立整页评审和 `tiles` 四象限高分辨率局部复核均为全新实时 DeepSeek Flash 推理，无任何历史回答回放。

### 3.1 历史对照与 A10.6–A10.7 三轮实扫汇总

|实验轮次与分组|完成|页数/溢页|5 pt 内锚点 (`/4104`)|行尾一致 (`/250`)|出界字符|外部碰撞数|缩栏保序|独立整页肯定|高分局部通过|总调用 / Token|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|`a104-live-5` `D+` (旧最优)|7/7|7 / 0|637|94|0|67|4/7|1/7|0/8|—|
|`a106-live-2` `A`|7/7|7 / 0|372|97|0|71|5/7|3/7|0/3|84 / 459,207|
|`a106-live-2` `B`|7/7|7 / 0|542|101|0|87|5/7|2/7|0/2|84 / 496,553|
|`a106-live-2` `D`|7/7|7 / 0|812|109|0|49|4/7|1/7|0/1|27 / 37,928|
|`a106-live-2` `DR`|7/7|7 / 0|811|109|0|49|4/7|2/7|0/2|8 / 15,885|
|`a106-live-2` `DB`|7/7|7 / 0|918|116|0|64|3/7|1/7|0/1|27 / 38,757|
|`a106-live-2` `DBR`|7/7|7 / 0|912|116|0|64|3/7|1/7|0/1|7 / 13,108|
|`a106-live-3` `A`|7/7|7 / 0|435|93|0|93|5/7|1/7|0/1|83 / 451,714|
|`a106-live-3` `B`|7/7|7 / 0|544|100|0|80|4/7|1/7|0/1|88 / 531,326|
|`a106-live-3` `D`|7/7|7 / 0|896|113|0|77|3/7|1/7|0/1|25 / 37,262|
|`a106-live-3` `DR`|7/7|7 / 0|889|113|0|77|3/7|1/7|0/1|7 / 13,097|
|`a106-live-3` `DB`|7/7|7 / 0|871|114|0|72|3/7|3/7|0/3|28 / 42,035|
|`a106-live-3` `DBR`|7/7|7 / 0|882|114|0|72|3/7|2/7|0/2|7 / 12,594|

> **费用与失败记录**：
> - `a106-live-1`（172 次调用，971,148 token，0 传输错误）：首次验证 `optical_diagnostics` 与 `B/6/H04` 实时公式邻区联合清除（`restored=375 px, scope_valid=true`）；但样本 3 因未本地化的 `paired`/`spaced` 报错与合并邻区映射缺失在 `A`/`B` 均耗尽预算失败（完整保留于 `results/audits/a106-live-1/`）。
> - `a106-live-2`（含探针与 `tiles` 共 249 次调用，1,100,826 token；`DR/2` 出现 1 次 `truncated` 自动重试成功）：全部 6 组 7/7 完成、0 溢页；`DB` 达到 `918/4104` 与 `116/250` 行尾，但暴露了四类根因（CJK 标点碰撞伪拒绝导致 30%–65% 探针被杀、`DB/5` 思源宋体未获宽度搜索而被文楷取代、无标头多图仲裁索引错绑、以及样本 6 误将 `{id: px}` 当作公式-邻区映射）。
> - 离线消融 `a106-offline-v3`（0 API 调用，基于冻结 `live-2` `A`/`B` 结构重跑样本 0–5）：`A(0–5)` 5 pt 锚点由 `666 -> 875`（`+209`），`B(0–5)` 由 `759 -> 881`（`+122`），唐诗样本 5 中位误差由 `77.3 / 42.0 pt` 骤降至 **`14.9 / 16.0 pt`**，三本中文书全部自动选出思源宋体。
> - `a106-live-3`（含探针与 `tiles` 共 249 次调用，1,125,042 token，无报错退出）：全部 6 组 7/7 完成、0 溢页。`D` 达 `896/4104`（较 `a104-live-5` `D+` 净增 **+259**，行尾 `+19`）；`DB`/`DBR` 在全部三本中文书均通过自标注双盲视觉仲裁选定思源宋体（`DB/0` 以 `[1, 1]` 一致票将 `Source Han Sans 400` 纠偏为 **`Source Han Serif 500`**；`DB/5` 以 `[1, 1]` 一致票将 `Source Han Sans 400` 纠偏为 **`Source Han Serif 600`**；`D/5` 以 `[0, 0]` 确认 **`Source Han Serif 600`**）；样本 6 `B/6/H04` 一次通过实时联合公式清除（`owned=[6,8,10]`, `cleared_neighbors=[7,9]`, `outside_changed_pixels=375`, `old_overhang_removed=375`, `new_overhang_introduced=0`, `other_outside=0`, `control_changes=0`, `scope_valid=true`）。

### 3.2 实际视觉检查与严格验收结论（`0/7`）

对 `a106-live-2` 与 `a106-live-3` 全部 7 页 `compare-p1.png`、`DR`/`DBR` 合订 `diagnostics/proof.pdf` 及 `tiles/report.json` 逐页人工审视，确认**严格高分辨率局部复核仍为 `0/9`（最终严格视觉验收 `0/7`，`accepted=false`）**，主要真实视觉缺陷如下：
1. **带圈脚注上标尺寸与间距**（样本 2、4）：正文中 `①②③...` 仍按 `1 em` 全字宽行内排版，未恢复扫描稿中紧凑贴附标点的 `~0.6 em` 上标样式，影响含脚注标号行的末字断行。
2. **装饰小图标、页眉左右短线与侧栏圆点**（样本 0、1、2、4）：如生物页蓝色花朵图标、历史书页眉左侧小印章及连续横线分段。
3. **英文数学行内公式与加粗前缀**（样本 6）：三个独立矩阵块在 `B/6/H04` 已全部清晰矢量修复，但行内数学符号（`A1`、`m × m`、`pn(λ)`、`RT R`）和部分加粗题号前缀（`Problem 6.4.`）仍未全面进入富文本/行内数学。
4. **固定槽高与反事实缩栏保序的耦合矛盾**（`ordered = 3/7`）：当光学反演将正文栏宽和行高贴合扫描满页高度后，`-0.5 em` 缩栏极易将最后 `1–2` 个字（如 `'落'`、`'致，'`、`'吗？'`）推至第 2 页且排在首页脚注之后；反映固定格 `thread.typ` 相对跨页连续流的结构局限。
5. **生物页双栏紧框与淡蓝仿宋字重**（样本 0、1）：虽已通过双盲仲裁稳定选回 `Source Han Serif 500`，但原扫描更接近纤细仿宋且双栏固定槽高下宽度仍停留在 `0`。
6. **种子 OCR 原文残差**（样本 3、5 竖排页码旁 `本白`/`缺李`，样本 4 半角连字符与括号）：不应对开发样本编写特化替换，后续需从通用上游识别与跨页共识解决。

---

## 4. 工程测试修复与复现命令

- 修复了 Windows 环境下两项测试基建问题：
  1. [pyproject.toml](../pyproject.toml) 补充 `pythonpath = ["."]`，消除直接运行 `pytest` 时 `scripts.audits.*` 导入失败。
  2. [src/bookrecon/studio/server.py](../src/bookrecon/studio/server.py) 在 Windows (`os.name == "nt"`) 下以原子无覆盖 `os.rename()` 替代受限令牌沙箱被拒的 `os.link()`，保留严格文件权限检查不降标。
- 新增 16 项合成单元测试 [tests/test_a106_optics_and_fonts.py](../tests/test_a106_optics_and_fonts.py)，覆盖 `BlockOptics`、绕图与缩进分离、结构阻断诊断、多框光学提案、非标点碰撞守门、白纸/底色面板光晕保护、优先字体族搜索、自标注横幅与公式邻区预授权。
- 在宿主 Windows 环境下完成单次全量测试与代码检查：`ruff check .` 与 `ruff check src tests scripts/audits` 均为 **0 errors**，`pytest tests/ -q` 单次完整通过 **`575 passed, 0 failed`**。

### 复现命令

```powershell
$py = ".venv\Scripts\python.exe"
# 1. 受控单段光学反演基准
& $py -m scripts.audits.a10.controlled results/audits/a106-optical-811 --optical
& $py -m scripts.audits.a10.controlled results/audits/a106-optical-104 --seed 104 --vary --optical
& $py -m scripts.audits.a10.controlled results/audits/a106-optical-105 --seed 105 --vary --optical

# 2. 六组匹配实时多模态研究（复用已校验字样库，全新调用 DeepSeek Flash）
& $py -m scripts.audits.a10.study_a106 results/audits/seed results/audits/a106-live-3 12 96 --library results/audits/a106-live-1/library

# 3. 完整代码检查与全量测试
.venv\Scripts\ruff.exe check .
.venv\Scripts\ruff.exe check src tests scripts/audits
.venv\Scripts\pytest.exe tests/ -q
```
