# 历史版本实验与失败记录

旧引擎已经移除。当前生产入口见[运行指南](USAGE.md)。保留下列历史数据用于追踪误差来源。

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
