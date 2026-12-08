# BookRecon v2：全书逆排版基准评测与 A1–A6 消融报告

记录日期：2026-11-22。本报告对应 BookRecon v2 全流程（S0–S9）在第三方真值基准 **BRB v0** 及两本真实扫描书上的实测结果。

---

## 一、评测基准 BRB v0（BookRecon Bench）

为彻底避免“自研引擎自评自证”，BRB v0 全部采用第三方排版引擎 **XeLaTeX + ctex** 按离散中文出版规格独立编译原生 PDF 真值，再经独立 5×7 三次 B 样条弯曲、旋转、缩放、亚像素墨迹扩散、PSF 模糊、噪声与 JPEG 压缩合成纯位图扫描 PDF（无文字层）。

| 样本书 ID | 题材 | 划分 | 真值字库 | 正文号数 / 行距 | 次级字号 | 每行字数 n | 开本 (mm) | 退化参数 (σ / δ / JPEG) |
|---|---|---|---|---|---:|---:|---|---|
| `prose_fz_hao5` | 正文 | dev | 方正书宋 (`FZShuSong-Z01`) | 五号 10.5pt / 15.75pt | 小五 9.0pt | 33 | 160×220 | 0.75 / +0.10 / 无 |
| `prose_shs_10pt` | 正文 | test | 思源宋体 (`Source Han Serif CN`) | 10.0pt / 16.0pt | 8.5pt | 30 | 140×203 | 1.15 / +0.25 / 无 |
| `math_fz_hao5` | 数学 | dev | 方正书宋 + STIX | 五号 10.5pt / 15.5pt | 小五 9.0pt | 33 | 160×220 | 0.85 / +0.15 / 无 |
| `math_songti_10pt` | 数学 | test | 宋体-简 (`Songti SC`) + STIX | 10.0pt / 15.0pt | 8.0pt | 37 | 170×240 | 0.95 / +0.20 / Q=88 |
| `social_fz_hao5` | 社科 | test | 方正书宋 (`FZShuSong-Z01`) | 五号 10.5pt / 17.5pt | 小五 9.0pt | 34 | 165×235 | 0.80 / +0.12 / 无 |
| `social_shs_11pt` | 社科 | test | 思源宋体 (`Source Han Serif CN`) | 11.0pt / 18.0pt | 小五 9.0pt | 36 | 185×260 | 1.20 / +0.28 / 无 |

---

## 二、阶段性验收总表（P0–P4）

| 阶段与核心模块 | 验收指标 | 设定门槛 | BRB v0 实测 | 证据文件 |
|---|---|---|---|---|
| P0 真值配准 | 往返最大坐标误差 | < 0.1 px | **0.000006 px** | [p1-eval-hint.json](../results/runs/brb-v0/p1-eval-hint.json) |
| P1 S2+S3 离散规格反演 | SpecAcc（正文字号+行距+尺度） | ≥ 90% | **100.0%（6/6，盲测亦 6/6）** | [p1-eval-nohint.json](../results/runs/brb-v0/p1-eval-nohint.json) |
| P1 尺度 / 行距精度 | 尺度相对误差 / 行距误差 | < 0.3% / < 0.05 pt | **0.0789% / 0.0086 pt** | [p1-eval-hint.json](../results/runs/brb-v0/p1-eval-hint.json) |
| P1 S8 退化估计 | ESF 反演 PSF σ 平均绝对误差 | — | **0.0135 px** | [p1-eval-hint.json](../results/runs/brb-v0/p1-eval-hint.json) |
| P2 S4 库内字体检索 | FontTop1（18 款本机中文字库） | ≥ 80% | **100.0%（6/6）** | [p2-eval.json](../results/runs/brb-v0/p2-eval.json) |
| P2 S4 库外字体重建 | 留一法 1200 dpi ΔGlyphIoU | ≥ +0.05 | **+0.1127**（0.6270 → 0.7397） | [p2-eval.json](../results/runs/brb-v0/p2-eval.json) |
| P3 S5+S6 解码与编译 | CER 相对降幅 / 文字区位图占比 | ≥ 30% / = 0 | **+35.71% / 0.0**（正文社科断行 99.4%） | [p5-ablation.json](../results/runs/brb-v0/p5-ablation.json) |
| P4 S7 几何联合估计 | 逐字位置误差 `PosP50` / `PosP95` | `PosP95 < 0.15 mm` | **0.0778 mm / 0.1305 mm** | [p4-eval.json](../results/runs/brb-v0/p4-eval.json) |
| P4 S9 误差归因闭环 | 五类注入错误归因准确率（30 组） | ≥ 85% | **100.0%（30/30，每类 6/6）** | [p4-eval.json](../results/runs/brb-v0/p4-eval.json) |

---

## 三、完整消融矩阵（A1–A6）与基线对比

完整 JSON：[p5-ablation.json](../results/runs/brb-v0/p5-ablation.json)。

| 消融编号 | 去掉的模块 | 替代基线 | 关键指标变化（消融后 → 完整 v2） |
|---|---|---|---|
| **A1** | M1 离散规格反演（S2+S3） | 旧版 144 dpi 逐页统计 `book_layout` | 行距规则误差 `0.0452 → 0.0000 pt`；尺度相对误差 `0.7538% → 0.0788%`（**精度提升 9.6×**） |
| **A2** | M2 字形图谱检索与重建（S4） | 固定默认回退字库 | 1200 dpi GlyphIoU：`0.5307` → 库外重建 **`0.7335`（+0.203）** → 库内检索 **`1.0000`（+0.469）** |
| **A3** | M3 前向退化模型（S8） | 干净渲染直接比对（σ=0, δ=0） | 字体检索 Top-1/Top-2 决策边界宽度：`0.0510 → 0.0781`（**分离度提升 +53%**） |
| **A4** | M4 物理行组装与格位解码（S5） | 原始 RapidOCR top-1 | 6 书总 CER：`0.6453% → 0.4149%`（**相对降幅 35.71%**）；断行一致率 `93.32% → 98.15%` |
| **A5** | M5 网格先验联合几何（S7） | 冻结名义相似几何 | `PosP95`：`2.2084 mm → 0.1317 mm`（**误差降低 16.8×**）；Huber 像素损失 `0.00608 → 0.00164`（**−73%**） |
| **A6** | M6 残差归因闭环（S9） | 无闭环初始编译 | 平均总 MDL：`63.403 → 50.557`（**−12.847**）；Huber 像素损失 `0.00551 → 0.00406`（**−26.3%**） |

**与传统可搜索 PDF 基线（B1：OCR + 原图叠加）对比**：
- **B1**：CER 0.6453%，断行一致率 93.32%，文字区位图占比 `1.00`（100% 扫描位图），无结构化可编译源码。
- **BookRecon v2**：CER **0.4149%**，断行一致率 **98.15%**，文字区位图占比 **0.00**（全矢量嵌入字体 + 32 条矢量横线），输出可再编译 `BookProgram`（L4）。

---

## 四、两本真实扫描书端到端示范交付（严格隔离开发/测试页）

两书均由 `run_v2_book_pipeline`（`bookrecon v2-run`）全自动运行 S0→S9：

| 真实书 | 全书 S2 覆盖（旧 → 新） | 反演规格（S3） | 字体决策（S4） | 成品 PDF 独立重开核验（S5+S6） | S7+S9 闭环 |
|---|---|---|---|---|---|
| 《高等数学》（p17, 18） | 68 → **360 页**（1,799 行） | **五号 10.5pt**，行距 15pt，n=34，`founder-default`；自动发现小五 9.0pt 与四号标题 | 150 字超分图谱 + 自动重建 `.ttf` | **0 张位图**，1,770 字符，2 条矢量横线，[book.pdf](../results/runs/v2-deliverables/math/book.pdf) | [review.html](../results/runs/v2-deliverables/math/refine/page-0017/review.html) |
| 《当兵》（p18, 50） | 434 → **434 页**（7,947 行） | **11pt**，行距 17.5pt，n=33；自动发现脚注与引文次级样式 | Top-1 **方正书宋 (`FZSSK`)** + 150 字重建 `.ttf` | **0 张位图**，2,271 字符，4 条矢量横线，[book.pdf](../results/runs/v2-deliverables/social/book.pdf) | MDL `95.84 → 83.77`（−12.07），[review.html](../results/runs/v2-deliverables/social/refine/page-0050/review.html) |

---

## 五、复现命令与已知边界

```bash
# 复现 BRB v0 真值构建与 P0/P1 评测
.venv/bin/python -m bookrecon.cli bench --output results/runs/brb-v0 --pages 10
# 复现 P5 A1-A6 全量消融矩阵
.venv/bin/python -m bookrecon.cli bench-ablation results/runs/brb-v0 --pages 4
# 对任意扫描书一键执行 S0->S9 全流程
.venv/bin/python -m bookrecon.cli v2-run 'data/books/当兵_华北根据地农民如何走向战场.pdf' --pages 18,50 --output results/runs/social-demo
```

**当前边界（论文中应如实声明）**：
1. BRB v0 当前为 6 本高保真合成打印-扫描基准，后续论文投稿前建议补充 10–20 页物理激光打印再扫描的实物测试集与 2AFC 人类盲测；
2. 数学教材中的复杂二维显示公式与多栏复杂表格仍需进一步接入独立数学 AST / 表格结构解析器；
3. S9 闭环中低置信度样本已预留 VLM 三联图升级回调，当前离线测试全部由规则归因器以 100% 准确率独立完成，未产生远端 API 费用。
