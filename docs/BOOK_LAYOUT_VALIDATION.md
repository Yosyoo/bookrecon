# 从全书扫描推断正文版式，再交给排版器

## 本次修正

旧流程已统计开本和奇偶页版心，但普通正文左端主要在单页内聚类。字号初始化使用本次任务中的 OCR 行框高度；高大的独立公式还可能进入标题分支。另一个问题是程序曾将发送给视觉模型的六页上限也用于样式初始化和共享参数拟合。只重建一页时，可用的排版证据尤其少。

现在先从输入 PDF 的全书范围逐页测量，再生成正文排版候选。页数上限只约束发给视觉模型的代表图。指定的校准页仍全部参与原有数值校准。公式与标题在字号初始化时分开处理。

1. 以 144 dpi 顺序读取可用物理页，从较长文字带中测量重复字位周期、文字墨迹高度、相邻行距和左右墨迹边界。按页归票，按物理尺寸、字位周期及行距归纳反复出现的正文格式，再分别估计奇偶页的边界。已指定的开发、独立测试和原生附加目录页从此次共享规则估计中剔除。
2. 待排页在校正后的坐标系中匹配已有格式。字号参考原图墨迹高度和候选字体的真实字面度量；全书字位周期约束字号与字距的组合。奇偶页边界帮助区分一般段落与首行缩进。连续正文行用共享行距和本段起点确定基线，遇到图、标题、公式或间隔异常时中断。
3. 由原生排版器测量每行实际墨迹宽度，限定局部中文字距修正为 ±0.08 em，再试排实际 PDF。分页、行成员和图像位置不变。独立公式、图注、脚注、绕图短行、已有显式约束的行和版式证据不足的页面沿用已有排版。本轮全书推断覆盖的是有长中文正文的单栏格式。
4. 将实际 PDF 在固定原页坐标下与源图比较。检查提取字符是否一致、行末误差及墨迹距离。参与比较的每一页都有退化限制，整体墨迹距离还须改善。主流程在校准或开发页选择候选，记录判定，并把推断的共享规则传入后续视觉比较。没有通过新候选的页面仍可查阅其试排结果。

## 两本书测到了什么

| 输入 | 实际测量页数 | 可稳定测出正文节奏的页数 | 进入重复格式的页数 | 最大一组正文格式 |
| --- | ---: | ---: | ---: | --- |
| 数学教材，442 页 | 430 | 68 | 62 | 57 页，字位周期 10.81 pt，行距 15.50 pt |
| 社科书，465 页 | 452 | 434 | 433 | 415 页，字位周期 10.96 pt，行距 17.50 pt |

“实际测量”指读取页面预览并检查墨迹；只有具备足够长正文行和可重复行距的页才给出测量值。数学教材中，含大量独立公式和短行的页很难满足这一条件。两书的规则各自估计。测出的字位周期包含相邻字符之间的空白，不能直接解释成印刷字号。[数学逐页测量](../results/layout/layout-study/math/profile.json) · [社科逐页测量](../results/layout/layout-study/social/profile.json)

## 固定识别内容的实际 PDF 对照

数学使用预先划分的第 19、40、70 页，社科使用第 9、50、100 页。两组都使用同一批本地 OCR 文字、行框和该书已有字体作为输入。诊断 PDF 只重排选中的长行，其余区域保留源像素。数学第 70 页缺少与共享正文格式匹配的证据，没有应用新约束。以下统计只包含实际改变的行。

| 留出页 | 实际比较行数 | 行末墨迹误差 P95，旧 → 新 | 平均墨迹距离，旧 → 新 |
| --- | ---: | ---: | ---: |
| 数学 | 18 | 12.62 → 0.48 pt | 0.608 → 0.590 pt |
| 社科 | 75 | 15.02 → 2.08 pt | 0.633 → 0.545 pt |

行末误差衡量字形实际右端与原图测得的右端之间的距离。源行右端直接参与拟合，因此该指标反映排版器实现约束的能力。墨迹距离在同一坐标的黑白渲染图与源图之间双向计算，单像素距离在 4 pt 处截断，再按行平均。两版提取出的字符在受比较的页面上一致。社科行末误差仍高于项目的 1 pt 目标。这些数字不衡量 OCR 对原书的正确率，也不代表整书视觉验收。

[数学改前 PDF](../results/layout/layout-study/math/heldout/before/reconstructed.pdf) · [数学试排 PDF](../results/layout/layout-study/math/heldout/trial/reconstructed.pdf) · [数学逐行指标](../results/layout/layout-study/math/heldout/comparison.json)

[社科改前 PDF](../results/layout/layout-study/social/heldout/before/reconstructed.pdf) · [社科试排 PDF](../results/layout/layout-study/social/heldout/trial/reconstructed.pdf) · [社科逐行指标](../results/layout/layout-study/social/heldout/comparison.json)

![数学第40页同一行的原图、改前和试排](../results/layout/layout-study/math/heldout/comparison.png)

![社科第50页同一行的原图、改前和试排](../results/layout/layout-study/social/heldout/comparison.png)

### 多少改善来自跨页共享

在相同匹配页面、相同文字行上，保留同一排版器和局部位置校准，只把共享的字位周期、墨迹高度、行距和边界换为该页单独的测量。数学的平均墨迹距离为逐页 **0.597 pt**、共享 **0.590 pt**；社科为逐页 **0.546 pt**、共享 **0.545 pt**。数学行末 P95 在两组中均为 0.48 pt。这里隔离的是已匹配行上的参数共享贡献，页面筛选仍相同。这个对照显示，大部分行末改善可由直接校准行宽解释，单独采用跨页共享参数在这批页面上的额外改善很小。[数学消融记录](../results/layout/layout-study/math/heldout/local-vs-shared.json) · [社科消融记录](../results/layout/layout-study/social/heldout/local-vs-shared.json)

### 开发页的反例与验收状态

社科第 12 页在原有整页描述上的 25 条正文行，行末 P95 从 14.70 降到 0.29 pt，但平均墨迹距离从 0.556 升到 0.564 pt，程序回退了该候选。数学第 20 页通过普通主流程用实际 PDF 验证并选择了两条正文行的修改。该页仍有上一版就存在的倾斜横线错误，整页评估仍为 `failed`。现有结果支持正文几何校正；数学混排、字形、层级和整书视觉质量仍有明显改进空间。[社科第 12 页回退记录](../results/layout/layout-study/social/development/comparison.json) · [数学第 20 页主流程决策](../results/layout/layout-study/math/pipeline-verified/book-layout-decision.json) · [数学第 20 页完整评估](../results/layout/layout-study/math/pipeline-verified/evaluation.json)

## 运行

普通 `prepare` 在开启共享样式、使用原生排版器时保存全书测量，`run` 用实际渲染验证候选。配置项 `infer_book_layout: false` 可关闭本步骤。单独比较已有 BookSpec 时，需保留原输入 PDF、校正图和字体文件。以下操作均可在本机执行。

```bash
uv run --locked bookrecon book-layout results/geometry/upright-rebuild/social/book.json --output results/runs/social-layout-comparison
uv run --locked python scripts/experiments/validate_book_layout.py
```

单独比较输出 `profile.json`、`before/`、`trial/`、`trial.book.json`、`selected.book.json` 和 `comparison.json`。JSON 的 `selected_pdf` 给出实际选中版本，退回旧版时仍保留试排证据。格式估计缓存绑定输入文件散列、估计器代码和排除页。两本书均未启动整书付费识别或整书重排。
