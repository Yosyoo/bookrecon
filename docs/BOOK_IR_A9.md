# A9.0 与 A9.1 · 外部对照和跨页可辨识性

实验代码见 [a9](../scripts/audits/a9/)，可行集与信息增益见 [identifiability.py](../src/bookrecon/solver/identifiability.py)。沿用 [A8](BOOK_IR_A8.md) 的独立生成器、0.1 pt 最大同页偏移、字符归属、页数、内容、图框、碰撞与位图检查。原稿、正文追加、侧栏追加、加宽分别评分。后面三项均在参数冻结后才生成，不允许重新拟合。

## 实验边界

6 组开发种子 1030–1035，10 组新种子 1240–1249，每组 6 篇辅助文章。首次语义和数字预测只向真实 DeepSeek 发送首页 PNG、物理尺寸、已知字体族及通用指令。模型输出同时用于直接估计和程序测量两个对照。直接估计保留模型宽度比例，按剩余版心归一。所有基于 BookIR 的路径使用已分成文章的无坐标正确文本，按开头绑定。辅助文章也提供无坐标全文。实际扫描没有这样的先验。两端共享 Typst、英文合成语料、固定字体、固定比例、对称边距和统一栏距。生成器不调用被测框链，评分单独执行。输入隔离由脚本约定实现。

新种子首次运行后检查过失败的参数与图像，发现最左墨迹受字形外伸影响。第二轮用各行墨迹左缘中位数估计栏起点，并给搜索上界增加 1 pt。没有将行位置写入排版源码。两轮均保存。第二轮为探索性复测，不能作为新的盲测。设计参数全对要求结构、文章、字号、行距、边距、栏宽和栏距一致。只有栏距做可行集搜索，其他量仍为条件点估计。

## A9.0 外部基线

[TexOCR-RL 官方模型](https://huggingface.co/chengyewang/TexOCR-RL) 固定提交 2cbeb26ce97dbb86c109aca5e8a2aade9ad796ef，使用官方指定 Qwen3-VL-2B-Instruct 处理器，具体版本写在各页 info.json。Transformers 4.57.6，torch 2.16.0，Apple Metal FP16，贪心解码最多 2048 tokens。按[论文](https://arxiv.org/abs/2604.22880)的正文片段约定统一补最小导言，在受限环境调用禁用 shell escape 的 pdfLaTeX。这里没有复现论文排行榜协议。屏幕渲染缩放到相同像素尺寸仅用于附加可视化，不进入严格几何验收。

10 页 TexOCR 全部编译，按页平均 NFKC 去空白字符错误率 1.4554%。Tesseract 5.5.4 英文自动分栏 PSM 3 为 0.2390%，强制单块 PSM 6 为 69.94%。都是图像输入。TexOCR 默认导言下的首屏墨迹 Dice 为 0.0453，受纸张和导言选择强烈影响。它是文字和可编译性对照，不能据此排出版面反演优劣。DeepSeek 直接数值配合相同编译器为 0.1332，A8 单点为 0.8813，两者有正确文章文本。未获得 ABBYY 和 AnyDoc 推理所需条件，未运行 REPLICA 或 DREAM，未用仿制结果代替。

## A9.1 条件可行集与主动选择

对正整数 pt 栏距网格，保持栏起点不动，让非末栏宽度补偿栏距变化。保留落入绝对观测误差界限的全部离散候选，允许不连续和空集。无解计失败。中点策略按排序取上中位候选。首轮干净图像采用零误差。预先对每个存活候选和每篇辅助文章试排，按首屏栅格分组。均匀先验、确定性观测下，预期熵减为各组概率乘负对数概率之和。最大化单位代价的熵减，收益为零时停止。先保存预测及选择再读被选图，更新支持集后再选择下一页。只有完成两次决策后才打开其余观测枚举对照。随机一页取全部六种结果的均值，随机两页取全部十五对无放回组合的均值。最长按纯文本字符数。预算指额外图像观测，不含本地预测渲染、已提供的文字与后验对照开销。合成真值只在评分阶段用于统计。

| 新种子策略 | 初轮几何 /40 | 复测几何 /40 | 复测编辑 /30 | 复测参数全对 /10 |
|---|---:|---:|---:|---:|
| 模型直接估参 | 0 | 0 | 0 | 0 |
| 可行集中点 | 26 | 30 | 21 | 5 |
| 最长一篇 | 26 | 30 | 21 | 5 |
| 随机一篇期望 | 26.83 | 32.17 | 23.17 | 6.5 |
| 主动一篇 | 28 | 34 | 25 | 8 |
| 随机两篇期望 | 27.27 | 33.53 | 24.53 | 7.4 |
| 主动至多两篇 | 28 | 36 | 27 | 9 |

复测 4 组单解，5 组多解，1 组空集。主动策略在 5 组上读取第一篇，在其中 2 组读取第二篇，最终 9 组全部唯一且正确。只有 5 组能区分选页策略，不作显著性或跨书泛化结论。开发组复测主动两页为 24/24。额外长文诊断恢复了空集案例中的未使用栏目，原始最左墨迹方案仍为 0/4，加入栏边共识后唯一候选 18 pt，4/4。该额外证据未计入主表。

扰动实验固定干净图恢复的结构、栏起点与字体等属性，观测端加入 0.5 和 1.0 px 高斯模糊以及灰度标准差 2 的噪声。绝对零误差覆盖 0/10。归一化灰度平均绝对差界限 0.01 下，直接比较分别覆盖 3、0 组。将渲染端模糊视作干扰参数，枚举无模糊与 0.4、0.6、0.8、1.2 px 后取最小损失，两个级别均覆盖 9 组，唯一正确仅 4 组。此为观测模型敏感性测试，不改变生产验收。噪声条件下的主动策略尚未验证。

## 复现

在根目录用新目录运行。live 和 review 会发送合成页面并收费。各命令按阶段分别执行，模型不可用时停止。研究脚本不提供扫描书生产入口。

```sh
py=.venv/bin/python
out=results/audits/a9-reproduction
$py -m scripts.audits.a9.press "$out" 1240 10
$py -m scripts.audits.a9.live "$out"
$py -m scripts.audits.a9.invert "$out"
$py -m scripts.audits.a9.score "$out"
$py -m scripts.audits.a9.invert "$out" --consensus
$py -m scripts.audits.a9.score "$out" --consensus
$py -m scripts.audits.a9.stress "$out"
$py -m scripts.audits.a8_source "$out" dense
$py -m scripts.audits.a9.review "$out"
$py -m scripts.audits.a9.recheck "$out"
```

按官方仓库准备本地权重与处理器，处理器目录内 revision.txt 写入模型提交号。texocr 依赖单独环境中的 torch、torchvision、transformers 和 accelerate，不要求核心项目安装。external 必须在隔离环境中编译模型生成的 LaTeX，另需 Tesseract eng 和 pdfLaTeX。report 汇总结果且拒绝缺失记录。

```sh
PYTHONPATH=work/a9deps HF_HUB_OFFLINE=1 $py -m scripts.audits.a9.texocr "$out" "$weights" "$processor" mps
OMP_THREAD_LIMIT=1 $py -m scripts.audits.a9.external "$out"
$py -m scripts.audits.a9.report "$out"
```

本机 results/audits/a9-dev、a9-new 保留私有实验记录。summary.json 为汇总，plan.json 为预测分组、损失和首选页，selected.json 与 controls.json 分别保留实际收缩过程和事后对照。相同源码与可行域的复测复用第一轮评分，见 consensus/identical.txt。直接估参与单点策略无支持集，coverage 和 unique 字段对它们不适用。
