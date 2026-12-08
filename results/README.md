# 实验结果索引

行内墨迹反演的新结果见[论文方法与实验](../docs/INVERSE_TYPESETTING_STUDY.md)。四种拟合输出及逐行记录位于 [layout/ink-fit/](layout/ink-fit/)。残余墨迹裁剪的面积、覆盖及可提取文字对照位于 [ocr/residual-study/](ocr/residual-study/)。

## 两本书的版式对照

每个 PDF 含同一本书的三张留出页，改前和试排使用相同的识别内容。试排重建选中的长正文行，其余区域保留原图。第 70 页缺少可用的共享格式证据。实验方法、候选取舍和未解决问题见[全书版式推断验证](../docs/BOOK_LAYOUT_VALIDATION.md)。

| 书籍与物理页号 | 改前 | 试排 | 局部对照 | 逐行测量 |
| --- | --- | --- | --- | --- |
| 高等数学 · 19、40、70 | [PDF](layout/layout-study/math/heldout/before/reconstructed.pdf) | [PDF](layout/layout-study/math/heldout/trial/reconstructed.pdf) | [第 40 页](layout/layout-study/math/heldout/comparison.png) | [JSON](layout/layout-study/math/heldout/comparison.json) |
| 当兵 · 9、50、100 | [PDF](layout/layout-study/social/heldout/before/reconstructed.pdf) | [PDF](layout/layout-study/social/heldout/trial/reconstructed.pdf) | [第 50 页](layout/layout-study/social/heldout/comparison.png) | [JSON](layout/layout-study/social/heldout/comparison.json) |

## 按主题查找

| 目录 | 收录内容 | 可直接打开 |
| --- | --- | --- |
| [layout/](layout/) | 全书正文格式、词组约束、文字与字体 | [词组约束验证](../docs/PHRASE_CONSTRAINT_VALIDATION.md) · [文字与字体核验](../docs/TEXT_AND_FONT_VALIDATION.md) |
| [geometry/](geometry/) | 开本、奇偶页版心、几何校正、展平和页面准备 | [数学第 20 页波浪线对照图](geometry/book-frame-study/comparison.png) · [两书端正前后对照](geometry/upright-rebuild/comparison/index.html) |
| [ocr/](ocr/) | 当前 Paddle 识别、原页对照及历史 OCR 探针 | [数学第 20 页](ocr/paddle-local/math/render/report/index.html) · [社科第 12 页](ocr/paddle-local/social/render/report/index.html) |
| [graphics/](graphics/) | 教材图形的像素观测、几何拟合、文字标注和矢量输出 | [图形重建报告](graphics/figure-reconstruction/index.html) |
| [rendering/](rendering/) | 自研排版内核的文字、公式和图文混排样例 | [渲染与提取检查](rendering/native-engine/index.html) |
| [validation/](validation/) | 真实接口探针、视觉反馈、可控退化实验 | [两页探针报告](validation/probe-hybrid/index.html) · [可控退化报告](validation/synthetic/report/index.html) |
| [audits/](audits/) | 识别、原页定位、图形拟合和排版路线的历史复核 | [排版路线审计](audits/route-audit/index.html) |
| [records/](records/) | 历次环境快照、测试记录、交付清单 | [历史交付清单](records/deliverables.json) |
| [packages/](packages/) | 各阶段生成的源码和结果 ZIP 快照 | [原生内核实验包](packages/bookrecon-native-engine-results.zip) |

## 保存与复现

命令的默认输出写入 `results/runs/`，首次运行时自动创建。复现实验可用 `--output` 指定目标。从项目根目录运行[实验脚本](../scripts/experiments/)、[识别探针](../scripts/ocr/)和[复核脚本](../scripts/audits/)。

检查开本实验的某一页时，从该页 `prepared.json` 的 `geometry.corrected_image` 打开最终图像，`valid_mask_path` 给出与之配套的掩膜。配准成功的页使用 `registered.png`，回退页使用各自记录的校正图。

复查局部公式时，`formula.pdf` 和 `formula.json` 给出实际输出、表达式和尺寸。若要查看编译输入，可在同一实验目录内按公式缓存目录名查找 `formula.tex`。输入和度量完全相同的多次试排共保留一套 TeX 源文件及配套字体。

已发布的 ZIP、线上模型请求原文和带校验值的冻结源参考记录了当时的目录名。当前脚本、查看报告和可继续排版的描述使用本索引中的实际目录。一些描述使用本机绝对路径，换机器时需重新指定资源位置。
