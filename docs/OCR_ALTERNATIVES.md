# Paddle OCR 运行说明

新书默认用本地 PP-OCRv6 识别校正后的整页。RapidOCR 和 ONNX Runtime 执行 Paddle 的检测与识别权重，返回物理行框、文字候选和置信度。配置了本地 PaddleOCR-VL-1.6 后，再对匹配的行内公式及强调词组裁剪复读。图表、照片和漏识别的文字可能落在行框外，这些区域以源图裁剪保留待复核。当前本地流程尚未验证整页公式结构、表格结构和多栏阅读顺序。

从项目根目录运行以下命令。仅识别时无需远端凭据。全流程中的视觉反馈单独读取 VLM 配置。

```bash
uv sync --locked --extra local-vl
uv run --locked --extra local-vl bookrecon ocr 'data/books/高等数学·上册 第七版 (同济大学数学系).pdf' --pages 20 --config configs/probe.yaml --output results/runs/math20
uv run --locked bookrecon render results/runs/math20/recognized.book.json --output results/runs/math20/render
```

`ocr` 也接受由 `prepare` 生成且尚未识别的页面描述。`probe` 和 `run` 共用相同的识别步骤。省略配置文件时只运行本地 PP-OCRv6；仓库中的探针和批量配置另启用本地 VL。需要 Paddle 官方托管解析服务时，可显式设置 `ocr.provider: paddle` 并配置服务令牌。已移除 DeepSeek OCR 联网客户端和独立探针，旧的 `hybrid` 配置会在加载时被拒绝。[运行配置](../configs/probe.yaml)

## 两张真实扫描页的离线验证

输入是数学第 20 页和社科第 12 页由 `prepare` 保存的校正整页，重新执行本地检测、识别和局部核验。两页均未向 OCR 或视觉服务发送请求。输出的文字和几何仍是待核验候选。

| 页面 | OCR 候选行 | 在初次 PDF 上观察到的结果 |
| --- | ---: | --- |
| 高等数学第 20 页 | 45 | 识别到了“整数部分”，生成 1 个行内数学片段。整页文字提取对照及行位置仍有偏差。[试排 PDF](../results/ocr/paddle-local/math/render/reconstructed.pdf) · [对照报告](../results/ocr/paddle-local/math/render/report/index.html) |
| 当兵第 12 页 | 33 | 本页未触发局部 VL 复读。部分行位置超限，2 行试排越界。[试排 PDF](../results/ocr/paddle-local/social/render/reconstructed.pdf) · [对照报告](../results/ocr/paddle-local/social/render/report/index.html) |

这两份 PDF 直接排印识别候选，整页评估均为 `failed`。行数是识别输出条数。缺少逐字人工真值，尚未测得 OCR 准确率。

## 本地 VL 与自研排版器的正式入口

从 2026-11-18 起，运行时可以在已有单行识别和排版之间加入本机 PaddleOCR-VL-1.6。适用对象是有中文正文和行内数学的扫描页，以及已经从像素中找到波浪强调线的文字行。模型只读取校正图中的裁剪。字符框和波浪线的量测使用本地 RapidOCR 与原图。

对于一条尚待确认、当前由单个文本片段组成的行，程序执行以下检查。

1. 版面行和图像 OCR 行的重合面积必须超过两个框中较大面积的 65%，并且能双向唯一对应。
2. VL 读取整行并给出行内公式。程序利用相邻的中文原文，同时在现有转写和 OCR 字符框中寻找唯一的替换区间，保留该区间以外的文字、断行和位置。
3. 根据找到的字符框从原图另取公式裁剪，让同一模型以公式模式再读一次。两种读数一致且公式能用行内的实际字体成功试排，才生成数学片段并记录来源。内容状态仍是候选。截断、位置歧义、符号分歧和公式试排失败均保留原文，原因写入逐行证据。
4. 对已有结构化片段的候选行，可对照 VL 强调标记与原图波浪线，再由词组排版步骤验证两端位置和字底净距。确认过的行、已被裁剪取代的文字不参与公式替换。当前自动替换要求公式两侧都有可匹配的汉字，跨行公式、纯公式行及行首行末缺少锚点的公式仍依赖原有识别或复核。

### 运行方式

已有 BookSpec 和本机模型时，可以在项目根目录运行下面的命令。该命令离线执行，输入描述保持原版本，修改后的内容另存为 `candidate.book.json`。其中 `before` 表示采用新内容后、调整词组位置前的排版。

```bash
uv run --locked --extra local-vl bookrecon phrase-fit \
  results/layout/phrase-study/heldout-40/diagnostic.book.json \
  --vl-model models/PaddleOCR-VL-1.6 --output results/ocr/local-vl-route/math40
```

从扫描 PDF 新识别时，在现有配置的 `ocr` 下添加 `local_vl_model: models/PaddleOCR-VL-1.6`。普通 `run` 和 `probe` 会在原 OCR 解析后、初次排版前执行公式核验。配置中的原 OCR 服务和视觉反馈服务仍按各自方式运行。仅复用已有观测的 `run --spec` 会沿用给定内容，需要重新核验未确认行时使用上面的 `phrase-fit`。自动波浪线试排及最终 PDF 位置验收由 `phrase-fit` 提供。

`vl-evidence/page-NNNN.json` 记录原值、行读数、局部裁剪范围、公式读数、是否写入候选及复核原因。`vl-cache` 按实际像素、提示、模型文件和推理版本缓存。`observations.json` 保存波浪线与最终 PDF 的量测。对公式的两次读取来自同一模型，仍可能出现相同识别错误。

### 真实页面验证

| 数学教材物理页 | 通过新入口得到的结果 | 实际 PDF 与局限 |
| --- | --- | --- |
| 19，诊断行 | 自动写入三个行内数学片段，其中值域符号恢复为带下标的 `R_f` | “自然定义域”通过对齐复测，“图形”待复核。[逐行证据](../results/ocr/local-vl-route/math19/vl-evidence/page-0019.json) |
| 40，诊断行 | 从原有 `{x}` 自动定位裁剪，公式读数与行读数均为带下标的 `{x_n}` | PDF 中可提取 x 和下标 n。两个强调词组仍未同时满足行末与词组端点约束。[诊断 PDF](../results/ocr/local-vl-route/math40/final/reconstruction.pdf) · [定位与替换证据](../results/ocr/local-vl-route/math40/vl-evidence/page-0040.json) |
| 20，整页候选 | VL 给出“整数部分”的强调范围，并与像素独立定位匹配 | 七处像素关联中五处通过最终位置复测。“分段函数”虽获模型支持，实际 PDF 复测仍回退。[整页 PDF](../results/ocr/local-vl-route/math20/final/reconstruction.pdf) · [波浪线验收](../results/ocr/local-vl-route/math20/observations.json) |

上述试验使用本机权重，没有付费调用。公式以数学片段另存，通用 PDF 文字提取器可能把下标单独排到下一行。第 19、40 页交付的是指定文字行的诊断 PDF，整书效果仍需更大范围的验证。

旧实验中针对第 40 页固定原值与公式的替换脚本已退出使用。六个固定裁剪的历史探针复用同一个推理实现，重跑另存 `replay.json`。本地模型权重存放在 `models/PaddleOCR-VL-1.6/`，该探针的原始响应和裁剪见[实验目录](../results/ocr/vl16-probe/)。曾位于实验目录的重复依赖现在由项目锁文件中的 `local-vl` 可选组提供。

## 历史 DeepSeek OCR 接口实验

以下记录用于核对过去的扫描结果、请求和费用。

## 2026-11-16的三次独立协议探测

| 页面 | 模式 | 实测输出 | 排版限制 |
|---|---|---|---|
| 数学PDF第20页 | rich_layout_recognition | 20个区域，含正文、5个公式、2幅图、图注、页眉页码；公式返回LaTeX | 多行正文合并为段落，不能直接当原书文字行 |
| 社科PDF第12页 | rich_layout_recognition | HTTP成功且stop，但文本为空 | 判为无可用识别内容；不接受空结果 |
| 同一社科页、相同PNG | text_recognition | 1030字符，含正文、引文、脚注和页码 | 该次响应无坐标，原书断行被合并 |

三次接口按返回成功页数估算费用合计 **¥0.0045**；官方中文价格为每1000页¥1.5，OCR返回的token仅用于参考，不按token计费。原始响应、请求散列及费用账本在 `results/ocr/deepseek-ocr-probe/`、`results/ocr/deepseek-ocr-text-probe/`。这次只观察到某页某模式返回空值，未确定其原因，也不能据三次结果估计普遍失败率。

数学页原始区域叠加图、逐区域原文和JSON均已保存。`stop` 只能表示输出结束，不能证明非空、原文正确、公式结构正确或保留了原书断行。

## 2026-11-17主探针结果

新几何图与历史PNG的字节散列不同，因此实际新增3个成功OCR请求：数学rich、社科成功空rich、社科text补充，OCR费用估算合计¥0.0045。随后恢复中的3次OCR缓存命中均复用本轮已付费请求，没有再次收费。它们与11月16日的独立三次协议探测分开记账。

最终两页PDF与本地对照报告已生成，均为 `needs_review`。数学真实文字对象覆盖54.91%，裁剪占页面积19.22%；社科文字对象覆盖100%，但33行尚未人工确认，不能称为100%OCR准确率。行内公式无法可靠定位而保留整行/段落，是当前数学文字覆盖偏低的直接限制之一。

本轮总计6次VLM和3次OCR，费用估算¥0.774282，其中4次VLM推断因thinking占满输出而失败；关闭thinking后两次真实反馈返回有效JSON，布局操作又因baseline=0违反坐标约束被拒绝。主探针没有完成推断/排序/反馈三阶段，也未证明视觉反馈改善。完整指标、全部失败费用、实际token和整书预算代理的限制见 `docs/EXPERIMENTS.md`；当前DeepSeek配置显式设置 `vlm.thinking_mode: disabled`、`vlm.contract_attempts: 1`。

随后根据原图及真实排版审计，在已有内容上完成不新增远端调用的本地端正版式修正，结果位于 `results/geometry/upright-rebuild/`。OCR观测通过原图像素映射转移到新几何，保留原始响应及其图像散列，不将旧缓存冒充新图识别。横线、共同左边界和显示公式实际占位已修正；数学页码因斜体数字、两侧点号身份和中线摆位未完全确认，保留约占页面0.1163%的明确小范围原图。数学文字对象覆盖相应变为54.11%，社科仍为100%，两页均待复核。这个后续改进来自本地几何与排版修正，不能归功于新增OCR或AI视觉反馈。

