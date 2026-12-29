# 识别实验档案

以下为历史样本及接口记录。当前 OCR 仅提供测量与核对证据。

## 两张真实扫描页的离线验证

输入是数学第 20 页和社科第 12 页由 `prepare` 保存的校正整页，重新执行本地检测、识别和局部核验。两页均未向 OCR 或视觉服务发送请求。输出的文字和几何仍是待核验候选。

| 页面 | OCR 候选行 | 在初次 PDF 上观察到的结果 |
| --- | ---: | --- |
| 高等数学第 20 页 | 45 | 识别到了“整数部分”，生成 1 个行内数学片段。整页文字提取对照及行位置仍有偏差。[试排 PDF](../results/ocr/paddle-local/math/render/reconstructed.pdf) · [对照报告](../results/ocr/paddle-local/math/render/report/index.html) |
| 当兵第 12 页 | 33 | 本页未触发局部 VL 复读。部分行位置超限，2 行试排越界。[试排 PDF](../results/ocr/paddle-local/social/render/reconstructed.pdf) · [对照报告](../results/ocr/paddle-local/social/render/report/index.html) |

这两份 PDF 直接排印识别候选，整页评估均为 `failed`。行数是识别输出条数。缺少逐字人工真值，尚未测得 OCR 准确率。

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

