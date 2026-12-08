# 真实扫描图形局部重建验证

记录日期：2026-11-18，Asia/Shanghai。本记录对应 `results/graphics/figure-reconstruction/` 的持久化原型和 `results/audits/figure-fit-audit/final-export/` 的独立复核。

本轮证明了一个有限但真实的环节：给定两幅原书图形的结构、标签转写和较宽的搜索窗口，程序可以从实际扫描像素测量几何，使用自研排版器输出可见 PDF 文字和矢量图形，并在重新打开实际 PDF 后检验点型、箭头、连接和标签。两图得到 `passed_known_structure_candidate`；整页集成候选仍为 `needs_review`。这不是自动图形识别、原书字体恢复或整书保真验收。

## 样本与独立证据

输入来自数学教材物理 PDF 第 20 页、印刷页码 5 的图 1-3 和图 1-4。页码标识为 `math:p0020`。这两幅图所在页面一直用于开发，不能作为独立测试页。这里使用真实扫描和当前几何校正坐标，没有把原生 PDF 控制样例当作恢复实验。

[冻结源参考](../results/audits/figure-fit-audit/source-reference.json) 是在查看拟合候选前直接读取原始 PNG 形成的审计；[SHA-256](../results/audits/figure-fit-audit/source-reference.sha256) 固定其字节。[源证据入口](../results/audits/figure-fit-audit/index.html) 展示原始裁剪、校正裁剪和标签标注。参考包含 13 条结构断言、12 个标签墨迹记录和原始全页像素到当前 canonical PDF bp 的映射。它由助手目视和简单阈值测量形成，**不是独立人工认证的出版社真值**，也没有从候选的自报结构复制答案。

冻结记录里的两个图像路径是采集时的地址。整理后的图像可在此打开并核对摘要。[原始扫描](../results/validation/probe-hybrid/math/pages/page-0020/original.png) · [校正图](../results/audits/upright-audit/math-raster-upright.png)

需要从像素复算时，从项目根目录运行 `.venv/bin/python scripts/audits/build_source_reference.py`。新测量写入 `results/runs/figure-source-reference/`，可以与冻结记录逐项对照。

原始 PNG SHA-256：

```text
5e019bfedd6f6a4f827a8c3ff38172ee6b663a06f51dcb9efd167c89c8f5df27
```

两图的明确源特征为：

| 区域 | 独立源观察 | 验收含义 |
| --- | --- | --- |
| 图 1-3 | V 形两支在原点相接，没有另画实心原点 | 不能自动补一个黑点；不能让两支越过原点形成短 X 尾 |
| 图 1-4 | 原点实心，纵轴 ±1 处空心 | 点型属于内容，不能作为普通描边参数互换 |
| 图 1-4 | 上方支线仅向右，下方支线仅向左 | 不能只核对水平线数量而忽略方向与端点关系 |
| 两图 | x 轴正端向右、y 轴正端向上有箭头；函数支线末端没有箭头 | 函数语义不授权在有限源笔画末端新增箭头 |
| 两图 | 原点标签视觉为斜体 O | 源像素不足以唯一确认 Unicode O/0，应保留转写不确定性 |
| 图 1-4 | `y=sgn x` 的 y、x 斜体，`sgn` 直立 | 不能为整串标签选同一种斜体样式 |

图 1-4 的源像素提供了稳定的点型证据。在灰度阈值 128、145、170 下，两个空心点内半径 2.5 px 的墨迹率均为 0，并有约 71–82 px² 的闭合白洞；实心原点内盘墨迹率均为 1，没有白洞。因此验收不能仅凭候选声明 `marker="open"`，还必须检查实际导出后的白心、环线和轴线遮挡。

标签的墨迹边界可测量，出版社字体和字号没有真值。[条件字号试算](../results/audits/figure-fit-audit/label-font-hypotheses.json) 只把独立本地 Termes 的单字轮廓高度与源墨迹高度匹配，得到约 7.78–8.42 bp 的搜索线索，不构成字体识别。实际候选的字号由其自身字体度量决定；字号不同不能直接推出源字号恢复正确或错误。

## 本轮实现路径

已知结构输入声明线段、V 形分支、箭头、点标记、标签及关系，几何种子主要是归一化的宽窗口，不提供最终端点坐标。程序从校正源图提取 LSD 线候选，再用原始墨迹截面拟合直线；空心点依据白洞和径向边界，实心点依据局部距离变换和圆形边界，箭头依据轴线及法向宽度剖面。失败对象保留 `review`，不会把种子坐标冒充测量结果。

连接约束在已有原像素支持下修正有限端点，并保留原始观测。例如早期两条 V 支线各自延长到交点下方；最终版本通过两条独立拟合直线的交点与源像素支持收端。符号函数支线在原拟合直线上投影到点标记附近，保持水平线方向，避免为了相交而扭斜整条线。

标签内容作为已知转写输入，程序测量其像素连通域，再用原生字体轮廓拟合自然字号和基线。候选记录 `content_given=true`、`source_visual_draft` 和 `font_identity_recovered=false`。这里的“标签已测量”指位置和候选字体参数已测量，**不指内容已经人工确认，也不指 OCR 自动识别成功**。

最终绘制采用自研页面组合、文字塑形和 PDF 输出。`native/figures.pdf` 两幅拟合图及轮廓基线没有调用 LaTeX。整页候选复用旧书页转换时仍可包含已有的局部公式适配资产；不能把两图未用 LaTeX 扩展成整页完全未使用 LaTeX。两种情况的主页面布局均由自研组合器完成。

## 最终实际文件与复核

[主结果入口](../results/graphics/figure-reconstruction/index.html)、[汇总 JSON](../results/graphics/figure-reconstruction/summary.json) 和 [四页 PDF](../results/graphics/figure-reconstruction/native/figures.pdf) 是本轮持久产物。PDF 第 1–2 页为已知结构拟合，第 3–4 页为同源的轮廓描摹基线，后两页沿用已拟合的真实文字标签。

本次复核的四页 PDF SHA-256：

```text
2d4e9c9d80031611c7379d1cee69541934cb9ffe2a05261411c5dd2fa62ebf28
```

主评估器重新打开实际 PDF，比对绘制路径和字形执行、检查字体嵌入及 ToUnicode、重新抽取标签并独立渲染；源几何比较使用固定坐标，不做自由配准。其结果为 15 个几何对象和 10 个标签完成测量，两幅拟合图全部获得 `passed_known_structure_candidate`。

另有一份[独立复核结果](../results/audits/figure-fit-audit/final-export/final-pdf-audit.json)和[可浏览的源／拟合／轮廓对照](../results/audits/figure-fit-audit/final-export/index.html)。该复核脚本不导入 figure fitter/evaluator，也不读取候选对象；它仅用场景的源区域坐标定位，将冻结的原始源中心映射到实际 PDF，重新以 Poppler 600 dpi 渲染，使用 pdfplumber/pypdf 重新读取实际路径、填色、标签与字体。固定中心检查补充了“候选 bbox 与错误 PDF 同时漂移，仍互相吻合”的盲点。

| 实际文件检查 | 图 1-3 | 图 1-4 |
| --- | --- | --- |
| 图形区域的图像对象 | 0 | 0 |
| 实际圆形标记路径 | 0 | 3，类型为空心／实心／空心 |
| 实际箭头三角形 | 2，向右和向上 | 2，向右和向上 |
| V 形两支端点 | 同点，距独立源近似原点 0.180 bp | 不适用 |
| 上／下支线端点距独立源点中心 | 不适用 | 0.224／0.388 bp |
| 实际标记中心相对源读数的误差 | 不适用 | 0.193–0.335 bp |
| 固定源位置的实际渲染内盘 | 不适用 | 空心 0、实心 1；三个阈值均通过 |
| 标签提取、字体嵌入和 ToUnicode | 通过 | 通过 |

这里源点坐标约有 2 px（约 0.48 bp）的人工读数不确定性，表中小数不应解释为出版社几何真值的高精度恢复。

主评估的图形前景指标如下。两个区域分别排除了 **14.96% 和 12.75% 面积的标签窗口**，所以该指标不能用来证明标签字形、字号、字重已经恢复。1.5 bp 是本轮预设的几何门限，不是所有局部字符细节的验收容差。

| 排除标签后的固定坐标指标 | 图 1-3 | 图 1-4 |
| --- | --- | --- |
| 重建前景 → 源前景距离 P95 | 0.240 bp | 0.240 bp |
| 源前景 → 重建前景距离 P95 | 0 bp | 0 bp |
| 前景 IoU，描述性指标 | 0.8510 | 0.8583 |
| 重建／源前景墨迹面积比 | 1.0892 | 1.1464 |

零距离分位数表示阈值化、采样后的前景重叠，不表示扫描退化、字体和出版社原始参数都已恢复。墨迹面积比也表明清晰拟合线与源墨迹并不完全相同。

## 目视复核与整页集成

已查看独立渲染的拟合页、轮廓页、整页候选和图形放大图。最终拟合页未发现原点短 X 尾、支线穿过空心点后继续外伸，或新增的标签碰撞；`y=sgn x` 的直立／斜体层级保留。轴顶端 y 与箭头的间隙较小，原图也存在这种近邻关系；这不是对字体细节已恢复的认定。

轮廓页仍可见扫描边缘的毛边和笔画厚度变化，与干净的中心线拟合页有明确视觉区别。轮廓基线是填充多边形的外观近似，不是箭头、节点或路径连接语义的恢复。两页分别有 2／1 条复合轮廓对象、1592／294 个轮廓顶点，第二图保留两个孔洞；真实标签数量为 4／6。其像素边界采用像素单元边界，已避免直接以边界像素中心填充导致的半像素收缩。

[整页候选 PDF](../results/graphics/figure-reconstruction/book-candidate/reconstruction.pdf) 只替换两个已知图形原图区域。[独立整页检查](../results/audits/figure-fit-audit/final-export/book-candidate-audit.json) 发现两个图形区域各有 4 条直线和 2／5 条曲线路径，均无图像对象；全页仍有 4 个图像对象。[实际图形放大图](../results/audits/figure-fit-audit/final-export/book-candidate-figures.png) 显示两图在原有位置关系中正常组合。整页候选 SHA-256 为：

```text
e951fec0428b523b5e2b4bda2df00cd356f40368fc01aa1ba04918ff9f27a23e
```

该整页仍为 `needs_review`：图注保留了前一阶段较细的替代字形，正文存在真实文字与原图区域的观感差异，其他内容和公式未在本轮建立独立真值。图形局部通过不能使这些问题自动通过。源参考记录了两个图注，但当前拟合窗口没有覆盖图注，也没有将其作为自动恢复结果。

## 故障注入与可证伪性

四个错误候选均实际导出 PDF，并在保留原有证据、置信度或关系声明的情况下执行评估。除主评估器的结果外，独立源坐标审计再次读取四份错误 PDF，均拒绝；[独立错误样例汇总](../results/audits/figure-fit-audit/final-export/faults-summary.json) 记录了各文件的当前哈希。

| 故障 | 独立实际 PDF 拒绝依据 |
| --- | --- |
| 空心点改实心 | 实际圆路径填色与固定源坐标内盘墨迹不符 |
| 箭头反向而方向元数据不变 | 根据实际三角形的尖角推导方向，不能得到向右／向上的轴箭头组合 |
| V 形端点断开而关系声明不变 | 实际两条线段的近端没有落在冻结源原点附近 |
| `−1` 丢失负号 | 实际标签提取不包含应有的负号标签 |

另外，针对“正确候选 IR、错误写入器”的回归测试直接将已导出 PDF 中空心点的白填色改黑，保持候选不变；重开的路径颜色和独立渲染内盘检查均拒绝。这避免仅对候选自报结构评分。

这些反例仍没有覆盖所有图形语义。裸黑色交叉无法凭像素或两个独立 PDF 路径唯一判断是否逻辑相连；需要节点、空隙、跨线桥或明确内容证据。未知交叉不能默认判为已验证连接。

## 运行与下一步验证

从当前书页描述重跑本地实验：

```bash
uv run bookrecon figure-demo \
  --spec results/geometry/upright-rebuild/math/book.json \
  --output results/graphics/figure-reconstruction
```

重跑独立源坐标审计：

```bash
.venv/bin/python scripts/audits/audit_figure_export.py \
  --pdf results/graphics/figure-reconstruction/native/figures.pdf \
  --document results/graphics/figure-reconstruction/native/document.json \
  --scene-dir results/graphics/figure-reconstruction/scenes \
  --output results/audits/figure-fit-audit/final-export
```

单独的轮廓基线入口为 `bookrecon figure-trace IMAGE --dpi 300`。没有已知标签场景时，它会连同文本墨迹一起描成不可搜索的路径，不能作为正文真实文字恢复方案。已实际运行的 [generic-outline PDF](../results/graphics/figure-reconstruction/generic-outline/reconstruction.pdf) 经独立重开检查为 1 页、0 个图像对象、0 个字符对象；[trace-summary](../results/graphics/figure-reconstruction/generic-outline/trace-summary.json) 将此明确标为 `outline_diagnostic`。零图像不等于文字已经可搜索。

两图实验的初次运行耗时约 6.78 秒；当前 `summary.json` 记录的缓存可用重跑约 1.62 秒，新增远端 OCR 与 VLM 调用均为 0。这是当前机器的一次本地运行记录，包含的资产、缓存和工作量不能代表整书速度或模型调用成本。最终项目全套测试记录为 **250 passed，40.75 秒**；图形与 CLI 相关定向测试为 **37 passed，5.29 秒**。定向测试与全套有重叠，不将两项计数相加。这些软件回归结果也不能替代独立源图保真验收。

下一最小验证应先冻结一个未参与开发的真实局部及其独立结构／标签参考，至少增加弧线、相邻标签或遮挡情形，再以固定窗口、固定阈值和相同渲染器运行。失败时先报告是内容、结构、定位还是字体问题，不能修改测试参考后仍称为独立测试。若要检验自动识别路线，应单独撤掉已知结构／转写输入，并将其错误率与几何拟合误差分开；若要检验视觉反馈，应保持内容、初始参数和排版器相同后比较真实试排结果。目前这两类实验均未由本轮结果证明。
