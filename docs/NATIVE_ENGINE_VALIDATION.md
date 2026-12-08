# 自研页面组合器的验证范围

主页面由项目的 `NativeDocument` / `NativePage` 场景描述、行布局和PDF绘制内核组合。HarfBuzz负责真实字体shaping；页面坐标、语义行与atom、可伸缩间隔、数学盒、图形路径、图片适配、裁剪和绘制顺序由本项目控制。LaTeX是可选的局部复杂公式适配器，不能接管页面或正文布局。

本阶段分别保留真实源小区和已知参数的组合压力页。两者不能合并成“扫描书恢复已通过”的结论。

## 真实源小区

`results/audits/route-audit/inline-reference.json` 和 `canonical-anchors.json` 记录数学PDF物理第20页原像素 `[195,1635,712,1755]` 中的“例如，[5/7]=0，[√2]=1，”前缀。它属于一条继续向右的原物理行。18个字／符号组有原像素墨迹框、明确坐标映射、分数上下关系、完整方括号及根号覆盖关系；数据状态为assistant视觉草稿，未冒充人工gold。

现canonical坐标为左上角PDF bp：小区范围约 `[46.9773,391.8257,170.6611,420.9028]`，局部画布约 `123.6838×29.0771 bp`。这些是原墨迹经现几何映射得到的观测，不是出版社的字体基线或排版参数真值。

原分子5、分母7、普通0、根号内2的墨迹高度比例为 `28:27:27:28`。原分数数字近于普通数字大小；完整方括号上端比最高分子墨迹低约7个原像素。应将语义结构与光学样式分开，不从裸LaTeX命令推断script字号，也不强迫所有墨迹框严格包含。

当前示例提供一个人工源锚点和光学参数辅助的native候选，不是自动OCR恢复实验。`results/rendering/native-engine/roi-comparison.json` 在固定源坐标、无自由配准下给出前景距离P95为1 bp、IoU约0.255742，明确只是描述性比较；内容确认、字体、标点、根号字形和完整物理行恢复尚未验收。不能因为没有使用原图贴回，就宣布原书相似性达标。

下一步仍按R1内容与锚点给定、R2内容给定而位置自动求解、R3使用当前识别证据逐层验证。每层使用相同候选/渲染预算；原图贴回只作R0视觉对照。原生已知参数control也不计入扫描恢复成绩。

## 六图组合压力页

生成器为 `bookrecon.native_fixtures`。它不配置字体，要求调用方提供 `title`、`label`、`small` 三个样式。数据和页面均明确标注 `DIAGNOSTIC`、`is_reconstruction_result=false`。

```bash
uv run python -m bookrecon.native_fixtures
uv run bookrecon native-demo --output results/rendering/native-engine
```

第一条生成 `pressure.page.json`、`pressure.acceptance.json` 和六个不同的RGB诊断资产；第二条把压力页连同其他局部证明页组合到自研PDF。若需要验证局部LaTeX适配器，可为 `native-demo` 显式添加 `--include-latex`；默认不调用TeX或远端服务。已有v2描述可用 `native-render document.json --pages native-composition-pressure-diagnostic` 单独输出该页。

压力页为612×792 bp，有六个不同图片、显式contain/cover/stretch、可见图内CJK和Latin文字、闭合路径、三次Bezier、嵌套矩形与evenodd复合圆环裁剪、页面空间clip下的平移路径，以及分层绘制。输入列表特意未按layer排好，最后一个白背景的layer为-1000；若后端忽略layer，它会擦掉整页。同层对象依原顺序绘制。这里的layer是绘制顺序分组，不承诺可切换的PDF OCG层。

八个平坦区域色值探针检查孔洞、clip交集、clip之外的背景、变换路径、前后层遮挡和同层稳定顺序；另外检查cover溢出不能越过viewport、contain留白不能被拉伸填满。所有比较基于实际导出的PDF重新渲染，不只检查内存中的描述。

可复现检查入口为 `native_verify.verify_pressure(document, artifact, output)`。它根据pressure页面ID及实际导出页集合定位PDF页，不假定第8页，也不使用artifact已有PNG。每次读取当前PDF字节并写入带当前散列的未完成状态，随后保存同一字节快照、用Poppler独立渲染、重新提取文字和检查XObject。完成前还确认源PDF散列未变化；工具或解析中途失败时不会遗留上一次的通过状态。结果自动写为 `pressure.qa.json`，独立图和PDF快照位于 `qa/`。

一次初始导出中，平移蓝色路径没有显示在正确位置，八个探针有一个失败：页面空间clip被item变换重复移动。修复后独立以288 dpi重新渲染，八个探针全部通过，额外三个图片适配探针也通过；实际PDF有六次图片绘制和六个不同的image XObject，放置框误差均小于0.001 bp。`pressure.qa.json` 保留实际PDF散列、所有期望/实际色值、图片框、字体嵌入及ToUnicode检查。

pdfplumber与Poppler的原始提取均包含所有期望标签。pypdf在部分CJK／Latin字体边界处额外加入空格；其原始不匹配项明确留在QA中，只折叠空白重复后全部字符及单词分隔均可恢复。没有删除标点、改写圈码或把不同文字归一化。`tests/test_native_fixtures.py` 对实际PDF、实际渲染、图片适配、嵌入字体、文字映射、裁剪与图层作回归。

## 这些检查能证明什么

压力页证明所列自研组合功能能够落成真实PDF对象，并发现了一个真实裁剪缺陷。它不证明任意SVG/CSS/filter均受支持，不证明任何书页已经恢复，也不证明字体反演或运行时视觉反馈有效。应继续分别报告页面组合能力、真实源小区相似性、自动识别/定位、跨页样式推断和整书验收。
