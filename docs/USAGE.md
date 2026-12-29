# 运行与复核

在项目根目录使用 Python 3.12 和项目虚拟环境。可用 `uv sync --locked` 同步依赖。原书、字体、模型权重、凭据和试验结果都留在本机。

## 开始一次重建

```bash
.venv/bin/bookrecon doctor
.venv/bin/bookrecon auth --show
.venv/bin/bookrecon vision-check
.venv/bin/bookrecon run "$SCAN" --pages "$PAGES" --rounds 3 \
  --config configs/vision-probe.yaml --output "$RUN"
```

先将 `SCAN` 设为原书路径，`PAGES` 设为从一开始的 PDF 物理页号集合，`RUN` 设为新的结果目录。省略页号会处理全书。运行时会向选定的模型服务发送扫描页、局部裁片、文字和排版预览。图片验证、校准、组合和复核会产生模型费用。以终端环境变量、项目根目录 `.env`、配置文件的顺序选择设置。缺少配置时可执行 `.venv/bin/bookrecon auth`，用隐藏输入保存。请勿将密钥放入命令历史。

`.venv/bin/bookrecon studio` 启动本机工作台。仅需检查书页时可独立使用 `census`、`measure`、`spec`、`fonts`、`decode`、`discover`。这些工具不发布重建成品。

## 结果和失败

- 先核对退出码和 `quality.json`。有合订稿时，`pdf_generated`、`verification_complete`、`verification_passed`、`accepted` 分别表示合订生成、报告与页映射完整、程序验证通过、允许交付。失败可能早于合订，届时查看错误与已保存的追踪。
- 只有通过的任务才会发布顶层 `book.pdf` 和 `book.typ`。编辑时保留同目录主题与资产。未通过的合订物仅存于 `hierarchy_typst/`，供内部查错。工作台不提供其成品下载。
- 查看 `verification.json` 的五类证据与未知项，核对 `hierarchy_typst/trace.jsonl`、`solver_trace.jsonl` 和每张对照图。页数、公式语义、阅读顺序、图注归属、遮挡和字重需要分别检查。
- 独立复核可执行 `.venv/bin/python scripts/audits/assembled.py "$RUN" --output "$AUDIT" --dpi 144`，其中 `AUDIT` 为新目录。脚本校验输入与合订文件，包含续页。OCR 和 PDF 文字层的顺序指标仅为代理值。若合订后复核中断，缺少最终报告，脚本会核对 Typst 编译摘要和逐页来源映射。此时 `range_source` 为 `interrupted_source_maps`，`reported_quality` 为空，不能作为交付依据。

## 实验

留出命令、校准隔离和主题冻结见[多模态重建与验收](SEMANTIC_RECONSTRUCTION.md)。当前本地书籍均为开发集。评测分组和历史失败见[泛化复核](GENERALIZATION_REVIEW.md)。

## 区分物理幅面与页内分布

独立合订审计保留等物理比例的对照图。先对照 `source_trim_bp`、`program_trim_bp` 和各输出的 `trim_bp`。再看 `first_output_ink_projection`，它对首张输出和原图分别按自身宽高归一化，以反相灰度作为质量，计算各轴累积分布差的绝对值积分（1024 个中点近似）。`x_w1` 和 `y_w1` 的单位是页宽和页高的比例。重心偏移取输出减原图，向右和向下为正。`mean_darkness_ratio` 是平均反相灰度之比。任一图全白时返回空值。

该检查不改变排版或验收。纸色、插图和续页都会影响统计。即使两轴投影完全相同，局部内容也可能互换。续页仍需逐张检查。

## 配对核查拉丁字母字重和斜体

如果原书有可用文字层，分别将两个任务的独立合订审计写入各自的 `assembled/`，再执行下列命令。两次输出须来自同一本书和同一组物理页。输出文件须为新文件。

```sh
.venv/bin/python scripts/audits/paired_typography.py "$SCAN" "$BEFORE" "$AFTER" --output "$REPORT"
```

脚本检查三个 PDF 的摘要和页映射，按原书物理页收集全部续页。它以 PDF 绘制顺序对齐连续匹配的至少四个 ASCII 字母，仅在两版都匹配且字体名称可解释的同一批源字符上比较粗体和斜体。结合 `source_letters`、`source_with_style`、`matched_before`、`matched_after` 和 `common` 查看覆盖范围。字体名仅提供字形风格线索。短片段、数学字体、不可识别名称或空文字层可能无法评估。不得用此报告替代扫描件检验，也不得将文字层送入重建。
