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
