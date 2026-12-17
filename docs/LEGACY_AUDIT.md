# 历史路径与冗余审查

审查基线为提交 `5d12494`。检查范围包括生产入口、模块导入、测试、脚本、函数定义和仓库内文本引用。静态结果无法排除外部 Python 调用和动态加载。

## 本次清理

- 移除下列五个无引用私有函数和字体检索中不可达的分支。保留公开接口 `fonts.default_styles`。
- 将句号测量迁入 `punctuation.py`，将位图计数迁入 `pdf_inspection.py`，保留离线引擎原有导入路径。仅在显式选择离线引擎时加载它。
- `typst_engine/literals.py` 统一字符串与普通文本转义。延迟加载 harness 导出，解除布局评测、字体探测和 IR 的循环导入。
- `formula_markup.py` 统一裸 LaTeX 和完整单层 MiTeX 包装的处理。公式证据与修订直接读取逻辑内容，代码块中的命令按字面保留。原英文样本中 12 个双重包装的表达式经本地独立编译后，PDF 中命令名残留为零。该检查没有重新识别书页，也未验证数学语义。
- 将旧引擎行距重试和最终合订分别提取为独立函数。保留两个对照引擎。验证文件新增 `verification_schema_version` 与 `reconstruction_engine_version`，旧 `engine_version` 字段仍按原格式输出。
- [兼容回归测试](../tests/test_shared_paths.py)覆盖公式输入、证据、转义、独立导入、旧版重试和合订分页保护。

## 清理前的调用关系

| 路径 | 判断与处置 |
| --- | --- |
| `v2_pipeline.py` 的 `hierarchy_v16` | 用户仍可显式选择。与默认路径共用 `run_hierarchical_vlm_harness`，通过 `v17_mode` 切换。保留对照入口，先为两个分支建立同输入的编译和证据回归，再分离旧实现。 |
| `facsimile/` | 离线对照仍可运行。默认引擎依赖其中的 `stylesheet` 句号规则，严格评测依赖 `native_renderer` 的 PDF 图像计数。先将这些共用函数及测试移到独立模块，直接删除目录会破坏导入。 |
| `harness/page_plan.py` 的直接编译与 `typst_engine/ir_compiler.py` | 两条路径都在使用。即使走 IR，`PagePlan.evidence()` 仍调用 `Block.compile()` 提取公式。已包装的公式可被 IR 重复包装，证据阶段又会拒绝反引号。优先统一公式输入校验和证据提取，保留兼容测试。 |
| 带版本号的测试、缓存和报告字段 | 版本号有兼容含义。检查使用方后再迁移。当前验证文件写入 18.0，而默认运行结果报告 17.0。后续应区分引擎版本与文件格式版本。 |

## 仅找到定义的候选

对顶层函数进行 AST 枚举，在源码、测试和脚本中统计标识符，并用仓库文本搜索复核。以下五个私有函数共 128 行。已在清理提交中移除。

| 模块 | 函数 |
| --- | --- |
| `harness/page_metrology.py` | `_measure_page_horizontal_margins`、`_measure_page_vertical_bands` |
| `facsimile/engine.py` | `_set_body_glyph_stroke` |
| `nontext/reconstruct.py` | `_estimate_table_col_widths` |
| `verification/feedback_router.py` | `_is_line_art_vectorizable` |

另有公开函数 `fonts.default_styles` 仅找到定义，需先核对外部接口。比较至少七行的顶层函数体 AST 没有发现完全一致的重复体。近似实现、嵌套函数与类方法不在此项结论范围内。

## 后续维护

1. 在陌生书籍上验证公式语义和内容覆盖，检查真实模型的新输出。
2. 从约 3000 行的 `run_hierarchical_vlm_harness` 逐步分离候选编译、反馈和合订验证。保留已有入口，逐项比较产物和错误状态。
3. 继续隔离旧版本对照入口。保留仍有测试与用户依赖的接口。
4. [绕排原型](../examples/typst-layout/regions.typ)只验证单侧轮廓与纯文本续排。后续在现有 PageIR 上扩展，避免新增独立生产引擎。
