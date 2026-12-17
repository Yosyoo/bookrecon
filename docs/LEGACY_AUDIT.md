# 历史路径与冗余审查

本次检查以提交 e695296 之后的工作区为准。检查范围包括生产入口、模块导入、测试、脚本、函数定义和仓库内文本引用。静态结果无法排除外部 Python 调用和动态加载。

## 仍有调用的旧实现

| 路径 | 判断与处置 |
| --- | --- |
| `v2_pipeline.py` 的 `hierarchy_v16` | 用户仍可显式选择。与默认路径共用 `run_hierarchical_vlm_harness`，通过 `v17_mode` 切换。保留对照入口，先为两个分支建立同输入的编译和证据回归，再分离旧实现。 |
| `facsimile/` | 离线对照仍可运行。默认引擎依赖其中的 `stylesheet` 句号规则，严格评测依赖 `native_renderer` 的 PDF 图像计数。先将这些共用函数及测试移到独立模块，直接删除目录会破坏导入。 |
| `harness/page_plan.py` 的直接编译与 `typst_engine/ir_compiler.py` | 两条路径都在使用。即使走 IR，`PagePlan.evidence()` 仍调用 `Block.compile()` 提取公式。已包装的公式可被 IR 重复包装，证据阶段又会拒绝反引号。优先统一公式输入校验和证据提取，保留兼容测试。 |
| 带版本号的测试、缓存和报告字段 | 版本号有兼容含义。检查使用方后再迁移。当前验证文件写入 18.0，而默认运行结果报告 17.0。后续应区分引擎版本与文件格式版本。 |

## 仅找到定义的候选

对顶层函数进行 AST 枚举，在源码、测试和脚本中统计标识符，并用仓库文本搜索复核。以下五个私有函数共 128 行。此次仅记录，未删除。

| 模块 | 函数 |
| --- | --- |
| `harness/page_metrology.py` | `_measure_page_horizontal_margins`、`_measure_page_vertical_bands` |
| `facsimile/engine.py` | `_set_body_glyph_stroke` |
| `nontext/reconstruct.py` | `_estimate_table_col_widths` |
| `verification/feedback_router.py` | `_is_line_art_vectorizable` |

另有公开函数 `fonts.default_styles` 仅找到定义，需先核对外部接口。比较至少七行的顶层函数体 AST 没有发现完全一致的重复体。近似实现、嵌套函数与类方法不在此项结论范围内。

## 维护顺序

1. 统一公式编译与证据生成，验证非法输入在候选选择前即被拒绝。
2. 从约 3000 行的 `run_hierarchical_vlm_harness` 逐步分离候选编译、反馈和合订验证。保留已有入口，逐项比较产物和错误状态。
3. 独立清理无引用函数及仅供它们使用的依赖。每组运行关联测试和全套回归，避免混入版面算法变更。
4. [绕排原型](../examples/typst-layout/regions.typ)只验证单侧轮廓与纯文本续排。后续在现有 PageIR 上扩展，避免新增独立生产引擎。
