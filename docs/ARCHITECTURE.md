# BookRecon 生产架构

目标是由多页扫描反推排版参数并生成可编辑文档。扫描图像存在字体替代、裁切、采样尺度与印刷变形等不确定性。系统应保留观测、模型选择、实际排版与验证证据，使每个误差可追溯。

| 阶段 | 输入与决策 | 可核对的证据 |
| --- | --- | --- |
| 物理测量 | 对非留出页面测量字格、奇偶页边距、字形、行距及候选开本 | measure.json、spec.json、measurement_scope.json |
| 书级设计 | 真实视觉模型判断代表页、字体样张与页型，程序锁定共享样式 | whole_book_census.json、book_design.json、book_theme.typ |
| 页面语义 | 模型读取扫描与候选来源，决定内容、分组、次序、平行栏及绕排 | plan-p*.json、source-p*.json、page_ir/ |
| 求解 | 程序绑定区域与资产，Typst 实排。按内容、分页、碰撞和位置评估方案 | solver_trace.jsonl、trace.jsonl |
| 修订与验收 | 扫描、渲染、遗漏区域和编译错误反馈给模型。合订后复查输出范围和视觉证据 | verification.json、quality.json、compare-p*.png |

同页跨栏内容可以由多个流组组成。栏内的独立图形通过资产 ID 绑定，图文次序来自模型，程序按来源实测宽度绘制图形。具备独立文字框和重复共同栏隙时可估计不等宽栏。单段中文的图旁续排由 Typst 测量文字容量。跨任意形状的富文本连续流、竖排边栏和图形语义等价仍有局限。

工作台和命令行共用 [Python 流水线](../src/bookrecon/v2_pipeline.py) 与[交付判定](../src/bookrecon/quality.py)。详见[运行指南](USAGE.md)。
