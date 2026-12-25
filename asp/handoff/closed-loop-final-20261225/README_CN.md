# ASP 六方法真实闭环对照（2026-12-25）

固定输入：GitHub main commit c45a98b3e6812e257f1d716365bb06985c228627，episodes.csv Git blob 937a087bd912c7f39e85f67ab876d2893d675fff。六种模式各 100 个相同 task/state 回合，共 600 条，未补造数据、未重新训练或改参数。

- 学习型 ASP：84/100，409.06 ms/action；原 VLA-Cache on：84/100，388.08 ms/action；off：86/100，372.03 ms/action。
- ASP 相比 on 成功率相同，动作时延约增加 5.4%；相比 off 增加约 10.0%。相较旧 rule（86/100，387.90 ms/action）亦没有显示提升。
- ASP 与五个基线的配对成功率差异均不显著（双侧精确 McNemar，探索性未校正）；不等于证明等效。unseen task 8–9 仅20回合，ASP 14/20，对照 on 17/20，不能声称泛化优势。
- 旧 rule = drift × (1+age)，不等于独立冻结的 R1/R2。不能冒充真实 R1/R2 GPU 结果。
- 结果只能说明当前实现与配置的性能；不能仅凭总体时延归因于 MLP、调度或 GPU 同步。若需定位原因，另用开发数据测量各模块耗时，不用这100回合调参。

文件：episodes.csv 原始已公开结果，results/report.md 可读统计报告，results/summary.json 完整配对差值及 bootstrap 区间，results/comparison.svg 对比图，analyze_closed_loop.py 可复现分析脚本。
复现：python analyze_closed_loop.py episodes.csv reproduced --source-ref c45a98b3e6812e257f1d716365bb06985c228627
