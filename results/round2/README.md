# 第二轮实验 · 2026-12-25

[RyeYen 任务单](../../ROUND2_RYEYEN.md) · [离线验证](offline.csv) · [滚动闭环结果](episodes.csv)

## 离线

沿用第一轮训练/验证拆分和标签归一化尺度。Spatial 训练 11262 帧，来自原来的 240 个训练回合，验证 776 帧 / 80 回合。指标为每帧 16 区，标签全同的帧不计排名指标，先回合内平均再回合等权。每组种子 7、17、27，按验证 MSE 早停。验证集同时用于选型，不是独立测试结果。

- base 是扩大训练集后保持原模型，rank 增加最高标签区域与其他区域的成对排序损失，忽略差值 ≤ 0.01 的对，系数 0.25。
- weighted 让非零标签权重为 3，零标签权重为 1。dedup 屏蔽 similarity。combined 组合上述三项。
- context 去掉 similarity，保留五维，添加帧内相对注意力、年龄、漂移及 4×4 区域行列坐标，共 10 维。context_rank 再添加排序损失。输入无未来观测。选择三种子平均排名表现较好的 context_rank，沿用第一版种子 7 做闭环，权重冻结。预测风险低的合法候选优先复用。

## 闭环和采样

episodes.csv 只写完整回合。主键为 run/suite/task/state/mode。以同套件同状态配对，各回合等权，ms 为平均每步动作预测毫秒，prefill 为 CUDA 计时，wall_s 为该回合循环耗时。以数据实际覆盖为准。

- timing 为 Spatial 复测。random17 和 random27 只改变候选排序随机种子偏移量，原随机公式加 sort_seed × 1000000。context7 的 asp 为第二版。模型 seed 7，环境 seed 0。第一轮对照见 [冻结数据](https://github.com/hkban99668-code/vla-cache-course-project/tree/986bcbcd323c0ec1b4b51073ce23ad6f7e569fa7/results/spatial4090/overnight)。不同负载和时段的绝对延迟不能直接归因于算法。
- cross 使用各套件对应的 OpenVLA-7B BF16 微调模型，软件 GLX 渲染，先等待 10 步。Goal 上限 300 步，Object 280 步。goal/ 和 object/ 按状态分片，完成回合后逐步加入。训练和验证只取任务 0–7，状态 0–29 训练，30–39 验证。40–49 用于独立闭环。控制步从 0 开始。
- 采样沿用[原干预口径](../../asp/inbox/spatial4090-overnight/README.md)，每帧 16 区分别强制复用，保留原始三个动作偏差和未裁剪的浮点漂移。candidate_ratio 缺失留空，不能当零。该批不是合法候选内干预的新标签。不同套件应按套件分别核验数据分布。
