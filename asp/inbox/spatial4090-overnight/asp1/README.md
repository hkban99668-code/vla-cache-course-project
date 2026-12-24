# ASP v1 · LIBERO-Spatial

CPU 训练，真实 BF16 采样，seed 7。基于 [RyeYen 训练代码](https://github.com/hkban99668-code/vla-cache-course-project/tree/5de3b5569b53f8fdbfa22369a3e288135cca2736/asp) 和 [固定数据快照](https://github.com/hkban99668-code/vla-cache-course-project/tree/f7e83a33721a64d67c269df8bcc789cfa64b1d53/results/spatial4090/overnight)。

训练 240 回合 2249 帧，验证 80 回合 776 帧。每帧 16 区，六维输入，MLP 6→64→32→1，Softplus 输出。标签为位置和旋转动作差各除以训练集非零差值的 95 分位数，再加夹爪翻转指示。未使用测试回合或补充采样。AdamW，学习率 0.001，batch 32，最多 100 轮，早停耐心 10。最佳第 33 轮，验证 MSE 0.211304。在线 CPU 打分与离线输出在全部 3025 帧逐元素一致。

在本目录用 NumPy、PyTorch 运行，复现训练请使用新输出目录。

```bash
python prepare.py ../../../../results/spatial4090/overnight
python verify.py
python train.py data.csv reproduced
```

[闭环结果](../../../../results/spatial4090/overnight/episodes.csv) 筛选 mode=asp。任务 0–9，初始状态 40–49，每组一次。原候选集与逐层预算规则保持不变，按 online.score 从低到高稳定排序候选，优先复用低敏感度区域。按相同 task 和 state 配对比较。验证 MSE 不代表闭环成功率。

asp.pt SHA-256 为 598f6815ed3162c358b31fd2310e15e33a6a17ebf3d668392823127e12fc0803。
