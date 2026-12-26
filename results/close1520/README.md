# 1520 回合收尾评测

[RyeYen 和 A10 Agent 任务单](A10_FINAL.md) · [12 个首步分歧起点的两卡原始指令与图像摘要](first_step.json) · [实时计数](progress.json) · [逐回合数据](episodes.csv)

以 progress.json 为准。counts_episodes_and_complete_groups 中每个数组依次为已保存的回合数、方法齐全的起点组数。时间戳 end 为 Unix 秒。总计 528 组，1,520 回合。

| 数据 | 起点组数 | 方法 | 回合数 |
|---|---:|---|---:|
| Spatial、Object、Goal、10 各 100 组 | 400 | off / on / asp | 1200 |
| Spatial ablate | 32 | on / region / ridge / asp | 128 |
| Spatial scan | 96 | on / asp | 192 |

off 为完整重算，on 为原始缓存，region 为仅区域排序，ridge 为单阶段交换，asp 为 freeze64 两阶段交换。10 对应 LIBERO-Long。top_k 记录静态候选上限，最终复用数量以逐层长度为准。组内共享初始状态，仅在方法齐全后统计配对结果。主实验使用任务 0–9、状态 40–49，开发实验使用任务 0–7、状态 32–35。共享起点的复测不能作为独立新样本。

完成的主实验按连续两个状态编号、十个任务汇总为每包 60 回合的 traces/*.jsonl.gz，开发实验按完整消融或单档预算打包。每步 stages 是 CPU 侧调用计时，部分嵌套，未触发记零。prefill 来自 CUDA，ms 是同步动作预测耗时。缺少独立解码事件时请保留为空。每成功一次占卡秒数为含失败回合的 wall_s 总和除以成功数。

执行环境沿用主干 80d195f 的 results/round5-final100 和 round5。当前目录脚本用于本轮有截止时间的服务器队列。Spatial 内依次执行主对照、消融和候选扫描，之后按 Object、Goal、Long 切换权重，以减少加载次数。已有的单阶段 beta 与两阶段参数从同一个 freeze64.npz 读取。
