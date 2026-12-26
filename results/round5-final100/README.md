# LIBERO Spatial · ASP V5 与 Full KV 配对评测

查看 [当前结果](RESULTS.md)、[逐对结果](pairs.csv)、[分任务统计](tasks.csv)、[逐回合指标](episodes.csv) 和 [完整统计](progress.json)。仅当 finished 为 true 且 paired 为 100 时视作最终结果。未完成时先结束的短回合可能偏多。

## 固定方案

- Spatial 任务 0–9 各取初始状态 40–49，共 100 对、200 次真实仿真闭环。先前 16 对和 32 对开发集均不计入。历史对照已评过这些起点，本轮不根据结果选权重或调参。V5 训练用任务 0–7 的状态 0–7，任务 8、9 没用于训练这个排序器，但基础模型可能见过。
- 固定 [正式开发版](../round5/) freeze64 和 context_rank7。V5 保持候选与逐层预算，预测收益超过 0.01 才交换。off 即 Full KV，每帧不传上一帧缓存，保留单次动作生成内的自回归缓存。逐步检查全部 32 层序列长度。Full KV 是同模型参考，不能视作数学上限。
- OpenVLA 7B BF16、种子 7、环境种子 0、等待 10 步、上限 220 步，成功由环境 done 给出。四卡按 (10 × (state − 40) + task) mod 4 分配，同一对同卡，task + state 为偶数时先 off，奇数先 asp。各卡预热两种模式。用首帧 SHA-256 核对起点，记录每步动作、夹爪命令、末端位置、时延和层长度。
- 主要比较是本轮 V5 减本轮 Full KV。胜指仅 V5 成功，负指仅 Full KV 成功。另列历史 V2 和原始缓存，非同期对照，仅作参考。历史 Full KV 用于核对重复性。单种子、固定任务，结果不外推到其他套件或真机。
- 100 对齐全后计算双侧精确 McNemar 检验和按任务分层、任务内成对重采样的 95% 百分位区间（10000 次，种子 7）。区间仅反映这些任务内起点差异，少量胜负时可能过窄。无显著差异不能证明等效或饱和。
- ms 为同步 GPU 后的动作推理墙钟耗时，含图像处理和排序，不含环境步进。主值先回合内取均值再等权平均。另列全部步均值和 P95。prefill 为模型打印的 CUDA 计时。peak_mib 为 PyTorch 峰值分配。visual_skip_pct 为各层跳过数相对 32 × 256 个视觉 token 位置的比例，含首帧，不能等同 FLOPs 或端到端节省。changed 为排序器选择交换的步数。

## 复核

完成后在此目录执行 python3 report.py，标准库即可从 traces 下 10 个 gzip JSONL 分片重新生成 CSV 和 progress.json。每行一个回合，rows 为逐步记录。history.json 保存历史结果及 Full KV 动作命令哈希。meta.json 记录环境、版本和关键文件哈希。RESULTS.md 由 summarize.py 生成。

重跑仿真需要原 VLA-Experiment 环境、OpenVLA Spatial 权重、LIBERO 数据、对应的 transformers-cache 和历史 V2 初始记录。source 内为本次依赖的本地代码和小模型，按相对路径放入实验根目录。evaluate.py 位于 round2/final100，PYTHONPATH 包含 round2/v5、fork/src、spatial-lib 和实验根目录。run.sh 和 launch.sh 是本次四卡调度存档，含本轮的时间、停机与锁保护。新实验应另设输出目录和授权时间。此处不分发基础大模型或服务器配置。
