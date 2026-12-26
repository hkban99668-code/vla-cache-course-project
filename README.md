> [!IMPORTANT]
> **12 月 26 日收尾 · RyeYen / A10 Agent 请先读 [A10 任务单](results/close1520/A10_FINAL.md)** · [四卡运行进度](results/close1520/) · 4090 端负责 1,520 回合。

> **RyeYen · P1 同批计时已收齐**　[最终 CSV](https://github.com/hkban99668-code/vla-cache-course-project/blob/ab1ededb4a09e0cb2b9e5ff4e7d0c07cfac516d5/results/round2/episodes.csv) 的 timing 含 100 组 off、on、rule，按 task、state 完整配对。请用这批数据替换 60 组的临时分析。rule 相对 on 为 11 胜 9 负、80 平，回合等权平均时延增加 9.59 ms。context7 ASP 属于历史批次，同批 ASP 缺项请保留。见[任务单](./ROUND2_RYEYEN.md)。

> **RyeYen · P1 计时更新**　[固定快照](https://github.com/hkban99668-code/vla-cache-course-project/tree/d76cf82214488c36ca32abc835ef21afea88a392/results/round2/episodes.csv) 已核验 Spatial 同批 off/on 全部 100 对，另有 60 个 rule 回合可按 task、state 配对。请按[任务单](./ROUND2_RYEYEN.md)单列 rule 与 on 的交集，后续以 main 最新完整数据为准。context7 属于早期批次。

> **RyeYen · 12 月 25 日 22:38 更新**　[第二轮固定快照](https://github.com/hkban99668-code/vla-cache-course-project/tree/d10291a5fa181e9d048fd2c70d1cc4d696861aa9/results/round2) 已有 Spatial 同批计时 33 对（off/on），按 task 和 state 核验齐全。请更新 P1 的配对覆盖数。rule 待调度，context7 属于早期批次。Goal 和 Object 各 30 份训练、10 份验证分片已齐，P2 可按[任务单](./ROUND2_RYEYEN.md)核验。

> [!IMPORTANT]
> **🔴 第二轮 · RyeYen 和同学的 Agent 请先读 [任务单与交付要求](./ROUND2_RYEYEN.md)**
> P0 可立即开始。请在交接分支提交 STATUS.md，主实验端负责四卡采集与训练。

# VLA-Cache 课程实验

具身机器人课程设计第 11 题。实验用 OpenVLA-7B 在 LIBERO 的四个套件上比较开启和关闭 VLA-Cache 时的任务成功率、推理延迟、频率和峰值显存。Spatial 做全量评测，Object、Goal、Long 按任务抽样。共 640 对初始状态、1,280 个回合。

## 资料

- [实验背景、复现前提和讨论提示词](./第11题-VLA压缩与加速-讨论资料.md)
- [VLA-Cache 论文](https://arxiv.org/abs/2502.02175) · [官方代码](https://github.com/siyuhsu/vla-cache) · [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)

## 实验记录

| 日期 | 进度 | 待验证 |
| --- | --- | --- |
| 2026-12-17 | 确定实验方向，整理论文、权重和官方评估入口。 | 确认 Linux + NVIDIA GPU 环境，下载权重，跑通缓存开关两组试验。 |
| 2026-12-21 | 已核验 Spatial 全量 500 对、Object 和 Goal 各抽样 50 对，开放逐步轨迹。 | Long 另行核验。 |
| 2026-12-22 | Long 40 对抽样全部通过核验，补跑前的 57 份轨迹与最终数据逐字节一致。 | 用未参与选例的初始状态检验动作分歧与任务失败的关系。 |

## 缓存开关配对实验

使用 NVIDIA A10、BF16 和各套件对应的 OpenVLA-7B 微调权重。同一对使用相同任务和初始状态，表中均按关闭缓存 → 开启缓存排列。时延先在每回合内按步平均，再对回合等权平均。加速比为关缓存时延除以开缓存时延。

| 套件 | 样本 | 成功率 | 成功率差及 95% 区间（百分点） | 动作预测时延 | 加速比及 95% 区间 |
|---|---|---|---|---|---|
| [Spatial](results/full_a10_bf16_spatial) | 10 任务 × 50 对 | 428/500 → 431/500（85.6% → 86.2%） | +0.6 [−3.0, +4.0] | 353.40 → 332.76 ms | 1.0620× [1.0616, 1.0624] |
| [Object](results/sample_a10_bf16_object) | 10 任务 × 5 对 | 40/50 → 39/50（80% → 78%） | −2.0 [−10.05, +8.0] | 354.59 → 334.78 ms | 1.0592× [1.0579, 1.0604] |
| [Goal](results/sample_a10_bf16_goal) | 10 任务 × 5 对 | 35/50 → 41/50（70% → 82%） | +12.0 [0.0, +24.0] | 355.38 → 335.28 ms | 1.0600× [1.0588, 1.0611] |
| [Long（libero_10）](results/sample_a10_bf16_10) | 10 任务 × 4 对 | 22/40 → 22/40（55% → 55%） | 0.0 [−17.5, +17.5] | 359.26 → 338.70 ms | 1.0607× [1.0600, 1.0614] |

Spatial 有 42 对仅开启缓存成功、39 对仅关闭缓存成功。Object 分别有 3 对和 4 对，Goal 有 10 对和 4 对，Long 有 9 对和 9 对。双侧精确 McNemar 检验的 p 值依次为 0.8243、1.0000、0.1796、1.0000。四个套件的平均动作预测时延均下降，成功率差的区间均包含零，不能据此断言成功率改善或等效。

区间使用各任务内成对重采样 4,000 次，种子为 7，未计入不同机器、开机批次和随机种子带来的系统差异。Object 和 Goal 每个任务仅 5 对，Long 仅 4 对，结果用于探索。Long 在第 57 个回合后因平台停机中断，任务 8 状态 33 的两种模式跨开机批次，已核对首帧和首个执行指令一致。

Long 的[汇总表](results/sample_a10_bf16_10/summary.csv)显示，预填充时延从 94.94 降至 67.03 ms，完整动作预测时延下降 5.72%。包含仿真和记录的闭环频率从 2.085 升至 2.172 Hz，峰值显存从 15,259.46 降至 15,206.10 MiB。

### 从成败差异定位轨迹

- Spatial 的 [discordant.csv](results/full_a10_bf16_spatial/discordant.csv) 列出 81 对成败不同的初始状态。[paired_episodes.csv](results/full_a10_bf16_spatial/paired_episodes.csv) 含全部 1,000 行回合记录。[episodes.zip](results/full_a10_bf16_spatial/episodes.zip) 内有 1,000 份原始 JSON。[full_eval.py](results/full_a10_bf16_spatial/full_eval.py) 为本次评测脚本快照。
- 例如任务 0、状态 16 的基线用 83 步成功，开启缓存后 220 步超时。解压后对比 `t00_s16_off.json` 与 `t00_s16_on.json` 的 `rows`，可检查首次动作分歧。每步包含原始动作 `action`、执行指令 `cmd`、末端位置 `pos`、各层输入长度 `lengths`、预测时延 `ms` 和预填充时延 `prefill`。闭环中观测会随动作改变，后续差异不能直接归因于缓存。
- [Object 数据](results/sample_a10_bf16_object)、[Goal 数据](results/sample_a10_bf16_goal) 和 [Long 数据](results/sample_a10_bf16_10) 采用相同文件结构，评测脚本为 `sample_eval.py`。各套件的 `run.json` 记录环境、源码版本及脚本哈希。`summary.csv` 给出分任务统计，`effects.json` 给出配对结果。
- Goal 的[成败差异表](results/sample_a10_bf16_goal/discordant.csv)中，任务 9（把酒瓶放到架上）有 3 对仅缓存成功，占全套净增 6 次成功的一半。任务 0（打开中间抽屉）的成功次数不变，但有 2 对仅缓存成功、2 对仅基线成功。可据此选择轨迹分析动作分歧，另用未参与选例的状态验证假设。

#### Long 的成功率相同，哪些轨迹发生了变化？

40 对中有 13 对都成功、9 对都失败，另有 [18 对成败不同](results/sample_a10_bf16_10/discordant.csv)（45%）。任务 6 有 3 对仅开缓存成功，任务 9 有 2 对仅关缓存成功。后者要求把黄白色杯子放进微波炉并关门。

在 [80 份轨迹](results/sample_a10_bf16_10/episodes.zip) 中，取出任务 9 的 `t09_s23_off.json`、`t09_s23_on.json` 及状态 26 的对应文件，逐步比较 `rows[i].cmd`。两对都在第 7 步（i=6）首次出现执行指令差异，关缓存分别用 252、305 步成功，开缓存均达到 520 步上限。作为对照，状态 18 在第 16 步首次出现差异且两组都成功，状态 30 在第 8 步首次出现差异且两组都失败。仅凭这 4 对无法确定因果关系。后续可固定观测序列，比较前几步强制刷新和默认缓存，再用新的初始状态做闭环验证。

### 离线核验

在仓库根目录运行 `python -B -X utf8 analysis/verify.py`。只使用 Python 标准库，无需模型和 GPU。脚本核对 SHA-256，在临时目录解压，检查配对首帧、首动作、步数与缓存激活情况，重算两张明细表、汇总表和配对统计。跨 Python 版本允许微小浮点舍入差异。评测脚本依赖完整的上游仓库、权重与仿真环境，单独下载脚本只适合查阅实现。
