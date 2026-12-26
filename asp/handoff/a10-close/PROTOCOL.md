# 复核方法

## 输入与运行

- 任务单来自 [main 的固定版本](https://github.com/hkban99668-code/vla-cache-course-project/blob/1a836cb3db8e47e0c7d292c71a4fa77d47f3b900/results/close1520/A10_FINAL.md)。divergence.csv 选取 mode=off 且 first_cmd_diff_zero_based=0。first_step.json 含这 12 个起点两个方法的历史记录。history_actions.json 增补同一批历史连续动作。可选的 extract_history.py 依赖前期本地复核目录、asp/analysis/audit_v5.py 和 A10-Spatial-100.zip，仅用于重建后一个文件。
- 云端沿用 80d195f 的冻结环境和 0eb963d 的原件，旧目录只读。launch.sh 在已准备好 env291、源码和权重的独立实验根目录执行，要求 a10-close 子目录内置 run_close.py、divergence.csv、first_step.json。它拒绝已有归档或繁忙显卡。已有本次结果时只需离线校验。诊断本身不启动原 100 对，不训练。断点按一次首步或一段 20 步落盘，输入和环境指纹相同才可复用。
- 对每个首步，重新构建环境、reset、应用指定状态、等待 10 步、重建策略并清空历史。每种方法重复三次，按任务、状态和重复序号交替先后。off 表示 Full KV，asp 表示冻结的 ASP V5。第一步两者均无可复用的历史。模型每次贪心生成 7 个动作 token，按顺序对应 7 个动作分量。
- 开发集逐任务先用 off 取得固定命令。每条回放重新初始化，每步强制执行对应的 ref_cmd，模型自己的 cmd 仍更新策略内部的命令历史。ASP 的历史只在自己的序列内传递，Full KV 每步全算。两种方法交替先后，重复 1–3 开启详细计时，重复 4 关闭详细计时。控制遍固定最后执行，因此时间差也可能反映运行顺序、负载波动或温度变化。
- 单独预热用任务 0 状态 32 的相同首帧，每方法连续 3 次，不推进环境。预热、参考生成、首步诊断、开发集详细回放、控制回放分组统计。回放既不估计闭环成功率也不计作新的成功回合。

## 离线验收

在本目录使用 Python 3.10 以上版本的标准库执行以下两条命令，无需显卡或外网。ZIP 中的首帧无需解压，脚本直接从归档解码比对。

```bash
python audit_close.py
python paired_timing.py
```

audit_close.py 检查整个 ZIP 摘要、成员名、CRC、PNG 像素、原始输入、CSV、逐帧一致性与回放覆盖范围。first_divergence.csv 为每次首步的首次差异，维度及步号从 0 开始，NA 表示未发现差异或不适用。replay_first.csv 按任务和遍次列出两方法最早不同的步与维度。replay_checks.csv 比较同方法的各次详细回放与第 1 遍、关闭计时遍和参考命令。所有动作对齐使用精确比较。相同起点的重复仅描述复现性。

## 字段和边界

- steps.csv 的 phase 为 probe、reference、detail、control。数组是 CSV 引号包裹的 JSON，先解析 CSV 再按 JSON 解码。suite、task、state、phase、mode、repeat、step 一起标识一行。warmup.csv 单列。ref_cmd 是实际推进模拟器的参考命令，action 是连续输出，cmd 是处理夹爪后该方法建议下发的命令。
- initial_sha 和 image_sha 是 get_libero_image 得到的 224×224 RGB 字节 SHA-256，前者对应该序列第一帧。ZIP 内 frames/ 每个起点一张无损首帧。首步 tensor_sha 和 input_ids_sha 取第一次多模态前向的连续张量原始字节，维度、类型、输入 ID 列在相同行。输出 token 取 generate 的末七项。logit_gap 是各位置原始 logits 转 float 后 top1 减 top2，top2_ids 保留候选 ID。并列时 topk 的顺序可能与 argmax 不同。历史轨迹仅用实存的动作、命令与图像摘要，未反推历史 logits。
- predict_ms 用同步 GPU 前后的墙钟包围 Local.forward，包含 ASP 特征和排序、处理器及模型预测，排除模拟、环境读帧、外层动作转换、CSV 及探针结果提取。peak_mib 是重置峰值后 PyTorch 进程的最大已分配显存，含模型常驻。sim_ms 仅计 env.step，不含初始化、等待和下一帧提取。
- prefill_ms 为首次多模态前向的 CUDA 事件间隔，内含 vision_ms。decode_ms 为后六次前向事件间隔之和，未囊括生成循环间隙。legacy_cuda_ms 保留原框架日志供追溯。计时窗口有嵌套和异步，不将这些列加到 predict_ms 上。
- image_ms 汇总 process_image 的图像处理，processor_ms 是 processor 调用，不含随后移至设备的时间。candidate_ms 包括稳定块查找和任务相关筛选。features_ms 为构造特征用时，扣除其中已单计的图像处理。schedule_ms 计层调度和配额计算。score_ms 包括基础打分与适配器 dot。index_ms 是 rank.order 扣除上述打分的时间，包含排序、候选交换生成和决策。未独立测量底层 GPU 索引内核。以上分项为主机侧墙钟，可能包含等待。未执行或未测项标 NA。
- 关闭详细计时遍不安装分项钩子，保留原实现日志、层长检查、预测墙钟、峰值及模拟步进。timing.csv 汇总每种模式各项均值、线性插值 P50/P95 和重复均值的极差与样本标准差，缺失项不补零。筛选 phase=detail、repeat=all、step=all 查看三遍整体，step=0 至 19 按步查看。paired_timing.csv 的 off_over_asp 为两个均值之比，mean_off_minus_asp 为配对差均值。窗口 cached_window 指第 1–19 步，含 Full KV 的对应位置。
