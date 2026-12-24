# Spatial 局部 KV 干预 · 第一批训练样本

下载 [regions.csv](regions.csv)、[split.csv](split.csv)、[manifest.json](manifest.json)。26 个训练回合，257 个观测，4,112 行。首批用于接口联调和训练，后续批次若包含相同键，按键去重。仅有 Spatial 任务 0–7 的训练数据，尚无正式验证集。请勿按行随机切分。

## 先做什么

1. 按 suite、task、state、step 分组，region 0–15 行优先排列成 4×4 热力图。用 16 行的 sensitivity 画实测风险。每行代表一块连续 4×4 视觉 Token 区域。
2. 依次使用 similarity、attention、cache_age、feature_drift、motion_magnitude、gripper_state，输入形状为 [B,16,6]。先跑 Age + Drift 规则和共享 MLP（6→64→32→1，ReLU、ReLU、Softplus）。若先做临时验证，整回合留出，重新拟合训练子集的输入标准化和标签尺度。
3. 交回推理代码、标准化参数、权重、一个真实样例及 16 个预测值和排序。4090 在线接口可直接读 asp.npz，键为 mu、sd、w0、b0、w1、b1、w2、b2。权重按输入维×输出维保存，PyTorch Linear.weight 导出时需转置。分数越小越优先复用。

## 字段和限制

- full_0…6 与 reuse_0…6 为同一观测下全算、仅复用该区历史 KV 后的七维执行指令。每次独立复制历史。前两层全算，后 30 层各跳过 16 个位置，采集脚本逐层断言。replaced_count 表示每个生效层的替换数。candidate_ratio 未记录，留空，勿填作 0。
- d_p、d_r 是平移与旋转指令差的 L2 范数，d_g 为夹爪翻转指示量。sensitivity = d_p/s_p + d_r/s_r + d_g。两项尺度取本批非零偏差的第 95 百分位，数值与 CSV 校验值见 manifest.json。合并训练批次后重算尺度。33 条区域样本发生夹爪翻转，不等于 33 次任务失败。
- cache_age 是上一步结束时连续复用次数的区域均值，按最深层复用位置更新。feature_drift 是与对应缓存写入时图块的像素余弦距离，非深层 Value 漂移。余弦浮点误差可能导致极小负值。注意力来自上一帧，运动量和夹爪取上一执行指令。
- 这些是单区域强制干预，无法直接推出联合缓存的闭环效果。未见任务 8、9 不参与训练。
