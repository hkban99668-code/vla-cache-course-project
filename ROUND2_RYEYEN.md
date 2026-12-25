# 🔴 第二轮任务单 · RyeYen / 同学的 Agent 请先读这里

**状态：可立即开始。负责人：RyeYen。工作范围：CPU 数据分析、时延诊断与报告。** 更新日期 2026-12-25（北京时间）。本轮 GPU 调度、跨套件采集、模型训练及选型由主实验端负责。无需登录服务器、重复训练或重新跑第一轮。

## 先接手，再按优先级交付

1. 从远端 main 读取本文件和数据，保留自己分支未合并的工作。沿用 asp-handoff-20261224，在该分支新增 asp/handoff/round2-ryeyen/STATUS.md。写明已接手、当前任务、所用 main SHA、待补字段和预计下一次更新。每次交付更新此文件。主实验端会定期检查这个分支。若另开分支，请在仓库 Issue 留下链接。
2. **P0 现在做**。复用 [已有六组配对分析](https://github.com/hkban99668-code/vla-cache-course-project/tree/86336ec482ca6f6d09c09ab65b1a71afba0c986d/asp/handoff/closed-loop-final-20261225)。以 [冻结的 600 回合](https://github.com/hkban99668-code/vla-cache-course-project/blob/986bcbcd323c0ec1b4b51073ce23ad6f7e569fa7/results/spatial4090/overnight/episodes.csv) 为输入，输出每任务的 ASP 对 on 和 random 的胜负、成功率差和平均动作延迟差。按任务 0–7 与 8–9 分层。核对 ASP 与 on 为 9 胜 9 负，ASP 在两层为 70/80 和 14/20。列出影响最大的任务及待查的 task/state，避免因小样本下定论。
3. **P1 数据滚动更新时做**。从 main 的 results/round2/episodes.csv 读取新结果。run=timing 是重复计时对照，按 task、state 对齐 off/on，比较同批 ms、prefill 和 ms−prefill。后者包括多种开销，不能直接归因于网络。分开报告旧批与新批，不能跨时段直接比较绝对时延。run=random17、random27 是两个新排序种子，第一轮 random 为原随机公式。对三次随机排序分别算成功率、相对第一轮 on 的配对胜负、区间与跨种子波动。同一初始状态重复出现不可当作独立样本。未满 100 回合时只报配对交集及覆盖数。若出现同批 ASP/规则计时，单独按配对分析。
4. **P2 有跨套件样本后做**。检查 results/round2/ 下 goal、object 分片的数据覆盖、缺失、全零标签比例、相似度与漂移冗余。按 suite/task/state/step 分组，检查每帧 16 个不同 region，逐帧 full 动作一致。训练只用任务 0–7 状态 0–29，验证 30–39。保留 40–49 和任务 8–9，不用于调参。列明尚未到达的分片，不补造数据。

### P2 冻结标签已确认 · 2026-12-25

RyeYen 可直接使用 [sensitivity.py](results/round2/sensitivity.py)，只需 Python 标准库。在仓库根目录执行以下命令，将派生表写入独立文件，保留原始分片。

```bash
python3 results/round2/sensitivity.py results/round2/goal/*.csv results/round2/object/*.csv > /tmp/asp_labels.csv
```

每个区域的标签为 `sensitivity = d_p / 0.4433838091385869 + d_r / 0.1279689164229613 + d_g`。平移和旋转分别取 full 与 reuse 动作前 3 维及第 4–6 维之差的 L2 范数，夹爪指令不同则 d_g 为 1，否则为 0。两项尺度沿用 [Spatial 冻结配置](results/round2/candidate/context_rank7.json) 的 scales，来自初始训练集中相应非零偏差的第 95 百分位。跨套件核验时保持这两个数，不对每个套件或验证集重新拟合，也不截断标签。缺失的 candidate_ratio 不参与标签计算。

已对 [c23d597 快照](https://github.com/hkban99668-code/vla-cache-course-project/tree/c23d5978bfee6a92f81a2447a6e8ee773ff6bbdc/results/round2) 的 10 个 Goal/Object 分片逐行用动作重算，691 帧共 11,056 行均一致。每帧 16 个区域齐全且 full 动作一致。请继续按套件报告覆盖率、全零比例与特征冗余。同一快照的 context7、random17、random27 均已各有 100 回合，同批计时仍不完整。


## 输出与验收

在自己分支的 asp/handoff/round2-ryeyen/ 提交 STATUS.md、analyze.py、README_CN.md、results/by_task.csv、results/seed_summary.csv、results/latency.csv、results/coverage.csv 和可直接用于答辩的中文图表。README 写出一条可复现命令、依赖、输入 SHA、样本量、统计口径及局限。脚本应支持部分数据，检测重复键并显式报告缺项。交付无需等待全部数据，可先交 P0。

第一轮 rule 是 drift × (1 + age)。新种子只改变随机候选排序，环境和模型种子保持一致。ms 是回合内平均动作预测毫秒数，prefill 是 CUDA 预填充毫秒数。闭环回合等权。避免将缓存带来的计算量下降等同于实测加速。

缺数据请在 STATUS.md 写 NEED、缺少的字段、用途、最小样本和期望路径。禁止提交服务器地址、凭证、完整 KV、私有文件或原始运行日志。保留第一轮冻结文件，勿直接改 main 的采集结果。
