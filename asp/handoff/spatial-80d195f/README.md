# Spatial 终批核验与开发集分析

固定 [main 的 80d195f 数据](https://github.com/hkban99668-code/vla-cache-course-project/tree/80d195f3a30b354cadb4bb1f8d803a7b4cc9b533/results)。本目录补充之前的 60 对规则快照。V5 和规则实验各有 100 个起点，使用同一组任务与状态，不能按 200 个独立起点汇总。

|用于什么|交付内容|
|---|---|
|报告主结果|[V5 与 Full KV](v5-80d195f/README.md)及[答辩图 PDF](v5-80d195f/paired.pdf)。V5 成功 87 次，Full KV 86 次。预填充每步节省 4.98 ms，整步推理增加 12.44 ms。|
|定位一成一败的案例|[13 对分叉索引](v5-80d195f/discordant.csv)，步号从 0 开始。优先看任务 3 状态 44 和任务 5 状态 48。|
|补齐第二轮规则对照|[100 对规则终表](spatial-80d195f/README.md)。规则排序比原缓存成功多 2 次，整步增加 9.59 ms。|
|解释候选数的影响|[同帧同候选数量分析](dev-80d195f/README.md)。相同的 139 个开发帧上，扩大候选池降低了事后可达误差，实际策略能否找到这些候选仍需验证。|

## 本地复算

在包含上述 main 提交的完整 Git 仓库内，切到本交接目录所在路径运行。仅依赖 Git 与 Python 3.10 以上的标准库。脚本用 git show 读取指定版本，模型只核对字节摘要。复算会重写本目录派生表，请在干净副本运行。

```bash
python audit_v5.py
python check_rule.py
python dev-80d195f/check_dev.py
python -m unittest discover -s . -p test_audit_v5.py
python -m unittest discover -s dev-80d195f -p test_check.py
```

原始轨迹、模型和输入表保留在来源提交。本目录仅含分析代码、测试、图表及核验后的派生结果。未运行训练或新 GPU 实验。
