# Spatial 四卡滚动数据

每半小时同步已完成并通过检查的回合。下载全部 train_s*.csv 合并训练，validation_s*.csv 单独验证。extra_s*.csv 是同一批训练起点加密采样的补充数据，跳过原采样步，归入训练集。仅统计已完成的回合。这里已包含 pilot257，勿重复拼接。按 split.csv 核对状态数。区域记录按 suite、task、state、step、region 唯一。正在运行的回合不计入。episodes.csv 是独立闭环评测，等同一初始状态的各方法齐全再比较。

字段与动作偏差见 [首批说明](../pilot257/README.md)。本目录的 sensitivity 固定使用 [首批训练尺度](../pilot257/manifest.json)，保留原始三项偏差，验证集不得重新拟合。candidate_ratio 未记录，留空。rule 是漂移乘以（1 + 年龄），drift 仅漂移，random 是固定种子的随机区域排序。asp 是[第一版动作敏感度网络](../../../asp/inbox/spatial4090-overnight/asp1)，优先复用预测敏感度较低区域的合法候选。仅出现已完成的组。
