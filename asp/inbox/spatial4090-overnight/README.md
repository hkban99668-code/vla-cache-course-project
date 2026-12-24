# Spatial 4090 联调包

对应 RyeYen [交接要求](https://github.com/hkban99668-code/vla-cache-course-project/blob/5de3b5569b53f8fdbfa22369a3e288135cca2736/asp/inbox/README.md)。在同学分支的仓库根目录运行下列命令，只取本目录内容到临时位置。

```bash
git fetch origin main
d=$(mktemp -d)
git archive origin/main:asp/inbox/spatial4090-overnight | tar xf - -C "$d"
PYTHONPATH=asp python -c 'import dataset,sys; print(len(dataset.read_csv(sys.argv[1])))' "$d/development.csv"
```

- first.csv 为 task 0、state 0、step 5 的 16 个区域。development.csv 已包含它，合计 task 0–7 各 state 0 共 8 回合、81 帧、1296 行。两份均经同学版本 5de3b55 的 read_csv 和 checked_protocol 验证。
- [原始 train_s00.csv](https://github.com/hkban99668-code/vla-cache-course-project/blob/2fa79f183d1bfc1946a65d37362390ea560b99eb/results/spatial4090/overnight/train_s00.csv) 保留原值。prepare.py 增加四项元信息，把 491 行微小负漂移截为 0。重新生成用 python prepare.py train_s00.csv > development.csv 。[滚动数据](../../../results/spatial4090/overnight) 中的 train_s*.csv 已含本批和 pilot，勿重复拼接。验证集单独保留。
- metadata.json 含权重标识、设备、种子、耗时和示例逐层预算。模型为 BF16，注意力统计转 FP32。全回合墙钟包含干预，主预测计时不含干预。full_eval.py 与 paired.py 为采集时源码，需原实验目录、权重、LIBERO、GLX 软件渲染及定制依赖，读取 CSV 无需跑仿真。版本为 siyuhsu/vla-cache a4909880573868dee2769343d52e793c0341678b、LIBERO 8f1084e3132a39270c3a13ebe37270a43ece2a01、siyuhsu/transformers 2302fce58afa3a4f8461625b1394f9e9c8a7f1ea。

## 数据口径

控制步从 0 开始，排除 10 个等待步。agentview 256×256 双轴翻转，JPEG 编解码、Lanczos3 缩到 224，中心裁剪面积 90% 再缩放至 224 RGB。每块 14×14 像素，16×16 块行优先。视觉位置为 1–256，减 1 得 p，区域号为 (p//64)*4+(p%16)//4。每区 16 块，以下六维逐区求均值。

- similarity 为当前和上一帧像素块余弦。feature_drift 为 1 减当前与上次刷新锚点的像素余弦，锚点可能早于上一帧。
- attention 取上一帧 attentions[15]，平均各头，用保留位置筛选 [257,292) 文本查询，对视觉键 1–256 取查询均值。
- cache_age 自 0 起，特征读取在本步更新前。主预测后按最深层累计跳过集合更新，复用块年龄加一且保留锚点，刷新块归零并替换锚点。干预不更新历史。
- motion_magnitude 为上一条执行指令前三维 L2 范数，gripper_state 为其末维。full 和 reuse 均为七维指令，先 normalize_gripper_action(binarize=True)，再 invert_gripper_action。

每帧同一观测全算一次，再独立复制历史、逐区强制复用各一次。层 0、1 全算，层 2–31 每层跳过同一组 16 块。replaced_count 按不同块计 16，跨层合计 480。强制干预绕过原候选筛选，candidate_ratio 未记录，空值不能当 0。若由合法集合另算区域覆盖率，分母为该区 16 块。

示例主轨迹层 0–1、2–5、6–31 分别跳过 0、36、62 块。旧日志缺少原合法编号、掩码和重复全算，不能由数量反推。main_cmd 是主轨迹输出，不能当作第二次全算。
