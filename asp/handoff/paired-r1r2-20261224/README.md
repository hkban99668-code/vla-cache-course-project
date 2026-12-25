# 4090 R1/R2 paired rule handoff（待 GPU 组员接入）
2026-12-24 | **本轮未启动 GPU、OpenVLA、仿真或训练。**

## 修复的真实缺口
现有 4090 `full_eval.py --job rule` 使用 drift × (1+age)，不是本组 R1/R2；现有 `asp/regions.py` 只做离线选位。新的独立 runner 生成器只修改 **候选排列**，保留原始合法视觉 token 集、层预算函数、BF16 模型、同一初始状态与动作后处理。原 runner 和团队主线均不变。来源：[4090 collector](https://github.com/hkban99668-code/vla-cache-course-project/blob/ad427c53136d97b0b2169404beb237990b34ed8c/asp/inbox/spatial4090-overnight/full_eval.py)（Git blob `f96fe7038365812e98c8ccee8b1f5533f328e57f`）。

冻结参数：由 [998 train / 167 validation 快照](https://github.com/hkban99668-code/vla-cache-course-project/commit/f76b9efbcf79cc5cf2fdf09c5f64daf6393f0f41) 的训练侧校准：age P95=38.5，drift P95=0.023565961420536036。R1=clip(drift/P95,0,1)，R2=(R1+clip(age/P95,0,1))/2，FP32 分数，同分按区域→绝对视觉位置（1–256）升序，低敏感度优先复用。不是原 rule，不重算标准化或用验证集调参。先前固定验证 R1/R2 Top-4 overlap 50.79% / 43.01%；该值只反映规则排序，不是成功率。

## CPU 复现（不导入 torch、OpenVLA 或 LIBERO）
```bash
python -B -m unittest -v test_frozen_rule_adapter
python -B build_rule_runner.py full_eval_source.py full_eval_r1r2.py
```
`full_eval_source.py` 是精确原始 public Git blob；生成器拒绝任何不匹配版本、不覆盖已有文件，静态 AST 检查。将新 runner 和 adapter 放在组员原运行目录（与 paired.py 同层），只在 GPU 组员已获授权、准备好时按下列验收执行。代码未在实际 OpenVLA 运行，不能标记 GPU PASS。

## 验收顺序（交给 4090 CPU/GPU 侧）
1. 同 observation / previous img / copied KV history / seed / 模型/processor + BF16，先复现 task 0,state 0,step 5 的真实帧。两种方法必须用同一原始 65 个合法位置和预登记 32 层预算（0、0，4 层 36，其余 26 层 62），不强制复用非法 token；不能预先把区域数当 token 数。比对 `replay-source/replay_step5.json`（官方基线 prefix 是推导，不是导出的内部掩码），两种方法的 CPU 选择已与原独立 audit 一致。每次实验分支仅复制历史，不改变主轨迹。确认实际 llama 层跳过掩码（明确导出）与 adapter 期望 prefix，核对实际 7D 命令、无 NaN、计时及预算。代码目前只核查 config 顺序与观察到的层长度，日志明确 `configured_prefix_only`；如未导出实际 mask，不得称真正逐层 GPU 通过。
2. 在同样环境及已审批的开发轨迹先测试 `r1r2` 两个 arm，首帧全刷新、后续年龄与锚点按团队采集协议更新。若两条闭环轨迹产生不同观测/动作，合法集合和预算的具体数值可不同；**只能声称使用相同原始预算函数**，必须把实际预算差异记录，不能声称逐步预算天然相等。固定同状态对照才严格共享合法集合和各层整数预算。
3. 测试真实配对：使用同一 task/state+seed，初始化图像 SHA 相等、交替运行顺序、相同 warmup/cap、同设备/时段算法，保留失败回合不筛掉。每回合先重置 history，保存 worker 分配、计划 SHA、环境和脚本/模型校验、逐步 action/time/32层长度/合法 IDs/预算记录、成功、步数、峰值显存。GPU synchronize 前后统一计时，另外报不含 profiler 的纯预测时延；不把 teammate 的采样并行 1.256× 当 ASP 加速。
4. 先使用 `development_plan.json` 仅 task0/state0 与 task1/state0 开发 smoke。独立正式 test 集由组内冻结后才用，禁止提前访问/用验证集调参；runner 要求明确 `--pair-plan`，无默认测试执行。下方只是 4090 组员使用前核对的命令示例，**我们尚未执行**：
```bash
# 组员复制全新 runner + adapter 至原 VLA-Experiment （不要覆盖原脚本）
# /ABS/path/development_plan.json 需替换成真实现有绝对路径
xvfb-run -a python /ABS/path/VLA-Experiment/full_eval_r1r2.py spatial --job r1r2 --rank 0 --world 1 --pair-plan /ABS/path/development_plan.json --limit 4
```
输出单独 `results/four_spatial/r1r2_<plan_sha>`，不同计划不混写；只在 GPU 侧执行。先报告两个完整 episode pair 的真实验收，后续正式评估再增加样本或启动独立测试。任何候选集合不一致/额度违反、配置 prefix 不一致、缺少日志均 fail closed。最终 paired report 建议报告：每 arm 成功率/成功差及配对统计、每回合等权时延、整条轨迹 wall time、峰值显存、实际 skip 预算、失败原因；不能把独立区域 Top-4 作为闭环成功率，也不能把本包 CPU 测试称为 GPU 的测量。

## CPU 核验回执（2026-12-24）
4/4 unittest PASS；锁定原始 full_eval.py Git blob 后生成新 runner，AST parse PASS。真实 step5 的 16 区域分数、合法编号顺序、32 层预期掩码与前次独立 replay audit **逐项完全相等**。无 GPU 运行、无真正内部逐层掩码或新闭环结果。新 runner 的 `ms` 包含 adapter 计算、线程同步及本次审计；只能标为 instrumented full-prediction latency，和原 base 无同口径 instrumentation 的数据不能直接计算加速比。必须排除未配全的任务，不能把暂时单臂完成的回合统计为完整配对。需要 GPU 组员实际核验接口再执行。
