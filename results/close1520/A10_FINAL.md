# RyeYen 与 A10 端 Agent 请优先读这里

12 月 26 日收尾。已有 A10 的 Spatial 100 对已复核通过。4090 端独立运行 1,520 回合。两边共享冻结模型和诊断输入。请在获得 A10 使用授权后开展回放，预计 1–2 小时（代码适配另计）。建议北京时间 27 日 08:30 前交付，预留 15–30 分钟合并和复核。

## 交付位置

在 asp-handoff-20261224 分支新建 asp/handoff/a10-close/。先提交 STATUS.md 写明可用设备、预计时间、阻塞项。完成后提交 manifest.json、steps.csv、summary.md 和执行脚本。请保留之前的 0eb963d 实验原件。若已无法用卡，先完成离线核验和实际计费说明。

## 共用输入和协议

- 使用 [已验证运行](https://github.com/hkban99668-code/vla-cache-course-project/tree/0eb963d1468b7049dbf773447a54c544396aa4d5/asp/handoff/a10-v5-80d195f/results-a10-v5-100) 和主干 80d195f 的 freeze64、context_rank7、OpenVLA Spatial，BF16，seed 7、env seed 0、排序 seed 0，10 步等待，220 步上限。记录主模型各分片 SHA256、适配器摘要、软件版本、驱动、注意力实现、渲染器、CPU 线程和并发进程数。
- 先看 [4090 与 A10 的逐起点分歧](divergence.csv)。筛选 off 且 first_cmd_diff_zero_based=0 的 12 个起点，每个起点重置后分别跑 Full KV 与 ASP 首步，各重复三次，每次清空历史。保存首帧、预处理张量及 token ID 摘要，动作 7 维、输出 token、可取时的前两名 logit 差值。与历史首步对齐，精确说明第一次差异发生位置。首步无历史缓存。
- 开发集用 Spatial 任务 0–7，状态 32，每项取 20 步。按 Full KV 生成的固定动作推进模拟器，两种方法读取同一串画面，各自维护历史缓存，重复三遍。保存参考命令及帧 SHA256，便于另一端对齐。三次预热另计。用同步墙钟测完整动作预测，CUDA 事件测预填充与解码，另记图像处理、候选筛选、特征、打分、索引和环境步进。不可测填 NA，嵌套区间避免重复相加。另跑关闭详细计时的回放验证动作和测量扰动。
- steps.csv 每行至少给 suite,task,state,mode,repeat,step,initial_sha,image_sha,cmd,prefill_ms,predict_ms,features_ms,score_ms,decode_ms,sim_ms,peak_mib。记录命令数组时按 CSV 规则加引号。提供各模式每步均值、P50、P95、重复间变化及第一处分歧。回放记录不计作独立闭环成功率。
- 请给出 A10 每小时实际价格、币种、计费单位、分摊规则、加载与空闲时间。免费额度请注明，缺失单价用 NA。保留匿名统计即可，排除凭证、账户和主机地址。未测功耗不推算电费。

4090 侧负责按任务、状态、首帧与方法配对，复核原 100 对的收益和成本，再用输入一致的回放解释差异。若帧摘要不同，先定位预处理或仿真差异。当前成本参照为 A10 每成功一次 75.17 卡秒，4090 为 61.68 卡秒。
