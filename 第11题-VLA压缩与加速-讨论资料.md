# 第 11 题 · VLA 模型压缩与加速

## 课程材料与拟定范围

课程材料给了三个改进方向：抓取时刻的显著性感知量化、剪枝后的性能恢复、在固定硬件上的标准化速度评测。本项目可以先做第三个方向，围绕 VLA-Cache 评估跨帧复用的速度与成功率，再加入一个小规模消融。材料里未列出评分、提交格式、截止日期或实机要求。

拟定题目：**基于 OpenVLA 和 LIBERO-Spatial 的视觉 KV 缓存加速评测**。

研究问题：在相同初始状态和硬件上，复用连续帧中的静态视觉 token 能省多少推理时间？相似度阈值变动时，任务成功率和尾延迟怎么变化？

## 先了解的概念

- **VLA** 把摄像头画面和语言指令变成机器人动作。LIBERO 仿真逐步执行动作，再把新画面交给策略，形成闭环。
- Transformer 的 **KV 缓存**保存注意力层的 key 和 value。VLA-Cache 比较相邻观测中对应的图像块，把适合复用的视觉 token 对应的 KV 保留下来。方法用注意力筛出与任务相关的区域，并按解码器层调整复用比例。
- **缓存复用、权重量化、token 剪枝**分别改变已有计算的复用、权重数值精度和参与计算的 token 数量。这套实验固定模型权重和精度。峰值显存需要实测，缓存本身也占用内存。
- 论文报告的最高 **1.7× CUDA 延迟加速**和 **15% 控制频率提升**是不同口径的作者结果。课程实验的结果由自己的日志得出。[NeurIPS 论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f062da1973ac9ac61fc6d44dd7fa309f-Abstract-Conference.html) · [项目主页](https://vla-cache.github.io/)

## 代码、权重和运行前提

| 资料 | 用途 |
| --- | --- |
| [VLA-Cache 官方仓库](https://github.com/siyuhsu/vla-cache) · [OpenVLA 分支说明](https://github.com/siyuhsu/vla-cache/blob/main/src/openvla/README_VLA_Cache.md) | 评估入口、缓存开关、本地权重下载命令；仓库同时有 OpenVLA 与 OpenVLA-OFT 两套实现。 |
| [OpenVLA 的 LIBERO-Spatial 权重](https://huggingface.co/openvla/openvla-7b-finetuned-libero-spatial/tree/main) | 对照两组共用，下载约 15.1 GB。 |
| [LIBERO 官方仓库](https://github.com/Lifelong-Robot-Learning/LIBERO) | 闭环仿真、任务套件与评估初始状态。 |
| [OpenVLA-OFT](https://github.com/moojink/openvla-oft) | 了解动作分块与并行解码。可作为资源允许时的扩展组，每个模型各自做缓存开关对照。 |
| [Gated VLA-Cache](https://github.com/zjw4321/gated-vla-cache) | 已有后续实现用动作预测置信度决定何时停止复用。适合用于相关工作和依赖排查，也说明“低置信度时刷新缓存”已有先例。 |

已查看本机配置，为 Apple Silicon Mac，16 GiB 统一内存。建议用本机读代码、编写统计脚本和绘图，在 **Linux + NVIDIA CUDA** 机器上跑官方对照。24 GB 显存可作为选机起点，这是工程估计，实际峰值以试跑为准。租机或借用前确认 GPU 型号、PyTorch/CUDA 版本、磁盘和 MuJoCo 无界面渲染条件。当前尚未下载权重或跑完评估。

从 VLA-Cache 仓库的 `src/openvla` 启动 `experiments/robot/libero/run_libero_eval.py`。两组都使用同一个本地 checkpoint 路径和 `--task_suite_name libero_spatial`，分别设置 `--use_vla_cache False` 和 `--use_vla_cache True`。官方说明要求传入下载到本地的 checkpoint 目录。[官方评估命令](https://github.com/siyuhsu/vla-cache/blob/main/src/openvla/README_VLA_Cache.md)

读代码可先看 `experiments/robot/vla_cache_utils.py` 的静态图块判定和任务相关 token 筛选，再追到 `openvla_utils.py` 里的调用。代码工具函数的默认参数与评估实际传参可能不同。做阈值消融前先查调用点，确认日志里记录了实际生效的值。[缓存工具源码](https://github.com/siyuhsu/vla-cache/blob/main/src/openvla/experiments/robot/vla_cache_utils.py) · [推理调用源码](https://github.com/siyuhsu/vla-cache/blob/main/src/openvla/experiments/robot/openvla_utils.py)

## 最小实验与测试口径

1. **先跑通两组。** 选 1～2 个 `libero_spatial` 任务，每个任务用少量相同初始状态，确认两组都返回成功标记、动作和耗时。小样本用于检查流程。
2. **正式对照。** A 组关闭缓存，B 组开启官方缓存。扩展实验只改静态判定的相似度阈值，用两三个设置观察成功率与延迟。每个设置使用相同任务、初始状态、种子、精度、模型权重及 GPU。每个 episode 起点重置缓存，确认没有跨任务复用。
3. **记录成功率、延迟与显存。** 成功率写成成功数 / 总回合数，保留逐任务数据。推理延迟记录均值和 P95，统一计时范围并采用 CUDA 同步或 CUDA Events。频率注明是每秒策略调用数还是控制循环频率。峰值显存可用 `torch.cuda.max_memory_allocated()`，注明这是 PyTorch 分配口径，并在每组按相同方式重置统计。
4. **产出一张对照表、一张成功率—延迟图和一段失败回放。** 阈值消融可同时记录缓存复用比例，帮助解释结果。用相同口径计算加速比，即基线延迟除以实验组延迟。

## 复制到 ChatGPT Instant

```text
我在做具身机器人课程设计第 11 题「VLA 的模型压缩与加速」。锚定论文是 VLA-Cache（NeurIPS 2025，https://arxiv.org/abs/2502.02175），官方代码 https://github.com/siyuhsu/vla-cache。我考虑做「基于 OpenVLA 和 LIBERO-Spatial 的视觉 KV 缓存加速评测」，采用官方现成的 OpenVLA-7B LIBERO-Spatial 权重，不训练模型。

我本机是 Apple Silicon Mac，16 GiB 统一内存。可用 Linux + NVIDIA GPU 的具体型号和时长待确认。当前没有下载权重，也没有试跑。初步方案是同一 checkpoint、同一批仿真初始状态、同一精度和同一张 GPU，对比官方 --use_vla_cache False 与 True，随后仅改相似度阈值做消融。报告任务成功率、推理延迟/P95、频率和峰值显存。课程材料没有写明具体交付和评分。

请先从课程项目角度审查这个范围，再给我最小试跑到正式评测的顺序、建议的实验矩阵和结果表头。请核对官方代码里实际可改的参数、依赖和计时位置，区分官方已有功能、我需要编写的工具和需要亲自跑出来的结果。如果暂时拿不到 CUDA，也给我一个能在 Mac 完成的前置工作方案，明确那些产出能验证什么。
```
