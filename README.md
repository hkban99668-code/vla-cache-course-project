# VLA-Cache 课程实验

具身机器人课程设计第 11 题。实验用 OpenVLA-7B 在 LIBERO-Spatial 上比较开启和关闭 VLA-Cache 时的任务成功率、推理延迟、频率和峰值显存，跑通基线后再做相似度阈值消融。

## 资料

- [实验背景、复现前提和讨论提示词](./第11题-VLA压缩与加速-讨论资料.md)
- [VLA-Cache 论文](https://arxiv.org/abs/2502.02175) · [官方代码](https://github.com/siyuhsu/vla-cache) · [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)

## 实验记录

| 日期 | 进度 | 待验证 |
| --- | --- | --- |
| 2026-12-17 | 确定实验方向，整理论文、权重和官方评估入口。 | 确认 Linux + NVIDIA GPU 环境，下载权重，跑通缓存开关两组试验。 |

后续记录保留代码提交、GPU 和依赖版本、模型权重、任务与初始状态、缓存参数、评估命令和实测指标。当前还没有试跑结果。
