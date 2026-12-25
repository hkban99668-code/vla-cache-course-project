# ASP-v2 · context_rank · seed 7

第二轮冻结候选。先读[对照定义和指标](../README.md)。本文件夹中的 scorer.py 使用相邻模块加载权重，请勿使用第一版的六维加载器。Model 的 config 中 features 指原始六维。输入为单帧按行优先的 16×6 矩阵，输出为 16 个区域分数。低分优先复用，同分保留候选原顺序。Python 环境需要 PyTorch 及 NumPy。

在此目录执行以下代码可核对验证集首帧。

```python
import scorer, numpy as np
p = scorer.load()
with np.load("example.npz", allow_pickle=False) as a:
    np.testing.assert_allclose(scorer.scores(p,a["x"]), a["z"], atol=1e-5)
```

eval2.py 在实验环境的 round2/ 下运行，候选文件放 round2/candidate/。依赖上一轮的 paired.py、定制 Transformers、LIBERO 环境与各套件权重。run=context7 对应 ASP_RUN=context7，ASP_SEED=0 只用于随机排序偏移，模型训练种子由 config 给出。不要将离线指标当作闭环结果。
