# 注意力与显存占用

[返回目录](../index.md) · [English](efficient-attention.en.md)

查询 Q 决定看什么，键 K 用来计算相关程度，值 V 提供要汇总的内容。四维输入通常按批次、注意力头、序列位置、每个头的特征排列。下例让所有分数相等，因此每个位置的输出都应等于两行值的平均数。

```python
import numpy as np
import jittor as jt
from jittor.nn import scaled_dot_product_attention

with jt.flag_scope(use_cuda=1):
    q = jt.zeros((1, 1, 2, 8))
    k = jt.zeros((1, 1, 2, 8))
    v = jt.arange(16).float32().reshape((1, 1, 2, 8))
    y = scaled_dot_product_attention(q, k, v, dropout_p=0.0).sync()
    assert str(y.device).startswith("cuda")
    expected = np.broadcast_to(np.arange(4, 12), (1, 1, 2, 8))
    np.testing.assert_allclose(y.numpy(), expected, atol=1e-6)
    print(y.shape)
```

## 序列变长时

普通实现可能保存每个查询和每个键之间的分数。两边长度同时翻倍，分数数量就变成四倍。融合实现分块计算，可减少中间存储。上例核对的是注意力结果，不要求使用某一种内核。

可选的 CUTLASS 路径为部分支持。它需要 SM80 或更新的 NVIDIA GPU、CUDA 工具链、上游注意力头文件和 CUTLASS。已有源码时分别用 `JITTOR_EFFICIENT_ATTN_SRC` 和 `JITTOR_CUTLASS_PATH` 指向相应目录。普通调用无需设置它们。

FlashAttention 是另一种可选实现。检查输入精度、头宽度、掩码和反向需求，再用[性能分析](../../performance/profiling.md)确认实际执行的内核。推理时显式将 `dropout_p` 设为 0。
