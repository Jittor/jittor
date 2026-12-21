# FP32 输入与内部计算精度

[返回目录](../index.md) · [English](float32-precision-policy.en.md)

张量的类型是 FP32，矩阵乘法内部仍可能使用较低精度的乘数。若需要定位误差，先固定输入、设备和随机种子，用最高精度计算参考结果，再逐项放宽。

| 设置 | 影响范围 | 默认值 |
| --- | --- | --- |
| `float32_matmul_precision` | FP32 矩阵乘法 | `highest` |
| `float32_cudnn_precision` | cuDNN 卷积和循环网络 | `high` |

`highest` 请求完整 FP32。`high` 允许 TF32，`medium` 允许更低精度的计算。是否采用取决于硬件、输入形状和库算法。它们不会把模型权重转换为 FP16。

```python
import jittor as jt

with jt.flag_scope(use_cuda=1):
    x = jt.ones((32, 32), dtype="float32")
    with jt.flag_scope(float32_matmul_precision="highest"):
        y = (x @ x).sync()
    assert str(y.device).startswith("cuda")
    assert y[0, 0].item() == 32
    print(y.dtype)
```

在退出设置范围前同步，避免延迟执行时使用外层设置。全 1 输入便于核对结果，不能用来衡量舍入误差。训练时另见[混合精度](../../guides/mixed-precision.md)。
