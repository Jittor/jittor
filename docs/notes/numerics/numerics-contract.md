# 怎样比较浮点结果

[返回目录](../index.md) · [English](numerics-contract.en.md)

并行求和会先把不同元素分组，乘加融合也会改变舍入次数。最后几位的差异不一定表示程序出错。先检查形状、类型和有限性，再用绝对与相对误差一起比较。

```python
import numpy as np
import jittor as jt

values = np.linspace(-2, 2, 129, dtype=np.float32)
x = jt.array(values)
y = jt.exp(x).numpy()
ref = np.exp(values.astype(np.float64))
assert y.shape == ref.shape and np.isfinite(y).all()
np.testing.assert_allclose(y, ref, rtol=1e-5, atol=1e-7)
print(np.max(np.abs(y - ref)))
```

这里逐项检查绝对误差是否不超过 `atol + rtol × abs(ref)`。当参考值接近零时主要依靠 `atol`。阈值只针对这个例子。训练还要比较梯度和参数更新。

排查 CUDA 数值问题时先保留默认的 `strict` 内核数学策略。快速数学可能改变极小值和特殊值的处理。遇到 NaN 或无穷时，优先检查除数、对数输入、梯度溢出和首次出现异常的中间结果。另见 [FP32 内部精度](float32-precision-policy.md)。
