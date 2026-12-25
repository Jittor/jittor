# 比较两种实现

[返回目录](index.md) · [English](comparison.en.md)

先确认两段计算在相同输入上有一致的输出和梯度，再用[相同的计时方法](benchmarking.md)比较。下面用原生线性层函数和显式矩阵乘法演示。

```python
import numpy as np
import jittor as jt

x = jt.array([[1.0, 2.0], [2.0, 1.0]])
w = jt.array([[3.0, 4.0], [1.0, 2.0]])
b = jt.array([0.5, 1.0])
a = jt.nn.linear(x, w, b)
c = x @ w.transpose(0, 1) + b
np.testing.assert_allclose(a.numpy(), c.numpy(), rtol=1e-5, atol=1e-6)
ga = jt.grad(a.sum(), w)
gc = jt.grad(c.sum(), w)
np.testing.assert_allclose(ga.numpy(), gc.numpy(), rtol=1e-5, atol=1e-6)
print(a[0, 0].item())
```

左上角的结果为 `11.5`。在目标设备上换成真实数据，保持权重、批量、精度、线程数和预热次数一致。若使用低精度，按模型可接受的误差设置容差，并检查多步损失。比较训练速度时应同时包含前向、反向和更新，计时之外再做结果读取。
