# 复数张量

[返回目录](../index.md) · [English](complex-dtype.en.md)

一个 `complex64` 元素由两个 FP32 分量组成，`complex128` 则由两个 FP64 分量组成。下面用模长和共轭检查实部与虚部有没有被正确保留。

```python
import numpy as np
import jittor as jt

a = np.array([3+4j, 1-1j], dtype=np.complex64)
x = jt.array(a)
assert str(x.dtype) == "complex64"
np.testing.assert_allclose(jt.conj(x).numpy(), a.conj())
np.testing.assert_allclose(jt.abs(x).numpy(), np.abs(a))
print(jt.abs(x).tolist())
```

第一个数的模长为 5，共轭为 3−4i。复数转实数会丢失虚部。只想改变布局时，使用实部和虚部分开的表示并保留两项。

基本算术、共轭、模长和部分[线性代数](../../api/linalg.md)操作可使用复数。不要假定实数算子都支持复数，例如没有按大小排序的通用规则。训练先构造实值损失，再检查需要的梯度。
