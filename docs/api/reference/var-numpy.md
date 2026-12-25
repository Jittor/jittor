# jittor.Var.numpy

`jittor.Var.numpy()`

<!-- implementation -->

将整个张量复制为主机内存中的 NumPy 数组。适合把结果交给绘图库、NumPy 分析代码，或保留一份可以独立修改的结果。

## 参数

无需参数。

## 返回值与形状

返回 `numpy.ndarray`，形状与张量相同。零维张量得到形状为 `()` 的数组。若输入是非连续视图，数组按视图中元素的逻辑顺序排列，无需保留原来的存储步长。通常沿用对应的 NumPy 数据类型，`bfloat16` 会转换为 `float32`。

结果与原张量不共享数据，修改数组不会改变原张量。对数组执行的 NumPy 运算不会被 Jittor 的自动微分记录。读取结果本身不改变原张量的求导状态。即便再用 [`jt.array`](array.md) 导入处理后的数组，新的张量也没有通往原计算的梯度路径。

## 读取方式与开销

- `x.numpy()` 与 `x.fetch_sync()` 使用同一实现。需要时会执行待完成的计算，等待结果，并从设备传回数据。大张量需要为完整数组预留主机内存。
- `x.data` 可以暴露共享存储的数组视图。需要安全地修改副本时用 `x.numpy()`。
- 如果只需要一个汇总数值，可先在张量上归约，再用 [`item()`](var-item.md) 读取。若只是想执行计算并继续使用张量，用 [`sync()`](var-sync.md)。

## 示例

保存一份二维预测结果，修改副本中的第一个值，再从原张量读取同一位置。

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
scores = jt.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32") * 2
snapshot = scores.numpy()
assert scores.sync().location() == "cpu"
assert isinstance(snapshot, np.ndarray)
assert snapshot.shape == (2, 2) and snapshot.dtype == np.float32
np.testing.assert_array_equal(snapshot, [[2, 4], [6, 8]])
snapshot[0, 0] = -1
assert scores[0, 0].item() == 2.0
print(snapshot.tolist(), scores[0, 0].item())
```

```text
[[-1.0, 4.0], [6.0, 8.0]] 2.0
```
