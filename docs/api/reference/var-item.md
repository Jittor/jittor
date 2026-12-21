# jittor.Var.item

`jittor.Var.item()`

<!-- implementation -->

把恰好含一个元素的张量读成 Python 标量，常用于记录损失、格式化输出或判断是否提前结束循环。

## 参数

无需参数。

## 元素数量与返回类型

要求 `x.numel() == 1`。形状 `()`、`(1,)` 和 `(1, 1)` 都满足条件。空张量或含多个元素的张量会报错。需要某个值时先索引，如 `scores[0, 1].item()`。需要整体统计量时先归约，如 `scores.mean().item()`。

| 输入数据类型 | Python 返回类型 |
|---|---|
| 布尔 | `bool` |
| 有符号或无符号整数 | `int` |
| 浮点，包括 `float16` 和 `bfloat16` | `float` |
| `complex64`、`complex128` | `complex` |

## 读取与求导

返回的数值独立于原张量的存储，没有张量形状或梯度关系。原张量仍可用于求导，因此记录损失时应保留 `loss`，另用变量接收 `loss.item()`。若希望保留形状和 NumPy 数据类型，可用 [`numpy()`](var-numpy.md)。

读取会在必要时触发延迟计算，等待设备结果并将数值传回主机。无需先调用 [`sync()`](var-sync.md)。循环中逐元素调用会反复等待，通常可以先在张量上完成统计再读取一次。

## 示例

把两个误差的平方取平均用于日志，并继续对原来的损失求导。这里平均平方误差为 `(1 + 9) / 2 = 5`。

```python
import jittor as jt

jt.flags.use_cuda = 0
error = jt.array([1.0, 3.0])
loss = (error * error).mean()
value = loss.item()
assert type(value) is float and value == 5.0
assert jt.array([[7]]).item() == 7
grad = jt.grad(loss, error)
assert grad.sync().location() == "cpu"
assert grad.tolist() == [1.0, 3.0]
print(value, grad.tolist())
```

```text
5.0 [1.0, 3.0]
```
