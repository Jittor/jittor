# jittor.Var.start_grad

`jittor.Var.start_grad()`

<!-- implementation -->

以张量的当前值为起点，记录后续运算的梯度。解冻参数时，在下一次前向计算之前调用此方法。

## 参数

无需参数。

## 返回值与副作用

返回同一个 `jt.Var` 对象，保留数值、形状和数据类型。浮点或复数张量可开启求导，此时 `x.requires_grad` 为 `True`，`x.is_stop_grad()` 为 `False`。整数和布尔张量无法开启求导，直接调用会发出警告。需要连续变量时，先将数据转换为浮点类型。

调用会将原对象指向一个共享当前存储的新求导起点，不需要复制数据到主机。如果先写了 `alias = x`，通过两个名字访问的是同一个对象。

## 在前向计算之前开启求导

[`stop_grad()`](var-stop-grad.md) 切断的历史无法通过 `start_grad()` 恢复。已经计算出的损失也不会自动关联到新的起点。解冻后需重新计算损失，再调用 [`jt.grad`](grad.md) 或优化器。

即使张量已经可以求导，调用本方法仍会建立新的起点。如果需要从损失一直求导到输入，保持中间结果原有的梯度路径即可。如果要保留中间结果的原路径，同时从同一个值开始另一段独立求导，使用 [`x.detach()`](var-detach.md) 返回的新对象。

## 示例

从输入 `x` 构造一个冻结的偏置 `b`。解冻后重新计算 `y = x + b`。虽然偏置初值来自 `2 * x`，但此时对 `x` 和 `b` 分别求导，两个偏导数都是 1。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([3.0])
b = (2 * x).stop_grad()
assert b.is_stop_grad()
active = b.start_grad()
assert active is b and b.requires_grad
assert not b.is_stop_grad()
y = x + b
dx, db = jt.grad(y.sum(), [x, b])
assert y.sync().location() == "cpu"
assert y.item() == 9.0
assert dx.item() == db.item() == 1.0
print(y.item(), dx.item(), db.item())
```

```text
9.0 1.0 1.0
```
