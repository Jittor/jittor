# jittor.Var.stop_grad

`jittor.Var.stop_grad()`

<!-- implementation -->

冻结当前张量。它仍参与前向计算，反向传播到这里停止。常见用法是在前向计算之前冻结部分模型参数，让其余参数继续学习。

## 参数

无需参数。

## 返回值与副作用

返回原来的 `jt.Var` 对象。`x.is_stop_grad()` 变为 `True`，`x.requires_grad` 变为 `False`。如果先写了 `alias = x`，从 `alias` 也能看到这个变化。调用保留数值、形状、数据类型和存储，无需把数据读回主机。

冻结张量仍可影响其他变量的梯度。例如 `y = x * w` 中，即使 `w` 已冻结，`y` 对 `x` 的导数仍是 `w`。原生 [`Optimizer.step`](optimizer-step.md) 更新时跳过冻结参数。这个方法只控制求导，仍可通过显式赋值修改参数。

## 如何选择冻结范围

- 只在一个分支中把 `x` 当作常量，使用 [`x.detach()`](var-detach.md) 后接 `.stop_grad()`，原对象保留梯度路径。
- 要在一段计算中关闭梯度记录，使用 `with jt.no_grad():`。直接冻结输入不会自动冻结所有下游浮点结果。
- 要重新训练冻结的浮点参数，在下一次前向计算之前调用 [`x.start_grad()`](var-start-grad.md)。它会建立新的求导起点，无法恢复已切断的历史。

## 示例

冻结权重 `w = 2`，只更新偏置 `b`。当输入为 3、偏置为 1 时，输出为 7。平方损失对偏置的梯度为 14，按学习率 0.25 更新后偏置为 `1 - 0.25 * 14 = -2.5`。

```python
import jittor as jt

jt.flags.use_cuda = 0
w = jt.array([2.0])
b = jt.array([1.0])
opt = jt.optim.Optimizer([w, b], lr=0.25)
frozen = w.stop_grad()
assert frozen is w
assert w.is_stop_grad() and not w.requires_grad
y = 3 * w + b
opt.step((y * y).sum())
assert b.sync().location() == "cpu"
assert w.item() == 2.0 and b.item() == -2.5
print(w.item(), b.item())
```

```text
2.0 -2.5
```
