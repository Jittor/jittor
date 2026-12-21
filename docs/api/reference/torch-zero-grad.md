# torch.optim.Optimizer.zero_grad

`torch.optim.Optimizer.zero_grad(set_to_none=True)`

<!-- implementation -->

清除优化器管理的所有参数组中累积的梯度。通常在一轮新的 [`backward()`](torch-backward.md) 前调用。如果要把多个小批次的梯度累加起来，只在第一个小批次前清除一次，最后一次反向传播后再调用 `optimizer.step()`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `set_to_none` | bool | `True` | 为 `True` 时，将每个参数的 `.grad` 设为 `None`。为 `False` 时，原地清零已有的梯度张量，保留其对象、形状和类型。原本缺失的梯度仍为 `None`。 |

## 返回值与后续更新

返回 `None`。参数值、动量和 Adam 的矩估计都保持不变。优化器只处理自己管理的参数。多个优化器共享一个参数时，它们看到的是同一个 `.grad`，通过其中一个优化器清除该梯度会影响其他优化器。

| 调用后 `p.grad` 的值 | 在没有新梯度时调用 `step()` 的效果 |
|---|---|
| `None` | [`SGD`](torch-sgd.md)、[`Adam`](torch-adam.md) 和 [`AdamW`](torch-adamw.md) 都会跳过该参数。 |
| 全零张量 | 优化器仍可更新该参数。例如，已有动量或非零权重衰减都可能改变参数值。 |

## 示例：清除累积的梯度

两次反向传播分别贡献 4 和 3，梯度之和为 7。`set_to_none=False` 让保存的梯度引用也读到零。随后默认调用将 `p.grad` 设为 `None`。整个过程没有更新参数。

```python
from jittor.compat.shim import activate
activate()
import torch

p = torch.tensor([2.0], device="cpu", requires_grad=True)
optimizer = torch.optim.SGD([p], lr=0.1)
(p * p).sum().backward()
(3 * p).sum().backward()
grad = p.grad
assert grad.sync().location() == "cpu"
assert grad.item() == 7.0
print(grad.item())

optimizer.zero_grad(set_to_none=False)
assert p.grad is grad and grad.item() == 0.0
print(p.grad.item())

result = optimizer.zero_grad()
assert result is None and p.grad is None
assert p.item() == 2.0
print(p.grad)
```

```text
7.0
0.0
None
```
