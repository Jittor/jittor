# torch.Tensor.backward

`torch.Tensor.backward(gradient=None, retain_graph=None, create_graph=False, inputs=None)`

<!-- implementation -->

从当前张量反向求导，将结果加到各目标张量的 `.grad`。训练时通常先用 `optimizer.zero_grad()` 清除上一步的梯度，再计算损失并调用 `loss.backward()`，最后用 `optimizer.step()` 更新参数。只想取得梯度值且保持 `.grad` 不变时，可用 `torch.autograd.grad`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `gradient` | Tensor 或 None | `None` | 损失对当前输出的梯度。输出为单个实数元素时可省略，隐含值为 1。多元素输出或复数输出需要显式提供张量，建议形状与输出完全相同。 |
| `retain_graph` | bool 或 None | `None` | 是否保留这次前向的计算图供再次反向使用。省略时取 `create_graph` 的值。多个损失共用同一段前向计算时，在最后一次反向之前设为 `True`。 |
| `create_graph` | bool | `False` | 设为 `True` 时记录求导过程，使得到的可微梯度能用于高阶求导。这会增加内存开销。 |
| `inputs` | Tensor、Tensor 序列或 None | `None` | 限定本次累积梯度的目标，例如 `inputs=(x,)`。序列不能为空，各目标都须开启 `requires_grad`。省略时处理可达的可训练叶子，以及调用过 `retain_grad()` 的中间结果。 |

## 返回值与形状

返回 `None`。每个获得梯度的目标 `x` 都从 `x.grad` 读取结果，其形状和类型与 `x` 相同。没有可微路径的目标不会收到新梯度，原先为 `None` 的梯度仍为 `None`。本方法只累积梯度，参数值保持不变。

设实数输出为 `y`，传入的 `gradient` 为常量张量 `v`。`y.backward(v)` 对输入的求导效果等同于 `(y * v).sum().backward()`，即用 `v` 指定每个输出对梯度的贡献。若每个元素同等重要，可按目标选择 `y.sum().backward()` 或 `y.mean().backward()`。

## 示例：为各输出指定权重并累积梯度

用 [`torch.tensor`](torch-tensor.md) 创建两个可求导的输入，只为 `x` 累积梯度。第一次求导的结果是 `2 * x * v`。第二次使用新的前向计算，每个分量再加 1，无需保留旧图。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([2.0, 3.0], device="cpu", requires_grad=True)
b = torch.tensor([1.0, 1.0], device="cpu", requires_grad=True)
v = torch.tensor([0.5, -1.0], device="cpu")
y = x * x + b
result = y.backward(gradient=v, inputs=(x,))
assert result is None and b.grad is None
assert x.grad.sync().location() == "cpu"
assert x.grad.tolist() == [2.0, -6.0]
print(x.grad.tolist())

x.sum().backward()
assert x.grad.tolist() == [3.0, -5.0]
print(x.grad.tolist())
```

```text
[2.0, -6.0]
[3.0, -5.0]
```

## 常见问题

- 报错提示输出不需要梯度时，检查输入是否开启 `requires_grad`，前向是否在 `torch.no_grad()` 中执行，以及是否调用了 `detach()` 或用 `torch.tensor(y)` 重新构造了输出。
- 兼容层会尝试将不同形状的 `gradient` 广播到输出形状，然后转换到输出类型。无法广播时引发 `RuntimeError`。传入 Python 数值会引发 `TypeError`。实数输出须配实数梯度，复数输出须配复数梯度。
- `retain_graph=True` 保留前向图，`y.retain_grad()` 则让中间结果 `y` 保存梯度。若希望独立叶子 `x` 在下一轮从空梯度开始，请设置 `x.grad = None`。优化器的 `zero_grad()` 只处理其管理的参数。
