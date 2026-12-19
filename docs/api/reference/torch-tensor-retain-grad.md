# torch.Tensor.retain_grad

`torch.Tensor.retain_grad()`

<!-- implementation -->

让反向传播把损失对某个中间张量的梯度保存在它的 `.grad` 中。可用于检查隐藏层收到的梯度是否过小，或者核对某一步的导数。

## 参数

无需参数。

## 返回值与生效条件

`h.retain_grad()` 返回 `None`。保留对 `h` 的引用，在前向计算生成 `h` 后、调用 [backward](torch-backward.md) 前执行该方法。将返回值赋回 `h` 会丢失原来的张量引用。

- `h.requires_grad` 必须为 `True`，否则抛出 `RuntimeError`。需要求导的叶子本来就会累积梯度，对它调用此方法没有额外效果。
- 对连接到损失的中间结果，普通反向传播后 `h.grad` 与 `h` 形状相同。若显式限定 `backward(inputs=...)` 的目标，当前兼容层只对列出的目标累积梯度。
- 该方法只指定保存哪个张量的梯度。需要再次经过同一计算图反向传播时，另行考虑 `backward(retain_graph=True)`。保存中间梯度会占用额外内存。

## 示例

令 `h = 3*x`，损失为 h 的平方和。损失对 h 的梯度是 `2*h`，对 x 的梯度还要再乘以 3。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([1., -2.], device="cpu", requires_grad=True)
h = 3 * x
assert not h.is_leaf and h.requires_grad
result = h.retain_grad()
assert result is None
(h * h).sum().backward()
assert h.grad.sync().location() == x.grad.sync().location() == "cpu"
assert tuple(h.grad.shape) == tuple(h.shape) == (2,)
assert h.grad.tolist() == [6., -12.]
assert x.grad.tolist() == [18., -36.]
print(h.grad.tolist(), x.grad.tolist())
```
