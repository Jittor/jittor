# torch.Tensor.cpu

`torch.Tensor.cpu(*a, **k)`

<!-- implementation -->

获得放在 CPU 上的张量，适合继续执行主机端张量运算。请保留返回值，例如 `host = x.cpu()`。如果原张量位于加速设备，单独调用这个方法不会把变量 `x` 重新绑定到 CPU 结果。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*a` | 额外位置参数 | 无 | 当前兼容层接收这些参数，但不使用。通常直接调用 `x.cpu()`。 |
| `**k` | 额外关键字参数 | 无 | 当前实现忽略额外关键字，包括 `memory_format`。需要指定布局时可改用 `x.to(device="cpu", memory_format=torch.contiguous_format)`。 |

## 返回值与复制

返回 CPU 上的 `torch.Tensor`，保留形状、类型和元素值。已经明确放在 CPU 上的普通张量可以直接返回原对象，因此修改结果也可能改到原张量。需要独立存储时使用 [clone](torch-tensor-clone.md)。

设备转换本身保留梯度路径。若还需要切断求导关系，可用 `x.detach().cpu()`。要同时转换数据类型和设备，见 [to](torch-tensor-to.md)。

## 示例

输入已经在 CPU 上，检查返回的是同一个张量。通过返回值计算损失后，梯度累积在原叶子上。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2.]], device="cpu", requires_grad=True)
host = x.cpu()
assert host is x and host.sync().location() == "cpu"
assert host.device.type == "cpu" and tuple(host.shape) == (1, 2)
assert host.tolist() == [[1., 2.]]
(host * 3).sum().backward()
assert x.grad.tolist() == [[3., 3.]]
print(host.tolist(), x.grad.tolist())
```
