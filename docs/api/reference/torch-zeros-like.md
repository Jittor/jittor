# torch.zeros_like

`torch.zeros_like(*args, **kwargs)`

<!-- implementation -->

从已有张量的形状创建全零张量，常用作累加器或偏置的初始值。若目标张量的大小会随批次变化，这样可以省去手写每一维的长度。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 将参考张量作为第一个位置参数，例如 `zeros_like(x)`。 |
| `**kwargs` | 关键字参数 | 无 | 按名称传入下表中的构造选项。当前转交给原生 [`jittor.zeros_like`](zeros-like.md) 时，参考参数名为 `x`，不接受 `input=`。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | Tensor | 必填 | 参考张量，提供形状和默认类型。不会读取或复制其中的元素值。 |
| `dtype` | torch.dtype 或 None | `None` | 默认沿用 `x.dtype`，显式传 `None` 也一样。可指定浮点类型为整数样本创建浮点累加器。 |
| `device` | str、torch.device 或 None | `None` | 默认跟随按位置传入的参考张量，可显式指定其他设备。 |
| `requires_grad` | bool | `False` | 设为 `True` 创建记录梯度的新叶子张量，结果须为浮点或复数类型。 |
| `pin_memory` | bool | `False` | 为非空 CPU 张量请求页锁定内存。仅使用 CPU 时可能只设置兼容标记，未实际锁定内存。 |

当前兼容层忽略 `out`、`layout`、`memory_format`、`non_blocking`。传入 `out` 不会写入指定缓冲区。

## 返回值与梯度

返回形状为 `x.shape` 的独立叶子张量。布尔结果各项为 `False`。参考张量即使需要梯度，结果默认也不记录梯度。指定 `requires_grad=True` 后，可以独立训练这个新张量。使用新张量计算损失不会仅因构造时引用了 `x` 就把梯度传给 `x`。

只需创建全零掩码时可用 `torch.zeros_like(x, dtype=torch.bool)`。若要将已有张量本身清零，可在允许原地修改的情况下调用 `x.zero_()`。

## 示例：初始化独立的偏置

只对新偏置计算损失。反向传播后偏置获得梯度，原张量没有梯度。

```python
from jittor.compat.shim import activate
activate()
import torch

source = torch.tensor([2., 4., 6.], device="cpu", requires_grad=True)
bias = torch.zeros_like(source, requires_grad=True)
assert bias.sync().location() == "cpu" and bias.is_leaf
assert bias.detach().tolist() == [0., 0., 0.]
(bias * 2).sum().backward()
assert bias.grad.tolist() == [2., 2., 2.]
assert source.grad is None
print(bias.grad.tolist())
```

```text
[2.0, 2.0, 2.0]
```
