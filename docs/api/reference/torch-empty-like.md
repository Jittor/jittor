# torch.empty_like

`torch.empty_like(*args, **kwargs)`

<!-- implementation -->

根据已有张量的形状分配存储空间。普通张量的初始值未定义，应先写满所有位置，再读取、打印或参与计算。若需要确定的初始值，可用 [`zeros_like`](torch-zeros-like.md) 或 [`full_like`](torch-full-like.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 第一个位置传入参考张量。其余设置用关键字传递。 |
| `**kwargs` | 关键字参数 | 无 | 可按下表名称传参。建议按位置传入参考张量，使兼容层能自动跟随其设备。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 提供形状、默认类型以及可保留的存储顺序。 |
| `dtype` | torch.dtype 或 None | `None` | 默认或传 `None` 时沿用 `input.dtype`，显式指定类型后按新类型分配。 |
| `device` | str、torch.device 或 None | `None` | 默认跟随按位置传入的参考张量，可显式指定其他设备。 |
| `requires_grad` | bool | `False` | 设为 `True` 创建记录梯度的新叶子张量，结果须为浮点或复数类型。 |
| `pin_memory` | bool | `False` | 为非空 CPU 张量请求页锁定内存。仅使用 CPU 时可能只设置兼容标记，未实际锁定内存。 |
| `memory_format` | 内存格式 | `torch.preserve_format` | 尽量保留稠密存储的轴顺序。可指定 `torch.contiguous_format` 创建常规连续存储，五维张量还可使用 `torch.channels_last_3d`。 |

当前兼容层忽略 `out`、`layout`、`non_blocking`。传入 `out` 不会写入指定缓冲区。

## 返回值与存储顺序

返回形状与参考张量相同的独立叶子张量。默认不继承梯度状态。若创建时指定 `requires_grad=True`，可在 `torch.no_grad()` 中调用 `fill_` 或 `copy_` 完成初始化。

- 默认按稠密存储的轴顺序分配。对于正步幅的转置视图会尽量保留轴顺序，切片留下的存储空隙可能被压紧，因此不能假定原始步幅逐项保留。
- `torch.channels_last_3d` 要求输入为五维，逻辑形状仍为 `(N, C, D, H, W)`，物理顺序为 `(N, D, H, W, C)`。其他格式不保证有对应的专门实现。
- 兼容层把带有已保存数据的模拟 `meta` 缓冲区转成实际张量时可能复制已有内容。普通计算仍应按未初始化存储使用本函数。

## 示例：先填满缓冲区，再核对内容

参考张量是一个转置视图。新缓冲区保留逻辑形状，并显式选择连续存储。

```python
from jittor.compat.shim import activate
activate()
import torch

source = torch.tensor([[1., 2., 3.], [4., 5., 6.]], device="cpu").T
buffer = torch.empty_like(source, memory_format=torch.contiguous_format)
buffer.fill_(-2.)
assert buffer.sync().location() == "cpu" and tuple(buffer.shape) == (3, 2)
assert buffer.is_contiguous() and buffer.dtype == source.dtype
assert buffer.tolist() == [[-2., -2.], [-2., -2.], [-2., -2.]]
assert source.tolist() == [[1., 4.], [2., 5.], [3., 6.]]
print(buffer.tolist())
```

```text
[[-2.0, -2.0], [-2.0, -2.0], [-2.0, -2.0]]
```
