# torch.Tensor.all

`torch.Tensor.all(*a, **k)`

<!-- implementation -->

检查每个切片是否全部为真。可用于判断每条样本的所有特征是否都通过检查。`x.all()` 自动将 `x` 作为 `self` 传入，默认对整个张量做逻辑与归约。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*a` | 位置参数 | 无 | 依次接受 `dim` 和 `keepdim`，例如 `x.all(1, True)`。 |
| `**k` | 关键字参数 | 无 | 可传入下面的轴和形状选项。方法不接受 `out` 或 `dtype`。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dim` | int、整数序列或 None | `None` | 默认选择所有轴。可传负轴号或多个不同轴。空元组 `()` 表示不归约，只逐项转为真值。 |
| `keepdim` | bool | `False` | 保留选中的轴，将长度改为 1。 |
| `axis` | int、整数序列或 None | `None` | 仅限关键字。非 `None` 时优先于 `dim` 和 `dims`。 |
| `dims` | int、整数序列或 None | `None` | 方法专有的关键字别名。非 `None` 时优先于 `dim`。 |
| `keepdims` | bool 或 None | `None` | 仅限关键字。非 `None` 时覆盖 `keepdim`。 |

## 返回值与真值转换

每组中只要有一个零，结果就是假。若只需要判断是否存在非零值，可用 [`x.any()`](torch-tensor-any.md)。负数和 `NaN` 也被视为真。返回值通常为 `torch.bool` 张量，`torch.uint8` 输入返回由 0 和 1 组成的 `torch.uint8` 张量。

对 `(N, T, D)` 的输入，`dim=(1, 2)` 得到 `(N,)`，加上 `keepdim=True` 得到 `(N, 1, 1)`。重复指定同一轴会引发 `RuntimeError`，越界轴会引发 `IndexError`。如需输出缓冲区，请使用顶层 [`torch.all`](torch-all.md) 并用 `dim` 指定轴。

## 示例：逐行检查数值范围

先逐项判断是否大于零，再检查每行的结果能否全部通过。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 3.], [2., 0.], [4., 8.]], device="cpu")
positive = x > 0
complete = positive.all(dim=1)
assert complete.sync().location() == "cpu" and complete.dtype == torch.bool
assert tuple(complete.shape) == (3,) and complete.tolist() == [True, False, True]
assert not positive.all().item()
print(complete.tolist())
```

```text
[True, False, True]
```
