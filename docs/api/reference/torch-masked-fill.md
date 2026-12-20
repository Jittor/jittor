# torch.masked_fill

`torch.masked_fill(x, mask, value)`

<!-- implementation -->

将掩码为真的位置替换成一个固定值，其他位置保留输入值。适合清除填充位置或把无效观测改成统一的占位值。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | Tensor | 必填 | 待处理的张量。当前顶层函数沿用原生 [`jittor.masked_fill`](masked-fill.md) 的参数名 `x`，不接受 `input=`。 |
| `mask` | Tensor | 必填 | 建议使用与 `x` 在同一设备的布尔张量。`True` 表示需要替换。掩码可以广播到输入形状。 |
| `value` | Python 标量或零维 Tensor | 必填 | 替换值。请选用能由目标类型表示的值。张量形式的替换值应与输入在同一设备上。 |

## 返回值与广播

返回填充后的张量，原输入保持不变。当掩码能广播到 `x.shape` 且填充值为标量时，结果与 `x` 形状相同。该接口没有 `out` 或 `dtype` 参数。广播路径通过条件选择处理，若要求固定精度，可先统一 `x` 与填充值的类型。

| 输入形状 | 掩码形状 | 替换范围 |
|---|---|---|
| `(N, D)` | `(N, 1)` | 每条记录整行替换 |
| `(N, D)` | `(D,)` | 所有记录共用同一组列标记 |
| `(N, D)` | `(N, D)` | 每个元素单独决定 |

若不同位置需要不同的替换值，可以用 [`where`](torch-where.md)，令条件为真时选择替换张量，条件为假时选择原张量。

## 示例：忽略一整条记录

将形状 `(3, 1)` 的掩码广播到两列，只替换第二行。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], device="cpu")
invalid = torch.tensor([[False], [True], [False]], device="cpu")
filled = torch.masked_fill(x, invalid, -1.)
assert filled.sync().location() == "cpu" and tuple(filled.shape) == (3, 2)
assert filled.tolist() == [[1., 2.], [-1., -1.], [5., 6.]]
assert x.tolist()[1] == [3., 4.]
print(filled.tolist())
```

```text
[[1.0, 2.0], [-1.0, -1.0], [5.0, 6.0]]
```
