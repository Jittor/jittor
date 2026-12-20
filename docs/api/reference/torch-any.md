# torch.any

`torch.any(input, dim=None, keepdim=False, *, axis=None, keepdims=None, out=None)`

<!-- implementation -->

判断一组元素中是否至少有一个为真。例如，检查一条记录是否存在异常值。要求所有元素都为真时，请用 [`all`](torch-all.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 布尔掩码或数值张量。零为假，非零为真，包括负数和 `NaN`。 |
| `dim` | int、整数元组或 None | `None` | 默认归约所有轴。可指定一个轴或多个不同轴，也可传入列表。空元组 `()` 仅逐元素转换为真值。 |
| `keepdim` | bool | `False` | 设为 `True` 时将归约轴保留为长度 1。 |
| `axis` | int、整数元组或 None | `None` | 仅限关键字。非 `None` 时覆盖 `dim`。 |
| `keepdims` | bool 或 None | `None` | 仅限关键字。非 `None` 时覆盖 `keepdim`。 |
| `out` | Tensor 或 None | `None` | 仅限关键字。接受 `torch.bool` 或 `torch.uint8` 张量，按需调整形状，写入并返回同一对象。其他类型引发 `RuntimeError`。 |

## 返回值与形状

每个切片只要含有非零值就返回真。未指定 `out` 时通常返回 `torch.bool` 张量，`torch.uint8` 输入保留字节类型，值为 0 或 1。若要检测缺失值，先调用 `torch.isnan(x)` 产生掩码再归约。

对 `(B, H, W)` 输入，`dim=(1, 2)` 得到 `(B,)`，同时指定 `keepdim=True` 得到 `(B, 1, 1)`。不指定轴时默认返回标量张量。显式传入 `dim=()` 会保留输入形状，与原生 `jittor.any` 的空元组表示所有轴这一约定不同。

支持负轴号。超出范围的轴会引发 `IndexError`。若两个轴号指向同一轴，例如二维输入的 `(1, -1)`，则引发 `RuntimeError`。

## 示例：找到含有异常标记的样本

每个样本包含一个二行二列的标记表。一次归约两个轴，得到每个样本的标记。

```python
from jittor.compat.shim import activate
activate()
import torch

flags = torch.tensor([[[0, 0], [0, 0]], [[0, 2], [0, 0]]],
                     dtype=torch.uint8, device="cpu")
marked = torch.any(flags, dim=(1, 2))
assert marked.sync().location() == "cpu" and marked.dtype == torch.uint8
assert tuple(marked.shape) == (2,) and marked.tolist() == [0, 1]
assert torch.any(flags).item() == 1
print(marked.tolist())
```

```text
[0, 1]
```
