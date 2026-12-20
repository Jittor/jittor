# torch.all

`torch.all(input, dim=None, keepdim=False, *, axis=None, keepdims=None, out=None)`

<!-- implementation -->

判断一组元素是否全部为真。例如，检查一条记录中的字段是否都有效。只需有一个元素为真时，请用 [`any`](torch-any.md)。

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

每个切片只要含有零就返回假。未指定 `out` 时通常返回 `torch.bool` 张量，`torch.uint8` 输入保留字节类型，值为 0 或 1。若要检测缺失值，先调用 `torch.isnan(x)` 产生掩码再归约。

对 `(B, H, W)` 输入，`dim=(1, 2)` 得到 `(B,)`，同时指定 `keepdim=True` 得到 `(B, 1, 1)`。不指定轴时默认返回标量张量。显式传入 `dim=()` 会保留输入形状，与原生 `jittor.all` 的空元组表示所有轴这一约定不同。

支持负轴号。超出范围的轴会引发 `IndexError`。若两个轴号指向同一轴，例如二维输入的 `(1, -1)`，则引发 `RuntimeError`。

## 示例：检查每条记录是否完整

零表示该位置缺失。按行归约后保留单列，以便把结果广播到原形状。

```python
from jittor.compat.shim import activate
activate()
import torch

records = torch.tensor([[1, -2, 4], [2, 0, 5]], device="cpu")
out = torch.zeros((2, 1), dtype=torch.bool, device="cpu")
complete = torch.all(records, dim=1, keepdim=True, out=out)
assert complete is out and out.sync().location() == "cpu"
assert complete.tolist() == [[True], [False]]
assert not torch.all(records).item()
assert torch.all(records, dim=()).tolist() == [[True, True, True], [True, False, True]]
print(complete.tolist())
```

```text
[[True], [False]]
```
