# torch.split

`torch.split(*args, **kwargs)`

<!-- implementation -->

沿一个轴按指定长度切分张量，适合从拼接结果中取回宽度不同的字段。若只知道想分成几块，可以用 [`chunk`](torch-chunk.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 依次传入张量、块长或长度序列、可选轴号。 |
| `**kwargs` | 关键字参数 | 无 | 第一个参数支持 `input=`。块长的关键字是 `split_size`，当前不接受 `split_size_or_sections`、`axis` 或 `out`。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 待切分的张量，原生 [`jittor.split`](split.md) 的参数名为 `d`。 |
| `split_size` | int、整数列表或元组 | 必填 | 整数指定每块的目标长度。列表或元组逐块指定非负长度，总和必须等于所选轴的长度。 |
| `dim` | int | `0` | 沿此轴切分，支持负轴号。 |

## 返回值与边界

返回按原始顺序排列的张量元组。各块保持原类型和维数，只改变所选轴的长度。切片可能与输入共享存储，需要单独修改时先调用 `clone()`。没有单独的 `dtype` 选项。

- 轴长为 7，块长为 3 时，返回长度为 3、3、1 的三块。非空轴的块长必须为正。
- 传入 `[2, 0, 5]` 时，中间保留一个长度为零的切片。长度总和不符会引发 `ValueError`。
- 轴长为零时，通用实现对非负整数块长返回只含一个空切片的元组。

## 示例：从五列中分出三组特征

显式指定每组宽度，并用 [`cat`](torch-cat.md) 把各组按原顺序拼回。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2., 3., 4., 5.], [6., 7., 8., 9., 10.]], device="cpu")
parts = torch.split(x, [2, 1, 2], dim=-1)
assert [tuple(t.shape) for t in parts] == [(2, 2), (2, 1), (2, 2)]
assert parts[1].sync().location() == "cpu" and parts[1].tolist() == [[3.], [8.]]
assert torch.cat(parts, dim=1).tolist() == x.tolist()
print(parts[1].tolist())
```

```text
[[3.0], [8.0]]
```
