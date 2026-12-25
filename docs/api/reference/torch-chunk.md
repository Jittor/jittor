# torch.chunk

`torch.chunk(*args, **kwargs)`

<!-- implementation -->

沿一条轴将张量切成若干段。传入期望块数，函数根据轴长确定块长。需要精确指定每段长度时，请用 [`split`](torch-split.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 位置参数 | 无 | 按 `input`、`chunks`、`dim` 的顺序传入，最后一个参数可选。 |
| `**kwargs` | 关键字参数 | 无 | 支持下表中的名称。当前没有 `axis`、`out` 或 `dtype` 选项。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 需要分块的张量。可用关键字 `input=`，原生 [`jittor.chunk`](chunk.md) 的参数名为 `x`。 |
| `chunks` | int | 必填 | 期望的块数，请使用正整数。非空轴实际返回的块数可能更少。 |
| `dim` | int | `0` | 分块的轴，支持负轴号。超出范围会引发 `IndexError`。 |

## 返回值与分块规则

返回按输入顺序排列的张量序列，当前 CPU 通用实现返回列表。各块保留输入类型、维数以及其他轴的长度。切片可能共享存储，需要独立修改时请先复制。

当轴长 L 大于零时，每块长度取 `ceil(L/chunks)`，最后一块可更短。不要假设返回值总能解包到 `chunks` 个变量。轴长为零时，当前通用实现返回 `chunks` 个空切片。

| L | 请求块数 | 各块实际长度 |
|---|---|---|
| 10 | 3 | 4、4、2 |
| 6 | 4 | 2、2、2 |
| 2 | 4 | 1、1 |

## 示例：请求四块，实际得到三块

长度为 6 的向量分块时，每块取两个元素，第三块已经读完所有数据。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([2, 4, 6, 8, 10, 12], device="cpu")
parts = torch.chunk(x, chunks=4)
assert len(parts) == 3 and all(tuple(p.shape) == (2,) for p in parts)
assert parts[0].sync().location() == "cpu"
values = [p.tolist() for p in parts]
assert values == [[2, 4], [6, 8], [10, 12]]
print(values)
```

```text
[[2, 4], [6, 8], [10, 12]]
```
