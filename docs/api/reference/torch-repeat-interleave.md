# torch.repeat_interleave

`torch.repeat_interleave(x, repeats=None, dim=None, output_size=None)`

<!-- implementation -->

按顺序把每个元素或切片重复指定次数。例子中，计数 `[2, 0, 1]` 会保留两份第一项、跳过第二项、保留一份第三项。也可以只传计数来生成对应的来源索引。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | Tensor | 必填 | 需要重复的数据。省略 `repeats` 时，它必须是 `int32` 或 `int64` 的一维计数张量。当前参数名为 `x`，不接受 `input=`。 |
| `repeats` | int、整数 Tensor、整数序列或 None | `None` | 一个非负整数统一控制次数。按位置指定时提供与选定轴等长的计数，单个计数也能扩展到整轴。 |
| `dim` | int 或 None | `None` | 默认先展平再重复。可用负轴号。只传计数时必须为 `None`。 |
| `output_size` | int 或 None | `None` | 指定重复后目标轴的长度，必须与所有计数之和一致。该选项不会补零或截短结果。 |

## 返回值与限制

提供 `repeats` 时，结果沿用输入的数据类型。若 `x` 的形状为 `(N, D)`，`dim=0` 表示重复整行，结果为 `(sum(repeats), D)`。次数为统一整数 r 时等价于 `(N*r, D)`。省略轴时返回一维向量。

只传入计数向量时，返回与计数同类型的一维索引张量。用它配合 [`index_select`](torch-index-select.md) 可以对多份数据复用相同的重复顺序。

负次数或 `output_size` 不符会引发 `RuntimeError`。兼容层沿用原生 [`jittor.repeat_interleave`](repeat-interleave.md) 的签名，不接受 `axis`、`dtype` 或 `out`。逐项计数的通用实现可能读取主机上的计数值。

## 示例：按次数复制整行

同时核对只传计数时的来源索引和直接重复得到的行。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], device="cpu")
counts = torch.tensor([2, 0, 1], dtype=torch.int64, device="cpu")
ids = torch.repeat_interleave(counts)
y = torch.repeat_interleave(x, counts, dim=0, output_size=3)
assert ids.tolist() == [0, 0, 2]
assert y.sync().location() == "cpu" and tuple(y.shape) == (3, 2)
assert y.tolist() == [[1., 2.], [1., 2.], [5., 6.]]
print(ids.tolist(), y.tolist())
```

```text
[0, 0, 2] [[1.0, 2.0], [1.0, 2.0], [5.0, 6.0]]
```
