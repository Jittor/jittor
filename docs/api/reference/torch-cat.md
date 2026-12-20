# torch.cat

`torch.cat(tensors, dim=0, out=None, axis=None)`

<!-- implementation -->

沿已有的轴将多个张量首尾相接。例如沿最后一轴拼接同一批样本的两组特征。若要新建一条轴来标识各个输入，请用 [`stack`](torch-stack.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `tensors` | Tensor 列表或元组 | 必填 | 非空序列。常规稠密输入应在同一设备上、维数相同，除拼接轴外其余各轴大小相等。 |
| `dim` | int | `0` | 拼接轴。默认沿第一轴，`-1` 表示最后一轴。 |
| `out` | Tensor 或 None | `None` | 稠密结果通过 `copy_` 写入该张量并返回它。请预先匹配输出形状和类型。 |
| `axis` | int 或 None | `None` | `dim` 的别名。非 `None` 时优先使用。 |

## 返回值与形状

返回维数与输入相同的张量。拼接轴长度是各输入在该轴上长度之和。例如 `(N, 2)` 与 `(N, 3)` 沿轴 1 拼成 `(N, 5)`。该操作不会在其他轴上自动广播。要按原始宽度拆开，可用 [`split`](torch-split.md)。

兼容层在普通稠密路径上按 `torch.result_type` 选择混合输入的公共类型，再调用原生 [`jittor.concat`](concat.md)。没有单独的 `dtype` 选项。空张量可以与非空张量一起传入。若只有一个非空输入，结果可能复用该张量，需要独立修改时请先 `clone()`。

## 示例：为每条记录追加一列

将第二个张量的唯一一列放在原有两列之后。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2.], [3., 4.]], device="cpu")
extra = torch.tensor([[8.], [9.]], device="cpu")
out = torch.zeros((2, 3), device="cpu")
y = torch.cat([x, extra], axis=-1, out=out)
assert y is out and y.sync().location() == "cpu"
assert tuple(y.shape) == (2, 3)
assert y.tolist() == [[1., 2., 8.], [3., 4., 9.]]
print(y.tolist())
```

```text
[[1.0, 2.0, 8.0], [3.0, 4.0, 9.0]]
```
