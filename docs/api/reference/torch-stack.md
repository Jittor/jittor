# torch.stack

`torch.stack(tensors, dim=0, *, axis=None, out=None)`

<!-- implementation -->

在指定位置插入一条新轴，将形状相同的多个张量按顺序放到这条轴上。例如可以把多张图片堆成一批。若希望沿已有的轴延长张量，使用 [`cat`](torch-cat.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `tensors` | Tensor 序列 | 必填 | 至少提供一个张量，各项形状必须完全相同。建议统一类型和设备。 |
| `dim` | int | `0` | 新轴在输出中的位置。对于 r 维输入，范围是 `[-r-1, r]`。`-1` 会把新轴放在末尾。 |
| `axis` | int 或 None | `None` | 仅限关键字。非 `None` 时覆盖 `dim`。 |
| `out` | Tensor 或 None | `None` | 仅限关键字。兼容层将结果赋给该张量并返回同一对象。建议使用与结果形状、类型和设备一致的缓冲区。 |

## 返回值与形状

返回维数比单个输入多一维的张量。新轴长度为输入数量 K。若输入都是 `(H, W)`，输出形状如下。

| 新轴位置 | 结果 | 对应含义 |
|---|---|---|
| `dim=0` | `(K, H, W)` | 每个输入是一个样本 |
| `dim=1` | `(H, K, W)` | 每行内按输入分组 |
| `dim=-1` | `(H, W, K)` | 每个位置保存 K 个值 |

只有一个输入时仍会增加一维。该函数沿用原生 [`jittor.stack`](stack.md) 的等形状要求，不会自动补齐长度。没有 `dtype` 选项，若要指定结果类型，请在堆叠前将各项转换为同一类型。

## 示例：把两条传感器曲线对齐到时间点

每个输入含三个读数。沿最后一轴堆叠时，每一行对应同一时刻的两项读数。

```python
from jittor.compat.shim import activate
activate()
import torch

a = torch.tensor([2., 4., 6.], device="cpu")
b = torch.tensor([3., 5., 7.], device="cpu")
paired = torch.stack((a, b), axis=-1)
assert paired.sync().location() == "cpu" and tuple(paired.shape) == (3, 2)
assert paired.tolist() == [[2., 3.], [4., 5.], [6., 7.]]
assert tuple(torch.stack((a, b)).shape) == (2, 3)
print(paired.tolist())
```

```text
[[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]
```
