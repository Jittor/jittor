# torch.mean

`torch.mean(input, *a, **k)`

<!-- implementation -->

沿一个或多个轴计算算术平均值。每组先求和，再除以这一组的元素数。若只需要总量，可用 [`sum`](torch-sum.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 建议使用浮点或复数张量。处理整数观测时可显式指定浮点 `dtype`。 |
| `*a` | 位置参数 | 无 | 常用写法为 `torch.mean(x, dim, keepdim)`，轴可以是单个整数或整数序列。 |
| `**k` | 关键字参数 | 无 | 使用下表中的轴、类型和输出选项。 |

## 支持的选项

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dim` | int、整数元组或 None | `None` | 默认对所有元素取平均。可传负轴号、元组或列表。兼容层也接受 `axis` 和 `dims`，重复指定时优先级为 `dims`、`dim`、`axis`。 |
| `keepdim` | bool | `False` | 保留归约轴并将长度设为 1。兼容别名为 `keepdims`，两者同时出现时以 `keepdim` 为准。 |
| `dtype` | torch.dtype 或 None | `None` | 归约前先转换输入类型。指定整数类型会引发 `RuntimeError`。 |
| `out` | Tensor 或 None | `None` | 写入并返回该张量，未指定 `dtype` 时使用 `out.dtype`。显式指定的类型必须与 `out.dtype` 相同。 |

## 返回值与形状

返回平均值张量。形状为 `(N, C, H, W)` 的输入沿 `dim=(2, 3)` 求平均时，分母为 `H * W`，结果形状为 `(N, C)`。设置 `keepdim=True` 时形状为 `(N, C, 1, 1)`，可直接与输入相减。默认全局平均得到标量。标量输入可选轴 0 或 -1，形状保持不变。

每个元素都计入分母，补零会改变均值。变长序列应先计算有效项之和，再除以有效项数，并单独处理计数为零的情况。

## 示例：按行减去平均值

将整数输入转成浮点数后取平均，保留每行均值的小数部分。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1, 2], [5, 8]], dtype=torch.int32, device="cpu")
avg = torch.mean(x, dim=1, keepdim=True, dtype=torch.float32)
assert avg.sync().location() == "cpu" and tuple(avg.shape) == (2, 1)
assert avg.tolist() == [[1.5], [6.5]]
centered = x.float() - avg
assert centered.tolist() == [[-0.5, 0.5], [-1.5, 1.5]]
print(avg.tolist(), centered.tolist())
```

```text
[[1.5], [6.5]] [[-0.5, 0.5], [-1.5, 1.5]]
```
