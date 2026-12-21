# torch.var_mean

`torch.var_mean(input, dim=None, unbiased=None, keepdim=False, correction=None, out=None, **kwargs)`

<!-- implementation -->

对同一组观测值计算[方差](torch-var.md)和[均值](torch-mean.md)。结果按 `(方差, 均值)` 的顺序返回。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 浮点或复数张量。整数观测值请先转为浮点数。 |
| `dim` | int、整数序列、bool 或 None | `None` | 默认归约所有元素。支持负轴号和多个轴。若传入布尔值，按旧式全局归约的 `unbiased` 处理，此时不能再指定 `unbiased`。 |
| `unbiased` | bool 或 None | `None` | 旧式修正开关。`True` 对应 `correction=1`，`False` 对应 `correction=0`。 |
| `keepdim` | bool | `False` | 设为 `True` 时，两个结果都保留长度为 1 的归约轴。 |
| `correction` | 数值或 None | `None` | 从每组元素数中减去的值。两种修正参数均省略时取 1。与 `unbiased` 同时传入非空值会引发 `RuntimeError`。 |
| `out` | 两个 Tensor 组成的元组或 None | `None` | 按 `(方差, 均值)` 的顺序写入并返回给定张量。写入时会转换到各自的目标类型。 |
| `**kwargs` | 关键字参数 | 无 | 支持 `keepdims` 别名。提供非空值时覆盖 `keepdim`。其他额外关键字（包括 `axis` 和 `dtype`）不生效。 |

## 返回值与形状

返回 `(variance, mean)`。默认得到两个零维张量。形状为 `(B, C, H, W)` 的输入按 `dim=(2, 3)` 归约后，两项形状都是 `(B, C)`，保留维度时都是 `(B, C, 1, 1)`。复数输入的方差是实数，均值可为复数。

每组的方差是离均差模平方和除以 `max(0, N - correction)`，其中 `N` 是组内元素数。均值始终按 `N` 个元素计算。只有一个有限值时，默认方差为 `NaN`，使用 `correction=0` 则为 0。

## 示例

将两行的样本方差和均值分别写入两个缓冲区。离均差平方和分别为 8 和 2，默认分母都是 2。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[2., 4., 6.], [5., 6., 7.]], device="cpu")
v_out = torch.empty(2, device="cpu")
m_out = torch.empty(2, device="cpu")
v, avg = torch.var_mean(x, dim=1, out=(v_out, m_out))
assert v is v_out and avg is m_out
assert v.sync().location() == avg.sync().location() == "cpu"
assert tuple(v.shape) == tuple(avg.shape) == (2,)
assert v.tolist() == [4.0, 1.0] and avg.tolist() == [4.0, 6.0]
print(v.tolist(), avg.tolist())
```

```text
[4.0, 1.0] [4.0, 6.0]
```
