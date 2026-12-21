# torch.Tensor.var

`torch.Tensor.var(input, dim=None, unbiased=None, keepdim=False, keepdims=None, correction=None, axis=None, **kwargs)`

<!-- implementation -->

计算全部元素或各个切片的方差。方差衡量每个数值相对组内平均值的平方偏差。`x.var(dim=1)` 与顶层 `torch.var(x, dim=1)` 使用同一实现。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | Tensor | 必填 | 建议使用浮点或复数张量。调用 `x.var()` 时由 `x` 自动传入，写成 `torch.Tensor.var(x)` 时才显式传入。 |
| `dim` | int、整数序列或 None | `None` | 默认使用全部元素。可传负轴号、元组或列表。 |
| `unbiased` | bool 或 None | `None` | 旧式开关。`True` 对应校正量 1，`False` 对应校正量 0。与 `correction` 不能同时指定非 `None` 值。 |
| `keepdim` | bool | `False` | 设为 `True` 时保留被归约的轴，大小为 1。 |
| `keepdims` | bool 或 None | `None` | 兼容拼写。它和 `keepdim` 任一为真就会保留归约轴。 |
| `correction` | int、float 或 None | `None` | 从每组元素数中减去的校正量。未指定它和 `unbiased` 时，实际校正量为 1。 |
| `axis` | int、整数序列或 None | `None` | 非 `None` 时覆盖 `dim`。 |
| `**kwargs` | 额外关键字参数 | 无 | 当前实现忽略额外关键字，包括 `out`、`dtype` 和 `dims`。请用 `dim` 选择多个轴，需要改变精度时先转换输入。 |

## 返回值与校正量

设一组有 N 个元素，组内均值为 m，校正量为 c。方差为 `sum(abs(x - m)**2) / max(0, N - c)`。本方法直接返回方差。若需要与原数据同量纲的结果，请用 [`std`](torch-tensor-std.md)。复数输入使用偏差的模平方，结果为实数张量。

默认全局归约返回标量。对形状 `(N, C, H, W)` 的输入，选择 `dim=(2, 3)` 时每组有 `H * W` 个元素，结果为 `(N, C)`。保留维度时为 `(N, C, 1, 1)`。

- 默认分母为每组元素数减 1。用 `correction=0` 可按整组元素数计算。若组内元素数不大于校正量，分母为零，结果可能为 `NaN` 或无穷大。
- 同时传入 `unbiased` 和 `correction` 两个非空值会引发 `RuntimeError`。第一个位置参数是轴号，建议用 `correction=` 明确指定校正量。

原生 [`jittor.Var.var`](var-var.md) 默认除以 N。要得到相同的结果，请在这里传入 `correction=0`。

## 示例：比较两种分母

每行两个值。第一行均值为 2，平方偏差之和为 2，默认除以 1，取消校正时除以 2。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 3.], [2., 6.]], device="cpu")
sample = x.var(dim=-1)
population = x.var(dim=-1, correction=0)
assert sample.sync().location() == "cpu" and tuple(sample.shape) == (2,)
assert sample.tolist() == [2., 8.]
assert population.tolist() == [1., 4.]
print(sample.tolist(), population.tolist())
```

```text
[2.0, 8.0] [1.0, 4.0]
```
