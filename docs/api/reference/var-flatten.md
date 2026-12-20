# jittor.Var.flatten

`jittor.Var.flatten(input, start_dim=0, end_dim=-1)`

<!-- implementation -->

把一段相邻的轴合并为一个轴。`x.flatten()` 将全部元素排成一维向量，`x.flatten(1)` 则保留第 0 轴，常用于将卷积层的每个样本转换为一个特征向量。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `input` | jt.Var | 必填 | 输入张量。调用 `x.flatten(...)` 时，`x` 自动传给 `input`。 |
| `start_dim` | int | `0` | 要合并的第一个轴。负数从最后一轴开始计数。 |
| `end_dim` | int | `-1` | 要合并的最后一个轴，包含该轴。默认一直合并到末尾。 |

## 返回值与范围

返回 `jt.Var`，合并轴长度为区间内各轴长度之积，区间外的轴保持原顺序。对于形状 `(N, C, H, W)`，`x.flatten(2)` 返回 `(N, C, H * W)`，`x.flatten(1, 2)` 返回 `(N, C * H, W)`。

按原张量维数解释负轴后，起始轴应小于或等于结束轴，反向区间会引发 `ValueError`。标量默认展平成长度为 1 的向量。实现通过 [reshape](var-reshape.md) 调整形状，非连续输入可能需要复制。要合并不相邻的轴，请先用 [permute](var-permute.md) 调整轴顺序。

## 示例

把两张特征图各自展平，保留批次和通道。再对比从通道轴起展平的结果。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]])
maps = x.flatten(start_dim=2, end_dim=-1).sync()
assert maps.location() == "cpu"
assert list(maps.shape) == [1, 2, 4]
assert maps.tolist() == [[[1, 2, 3, 4], [5, 6, 7, 8]]]
assert x.flatten(1).tolist() == [[1, 2, 3, 4, 5, 6, 7, 8]]
assert x.flatten().tolist() == list(range(1, 9))
```
