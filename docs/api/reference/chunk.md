# jittor.chunk

`jittor.chunk(x, chunks, dim=0)`

<!-- implementation -->

沿指定轴把张量顺序分成若干块。适合把一个批次拆开处理，或将最后一轴中等宽的几组特征分开。`chunks` 表示期望的块数，实际数量可能更少。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量，至少有一个轴。 |
| `chunks` | int | 必填 | 期望的块数，传正整数。 |
| `dim` | int | `0` | 拆分轴。允许负轴号，越界会引发 `IndexError`。 |

## 返回值和实际块数

原生 CPU 路径返回按输入顺序排列的张量列表。各块保留拆分轴，其他轴的长度不变。轴长度 `L > 0` 时，先将 `L / chunks` 向上取整作为块长，再按这个长度连续切片，末块可以更短。

| `L` | `chunks` | 各块长度 |
|---|---|---|
| 8 | 3 | `3, 3, 2` |
| 5 | 4 | `2, 2, 1` |
| 2 | 4 | `1, 1` |
| 0 | 4 | `0, 0, 0, 0` |

拆空轴会保留指定数量的空块。对非空轴直接解包前，请确认实际块数。若必须得到固定数量和长度的结果，用 [split](split.md) 传入明确的长度列表。不同片段可能共享输入存储。

## 梯度与示例

每块梯度按切片位置回传。把五个样本请求分成四块，实际只得到三块。给各块依次乘以 1、2、3 后求和，梯度可用于核对边界。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([1., 2., 3., 4., 5.])
parts = jt.chunk(x, 4)
assert len(parts) == 3
loss = parts[0].sum() + 2 * parts[1].sum() + 3 * parts[2].sum()
dx = jt.grad(loss, x)
assert loss.sync().location() == "cpu" and loss.item() == 32.
assert [part.tolist() for part in parts] == [[1., 2.], [3., 4.], [5.]]
assert dx.tolist() == [1., 1., 2., 2., 3.]
```
