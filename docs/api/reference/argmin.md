# jittor.argmin

`jittor.argmin(x, dim: int, keepdims: bool=False, keepdim=None)`

<!-- implementation -->

找出每组最小元素的下标和对应数值。输入为每个样本到各个中心的距离时，可一次得到最近中心的编号以及最短距离。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量。每个待比较的切片至少需要一个元素。 |
| `dim` | int | 必填 | 选择沿哪个轴比较。负轴号从末尾计数。要求全局下标时先展平，再传入轴 0。 |
| `keepdims` | bool | `False` | 是否将被归约的轴保留为长度 1。 |
| `keepdim` | bool 或 None | `None` | 非 `None` 时覆盖 `keepdims`。建议只用其中一个。 |

## 返回值和下标

返回 `(indices, values)`，下标在前。原生 CPU 实现使用从 0 开始的 `int32` 下标，数值沿用输入类型。两项形状相同。对 `(B, C)` 的输入，`dim=1` 返回两个 `(B,)` 张量，`keepdims=True` 时为 `(B, 1)`。`dim=0` 则为每列返回最小值所在的行号及最小值。

- 轴越界或所选轴长度为零时会引发 `IndexError`。当前原生 `argmin` 要求传入整数轴。全局查询请写 `jt.argmin(x.flatten(), 0)`，下标是展平后的位置。
- [torch.argmin](torch-argmin.md) 只返回下标。原生接口只需要最小值时可直接用 [min](min.md)。
- 数值分支把梯度传给实际选中的元素，整数下标不参与求导。CPU 实现对并列的有限最小值选取第一个。`jt.min` 则会让并列的最小值平分梯度。

## 示例

保留列轴，使索引可以直接用于 [gather](gather.md)。再比较每行最近中心编号和全局最短距离对应的展平下标。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[8., 2., 5.], [1., 7., 4.]])
ids, distances = jt.argmin(x, -1, keepdims=True)
dx = jt.grad(distances.sum(), x)
assert distances.sync().location() == "cpu" and str(ids.dtype) == "int32"
assert list(ids.shape) == list(distances.shape) == [2, 1]
assert ids.tolist() == [[1], [0]] and distances.tolist() == [[2.], [1.]]
assert jt.gather(x, 1, ids).tolist() == distances.tolist()
assert dx.tolist() == [[0., 1., 0.], [1., 0., 0.]]
pos, nearest = jt.argmin(x.flatten(), 0)
assert pos.item() == 3 and nearest.item() == 1.
```
