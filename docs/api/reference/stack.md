# jittor.stack

`jittor.stack(x, dim=0)`

<!-- implementation -->

将一组形状相同的张量沿一条**新轴**堆起来。例如将多张形状为 `(C, H, W)` 的图片组成第一维为样本编号的批次。若已有批次维，只是想把两个批次接起来，请用 [concat](concat.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | list, tuple | 必填 | 非空张量序列，所有输入的形状必须相同。各项的先后顺序决定它们在新轴上的位置。 |
| `dim` | int | `0` | 新轴在输出中的位置。`0` 放在最前面，`-1` 放在最后。对 n 维输入，非负位置从 0 到 n。 |

## 返回值

返回一个 `jt.Var`。若输入为 K 个形状为 `(A, B)` 的矩阵，`dim=0` 产生 `(K, A, B)`，`dim=1` 产生 `(A, K, B)`。即使只传一个矩阵也会增加一维。

## 示例：合并坐标

有三个点，横纵坐标分别保存在两个向量里。把新轴放在最后，每个输出行就包含一个点的两个坐标。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([1., 2., 3.])
y = jt.array([4., 5., 6.])
points = jt.stack([x, y], dim=-1)
assert points.tolist() == [[1., 4.], [2., 5.], [3., 6.]]
dx, dy = jt.grad((points ** 2).sum(), [x, y])
assert dx.tolist() == [2., 4., 6.]
assert dy.tolist() == [8., 10., 12.]
print(points.tolist())
```

反向传播时，每个输入收到新轴上对应切片的梯度。若序列长度不等，先补齐并保存真实长度，或使用 [concat](concat.md) 保存拼接后的值与分段位置；`stack` 不会自动填充。
