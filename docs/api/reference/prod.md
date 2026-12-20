# jittor.prod

`jittor.prod(x: Var, dim: int, keepdims: bool=False)`

<!-- implementation -->

将指定轴上的元素相乘，每组得到一个乘积。例如把多个阶段的缩放倍数合成为总倍率。若需要保留每一步的累计乘积，可用 `jt.cumprod(x, dim)`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 参与连乘的输入张量。较长的连乘可能溢出或下溢。 |
| `dim` | int | 单轴重载必填 | 要相乘的轴。负轴号从末尾计数。省略轴时使用全局重载。 |
| `keepdims` | bool | `False` | 默认移除归约轴，`True` 时保留为长度 1。也接受 `keepdim`。 |

## 返回值和重载

返回 `jt.Var`。`jt.prod(x)` 计算全部元素的乘积，得到标量。多轴重载 `jt.prod(x, dims=(1, 2))` 将 `(B, M, N)` 归约为 `(B,)`，保留维度时为 `(B, 1, 1)`。默认 `dims=()` 代表所有轴。另有 `dims_mask` 和 `keepdims_mask` 位掩码重载。

空组的乘积为 1。若所有因子都是正数且只需对数结果，可改为 `jt.sum(x.log(), dim)`，避免先连乘再取对数时丢失极小值。此变换要求严格正的输入。

## 梯度与零元素

对实数输入，每项对乘积的导数是同组其余各项的乘积。只有一个零时，该零位置仍可得到非零梯度。有两个或更多零时，组内所有一阶导数均为零。直接用总乘积除以各元素无法正确处理含零的情况。

## 示例

三行分别含零个、一个和两个零。检查各行乘积以及这些乘积之和对输入的梯度。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[2., 3., 4.], [2., 0., 4.], [0., 0., 4.]])
products = jt.prod(x, dim=1, keepdims=True)
dx = jt.grad(products.sum(), x)
assert products.sync().location() == "cpu" and list(products.shape) == [3, 1]
assert products.tolist() == [[24.], [0.], [0.]]
assert dx.tolist() == [[12., 8., 6.], [0., 8., 0.], [0., 0., 0.]]
```
