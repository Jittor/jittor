# jittor.max

`jittor.max(x: Var, dim: int, keepdims: bool=False)`

<!-- implementation -->

取全部元素或指定轴上的最大值。对形状 `(B, C)` 的分数表调用 `jt.max(scores, dim=1)`，每个样本得到一个最高分。需要类别编号时用 [argmax](argmax.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 待比较的实数张量。参与比较的轴长度须大于零。 |
| `dim` | int | 单轴重载必填 | 沿此轴寻找最大值。支持负轴号。省略轴时使用下方的全局重载。 |
| `keepdims` | bool | `False` | 默认移除所选轴。设为 `True` 后将这些轴保留为长度 1。也接受 `keepdim`。 |

## 重载和返回值

返回只含最大值的 `jt.Var`。上方签名展示单轴重载。其他常用形式如下。

| 调用 | 输入 `(N, C, H, W)` 的结果 |
|---|---|
| `jt.max(x)` | 标量，全局最大值 |
| `jt.max(x, dims=(2, 3))` | `(N, C)`，每个通道的空间最大值 |
| `jt.max(x, dim=1, keepdims=True)` | `(N, 1, H, W)`，每个空间位置的通道最大值 |

多轴重载的 `dims` 默认是 `()`，表示全部轴。另有按位选择归约轴的 `dims_mask` 和 `keepdims_mask` 重载。空组没有最大值，沿长度为 0 的轴取最大值会报错。

## 梯度与相邻接口

并列最大值平分上游梯度。只保留唯一获胜位置的索引时，可用 `indices, values = jt.argmax(x, dim)`。[torch.max](torch-max.md) 的指定轴形式返回 `(values, indices)`。原生逐元素比较两个张量时请用 `jt.maximum(x, y)`。

## 示例

沿每行取最大值并保留列轴，便于把每行最高分平移到零。第一行有两个最高分，各分得一半梯度。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[2., 5., 5.], [7., 4., 1.]])
peaks = jt.max(x, dim=1, keepdims=True)
dx = jt.grad(peaks.sum(), x)
assert peaks.sync().location() == "cpu" and list(peaks.shape) == [2, 1]
assert peaks.tolist() == [[5.], [7.]] and jt.max(x).item() == 7.
assert (x - peaks).tolist() == [[-3., 0., 0.], [0., -3., -6.]]
assert dx.tolist() == [[0., 0.5, 0.5], [1., 0., 0.]]
```
