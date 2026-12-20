# jittor.Var.max

`jittor.Var.max(dim: int, keepdims: bool=False)`

<!-- implementation -->

找出每组最大的数值。分类器给出形状为 `(B, C)` 的分数时，`x.max(dim=1)` 返回每个样本的最高分。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dim` | int | 单轴重载必填 | 沿该轴寻找最大值。负数从末轴向前计数。 |
| `keepdims` | bool | `False` | 保留归约轴，将其长度设为 1。 |

上方签名显示单轴重载。还可调用 `x.max()` 比较所有元素，或用 `x.max(dims=(1, 2))` 同时归约多个轴。输入张量由方法调用自动提供。

## 返回值与梯度

返回一个只包含最大值的 `jt.Var`。若还需要位置，使用 [argmax](var-argmax.md) 并按下标、值的顺序解包。默认移除归约轴，全部归约得到形状为 `()` 的标量。被归约的轴长度为 0 时没有最大值，调用会报错。

对于浮点输入，同一组中多个元素并列最大时，反向传播将该组的上游梯度平均分给这些位置。

## 示例

第一行有两个并列最大值，第二行只有一个。对各行最大值的和求导，第一行的两个位置各得到 0.5。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 4., 4.], [3., 2., 1.]])
best = x.max(dim=1, keepdims=True)
assert best.sync().location() == "cpu"
assert tuple(best.shape) == (2, 1) and best.tolist() == [[4.], [3.]]
dx = jt.grad(best.sum(), x)
assert dx.tolist() == [[0., 0.5, 0.5], [1., 0., 0.]]
print(best.tolist(), dx.tolist())
```
