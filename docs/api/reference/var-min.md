# jittor.Var.min

`jittor.Var.min(dim: int, keepdims: bool=False)`

<!-- implementation -->

找出每组最小的数值。例如每行代表一个候选方案、每列代表一个任务时，`cost.min(0)` 会给出每项任务的最低成本。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `dim` | int | 单轴重载必填 | 沿该轴寻找最小值。负数从末轴向前计数。 |
| `keepdims` | bool | `False` | 保留归约轴，将其长度设为 1。 |

上方签名显示单轴重载。还可调用 `x.min()` 比较所有元素，或用 `x.min(dims=(1, 2))` 同时归约多个轴。输入张量由方法调用自动提供。

## 返回值与梯度

返回一个只包含最小值的 `jt.Var`。若还需要位置，使用 [argmin](var-argmin.md) 并按下标、值的顺序解包。默认移除归约轴，全部归约得到形状为 `()` 的标量。被归约的轴长度为 0 时没有最小值，调用会报错。

对于浮点输入，同一组中多个元素并列最小时，反向传播将该组的上游梯度平均分给这些位置。

## 示例

先逐列求最低成本，再计算各方案比该列最优值多出的成本。保留第 0 轴，便于直接与原矩阵相减。

```python
import jittor as jt

jt.flags.use_cuda = 0
cost = jt.array([[4., 2., 9.], [1., 5., 7.]])
lowest = cost.min(0, keepdims=True)
assert lowest.sync().location() == "cpu"
assert tuple(lowest.shape) == (1, 3)
assert lowest.tolist() == [[1., 2., 7.]]
assert (cost - lowest).tolist() == [[3., 0., 2.], [0., 3., 0.]]
assert tuple(cost.min().shape) == () and cost.min().item() == 1.
print(lowest.tolist())
```
