# jittor.min

`jittor.min(x: Var, dim: int, keepdims: bool=False)`

<!-- implementation -->

沿指定轴找出每组中的最小值。例如距离矩阵的每一行对应一次查询，沿列轴取最小值即可得到各次查询的最近距离。还要候选项编号时可用 [argmin](argmin.md)。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 参与比较的实数张量。所选轴不能为空。 |
| `dim` | int | 单轴重载必填 | 选择比较轴。`-1` 表示最后一轴。省略轴时使用全局重载。 |
| `keepdims` | bool | `False` | 默认删除归约轴。设为 `True` 时保留该轴，长度为 1。也可拼作 `keepdim`。 |

## 返回值和重载

结果为只含最小值的 `jt.Var`。`jt.min(x)` 取全局最小值，返回标量。多轴形式使用 `dims`，例如 `jt.min(x, dims=(1, 2))` 把 `(B, H, W)` 归约成 `(B,)`。`dims=()` 表示归约全部轴。底层还可用 `dims_mask` 和 `keepdims_mask` 指定轴的位掩码。

空轴的位置会影响运算是否有效。例如输入为 `(0, 3)` 时，沿轴 1 归约得到长度为 0 的结果。沿轴 0 归约则要从空组中选最小值，会报错。

## 梯度和迁移提示

同组中并列的最小值平分该组梯度。要逐元素比较两个张量，请用 `jt.minimum(x, y)`。从 [torch.min](torch-min.md) 迁移时注意，兼容接口沿轴归约返回 `(values, indices)`，原生 `jt.min` 只返回数值。

## 示例

每列是一种商品，每行是一家商店。沿第 0 轴得到每件商品的最低价。最后一件商品在两家商店同价，梯度平均分配。

```python
import jittor as jt

jt.flags.use_cuda = 0
prices = jt.array([[4., 9., 3.], [6., 5., 3.]])
best = jt.min(prices, 0)
dx = jt.grad(best.sum(), prices)
assert best.sync().location() == "cpu" and list(best.shape) == [3]
assert best.tolist() == [4., 5., 3.]
assert jt.min(prices).item() == 3.
assert dx.tolist() == [[1., 0., 0.5], [0., 1., 0.5]]
```
