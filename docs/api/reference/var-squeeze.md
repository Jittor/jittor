# jittor.Var.squeeze

`jittor.Var.squeeze(x, dim=None)`

<!-- implementation -->

移除长度为 1 的轴。若分类器输出 `(N, 1)`，可用 `x.squeeze(-1)` 提取形状为 `(N,)` 的分数，批量只有 1 时也能保留批次轴。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `x` | jt.Var | 必填 | 输入张量。调用 `x.squeeze(...)` 时自动传入。 |
| `dim` | int、tuple、list 或 None | `None` | 默认检查所有轴，也可指定一个或多个原始轴。负数从末尾计数。 |

## 返回值与边界

返回 `jt.Var`。只有选中且长度为 1 的轴会消失，长度为 0 的轴和大于 1 的轴保持不变。若显式指定的轴均不满足条件，当前实现直接返回输入。移除所有轴会得到标量 `()`，有一个元素。

指定多个轴时，轴号按移除前的形状解释。例如对 `(1, 3, 1)` 调用 `x.squeeze((0, 2))` 得到 `(3,)`。重复指定同一轴会引发 `RuntimeError`，即使一个轴号为负数，例如三维输入的 `(2, -1)`。轴越界引发 `IndexError`。要恢复某个长度为 1 的轴，使用 [unsqueeze](var-unsqueeze.md)。

## 示例

同一批只有一条预测时，对比仅移除末轴与移除全部单例轴。再检查空批次仍保留长度为 0 的轴。

```python
import jittor as jt

jt.flags.use_cuda = 0
scores = jt.array([[0.75]])
batch = scores.squeeze(-1).sync()
assert batch.location() == "cpu"
assert batch.tolist() == [0.75]
scalar = scores.squeeze()
assert list(scalar.shape) == [] and scalar.item() == 0.75
features = jt.array([[[1], [2], [3]]])
assert features.squeeze((0, 2)).tolist() == [1, 2, 3]
assert list(jt.zeros(0, 1).squeeze().shape) == [0]
```
