# jittor.grad

`jittor.grad(loss, targets, retain_graph=True)`

<!-- implementation -->

计算一个量对输入、模型参数或中间张量的导数。用 `jt.grad(loss, x)` 查看一个输入的梯度，用 `dx, dw = jt.grad(loss, [x, w])` 在一次反向传播中取得多个梯度。函数返回梯度张量，参数值保持不变。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `loss` | jt.Var | 必填 | 浮点张量，表示被求导的量。可以是标量，也可以包含多个元素，此时每个元素在求导时的初始权重都为 1。 |
| `targets` | jt.Var、list 或 tuple | 必填 | 对哪些张量求导。每项应为浮点或复数 `jt.Var`。传入构造 `loss` 时所用的对象，重新创建一个值相同的张量无法恢复原有依赖。 |
| `retain_graph` | bool | `True` | 保留计算图以便再次求导。确定这是本次前向计算的最后一次反向传播时，可设为 `False`，允许释放不再需要的中间节点。 |

## 返回值与形状

| 调用 | 返回值 | 形状 |
|---|---|---|
| `jt.grad(loss, x)` | 一个 `jt.Var` | 与 `x` 相同 |
| `jt.grad(loss, [x])` | 长度为 1 的列表 | 第一个元素与 `x` 形状相同 |
| `jt.grad(loss, (x, w))` | 按输入顺序排列的列表 `[dx, dw]` | 分别与 `x` 和 `w` 相同 |

反向传播沿前向计算的依赖关系应用链式法则。同一张量在多处参与运算时，来自不同路径的贡献要相加。例如形状 `(1,)` 的权重广播给一批样本后，所有样本对它的贡献会加回这个位置。要训练参数，可以把损失直接交给[优化器](../optim.md)的 `step(loss)`。

## 多元素输出如何求导

假设 `scores` 里每个样本有一个分数，共 `N` 个样本。

- `jt.grad(scores, w)` 等价于对 `scores.sum()` 求导，得到全部分数之和对 `w` 的梯度。
- `jt.grad(scores.mean(), w)` 将每个分数的贡献缩放到 `1 / N`。当最后一批更小时，求平均能避免梯度单纯随批量大小等比例变化。
- `jt.grad((scores * v).sum(), w)` 按给定的 `v` 加权。若 `v` 形状与 `scores` 相同且不依赖 `w`，这就计算了向量与雅可比矩阵的乘积。令 `v` 只有一个位置为 1、其余为 0，可以取出该位置的导数。

要得到每个输出对每个输入的偏导数，参阅[自动微分](../autograd.md)中的 `jittor.autograd.functional.jacobian`。直接传入多元素输出时，输出维度上的贡献已相加。

## 示例

同一个权重 `w = [2]` 分别乘以 `1` 和 `3`，得到两个分数。对权重求导时，两个分数各贡献 `1` 和 `3`。求和得到 `4`，平均得到 `2`，给第二项一半权重得到 `1 + 0.5 × 3 = 2.5`。前两次调用保留图，最后一次允许释放。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([1.0, 3.0])
w = jt.array([2.0])
scores = x * w
dx, dw = jt.grad(scores, [x, w])
dw_mean = jt.grad(scores.mean(), w)
weights = jt.array([1.0, 0.5])
dw_weighted = jt.grad((scores * weights).sum(), w, retain_graph=False)

assert dx.sync().location() == "cpu"
assert dx.tolist() == [2.0, 2.0]
assert list(dw.shape) == [1]
assert dw.item() == 4.0
assert dw_mean.item() == 2.0
assert dw_weighted.item() == 2.5
print(dx.tolist(), dw.item(), dw_mean.item(), dw_weighted.item())
```

程序会打印输入梯度和三种权重梯度。

```text
[2.0, 2.0] 4.0 2.0 2.5
```

## 常见问题

**梯度为零，怎样判断原因？** `x - x` 的导数确实为零。若目标与损失之间缺少可微路径，默认行为是发出警告并返回零张量。调试时可在 `with jt.runtime.scope(missing_grad_error=1):` 中调用 `jt.grad`，让缺失梯度直接报错。检查是否在前向中使用了 `detach()`、`stop_grad()`、`jt.no_grad()`，或把中间值转成 NumPy 后又用 [jt.array](array.md) 重新构造。

**第二次求导提示图已释放，怎么办？** 从第一次求导起保留图，或重新执行前向计算。若只需要多个参数的一阶导数，直接把它们放进同一个列表。

**怎样求二阶导数？** 对可重复求导的运算，先算 `g = jt.grad(loss, x)` 再算 `jt.grad(g.sum(), x)`。若 `x` 是向量，结果汇总了各梯度分量的导数。保留图无法为仅支持一阶导数的运算补充高阶求导规则。
