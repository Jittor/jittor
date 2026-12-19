# jittor.no_grad

`class jittor.no_grad(**jt_flags)`

<!-- implementation -->

在作用域内构造计算时暂时停止记录反向传播所需的信息。适合验证模型、生成预测或计算只用于显示的指标。离开作用域时恢复之前的设置。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `**jt_flags` | 运行时关键字参数 | 无额外选项 | 可同时传入其他支持作用域的运行时设置。通常无需传入参数。该上下文始终将 `no_grad` 置为 1。 |

## 返回值和影响范围

返回一个上下文管理器。进入时不会更改现有张量的求导属性。退出后，作用域内新计算的结果也不会自动恢复到之前的计算图。要让一个预测参与训练损失，需要在开启求导时重新计算。

`model.eval()` 改变 Dropout 和 BatchNorm 等模块的运行方式，`no_grad()` 控制是否为新计算记录梯度。验证时通常同时使用，训练前再调用 `model.train()`。要冻结一个参数并在其他位置继续求导，请参阅 [stop_grad](var-stop-grad.md)。

## 示例：将指标与损失分开

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([1., 2., 3.])
with jt.no_grad():
    metric = (x ** 2).mean()
    assert metric.is_stop_grad()
assert not x.is_stop_grad()

loss = (x ** 2).sum()
dx = jt.grad(loss, x)
assert dx.tolist() == [2., 4., 6.]
print(round(metric.item(), 4), dx.tolist())
```

指标约为 4.6667。尽管在作用域内使用过同一个输入，作用域外的平方和仍能对它求导。若只想在推理过程中给某一段计算重新开启求导，见 [enable_grad](enable-grad.md)。
