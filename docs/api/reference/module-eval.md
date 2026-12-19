# jittor.Module.eval

`jittor.Module.eval()`

<!-- implementation -->

将当前模块及其已登记的后代切换到评估模式。常用于验证、预测，或在关闭随机丢弃后计算模型对输入和权重的梯度。

## 参数

无需参数。

## 返回值与模式

返回模块自身，并把 `training` 设为 `False`。此设置会持续到下一次切换。对某个子模块调用 `eval()` 只影响该子树。恢复整个模型的训练模式可用 [train](module-train.md)。

评估时 `Dropout` 直接返回输入。配置了运行统计量的 BatchNorm 层使用已保存的统计量。自定义层若要区分两种行为，请在 `execute` 中检查 `self.training`。

## 评估时如何处理梯度

| 目标 | 用法 |
|---|---|
| 关闭训练时的随机丢弃，仍要对损失求导 | 调用 `model.eval()` 后按常规计算。此方法不会给参数调用 `stop_grad()`。 |
| 只做预测，不记录本次前向的梯度 | 调用 `model.eval()` 后，在 [jt.no_grad()](no-grad.md) 上下文中运行前向。 |
| 冻结模型参数，仍需对输入求导 | 调用 `model.requires_grad_(False)`，让可微输入继续参与求导。 |

退出 `jt.no_grad()` 后模型仍处于此前设置的模式。反过来，`model.eval()` 也不会重新开启原先已关闭的梯度。

## 示例

评估时关闭 Dropout，计算加权和对权重的梯度。随后对同样的输入执行一次无需梯度的预测。

```python
import jittor as jt

jt.flags.use_cuda = 0

class Scale(jt.Module):
    def __init__(self):
        super().__init__()
        self.weight = jt.array([2., 3.])
        self.drop = jt.nn.Dropout(p=0.5, is_train=True)

    def execute(self, x):
        return self.drop(x) * self.weight

model = Scale()
assert model.eval() is model
assert not model.training and not model.drop.training
assert not model.weight.is_stop_grad()
x = jt.array([4., 5.])
out = model(x)
dw = jt.grad(out.sum(), model.weight).sync()
assert dw.location() == "cpu" and dw.tolist() == [4., 5.]
with jt.no_grad():
    assert model(x).tolist() == [8., 15.]
assert not model.training
```
