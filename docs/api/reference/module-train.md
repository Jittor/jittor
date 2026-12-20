# jittor.Module.train

`jittor.Module.train()`

<!-- implementation -->

把当前模块和已登记的后代模块切换到训练模式。通常在训练开始或验证结束后调用一次 `model.train()`，使 Dropout 和 BatchNorm 等层按训练规则处理后续输入。

## 参数

无需参数。

## 返回值与作用范围

原地修改模式并返回 `self`。可通过 `model.training` 或 `model.is_training()` 查看模式。原生接口不接收布尔参数，切换到评估模式使用 [eval](module-eval.md)。

- 父模块调用 `train()` 会覆盖子模块先前的评估设置。若某个子模块需要保持评估模式，可先调用 `model.train()`，再调用 `model.encoder.eval()`。
- 基类默认处于训练模式，但子类构造函数可以另设初始模式。例如原生 [Dropout](dropout.md) 默认 `is_train=False`，建议在训练前显式切换整个模型。
- 训练模式控制前向行为。已经冻结的参数保持冻结，`train()` 也不会退出 [no_grad](no-grad.md) 上下文或执行优化器更新。若要重新启用参数梯度，可调用 `model.requires_grad_(True)`。

## 示例

使用丢弃概率为 1 的子层，让两种模式产生确定的结果。检查切换到训练模式后，先前冻结的权重仍保持冻结。

```python
import jittor as jt

jt.flags.use_cuda = 0

class Block(jt.Module):
    def __init__(self):
        super().__init__()
        self.weight = jt.array([2.])
        self.drop = jt.nn.Dropout(p=1.)

    def execute(self, x):
        return self.drop(x * self.weight)

model = Block().requires_grad_(False)
x = jt.array([1., 3.])
model.eval()
assert model(x).tolist() == [2., 6.]
assert model.train() is model
assert model.training and model.drop.training
assert not model.weight.requires_grad
out = model(x).sync()
assert out.location() == "cpu" and out.tolist() == [0., 0.]
```
