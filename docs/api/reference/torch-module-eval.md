# torch.nn.Module.eval

`torch.nn.Module.eval()`

<!-- implementation -->

将模块及其子模块切换到评估模式。通常在验证、推理或比较模型输出前调用。依赖训练模式的层会调整行为，例如 [`Dropout`](torch-dropout.md) 会直接传递输入。

## 参数

无参数。要用一个布尔开关控制模式，可调用 [`train(mode)`](torch-module-train.md)。

## 返回值与梯度

返回模块自身。兼容层使用与 `train(False)` 相同的模式切换逻辑，将 `training` 设为 `False`，并把该状态传播给子模块。此设置会持续到下一次模式切换。退出某段代码时不会自动恢复。

评估模式保留参数的 `requires_grad` 状态，也允许对输入求导。若只需预测，可以同时使用 [`torch.no_grad()`](torch-no-grad.md) 避免记录求导过程。准备继续训练时调用 `model.train()`。

## 示例：在评估模式下对输入求导

关闭 Dropout 后输入数值保持不变。对输出求和再反向传播，每个输入元素得到梯度 1。

```python
from jittor.compat.shim import activate
activate()
import torch

drop = torch.nn.Dropout(p=0.5)
assert drop.eval() is drop and not drop.training
x = torch.tensor([2., -1., 4.], device="cpu", requires_grad=True)
y = drop(x)
assert y.sync().location() == "cpu"
assert y.detach().tolist() == [2., -1., 4.]
y.sum().backward()
assert x.grad.tolist() == [1., 1., 1.]
print(drop.training, x.grad.tolist())
```

```text
False [1.0, 1.0, 1.0]
```
