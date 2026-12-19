# torch.nn.Module.train

`torch.nn.Module.train(mode=True)`

<!-- implementation -->

设置当前模块和子模块的训练模式。常在验证结束、准备恢复训练时调用 `model.train()`。依赖模式的层会在随后的前向计算中使用训练行为。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `mode` | bool | `True` | 设为 `True` 进入训练模式，`False` 进入评估模式。兼容层先调用 `bool(mode)`，请直接传布尔值，非空字符串 `"False"` 会被解释为真。 |

## 返回值与状态传播

返回模块自身，可用 `model.training` 读取当前模式。兼容层会将模式传给直接子模块的 `train(mode)`，再由子模块继续递归。自定义层重写 `train` 时，通常应调用 `super().train(mode)` 以更新自身和后代的状态。

切换模式不会重新启用冻结参数的梯度，也不会清除已累积的梯度。若只想临时切换到评估模式，可用 [`eval`](torch-module-eval.md)。若需要在评估后恢复部分层的特殊模式，请在整体切换后再单独设置这些层。

## 示例：恢复训练并保持权重冻结

让父模块和两个子模块都进入评估模式，然后恢复训练。被冻结的权重仍然不需要梯度。

```python
from jittor.compat.shim import activate
activate()
import torch

model = torch.nn.Module()
model.head = torch.nn.Linear(2, 1, device="cpu")
model.drop = torch.nn.Dropout(p=0.5)
model.head.weight.requires_grad_(False)
assert model.train(False) is model
assert not any(m.training for m in model.modules())
assert model.train() is model
assert all(m.training for m in model.modules())
assert not model.head.weight.requires_grad
print(model.training, model.drop.training, model.head.weight.requires_grad)
```

```text
True True False
```
