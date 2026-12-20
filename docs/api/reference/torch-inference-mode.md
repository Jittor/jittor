# torch.inference_mode

`torch.inference_mode(mode=True)`

<!-- implementation -->

在当前线程切换推理模式，并同时设置梯度记录状态。适合只需前向结果的预测过程。若模型包含 Dropout 或 BatchNorm 等依赖训练状态的层，请另行调用 `model.eval()`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `mode` | bool 或可调用对象 | `True` | `True` 开启推理模式并关闭梯度记录。切换为 `False` 会暂时退出推理模式并开启梯度记录。直接写 `@torch.inference_mode` 时，被装饰的函数传入此参数，按 `True` 处理。 |

## 返回值与嵌套

返回上下文管理器或装饰后的可调用对象。可用 `@torch.inference_mode()` 装饰整个预测函数。退出时恢复进入前的两个状态，包括异常退出的情形。

兼容层分别维护推理标志和梯度开关。下面列出从常规训练状态进入各作用域后的查询结果。

| 作用域 | `torch.is_inference_mode_enabled()` | `torch.is_grad_enabled()` |
|---|---|---|
| [`torch.no_grad()`](torch-no-grad.md) | `False` | `False` |
| `torch.inference_mode()` | `True` | `False` |
| 推理模式内嵌套 [`torch.enable_grad()`](torch-enable-grad.md) | `True` | `True` |
| 推理模式内嵌套 `torch.inference_mode(False)` | `False` | `True` |

即使外层只有 `no_grad()`，内层 `inference_mode(False)` 也会开启梯度记录。重新开启记录只影响接下来的操作，需要求导时请从保留梯度的输入重新计算。

## 示例：预测时临时恢复求导

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([3.], device="cpu", requires_grad=True)
with torch.inference_mode():
    prediction = x * x
    assert torch.is_inference_mode_enabled()
    assert not prediction.requires_grad
    with torch.inference_mode(False):
        assert not torch.is_inference_mode_enabled()
        assert torch.is_grad_enabled()
        score = (x * x).sum()
    assert torch.is_inference_mode_enabled()
    assert not torch.is_grad_enabled()
assert not torch.is_inference_mode_enabled()
assert prediction.sync().location() == "cpu"
assert prediction.item() == 9.0
score.backward()
assert x.grad.item() == 6.0
```
