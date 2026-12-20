# torch.enable_grad

`torch.enable_grad(func=None)`

<!-- implementation -->

在当前线程临时开启梯度记录。适合在 [`torch.no_grad()`](torch-no-grad.md) 包围的验证流程中，单独计算某个分数对输入的导数。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `func` | 可调用对象或 None | `None` | 省略时可写 `with torch.enable_grad():` 或 `@torch.enable_grad()`。直接写 `@torch.enable_grad` 时，被装饰的函数会作为 `func` 传入。 |

## 返回值与作用范围

返回上下文管理器或装饰后的可调用对象。退出作用域时会恢复之前的梯度模式。即使外层关闭了梯度记录，也可以在退出内层后对内层构建的图调用 [`backward()`](torch-backward.md)。

至少一个参与可微运算的输入需要设置 `requires_grad=True`。进入作用域不会解冻已有参数，也无法补回之前未记录的运算。要让梯度传回最初的输入，请在作用域内从该输入重新计算。

兼容层分别记录梯度模式和推理模式。在推理模式中使用 `enable_grad()` 时，`torch.is_inference_mode_enabled()` 仍为真。需要同时退出推理模式时，用 [`torch.inference_mode(False)`](torch-inference-mode.md)。

## 示例：单独计算分数对输入的梯度

只在计算平方和并加上偏移量时记录梯度。先前求出的偏移量作为常数参与运算，因此最终梯度等于 `2 * x`。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([1., 3.], device="cpu", requires_grad=True)
with torch.no_grad():
    offset = x.sum()
    assert not offset.requires_grad
    with torch.enable_grad():
        score = (x * x).sum() + offset
        assert score.requires_grad
    assert not torch.is_grad_enabled()
assert score.sync().location() == "cpu"
assert score.item() == 14.0
score.backward()
assert x.grad.tolist() == [2.0, 6.0]
```
