# torch.no_grad

`torch.no_grad(func=None)`

<!-- implementation -->

在当前线程暂时关闭梯度记录。训练时，可在这个范围内计算监控指标或复制参数，后续训练仍能对原参数求导。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `func` | 可调用对象或 None | `None` | 省略时可写 `with torch.no_grad():` 或 `@torch.no_grad()`。直接写 `@torch.no_grad` 时，被装饰的函数会作为 `func` 传入。 |

## 返回值与作用范围

返回上下文管理器或装饰后的可调用对象。进入作用域后，普通乘法、求和等操作产生的结果不记录反向路径。退出时恢复之前的梯度模式，即使中途抛出异常也会恢复。装饰生成器函数时，每次恢复生成器执行都会重新进入作用域。

已有张量的 `requires_grad` 和已累积的 `.grad` 保持不变。共享存储的视图仍可能继承源张量的 `requires_grad`，不能只凭这个标志判断创建视图的操作是否记录在图中。

`no_grad()` 不切换模块的训练状态。若验证时还要停用 Dropout 等训练行为，请另行调用 `model.eval()`。需要在局部重新求导时，可嵌套 [`torch.enable_grad()`](torch-enable-grad.md)。

## 示例：记录指标并继续训练

用同一输入计算两次平方和。第一次只读取数值，第二次的梯度为 `2 * x`。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([2., -3.], device="cpu", requires_grad=True)
with torch.no_grad():
    metric = (x * x).sum()
    assert not torch.is_grad_enabled()
    assert not metric.requires_grad
assert metric.sync().location() == "cpu"
assert metric.item() == 13.0
assert x.requires_grad and torch.is_grad_enabled()

loss = (x * x).sum()
loss.backward()
assert x.grad.tolist() == [4.0, -6.0]
```
