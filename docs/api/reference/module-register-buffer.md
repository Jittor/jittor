# jittor.Module.register_buffer

`jittor.Module.register_buffer(key, value=None, persistent=True, **kwargs)`

<!-- implementation -->

把模块需要保存或移动的张量登记为缓冲区，例如输入均值、掩码或计数器。通过 `model.parameters()` 创建优化器时，这些缓冲区不会作为参数交给优化器。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `key` | str | 必填 | 模块上的属性名，例如 `'center'`。建议使用不含点号且不与现有方法或参数冲突的名称。 |
| `value` | jt.Var 或 None | `None` | 要登记的张量，或用于稍后赋值的占位符。 |
| `persistent` | bool | `True` | 默认纳入 [state_dict](module-state-dict.md)。可以重新生成的临时张量可设为 `False`。 |
| `**kwargs` | 关键字参数 | 空字典 | 当 `value` 为 `None` 时，也可用 `tensor=...` 指定张量。传入其他关键字或同时传非空 `value` 和 `tensor` 会引发 `TypeError`。 |

## 返回值与生命周期

返回登记的值，随后可用 `model.center` 等属性访问。登记 `None` 时返回 `None`。将新张量赋给同名属性后，缓冲区身份和持久化设置仍然有效。再次调用此方法登记同名属性会覆盖旧值，并采用这次传入的持久化设置。

持久和非持久缓冲区都随模块移动设备，都能通过 [named_buffers](module-named-buffers.md) 找到。注册本身不改变求导设置。固定的浮点常量可以先调用 [stop_grad](var-stop-grad.md)。

## 示例

用持久缓冲区保存两个特征的中心值，再用非持久缓冲区记录本次输入中哪些特征有效。

```python
import jittor as jt

jt.flags.use_cuda = 0
model = jt.Module()
center = jt.array([1., 2.]).stop_grad()
assert model.register_buffer("center", center) is center
assert model.register_buffer("valid", persistent=False) is None
model.valid = jt.array([1., 0.]).stop_grad()
assert model.parameters() == []
assert set(dict(model.named_buffers())) == {"center", "valid"}
assert set(model.state_dict()) == {"center"}
out = ((jt.array([4., 7.]) - model.center) * model.valid).sync()
assert out.location() == "cpu" and out.tolist() == [3., 0.]
```
