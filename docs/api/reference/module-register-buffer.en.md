# jittor.Module.register_buffer

`jittor.Module.register_buffer(key, value=None, persistent=True, **kwargs)`

<!-- implementation -->

Register tensors such as input means, masks or counters as buffers managed by a module. Optimizers created from `model.parameters()` exclude these buffers.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `key` | str | Required | Attribute name on the module, for example `'center'`. Choose a name without dots or conflicts with methods or parameters. |
| `value` | jt.Var or None | `None` | Tensor to register or a placeholder for later assignment. |
| `persistent` | bool | `True` | Include the buffer in [state_dict](module-state-dict.en.md) by default. Use `False` for temporary tensors you can regenerate. |
| `**kwargs` | Keyword arguments | Empty dictionary | When `value` is `None`, `tensor=...` can supply the tensor. Other keywords or supplying both a nonempty `value` and `tensor` raise `TypeError`. |

## Return value and lifetime

Returns the registered value, accessible as an attribute such as `model.center`. Registering `None` returns `None`. Assigning a new tensor to the same attribute preserves its buffer role and persistence setting. Calling this method again for that name replaces the value and applies the new registration's persistence setting.

Both persistent and nonpersistent buffers move with the module and appear in [named_buffers](module-named-buffers.en.md). Registration leaves gradient settings unchanged. For a fixed floating-point constant, call [stop_grad](var-stop-grad.en.md) first.

## Example

Store feature centers persistently and use a temporary buffer to track which features are valid for the current input.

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
