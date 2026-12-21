# jittor.Module

`class jittor.Module(*args, **kw)`

<!-- implementation -->

Base class for neural network layers and models. Store reusable parameters and child layers in `__init__` and define the computation for each input in `execute`. You can then call the whole model as a function and pass its parameters to an optimizer in one step.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | arbitrary positional arguments | Empty tuple | The base class accepts extra positional arguments and currently ignores them. Interpret options such as feature counts in the subclass. |
| `**kw` | arbitrary keyword arguments | Empty dictionary | The base class accepts extra keywords without storing them as attributes. Declare and save the configuration you need in the subclass. |

Normally start the subclass constructor with `super().__init__()` to initialize the structures that track children, parameters and buffers. The constructor takes model configuration. Each call to `execute` receives the data for that invocation.

## Calling a module and using its result

`layer(*args, **kw)` passes the current inputs to the subclass's `execute(self, *args, **kw)` and returns its result. The subclass defines the input and output shapes and may return a single `jt.Var` or several results. Calling a module that has no implementation of `execute` raises `NotImplementedError`.

For example, a feature scaling layer takes input of shape `(..., D)` and a weight of shape `(D,)`, one value per feature. Broadcasting shares the weights across samples and preserves the shape `(..., D)`, with any number of leading dimensions.

## Storing layers, parameters and buffers

| Constructor statement | Role | Access and persistence |
|---|---|---|
| `self.proj = jt.nn.Linear(4, 2)` | Child module | Recursive parameter lookup finds `proj.weight` and `proj.bias`. Mode changes reach the child |
| `self.weight = jt.ones((4,))` | Parameter | An ordinary public `jt.Var` attribute appears in `parameters()` and `state_dict()` by default |
| `self.register_buffer("center", value)` | Persistent buffer | Read it as `self.center`. It appears in `named_buffers()` and `state_dict()` and stays out of the optimizer's `parameters()` list |
| `self.register_buffer("mask", value, persistent=False)` | Nonpersistent buffer | Moves with the module but stays out of checkpoints. Useful for a mask that can be rebuilt |

`register_buffer(key, value=None, persistent=True, **kwargs)` returns the registered value. Use `None` as a placeholder. Registration determines how the module tracks a tensor. The tensor's own settings control gradient tracking. For a constant, call `value.stop_grad()` before registration.

- `parameters(recurse=True)` returns a list of parameters. `named_parameters(recurse=True)` returns a list of `(name, tensor)` pairs. Both report a shared weight once, using the first path encountered for its name. Pass `recurse=False` to inspect only this layer.
- `named_buffers(recurse=True)` lists persistent and nonpersistent buffers. `children()` lists direct children. `modules()` includes the module itself and all descendants. Use `named_children()` and `named_modules()` to get names as well.
- `add_module(name, module)` attaches a child dynamically. `apply(func)` calls `func(module)` recursively, children first, which is useful for initialization. Both methods return the module.

## Training, evaluation and gradients

| Goal | Call | Effect |
|---|---|---|
| Inspect the current mode | `model.training` or `model.is_training()` | Defaults to `True` |
| Change mode across the model | `model.train()` or `model.eval()` | Returns the model. Changes the behavior of layers such as Dropout and BatchNorm while preserving parameter gradient settings |
| Freeze or unfreeze parameters | `model.requires_grad_(False)` or `model.requires_grad_(True)` | Updates parameters recursively and returns the model. Gradients can still flow to differentiable inputs through frozen layers |
| Skip recording gradients during inference | Call `model.eval()`, then run the model inside `with jt.no_grad():` | Applies evaluation behavior and skips gradient recording for that computation |

`model.cpu()` or `model.to(device=..., dtype=...)` converts parameters and buffers in place and returns the same module. When specifying a dtype for `to`, choose a floating-point or complex type. Integer buffers retain their dtype. Prepare input tensors on the appropriate device separately.

## Exporting and restoring state

`state_dict(to=None, recurse=True, destination=None, prefix="", keep_vars=None)` maps paths to parameters and persistent buffers. A shared weight appears under every registered name. Use `recurse=False` to export this layer alone, `prefix` to prepend text to each key and `destination` to supply the mapping to update and return.

By default the dictionary holds live tensors. Setting `keep_vars=False` explicitly detaches the gradient history, but storage can still be shared. To preserve values from a particular training step, export independent arrays with `state_dict(to="numpy")` or write a file with `save(path)`.

Construct a model with matching structure and shapes, then call `load_state_dict(params)` or `load(path)`. Both update the existing model and raise `RuntimeError` on shape mismatches. Set the training or evaluation mode after restoring weights. Resuming training exactly also requires saving and restoring other state such as the [optimizer](../optim.en.md).

## Example

Subtract a fixed center from each of two features, then multiply by learned weights. The centered samples are `[1, 2]` and `[4, 4]`, so the gradient of the output sum with respect to the weights is `[5, 6]`. This example checks the gradient in evaluation mode and loads the state into another model initialized with zero weights.

```python
import jittor as jt

jt.flags.use_cuda = 0

class CenteredScale(jt.Module):
    def __init__(self, scale):
        super().__init__()
        self.weight = jt.array(scale, dtype="float32")
        self.register_buffer("center", jt.array([1.0, 2.0]).stop_grad())

    def execute(self, x):
        return (x - self.center) * self.weight

layer = CenteredScale([2, 3])
assert [name for name, _ in layer.named_parameters()] == ["weight"]
assert [name for name, _ in layer.named_buffers()] == ["center"]
assert set(layer.state_dict()) == {"weight", "center"}

x = jt.array([[2.0, 4.0], [5.0, 6.0]])
layer.eval()
assert not layer.training
y = layer(x).sync()
assert y.location() == "cpu"
assert y.tolist() == [[2.0, 6.0], [8.0, 12.0]]
dw = jt.grad(y.sum(), layer.weight)
assert dw.tolist() == [5.0, 6.0]

restored = CenteredScale([0, 0])
restored.load_state_dict(layer.state_dict())
restored.eval()
with jt.no_grad():
    assert restored(x).tolist() == y.tolist()
print(y.tolist(), dw.tolist())
```

The program prints predictions and weight gradients.

```text
[[2.0, 6.0], [8.0, 12.0]] [5.0, 6.0]
```

## Common questions

**Why is a child layer missing from the optimizer?** A module inside a regular Python list is invisible to direct child lookup. Use `jt.nn.ModuleList`, `jt.nn.Sequential` or individual `add_module` calls. Check paths with `named_parameters()` before creating the optimizer. Keep temporary tensors in local variables to avoid treating them as parameters.

**Why didn't my forward hook run?** Use `layer(x)` to enter the module call machinery. Calling `layer.execute(x)` directly bypasses hooks. By default, `register_forward_hook(func)` calls `func(module, args, output)` after the forward pass. Return `None` to observe the output. Any other return value replaces it. Call `handle.remove()` on the returned handle to remove just that hook.
