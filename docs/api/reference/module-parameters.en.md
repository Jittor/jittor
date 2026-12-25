# jittor.Module.parameters

`jittor.Module.parameters(recurse=True) -> List`

<!-- implementation -->

Collect model parameters to build an optimizer or count parameter elements. Finish constructing the model and tying weights before calling `model.parameters()`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `recurse` | bool | `True` | Include the current module and all registered descendants by default. Set to `False` for parameters owned directly by this module. |

## Return value and selection rules

Returns a Python list of the model's current `jt.Var` parameter objects. A module with no parameters returns an empty list. Multiple names for the same object contribute one entry. `len(params)` counts tensors. Use `sum(p.numel() for p in params)` to count individual elements.

- Native [Module](module.en.md) normally treats public `jt.Var` attributes as parameters. Use [register_buffer](module-register-buffer.en.md) for statistics and masks to keep them out of the parameter list.
- Freezing affects differentiation. Calling `stop_grad()` or `requires_grad_(False)` leaves existing parameters in the list. To count only parameters enabled for differentiation, filter by `p.requires_grad`.
- A previously collected list does not grow when you add layers. After a structural change, check paths with [named_parameters](module-named-parameters.en.md) and verify that the optimizer holds the intended objects.

## Example

The parent owns a bias and a child owns a two-element weight. A shared alias and a buffer leave the total at two parameter tensors containing three elements.

```python
import jittor as jt

jt.flags.use_cuda = 0
model = jt.Module()
model.bias = jt.array([1.])
model.block = jt.Module()
model.block.weight = jt.array([2., 3.])
model.block.shared = model.block.weight
model.register_buffer("count", jt.array([4]))
params = model.parameters()
assert len(params) == 2 and sum(p.numel() for p in params) == 3
assert model.parameters(recurse=False)[0] is model.bias
assert {id(p) for p in params} == {id(model.bias), id(model.block.weight)}
total = (model.block.weight + model.bias).sum().sync()
assert total.location() == "cpu" and total.item() == 7.
```
