# jittor.Module.state_dict

`jittor.Module.state_dict(to=None, recurse=True, destination=None, prefix='', keep_vars=None)`

<!-- implementation -->

Export parameters and persistent buffers by name. The default mapping is useful for inspecting a model or passing directly to [load_state_dict](module-load-state-dict.en.md). To preserve the values from one step as training continues, use `model.state_dict(to='numpy')` for independent arrays.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `to` | str or None | `None` | Default to native tensors. Use `'numpy'` for NumPy arrays or `'torch'` for conversion with `torch.from_numpy`, which requires an importable `torch`. |
| `recurse` | bool | `True` | Include descendants by default. `False` exports only locally owned parameters and persistent buffers. |
| `destination` | Mutable mapping or None | `None` | Update and return this mapping when supplied. Matching keys are overwritten and other entries remain. |
| `prefix` | str | `''` | Prepend this string directly to every key. Include the trailing dot for a dotted path, for example `'encoder.'`. |
| `keep_vars` | bool or None | `None` | The default and `True` keep the original tensors. Explicit `False` calls `detach()` on ordinary tensors before any conversion requested by `to`. |

## Return value and snapshots

The default result is an `OrderedDict` keyed by relative paths such as `block.weight`. A shared parameter appears under every registered path, while [named_parameters](module-named-parameters.en.md) retains only the first. Nonpersistent buffers, `None` placeholders, training mode and optimizer state are absent from the default export.

Default entries refer to the tensors held at export time. In-place updates can change the values seen through the mapping. Rebinding a module attribute to a new tensor leaves the old mapping pointing to the original object. `keep_vars=False` cuts gradient history but [detach](var-detach.en.md) can still share storage. For independent native tensors, apply `v.detach().clone()` to each entry.

## Example

Keep the default mapping and a NumPy snapshot, then update a parameter. Also export local state into an existing mapping with a prefix.

```python
import jittor as jt

jt.flags.use_cuda = 0
model = jt.Module()
model.weight = jt.array([2., 3.])
model.register_buffer("center", jt.array([1., 1.]))
live = model.state_dict()
snapshot = model.state_dict(to="numpy")
assert live["weight"] is model.weight
model.weight.assign(jt.array([5., 7.]))
assert live["weight"].sync().location() == "cpu"
assert live["weight"].tolist() == [5., 7.]
assert snapshot["weight"].tolist() == [2., 3.]
entries = {"step": 4}
result = model.state_dict(destination=entries, prefix="encoder.", recurse=False)
assert result is entries and set(entries) == {"step", "encoder.weight", "encoder.center"}
```
