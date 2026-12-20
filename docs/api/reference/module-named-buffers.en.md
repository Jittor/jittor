# jittor.Module.named_buffers

`jittor.Module.named_buffers(recurse=True)`

<!-- implementation -->

List registered buffers and their paths. Inspect running statistics, check mask dtypes or confirm that a temporary buffer moved with its model.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `recurse` | bool | `True` | Include descendants and prefix their buffer names with module paths by default. Set to `False` for buffers owned directly by this module. |

## Return value and selection

Returns a list of `(name, buffer)` pairs with references to the current tensors. Names are relative to the caller and use dots between levels. Each tensor object appears only under its first buffer path. A `None` placeholder appears only after it receives a tensor value.

| Module attribute | `named_buffers()` | `state_dict()` |
|---|---|---|
| Ordinary parameter | Excluded | Saved |
| Persistent buffer | Listed | Saved |
| Nonpersistent buffer | Listed | Omitted |

Use [register_buffer](module-register-buffer.en.md) to specify persistence. Calling `stop_grad()` on a parameter changes its gradient setting and leaves it listed by [named_parameters](module-named-parameters.en.md).

## Example

A parent counts steps and a child stores a mean and a temporary offset. Compare the paths at each recursion depth. The temporary offset participates in computation but stays out of the checkpoint.

```python
import jittor as jt

jt.flags.use_cuda = 0
model = jt.Module()
model.register_buffer("steps", jt.array([7]))
model.block = jt.Module()
model.block.register_buffer("mean", jt.array([3., 4.]))
model.block.register_buffer("offset", jt.array([1., 2.]), persistent=False)
buffers = dict(model.named_buffers())
assert set(buffers) == {"steps", "block.mean", "block.offset"}
assert set(dict(model.named_buffers(recurse=False))) == {"steps"}
assert set(model.state_dict()) == {"steps", "block.mean"}
value = (buffers["block.mean"] + buffers["block.offset"]).sync()
assert value.location() == "cpu" and value.tolist() == [4., 6.]
```
