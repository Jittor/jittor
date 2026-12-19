# jittor.Module.load_state_dict

`jittor.Module.load_state_dict(params) -> None`

<!-- implementation -->

Load values from a state mapping into an existing model. Construct a module of the desired structure first, then restore parameters and persistent buffers by path. For a file path, use `model.load(path)`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `params` | Mapping | Required | Keys are dotted paths such as `'encoder.weight'` or `'layers.0.bias'`. Values may be `jt.Var` objects, NumPy arrays or lists. Match the target shapes and dtypes in advance. |

## Return value and matching rules

Returns `None`. Matching values update tensors already held by the model. The target model determines training mode, module structure and parameter sharing. Keep values consistent when several keys point to one weight because later entries may overwrite earlier ones.

The native method accepts only `params`. It has no `strict` option and returns no list of incompatible keys. The default behavior is as follows.

| Case | Behavior |
|---|---|
| A model key is missing from the mapping | The current value stays in place, allowing partial loads. |
| An input path is absent from the model | Usually logs a warning and skips the entry. Unknown paths ending in `num_batches_tracked` are silently skipped. |
| A path resolves to a module or ordinary nontensor attribute | It cannot receive a tensor value and may trigger an assertion. |
| A matched tensor has a different shape | Shape errors are collected and raised as `RuntimeError`. A scalar `num_batches_tracked` can load into a counter of shape `(1,)`. |

Other entries may already have changed when an error surfaces. For an exact match, check key sets and shapes before loading. Any `prefix` added on export remains in the keys. To load `encoder.weight` into `model.encoder`, pass the key `weight` to that child.

## Example

Restore just the bias first. Then check all keys and shapes before loading an independent snapshot produced by [state_dict](module-state-dict.en.md).

```python
import jittor as jt

jt.flags.use_cuda = 0

def make_model(scale, shift):
    model = jt.Module()
    model.block = jt.Module()
    model.block.weight = jt.array([scale])
    model.bias = jt.array([shift])
    return model

target = make_model(1., 0.)
assert target.load_state_dict({"bias": jt.array([2.])}) is None
assert target.bias.item() == 2. and target.block.weight.item() == 1.
state = make_model(3., 4.).state_dict(to="numpy")
expected = target.state_dict()
assert set(state) == set(expected)
assert all(tuple(state[k].shape) == tuple(expected[k].shape) for k in state)
target.load_state_dict(state)
out = (target.block.weight * 2 + target.bias).sync()
assert out.location() == "cpu" and out.item() == 10.
```
