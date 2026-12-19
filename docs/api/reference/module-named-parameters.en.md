# jittor.Module.named_parameters

`jittor.Module.named_parameters(recurse=True) -> List[Tuple[str, jittor.jittor_core.Var]]`

<!-- implementation -->

List each parameter with its relative path. Use these pairs to check optimizer groups, locate a particular layer's weights or verify that shared parameters contribute only once to a count.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `recurse` | bool | `True` | Descend into child modules and prefix each parameter with its module path by default. Set to `False` for locally owned parameters only. |

## Return value and paths

Returns a list of `(name, parameter)` pairs in the same order and with the same objects as [parameters](module-parameters.en.md). Names are relative to the caller. For example, `model` sees `encoder.weight` and `model.encoder` sees `weight`. The query leaves the tensor's own name unchanged.

For a shared tensor object only the first path encountered is retained. Independently created tensors with equal values still count separately. To inspect all checkpoint aliases, use [state_dict](module-state-dict.en.md). Persistent buffers also appear there and can be inspected separately with [named_buffers](module-named-buffers.en.md).

## Example

The input and output layers share one weight. The parameter list keeps the first path while exported state contains both paths.

```python
import jittor as jt

jt.flags.use_cuda = 0
model = jt.Module()
model.encoder = jt.Module()
model.decoder = jt.Module()
model.encoder.weight = jt.array([2., 5.])
model.decoder.weight = model.encoder.weight
params = dict(model.named_parameters())
assert list(params) == ["encoder.weight"]
assert model.named_parameters(recurse=False) == []
assert dict(model.decoder.named_parameters())["weight"] is params["encoder.weight"]
assert set(model.state_dict()) == {"encoder.weight", "decoder.weight"}
weight = params["encoder.weight"].sync()
assert weight.location() == "cpu" and weight.tolist() == [2., 5.]
```
