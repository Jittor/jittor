# torch.nn.Module.load_state_dict

`torch.nn.Module.load_state_dict(state_dict, strict=True, assign=False)`

<!-- implementation -->

Load checkpoint parameters and persistent buffers into an existing module. Usually you construct a matching model first and pass the mapping produced by [`state_dict`](torch-module-state-dict.en.md). For partial transfers, relax key checks and inspect the returned differences.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `state_dict` | Mapping of names to tensors | Required | Keys are complete paths relative to the receiving module, such as `head.weight`. When loading a submodule, use paths relative to that submodule. |
| `strict` | bool | `True` | Missing or unexpected keys raise `RuntimeError` by default. Set to `False` to load matching entries and report differences. |
| `assign` | bool | `False` | By default copy values into existing tensors, preserving destination dtype and device for ordinary parameters and buffers. With `True`, checkpoint tensors can replace module attributes and change parameter identity. |

## Returns and errors

On success, returns a named tuple `(missing_keys, unexpected_keys)`. The first list contains model keys absent from the mapping. The second contains supplied keys absent from the model. Both are empty for a complete match. The ordinary compatibility checks tolerate a missing `num_batches_tracked` counter.

- A shape mismatch for a matching tensor raises `RuntimeError` even with `strict=False`. When replacing a classifier head, remove entries whose shapes changed and check the reported differences.
- Ordinary parameters retain the target module's `requires_grad` setting. With `assign=True`, create the optimizer after loading to avoid stale parameter references.
- Loading leaves training mode unchanged. Call [`eval`](torch-module-eval.en.md) before inference as needed.

## Example loading only a weight and checking both key lists

Set the original bias to one. The supplied weight takes effect, the missing bias retains its value and the extra key is reported.

```python
from jittor.compat.shim import activate
activate()
import torch

layer = torch.nn.Linear(2, 1, device="cpu")
with torch.no_grad():
    layer.bias.fill_(1.)
state = {"weight": torch.tensor([[2., 3.]], device="cpu"),
         "old": torch.tensor([0.], device="cpu")}
report = layer.load_state_dict(state, strict=False)
assert report.missing_keys == ["bias"]
assert report.unexpected_keys == ["old"]
x = torch.tensor([[4., 2.]], device="cpu")
assert layer(x).item() == 15.
print(report.missing_keys, report.unexpected_keys)
```

```text
['bias'] ['old']
```
