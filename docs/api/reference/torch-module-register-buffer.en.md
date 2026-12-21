# torch.nn.Module.register_buffer

`torch.nn.Module.register_buffer(key, value=None, persistent=True, **kwargs)`

<!-- implementation -->

Register a tensor under a module attribute for state managed with the module, such as a running mean in a normalization layer. Buffers are excluded from [`parameters`](torch-module-parameters.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `key` | str | Required | Local attribute name. Choose an unused name without dots to avoid overwriting another attribute. The keyword is `key`. The alias `name=` is unsupported. |
| `value` | Tensor or None | `None` | Tensor object to store. Use `None` to reserve the attribute without an exportable tensor. |
| `persistent` | bool | `True` | Include the buffer in [`state_dict`](torch-module-state-dict.en.md) by default. Use `False` for a cache that can be regenerated. |
| `**kwargs` | Keyword arguments | None supplied | Supply `tensor=` when `value` is omitted or `None`. Passing both a non-`None` `value` and `tensor`, or an unknown keyword, raises `TypeError`. |

## Returns and registration

The compatibility layer follows the return convention of [`jittor.Module.register_buffer`](module-register-buffer.en.md) and returns the registered tensor itself or `None`. Access the buffer as a module attribute. Buffers with tensor values appear in [`named_buffers`](torch-module-named-buffers.en.md).

Registration follows the attribute name. Replacing its contents with an ordinary tensor preserves the buffer registration. Setting `persistent=False` only controls state export. To keep fixed data out of gradient tracking, create the tensor with `requires_grad=False`.

## Example reserving a slot before supplying an offset

Reserve an empty offset and supply a vector once the feature count is known. The vector can be saved with the model while the parameter collection remains empty.

```python
from jittor.compat.shim import activate
activate()
import torch

block = torch.nn.Module()
assert block.register_buffer("offset") is None
assert "offset" not in block.state_dict()
block.offset = torch.tensor([1., -2.], device="cpu")
assert dict(block.named_buffers())["offset"] is block.offset
assert len(block.parameters()) == 0
assert block.state_dict()["offset"].tolist() == [1., -2.]
x = torch.tensor([3., 5.], device="cpu")
assert (x + block.offset).tolist() == [4., 3.]
print((x + block.offset).tolist())
```

```text
[4.0, 3.0]
```
