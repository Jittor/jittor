# torch.amp.autocast

`class torch.amp.autocast(device_type, dtype=None, enabled=True, cache_enabled=None)`

<!-- implementation -->

Choose mixed precision for forward operations on a given device type. Matrix multiplication can use a lower precision while model parameters stay in FP32. In training, typically compute the model output and loss in this scope, then run backward outside it.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `device_type` | str | Required | Device type string such as `"cpu"` or `"cuda"`. Builds with ACL also accept `"npu"`. Read this from an input with `x.device.type`. |
| `dtype` | torch.dtype or None | `None` | Uses the current configuration for this device type when omitted. The initial setting is `torch.bfloat16` on CPU and `torch.float16` on CUDA. |
| `enabled` | bool | `True` | Pass `False` in a nested scope to suspend autocasting for this device type. Call `.float()` explicitly if you need an existing low-precision result in FP32. |
| `cache_enabled` | bool or None | `None` | Inherits the current cache flag when omitted. The compatibility layer records and restores this flag. It casts inputs per operation and has no low-precision weight cache. |

## Return value and precision limits

Returns a context manager that also works as a decorator, for example `@torch.amp.autocast("cpu")`. Exiting restores the previous enabled state, target dtype and cache flag. Check CPU state with `torch.is_autocast_enabled("cpu")`. The no-argument form checks CUDA.

The compatibility layer uses a global Jittor precision setting shared across devices. Per-operation casting rules differ from PyTorch's. Even CPU-only builds accept `"cuda"`, and entering the scope leaves tensors on their existing devices. Choose the device type from the inputs and check output dtypes for critical operations. For loss scaling, use [`torch.amp.GradScaler`](torch-grad-scaler.en.md) separately.

## Example — Compare matrix products at two precisions

Use small, exactly representable integers as floating-point inputs and compare products in the outer and inner scopes.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float32, device="cpu")
with torch.amp.autocast("cpu", dtype=torch.bfloat16):
    low = x @ x
    assert low.dtype == torch.bfloat16
    with torch.amp.autocast("cpu", enabled=False):
        full = x @ x
        assert full.dtype == torch.float32
    assert torch.is_autocast_enabled("cpu")
assert not torch.is_autocast_enabled("cpu")
assert low.sync().location() == "cpu"
assert low.float().tolist() == full.tolist() == [[7., 10.], [15., 22.]]
```
