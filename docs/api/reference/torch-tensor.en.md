# torch.tensor

`torch.tensor(data, dtype=None, device=None, requires_grad=False, pin_memory=False, **kw)`

<!-- implementation -->

Create a new leaf tensor from values. When the input is a tensor, the compatibility layer copies its values and detaches them from the previous computation. To keep gradients flowing to the original tensor, use `x.clone()` for a differentiable copy or `torch.as_tensor(x)` to reuse it when the device and dtype match.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `data` | Scalar, sequence, NumPy array or Tensor | Required | Values to store. Nested lists or tuples should have consistent lengths at each level. Passing `3` stores the value 3. Use `torch.zeros(3)` for three zeros. |
| `dtype` | torch.dtype or None | `None` | Element type, inferred from the data by default. To differentiate with respect to integer data, request a floating-point type such as `torch.float32` at construction. |
| `device` | str, torch.device or None | `None` | Result device. Tensor inputs default to the source device. Other inputs follow the current device setting. Specify `"cpu"` to place the result in host memory. |
| `requires_grad` | bool | `False` | Set to `True` to accumulate gradients on this new leaf during backpropagation. Only floating-point and complex dtypes can require gradients. |
| `pin_memory` | bool | `False` | Request page-locked memory for nonempty CPU data. Passing `True` when constructing directly from an existing tensor raises `RuntimeError`. |
| `**kw` | Extra keyword arguments | None supplied | The compatibility layer accepts extra keywords but defines no additional construction options here. Use the listed names, as misspelled keywords can be ignored. |

## Return value, shape and dtype

Returns a `torch.Tensor` with `.grad` initially set to `None`. A scalar has shape `()`, a one-element list gives `(1,)`, and an empty list gives `(0,)`. A list of `m` rows of `n` numbers gives shape `(m, n)`.

| Input with `dtype` omitted | Inferred dtype |
|---|---|
| Python boolean or list of booleans | `torch.bool` |
| Python integer or list of ordinary integers | `torch.int64` |
| Python float, list of floats or empty list | `torch.get_default_dtype()`, initially `torch.float32` |
| Python complex number | `complex64` for a default float dtype of `float32`, or `complex128` for `float64` |
| Existing tensor or supported NumPy array | Source dtype, including NumPy `int64` and `float64` |

## Example using a computed value as a new leaf

Create `x` from a list of integers with an explicit floating-point dtype. Use the values of `2 * x` to create a new leaf `z`, then call [`backward()`](torch-backward.en.md) on its sum of squares. The gradient is `2 * z` and the original `x.grad` remains `None`.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32, device="cpu", requires_grad=True)
z = torch.tensor(2 * x, requires_grad=True)
assert z.is_leaf and z.dtype == torch.float32
assert tuple(z.shape) == (2, 2)
assert z.sync().location() == "cpu"
(z * z).sum().backward()
assert z.grad.tolist() == [[4.0, 8.0], [12.0, 16.0]]
assert x.grad is None
print(z.grad.tolist())
print(x.grad)
```

```text
[[4.0, 8.0], [12.0, 16.0]]
None
```

## Common pitfalls

- To batch tensors of the same shape while preserving gradients to each input, use `torch.stack(items)`. Passing a sequence to `torch.tensor` detaches the tensors it contains and treats each one-element tensor as a scalar.
- `pin_memory=True` applies to host data. Empty tensors and CUDA results are unpinned. With CUDA disabled, the compatibility layer can simulate pinned status with a flag, so `is_pinned()` alone cannot confirm physical page locking.
