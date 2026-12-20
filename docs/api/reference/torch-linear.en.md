# torch.nn.Linear

`class torch.nn.Linear(in_features, out_features, bias=True, device=None, dtype=None)`

<!-- implementation -->

Apply the same weights and bias to each vector along the last axis. For example, `torch.nn.Linear(3, 2)` turns three features at each sequence position into two scores. The batch size and sequence length may change between calls. The feature count must match the layer.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `in_features` | int | Required | Number of features per input vector. Use a positive integer. Initialization divides by a value derived from this count and fails for `0`. |
| `out_features` | int | Required | Number of features per output vector and number of rows in the weight matrix. |
| `bias` | bool | `True` | Learn an additive offset for each output feature. With `False`, the layer performs only the matrix product and `layer.bias` is `None`. |
| `device` | str, torch.device or None | `None` | Device for the parameters. Defaults to the current device setting. You can specify `"cpu"` explicitly. Create the input on the same device. |
| `dtype` | torch.dtype or None | `None` | Parameter dtype. Defaults to `torch.get_default_dtype()`. For ordinary floating-point computation, match the input dtype to the weight dtype. |

## Returns and shapes

Construction returns a `Linear` module. Calling `layer(x)` returns a `torch.Tensor` computed as `x @ layer.weight.T + layer.bias`. Disabling the bias skips the addition. The layer applies no activation function.

| Input `x` | Output | Use case |
|---|---|---|
| `(in_features,)` | `(out_features,)` | One sample |
| `(B, in_features)` | `(B, out_features)` | A batch of samples |
| `(B, T, in_features)` | `(B, T, out_features)` | Independent projection at each position, preserving all leading dimensions |

## Weights and initialization

- `layer.weight` has shape `(out_features, in_features)`. Row `j` determines output feature `j`. When enabled, `layer.bias` has shape `(out_features,)` and broadcasts across all leading dimensions.
- The compatibility layer calls Jittor's native constructor to initialize parameters in `float32`, then converts them to the target dtype and device. Both weights and biases are uniform on `[-k, k]`, where `k = 1 / sqrt(in_features)`. Even with `torch.float64`, the initial random values have single precision. Load identical parameters when comparing frameworks.
- `layer.reset_parameters()` resamples values into the existing parameters. Pass `layer.parameters()` to an optimizer. If you already have separate weights and bias, you can call `torch.nn.functional.linear(x, weight, bias)` directly.

## Example with two sequence positions

Create a batch with [`torch.tensor`](torch-tensor.en.md) and set the weights by hand so the calculation is easy to check. Each input `(a, b, c)` yields the scores `a + b + 0.5` and `b - c - 1`.

```python
from jittor.compat.shim import activate
activate()
import torch

layer = torch.nn.Linear(3, 2, device="cpu", dtype=torch.float32)
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[1., 1., 0.], [0., 1., -1.]], device="cpu"))
    layer.bias.copy_(torch.tensor([0.5, -1.0], device="cpu"))

x = torch.tensor([[[1., 2., 3.], [4., 1., 0.]]], device="cpu")
y = layer(x)
assert tuple(y.shape) == (1, 2, 2)
assert y.sync().location() == "cpu"
scores = y.detach().tolist()
assert scores == [[[3.5, -2.0], [5.5, 0.0]]]
y.sum().backward()
assert layer.bias.grad.tolist() == [2.0, 2.0]
print(scores)
print(layer.bias.grad.tolist())
```

```text
[[[3.5, -2.0], [5.5, 0.0]]]
[2.0, 2.0]
```

Both positions share the bias, so each bias receives two contributions when you sum the outputs and call [`backward()`](torch-backward.en.md). If the input layout is `(B, C, T)`, first move the feature axis `C` to the end with `x.transpose(1, 2)`.
