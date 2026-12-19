# jittor.nn.ReLU

`class jittor.nn.ReLU(inplace=False)`

<!-- implementation -->

Apply the rectified linear unit `y = max(0, x)` element by element. Negative values become zero and positive values pass through unchanged. Placing ReLU between two [linear layers](linear.en.md) introduces a nonlinearity so the second layer can respond differently depending on which outputs of the first layer are positive.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `inplace` | bool | `False` | Compatibility option. The native implementation always returns a new tensor and leaves the input unchanged. With `True`, the forward pass triggers a `UserWarning` once per process for this argument. |

## Inputs and output

`layer(x) → jt.Var`. Pass a floating-point tensor of any shape, such as a feature matrix `(N, D)` or feature map `(N, C, H, W)`. The output has the same shape and each element is processed independently. ReLU has no learnable parameters or running statistics. Training and evaluation use the same formula.

For positive inputs, the upstream gradient passes through unchanged. Negative inputs receive zero gradient. The derivative at zero is undefined, and Jittor chooses zero there. A unit whose input is nonpositive for every sample gets no gradient through this path. To keep a slope for negative inputs, see [`nn.LeakyReLU`](../nn.en.md).

## Example

Summing the outputs gives an upstream gradient of one at each position. Only the last input is positive, so only that position receives a gradient of one.

```python
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
layer = nn.ReLU()
x = jt.array([-2.0, 0.0, 3.0])
y = layer(x).sync()
assert y.location() == "cpu"
assert list(y.shape) == [3]
assert y.tolist() == [0.0, 0.0, 3.0]
assert x.tolist() == [-2.0, 0.0, 3.0]
dx = jt.grad(y.sum(), x)
assert dx.tolist() == [0.0, 0.0, 1.0]
print(y.tolist(), dx.tolist())
```

The example prints the activations followed by the input gradients.

```text
[0.0, 0.0, 3.0] [0.0, 0.0, 1.0]
```

If the next layer still sees negative values, check that you used the return value. Calling `layer(x)` alone leaves `x` unchanged even with `inplace=True`. Write `x = layer(x)` or use the functional form `x = nn.relu(x)`. For differentiation, see [jt.grad](grad.en.md).
