# jittor.nn.Dropout

`class jittor.nn.Dropout(p=0.5, is_train=False, inplace=False)`

<!-- implementation -->

Randomly zero individual input elements during training to reduce reliance on particular features. **Native `nn.Dropout()` starts in evaluation mode.** Call `layer.train()` before training or pass `is_train=True` to the constructor. If the layer is part of a model, `model.train()` switches its mode too.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `p` | float | `0.5` | Probability of dropping each element, in `[0, 1]`. The constructor raises `jt.JittorValueError` for values outside this range. |
| `is_train` | bool | `False` | Initial mode. `True` enables training behavior and `False` passes the input through. |
| `inplace` | bool | `False` | During training with `p > 0`, setting this to `True` writes the result back using `input.assign(out)` and returns the same `jt.Var` object. |

## Inputs and output

`layer(input) → jt.Var`. Pass a floating-point tensor of any shape. The output preserves the input shape and dtype. The layer has no learnable parameters or running statistics.

- During training with `0 < p < 1`, each call samples an elementwise mask. Dropped elements become zero and the rest are multiplied by `1 / (1 - p)`. For example, `p=0.2` scales retained values by 1.25, preserving the expected value of each element. The fraction dropped varies from call to call.
- During training with `p=1`, all finite input values become zero. Evaluation mode or `p=0` returns the original input object without further scaling.
- Backpropagation uses the forward mask. Dropped elements receive zero gradient and the gradients at retained positions get the same scale factor as in the forward pass.

## Example

With an input of ones and `p=0.5`, each training output must be 0 or 2. The gradient of the sum with respect to the input also equals twice the mask. This checks the gradient without fixing a random seed.

```python
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
layer = nn.Dropout(p=0.5)
x = jt.ones((2, 4))
assert layer(x) is x
layer.train()
y = layer(x).sync()
assert y.location() == "cpu"
assert list(y.shape) == [2, 4]
assert all(v in (0.0, 2.0) for row in y.tolist() for v in row)
dx = jt.grad(y.sum(), x)
assert dx.tolist() == y.tolist()
layer.eval()
assert layer(x) is x
print(layer(x).tolist())
```

After switching back to evaluation mode, the output is

```text
[[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
```

## Usage notes

If predictions still vary at inference, check that you called `model.eval()`. The `jt.no_grad()` context disables gradient recording while leaving the training mode unchanged. See [Module](module.en.md) for details.

Keep `inplace=False` if a residual branch still needs the original input. Other Python references to the same object see the updated values. The `assign` call does not guarantee reuse of the underlying storage.
