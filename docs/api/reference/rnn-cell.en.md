# jittor.nn.RNNCell

`class jittor.nn.RNNCell(input_size, hidden_size, bias=True, nonlinearity='tanh')`

<!-- implementation -->

Advance a batch of samples by one step. Create the cell outside the loop and pass the previous hidden state back into each call. This lets you insert custom logic between steps.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input_size` | int | required | Input features I per time step. Must match the last input dimension. |
| `hidden_size` | int | required | Hidden state width H per sample. |
| `bias` | bool | `True` | Add separate biases to the input and hidden transformations. |
| `nonlinearity` | str | `'tanh'` | Hidden activation, either `'tanh'` or `'relu'`. |

## Inputs and output

`h_next = cell(x_t, h)`. The input `x_t` has shape `(B, I)`. Both the previous state `h` and the returned state `h_next` have shape `(B, H)`. Keep the batch axis B even for one sample. Start with FP32 `jt.Var` tensors. Omitting `h` starts that call from zero. The cell does not retain its last output automatically.

For a sequence of shape `(T, B, I)`, pass `x[t]`. For `(B, T, I)`, pass `x[:, t, :]`. The state has no layer or direction axis. Use [RNN](rnn.en.md) to run a full sequence through multiple layers or both directions.

## Learnable parameters

The preactivation is `x_t @ weight_ih.T + h @ weight_hh.T` plus `bias_ih` and `bias_hh` when enabled. The input weight has shape `(H, I)` and the recurrent weight has shape `(H, H)`. Both biases have length H. The cell returns only the activated hidden state.

## Example

Process two samples over two steps. Unit weights give the update `relu(x_t + h)`. The second sample reaches zero on the first step and adds 4 to that zero on the second.

```python
import jittor as jt
import numpy as np
from jittor import nn

jt.flags.use_cuda = 0
cell = nn.RNNCell(1, 1, bias=False, nonlinearity="relu")
cell.weight_ih.assign(jt.ones((1, 1)))
cell.weight_hh.assign(jt.ones((1, 1)))
x = jt.array([[[1.], [-2.]], [[2.], [4.]]])
h = None
steps = []
for t in range(x.shape[0]):
    h = cell(x[t], h)
    steps.append(h)
out = jt.stack(steps, dim=0)
assert list(out.shape) == [2, 2, 1]
np.testing.assert_allclose(out.numpy()[:, :, 0], [[1, 0], [3, 4]])
print(h.numpy().tolist())
```
