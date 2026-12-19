# jittor.nn.LSTMCell

`class jittor.nn.LSTMCell(input_size, hidden_size, bias=True)`

<!-- implementation -->

Update a hidden state h and a cell state c from one time step. Reading both states on every call lets you inspect memory changes or reset selected samples in a custom loop.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input_size` | int | required | Input features I per time step. Must match the last input dimension. |
| `hidden_size` | int | required | Cell state width H. Each gate also has H components. |
| `bias` | bool | `True` | Add separate biases to the input and hidden transformations. |

## Inputs and output

`h_next, c_next = cell(x_t, (h, c))`. The input `x_t` is a `jt.Var` of shape `(B, I)`, where B is the batch size. The incoming and outgoing hidden and cell states all have shape `(B, H)`. Start with FP32. Keep the batch axis even for a single sample.

Calling the cell with only `x_t` starts both states at zero. Pass both returned tensors back as one tuple in the same order on the next step. Keeping only `h_next` loses the memory carried by the cell state.

The full sequence [LSTM](lstm.en.md) returns `output, (hn, cn)`. This cell returns `(h_next, c_next)` directly, with no separate sequence output, layer axis, direction axis or projection. Collect the hidden states and call `jt.stack(steps, dim=0)` to form a sequence of shape `(T, B, H)`.

## Learnable parameters and update

`weight_ih` and `weight_hh` have shapes `(4*H, I)` and `(4*H, H)` respectively. Both optional biases have length `4*H`. The sum of the two transformations splits along the feature axis into the input gate i, forget gate f, cell candidate g and output gate o. The three gates use sigmoid and the candidate uses tanh.

The cell computes `c_next = f * c + i * g` followed by `h_next = o * tanh(c_next)`. The output gate can therefore change the visible hidden state while preserving memory for the next step.

## Example

Only the candidate reads the input. All three gates equal 0.5. The first step writes `0.5 * tanh(1)`. The second input is zero, so the cell retains half its memory.

```python
import jittor as jt
import numpy as np
from jittor import nn

jt.flags.use_cuda = 0
cell = nn.LSTMCell(1, 1, bias=False)
cell.weight_ih.assign(jt.array([[0.], [0.], [1.], [0.]]))
cell.weight_hh.assign(jt.zeros((4, 1)))
h1, c1 = cell(jt.ones((1, 1)))
h2, c2 = cell(jt.zeros((1, 1)), (h1, c1))
expected = 0.5 * np.tanh(1.0)
assert list(h2.shape) == list(c2.shape) == [1, 1]
np.testing.assert_allclose(c1.numpy(), [[expected]], rtol=1e-5)
np.testing.assert_allclose(c2.numpy(), [[expected / 2]], rtol=1e-5)
np.testing.assert_allclose(h2.numpy(), [[0.5 * np.tanh(expected / 2)]], rtol=1e-5)
print(c2.numpy().round(4).tolist())
```
