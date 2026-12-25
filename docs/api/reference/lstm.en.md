# jittor.nn.LSTM

`class jittor.nn.LSTM(input_size, hidden_size, num_layers=1, bias=True, batch_first=False, dropout=0, bidirectional=False, proj_size=0)`

<!-- implementation -->

Update a hidden state h and a cell state c at each step. The hidden state feeds the next step and serves as the layer output. The cell state travels within the same layer. Use [LSTMCell](lstm-cell.en.md) to inspect or modify the cell state after every step.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input_size` | int | required | Input features I per time step. Must match the last input dimension. |
| `hidden_size` | int | required | Cell state width H. Each gate also has H components. |
| `num_layers` | int | `1` | Number of recurrent layers L. Each higher layer reads the sequence produced below it. |
| `bias` | bool | `True` | Add separate biases to the input and hidden transformations. |
| `batch_first` | bool | `False` | Put the batch axis first for 3D inputs and output sequences. State axes are unchanged. |
| `dropout` | float | `0` | Drop probability between recurrent layers during training. Has no effect with one layer. |
| `bidirectional` | bool | `False` | Add an independent reverse recurrence and concatenate directions along the feature axis. |
| `proj_size` | int | `0` | Positive values project the output and hidden state to this width. Zero disables projection. |

## Inputs and output

`output, (hn, cn) = layer(x, (h0, c0))`. Pass the initial states as one tuple, hidden state first and cell state second. Calling the layer with only `x` initializes both to zero. Start with FP32 `jt.Var` inputs and states.

T counts steps, B counts samples and D counts directions, either 1 or 2. The output width P per direction equals `proj_size` when projection is enabled and H otherwise.

| Tensor | Default | `batch_first=True` | Unbatched |
|---|---|---|---|
| Input x | `(T, B, I)` | `(B, T, I)` | `(T, I)` |
| Top-layer sequence output | `(T, B, D*P)` | `(B, T, D*P)` | `(T, D*P)` |
| Hidden states h0 and hn | `(L*D, B, P)` | `(L*D, B, P)` | `(L*D, P)` |
| Cell states c0 and cn | `(L*D, B, H)` | `(L*D, B, H)` | `(L*D, H)` |

Both bidirectional state tensors are grouped by layer. Forward and reverse states for zero-based layer k have indices `2*k` and `2*k+1`. Each output step contains forward then reverse features. To classify from both final states, concatenate `hn[-2]` and `hn[-1]` along the feature axis. The classifier then needs `2*P` input features.

## Learnable parameters

`weight_ih_l0` has shape `(4*H, I)`. Higher layers have input width `D*P`. Recurrent weights such as `weight_hh_l0` have shape `(4*H, P)`. Both optional biases have length `4*H`. The four blocks correspond to the input gate, forget gate, cell candidate and output gate. When enabled, `weight_hr_l0` has shape `(P, H)` and projects only the hidden state. Reverse parameter names end in `_reverse`.

## Example

The cell state has width 2 and the projection selects its first hidden component. Zero gate weights and no bias give forget and output gates of 0.5 and a zero candidate. The cell state halves at every step. The projected hidden state equals half the hyperbolic tangent of the first cell component.

```python
import jittor as jt
import numpy as np
from jittor import nn

jt.flags.use_cuda = 0
layer = nn.LSTM(1, 2, bias=False, proj_size=1)
layer.weight_ih_l0.assign(jt.zeros((8, 1)))
layer.weight_hh_l0.assign(jt.zeros((8, 1)))
layer.weight_hr_l0.assign(jt.array([[1., 0.]]))
x = jt.zeros((2, 1, 1))
h0 = jt.zeros((1, 1, 1))
c0 = jt.array([[[4., -4.]]])
output, (hn, cn) = layer(x, (h0, c0))
assert list(output.shape) == [2, 1, 1]
assert list(hn.shape) == [1, 1, 1] and list(cn.shape) == [1, 1, 2]
expected = 0.5 * np.tanh([2., 1.])
np.testing.assert_allclose(output.numpy()[:, 0, 0], expected, rtol=1e-5)
np.testing.assert_allclose(hn.numpy()[0, 0, 0], expected[-1], rtol=1e-5)
np.testing.assert_allclose(cn.numpy(), [[[1., -1.]]])
print(cn.numpy().tolist())
```
