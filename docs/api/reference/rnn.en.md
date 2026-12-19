# jittor.nn.RNN

`class jittor.nn.RNN(input_size: int, hidden_size: int, num_layers: int = 1, nonlinearity: str = 'tanh', bias: bool = True, batch_first: bool = False, dropout: float = 0, bidirectional: bool = False) -> None`

<!-- implementation -->

Read a sequence one step at a time with shared weights. Each step transforms the current input and previous hidden state separately, adds the two results and applies an activation. Use [RNNCell](rnn-cell.en.md) to control individual updates.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input_size` | int | required | Input features I per time step. Must match the last input dimension. |
| `hidden_size` | int | required | Hidden state width H per direction. |
| `num_layers` | int | `1` | Number of recurrent layers L. Each higher layer reads the sequence produced below it. |
| `nonlinearity` | str | `'tanh'` | Hidden activation, either `'tanh'` or `'relu'`. |
| `bias` | bool | `True` | Add separate biases to the input and hidden transformations. |
| `batch_first` | bool | `False` | Put the batch axis first for 3D inputs and output sequences. State axes are unchanged. |
| `dropout` | float | `0` | Drop probability between recurrent layers during training. Has no effect with one layer. |
| `bidirectional` | bool | `False` | Add an independent reverse recurrence and concatenate directions along the feature axis. |

## Inputs and output

`output, hn = layer(x, h0)`. Supply `jt.Var` inputs and states. Start with FP32. Omitting `h0` initializes every layer and direction to zero. T counts steps, B counts samples, and D is 1 for a single direction or 2 for both.

| Layout | Input x | Top-layer sequence output | Initial state h0 and final state hn |
|---|---|---|---|
| Default | `(T, B, I)` | `(T, B, D*H)` | `(L*D, B, H)` |
| `batch_first=True` | `(B, T, I)` | `(B, T, D*H)` | `(L*D, B, H)` |
| Unbatched sequence | `(T, I)` | `(T, D*H)` | `(L*D, H)` |

For zero-based layer k in a bidirectional network, state indices `2*k` and `2*k+1` hold the forward and reverse states respectively. Outputs follow the original time order. Each step contains H forward features followed by H reverse features. The top layer's final states are `hn[-2]` and `hn[-1]`.

## Learnable parameters

The first layer's `weight_ih_l0` has shape `(H, I)`. Higher input weights have shape `(H, D*H)`. Each recurrent weight such as `weight_hh_l0` has shape `(H, H)`. Both optional biases have length H. Reverse parameter names end in `_reverse`.

## Example

Accumulate positive numbers in both directions. The forward outputs are prefix sums and the reverse outputs are suffix sums. The final reverse state occurs at the first original time step, so taking just `output[-1]` misses it.

```python
import jittor as jt
import numpy as np
from jittor import nn

jt.flags.use_cuda = 0
layer = nn.RNN(1, 1, nonlinearity="relu", bias=False, bidirectional=True)
for weight in layer.parameters():
    weight.assign(jt.ones((1, 1)))
x = jt.array([[[1.]], [[2.]], [[4.]]])
output, hn = layer(x)
assert list(output.shape) == [3, 1, 2]
assert list(hn.shape) == [2, 1, 1]
np.testing.assert_allclose(output.numpy()[:, 0], [[1, 7], [3, 6], [7, 4]])
np.testing.assert_allclose(hn.numpy()[:, 0, 0], [7, 7])
print(output.numpy()[:, 0].tolist())
```
