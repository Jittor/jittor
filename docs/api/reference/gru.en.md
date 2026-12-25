# jittor.nn.GRU

`class jittor.nn.GRU(input_size: int, hidden_size: int, num_layers: int = 1, bias: bool = True, batch_first: bool = False, dropout: float = 0, bidirectional: bool = False) -> None`

<!-- implementation -->

Process a sequence with gated recurrent units. The reset gate controls how the previous state contributes to a candidate, and the update gate controls how much of the previous state survives. Each layer and direction carries one hidden state.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input_size` | int | required | Input features I per time step. Must match the last input dimension. |
| `hidden_size` | int | required | Hidden state width H per direction. |
| `num_layers` | int | `1` | Number of recurrent layers L. Each higher layer reads the sequence produced below it. |
| `bias` | bool | `True` | Add separate biases to the input and hidden transformations. |
| `batch_first` | bool | `False` | Put the batch axis first for 3D inputs and output sequences. State axes are unchanged. |
| `dropout` | float | `0` | Drop probability between recurrent layers during training. Has no effect with one layer. |
| `bidirectional` | bool | `False` | Add an independent reverse recurrence and concatenate directions along the feature axis. |

## Inputs and output

`output, hn = layer(x, h0)`. Omitting `h0` gives zero initial states. Use `jt.Var` for the input and states, starting with FP32. T counts steps, B counts samples and D counts directions, either 1 or 2.

| Layout | Input x | Top-layer sequence output | States h0 and hn |
|---|---|---|---|
| Default | `(T, B, I)` | `(T, B, D*H)` | `(L*D, B, H)` |
| `batch_first=True` | `(B, T, I)` | `(B, T, D*H)` | `(L*D, B, H)` |
| Unbatched | `(T, I)` | `(T, D*H)` | `(L*D, H)` |

Bidirectional states are grouped by layer, forward before reverse. For two layers the order in `hn` is lower forward, lower reverse, upper forward, upper reverse. Each output step places forward features before reverse features on the last axis. The final reverse state of the top layer corresponds to the first original time step.

For consecutive chunks of the same batch in a unidirectional model, pass `hn` as the second argument for the next chunk and keep sample order fixed. Passing only the last step of `output` loses the lower layers' states. A bidirectional model needs future inputs, so carrying states forward through chunks cannot reproduce the full reverse pass.

## Learnable parameters

`weight_ih_l0` has shape `(3*H, I)`. Higher layers have input width `D*H`. The shape of `weight_hh_l0` is `(3*H, H)`. Both optional biases have length `3*H`. The three blocks hold reset, update and candidate parameters, in that order. Reverse parameter names end in `_reverse`. See [GRUCell](gru-cell.en.md) for one step.

## Example

The two layers start at 4 and 8. With zero weights and no bias, the update gate is 0.5 and the candidate is zero. Each step halves both states. The output sequence shows only the second layer.

```python
import jittor as jt
import numpy as np
from jittor import nn

jt.flags.use_cuda = 0
layer = nn.GRU(1, 1, num_layers=2, batch_first=True, bias=False)
for weight in layer.parameters():
    weight.assign(jt.zeros(weight.shape))
x = jt.zeros((1, 2, 1))
h0 = jt.array([[[4.]], [[8.]]])
output, hn = layer(x, h0)
assert list(output.shape) == [1, 2, 1]
assert list(hn.shape) == [2, 1, 1]
np.testing.assert_allclose(output.numpy(), [[[4.], [2.]]])
np.testing.assert_allclose(hn.numpy(), [[[1.]], [[2.]]])
print(hn.numpy().reshape(-1).tolist())
```
