# jittor.nn.GRUCell

`class jittor.nn.GRUCell(input_size, hidden_size, bias=True)`

<!-- implementation -->

Use the current input and previous hidden state to compute one gated update. Call this cell in a custom loop to decide which samples continue at each step or to feed the output back into the next input.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input_size` | int | required | Input features I per time step. Must match the last input dimension. |
| `hidden_size` | int | required | Hidden state width H per sample. |
| `bias` | bool | `True` | Add separate biases to the input and hidden transformations. |

## Inputs and output

`h_next = cell(x_t, h)`. The input `x_t` is a `jt.Var` of shape `(B, I)`, where B is the batch size. The previous and returned states both have shape `(B, H)`. Start with FP32. Omitting the second argument starts from zero. Pass `h_next` explicitly to subsequent steps.

The second argument is one tensor. There is no separate cell state, layer axis or direction axis. To reuse one layer and direction from a batched [GRU](gru.en.md) final state `hn`, index the first axis. For example, `hn[-2]` selects the forward state of the top bidirectional layer.

## Learnable parameters and update

`weight_ih` has shape `(3*H, I)` and `weight_hh` has shape `(3*H, H)`. Both optional biases have length `3*H`. Transform the input and hidden state separately, including their respective biases. Split each result along the feature axis into reset, update and candidate blocks, denoted by `(ir, iz, inew)` and `(hr, hz, hnew)`.

- The reset gate is `r = sigmoid(ir + hr)` and the update gate is `z = sigmoid(iz + hz)`.
- The candidate is `n = tanh(inew + r * hnew)`. The reset gate scales the candidate block after the hidden transformation.
- The new state is `h_next = n + z * (h - n)`. Values of the update gate closer to 1 preserve more of the old state.

## Example

Both gate inputs are zero, giving gate values of 0.5. The candidate is `tanh(-1 + 0.5 * 2) = 0`, so the new state keeps half the old value.

```python
import jittor as jt
import numpy as np
from jittor import nn

jt.flags.use_cuda = 0
cell = nn.GRUCell(1, 1, bias=False)
cell.weight_ih.assign(jt.array([[0.], [0.], [1.]]))
cell.weight_hh.assign(jt.array([[0.], [0.], [2.]]))
x = jt.array([[-1.]])
h = jt.array([[1.]])
h_next = cell(x, h)
assert list(h_next.shape) == [1, 1]
np.testing.assert_allclose(h_next.numpy(), [[0.5]], atol=1e-6)
print(h_next.numpy().tolist())
```
