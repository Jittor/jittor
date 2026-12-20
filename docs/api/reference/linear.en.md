# jittor.nn.Linear

`class jittor.nn.Linear(in_features, out_features, bias=True)`

<!-- implementation -->

Map the last dimension of an input to a new feature space. If each token in a sentence has 768 features and the task has ten classes per token, `nn.Linear(768, 10)` produces ten scores at every position. The batch and sequence dimensions are preserved.

All positions share the same parameters. The transformation is `y = x @ weight.T + bias`, without the addition if bias is disabled. There is no normalization into probabilities.

## Parameters

| Name | Type | Default | Meaning |
| --- | --- | --- | --- |
| `in_features` | int | required | Positive feature count per position. It must match `x.shape[-1]`, not the batch size. |
| `out_features` | int | required | Number of scores or features produced at each position. A classifier typically uses its class count. |
| `bias` | bool | `True` | Learn a separate offset for each output feature. If disabled the layer does not create a bias parameter. |

Construction creates a layer that owns the parameters. Store the layer in the model so each forward pass uses the same weights. Recreating it in the forward pass would replace learned parameters with fresh ones.

## Inputs and output

`layer(x) → jt.Var`. Given a tensor of shape `(..., in_features)`, the returned tensor has shape `(..., out_features)`. Start with FP32 inputs and weights.

| Input | Layer | Output | Meaning |
| --- | --- | --- | --- |
| `(32, 768)` | `Linear(768, 10)` | `(32, 10)` | One prediction per sample |
| `(32, 128, 768)` | `Linear(768, 10)` | `(32, 128, 10)` | One prediction per token |

If you need one label **per sentence**, select a representative vector or pool the sequence with padding masked out before the projection.

## Learnable parameters

- `weight` has shape `(out_features, in_features)`. One row corresponds to each output feature.
- `bias` has shape `(out_features,)` when enabled and is `None` otherwise.
- Weight and bias start as FP32. The initial values are uniform around zero with half-width `1 / sqrt(in_features)`. [Initialization](../init.md)

## Example: verify that positions share weights

There are three samples with five positions and four features each. Differentiate the sum of all outputs. Each input feature equals one, so each weight gets fifteen contributions of one, independent of the random initial values.

```python
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
layer = nn.Linear(4, 2, bias=False)
x = jt.ones((3, 5, 4))
y = layer(x).sync()
assert y.location() == "cpu"
assert list(y.shape) == [3, 5, 2]
assert list(layer.weight.shape) == [2, 4]
assert layer.bias is None
dw = jt.grad(y.sum(), layer.weight)
assert dw.tolist() == [[15.0] * 4, [15.0] * 4]
print(list(y.shape), dw.tolist())
```

Output:

```text
[3, 5, 2] [[15.0, 15.0, 15.0, 15.0], [15.0, 15.0, 15.0, 15.0]]
```

If the last dimension does not match, compare `x.shape[-1]` with `layer.in_features`. A tensor of shape `(3, 4, 5)` has five features in the last dimension. If the four features are actually on the middle axis, swap the axes. Reshaping alone can mix values from different positions.

## See also

Use the [functional interface](../functional.en.md) for an existing weight tensor. Follow the [classification tutorial](../../tutorials/getting_started.en.md) to optimize the weights. For a PyTorch model see the [Torch frontend](../torch-nn.en.md).
