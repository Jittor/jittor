# jittor.gather

`jittor.gather(x, dim, index)`

<!-- implementation -->

Select values along one axis with an index for each output position. Different samples in a batch can read different class scores. If every row uses the same column list, [index_select](index-select.en.md) is simpler.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Input data. For scores of shape `(B, C)`, rows represent samples and columns represent classes. |
| `dim` | int | Required | Axis whose coordinate is replaced by the index. Negative axes count from the end. |
| `index` | jt.Var | Required | Integer tensor, preferably `int32` or `int64`, with values in `[0, x.shape[dim])`. A nonempty index must have the input rank. |

## Return value and indexing rules

Returns a `jt.Var` with the shape of `index` and dtype of `x`. For matrices, `dim=1` gives `out[i, j] = x[i, index[i, j]]`. With `dim=0`, `out[i, j] = x[index[i, j], j]`.

On axes other than `dim`, index lengths must be no larger than the input lengths. A shorter axis uses only the matching initial positions. The index tensor does not broadcast to the input shape. For one class per sample, turn `(B,)` labels into `(B, 1)` with `labels.unsqueeze(1)`. Restore a vector with `.squeeze(1)` after selection. An empty index gives an empty result of the same shape.

## Gradients and example

Floating-point input gradients accumulate at the indexed positions. Repeated selections add up and unselected entries receive zero. Integer indices are not differentiated. The first row below selects class 2 twice and the second selects classes 0 and 1.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 3., 5.], [2., 4., 6.]])
index = jt.array([[2, 2], [0, 1]], dtype="int32")
chosen = jt.gather(x, 1, index)
dx = jt.grad(chosen.sum(), x)
assert chosen.sync().location() == "cpu"
assert list(chosen.shape) == [2, 2]
assert chosen.tolist() == [[5., 5.], [2., 4.]]
assert dx.tolist() == [[0., 0., 2.], [1., 1., 0.]]
```
