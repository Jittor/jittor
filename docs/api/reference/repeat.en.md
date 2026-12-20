# jittor.repeat

`jittor.repeat(x, *shape)`

<!-- implementation -->

Tile the input as a whole along each axis. Repeating `[1, 2]` twice produces `[1, 2, 1, 2]`. For `[1, 1, 2, 2]`, use [repeat_interleave](repeat-interleave.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Tensor to tile. |
| `*shape` | int, tuple or list | Repeats per axis | Nonnegative integer factors supplied separately or as one tuple or list. A factor of 1 keeps the corresponding length. |

## Return value and shapes

Returns a tiled `jt.Var`. Input sizes and repeat counts align from the right. The shorter sequence gains leading ones. Multiply the aligned input length by the repeat count to obtain each output length.

| Input shape | Repeat counts | Output shape |
|---|---|---|
| `(3,)` | `(2, 4)` | `(2, 12)` |
| `(2, 3)` | `(2,)` | `(2, 6)` |
| `(2, 3)` | `(3, 1)` | `(6, 3)` |

Native Jittor accepts fewer repeat counts than input dimensions. The output element count grows with the product of the factors. To reuse data along singleton axes, consider [expand](expand.en.md) with target lengths. Gradients from each copy accumulate at the corresponding input position.

## Example

Tile two features into two rows of three groups each. Summing all output elements gives each original feature six gradient contributions.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([1., 2.])
tiled = jt.repeat(x, 2, 3)
dx = jt.grad(tiled.sum(), x)
assert tiled.sync().location() == "cpu" and list(tiled.shape) == [2, 6]
assert tiled.tolist() == [[1., 2., 1., 2., 1., 2.]] * 2
assert dx.tolist() == [6., 6.]
```
