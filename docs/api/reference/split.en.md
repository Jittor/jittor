# jittor.split

`jittor.split(d, split_size, dim=0)`

<!-- implementation -->

Take consecutive slices along one axis. Pass an integer for a known block length or list each length for feature groups of different widths. If you know the desired number of pieces, see [chunk](chunk.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `d` | jt.Var | Required | Tensor to split, with at least one axis. |
| `split_size` | int, list or tuple | Required | An integer specifies the desired length per block. A sequence gives nonnegative lengths whose sum must equal the selected axis length. |
| `dim` | int | `0` | Axis to split. Use `0` for a typical batch axis or `-1` for the final axis. |

## Return value and boundaries

Returns a tuple of `jt.Var` slices in input order. Each keeps the input rank and all other axis lengths. Use [concat](concat.en.md) along the same axis to reconstruct the input. Slices can share storage with the input. Copy them before independent edits.

- Splitting length 7 with `split_size=3` gives lengths `3, 3, 1`. The final slice has no padding.
- Explicit lengths `[2, 0, 5]` preserve an empty middle slice. An incorrect sum raises `ValueError`.
- A nonnegative integer applied to a length-zero axis gives one empty slice. For a nonempty axis use a positive block length. An invalid axis raises `ValueError`.

## Gradients and example

Backpropagation places gradients from each slice in the corresponding positions. Here the first two columns and the last column have different coefficients. The unused middle column contributes nothing to the loss.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 2., 3., 4.], [5., 6., 7., 8.]])
first, middle, last = jt.split(x, [2, 1, 1], dim=-1)
dx = jt.grad(first.sum() * 2 + last.sum() * 3, x)
assert first.sync().location() == "cpu"
assert first.tolist() == [[1., 2.], [5., 6.]]
assert middle.tolist() == [[3.], [7.]]
assert last.tolist() == [[4.], [8.]]
assert dx.tolist() == [[2., 2., 0., 3.], [2., 2., 0., 3.]]
assert [p.shape[1] for p in jt.split(x, 3, dim=1)] == [3, 1]
```
