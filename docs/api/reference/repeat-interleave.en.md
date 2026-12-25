# jittor.repeat_interleave

`jittor.repeat_interleave(x, repeats=None, dim=None, output_size=None)`

<!-- implementation -->

Repeat items consecutively along one axis. Expand samples by individual counts or generate group IDs from group sizes. To tile a whole block, use [repeat](repeat.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Source data when `repeats` is supplied. Otherwise a one-dimensional `int32` or `int64` tensor of counts. |
| `repeats` | int, integer sequence, integer jt.Var or None | `None` | One shared count or a nonnegative count per position on the selected axis. `None` selects group ID generation. |
| `dim` | int or None | `None` | In data mode, omit to flatten first or specify an axis to repeat whole slices. Negative axes are accepted. Must be `None` for group IDs. |
| `output_size` | int or None | `None` | Length of the repeated axis. It must equal the sum of the counts across positions. Inferred when omitted. |

## Return value and boundaries

Returns a `jt.Var`. With `dim` specified, other axes stay unchanged. A uniform count `r` on an axis of length `L` gives length `L * r`. Positions with zero count are skipped. Omitting `dim` gives a vector.

Passing only `counts` returns a vector of indices with the same dtype. Index `i` occurs `counts[i]` times in a row. For example, `[2, 0, 1]` gives `[0, 0, 2]`. Negative counts and incorrect `output_size` values cause errors. Inferring the length from tensor counts can require synchronization.

## Gradients and example

Each row receives the sum of its output row gradients. Skipped rows receive zero. Discrete counts are not differentiated. Use the same counts to produce repeated samples and the corresponding source row numbers.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 2.], [3., 4.], [5., 6.]])
counts = jt.array([2, 0, 1], dtype="int32")
rows = jt.repeat_interleave(x, counts, dim=0, output_size=3)
dx = jt.grad(rows.sum(), x)
assert rows.sync().location() == "cpu"
assert rows.tolist() == [[1., 2.], [1., 2.], [5., 6.]]
assert jt.repeat_interleave(counts).tolist() == [0, 0, 2]
assert dx.tolist() == [[2., 2.], [0., 0.], [1., 1.]]
```
