# jittor.chunk

`jittor.chunk(x, chunks, dim=0)`

<!-- implementation -->

Split a tensor into consecutive pieces along one axis. Use this to process a batch in parts or separate equally wide feature groups on the last axis. `chunks` gives a requested count and the actual count may be smaller.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Input tensor with at least one axis. |
| `chunks` | int | Required | Requested number of pieces. Supply a positive integer. |
| `dim` | int | `0` | Axis to split. Negative indices are allowed. Out-of-range indices raise `IndexError`. |

## Return value and actual count

The native CPU path returns a list of tensors in input order. Each preserves the selected axis and the sizes of the other axes. For an axis of length `L > 0`, round `L / chunks` up to obtain the chunk length. Take consecutive slices of this length with a possibly shorter final slice.

| `L` | `chunks` | Piece lengths |
|---|---|---|
| 8 | 3 | `3, 3, 2` |
| 5 | 4 | `2, 2, 1` |
| 2 | 4 | `1, 1` |
| 0 | 4 | `0, 0, 0, 0` |

An empty axis gives the requested number of empty pieces. For a nonempty axis, check the actual count before unpacking. For exact control over piece counts and lengths, pass a list of lengths to [split](split.en.md). Pieces may share storage with the input.

## Gradients and example

Each gradient returns to the corresponding slice. Requesting four chunks of five samples gives three pieces. Weight their sums by 1, 2 and 3 and inspect the gradient to check the boundaries.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([1., 2., 3., 4., 5.])
parts = jt.chunk(x, 4)
assert len(parts) == 3
loss = parts[0].sum() + 2 * parts[1].sum() + 3 * parts[2].sum()
dx = jt.grad(loss, x)
assert loss.sync().location() == "cpu" and loss.item() == 32.
assert [part.tolist() for part in parts] == [[1., 2.], [3., 4.], [5.]]
assert dx.tolist() == [1., 1., 2., 2., 3.]
```
