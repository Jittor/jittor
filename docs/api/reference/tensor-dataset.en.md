# jittor.dataset.TensorDataset

`class jittor.dataset.TensorDataset(*args)`

<!-- implementation -->

Pair columns already in memory along axis 0. For example, `TensorDataset(x, y)` groups features and labels under a shared sample index, keeping them aligned when shuffled. `TensorDataset` is an alias of `jittor.dataset.VarDataset`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | One or more jt.Var objects or indexable sequences | Required | Pass each column as a separate positional argument. All columns must support `len` and integer indexing and have equal lengths. Other dimensions can differ between columns. |

## Return value and shapes

Returns a dataset holding references to the original columns. `ds.total_len` is the length of the first column. `ds[i]` returns a list `[x[i], y[i]]` in argument order. For inputs of shapes `(N, D)` and `(N,)`, a batch of `B` samples contains tensors of shapes `(B, D)` and `(B,)`. A final batch with one sample retains the batch axis.

## Common pitfalls

- Missing inputs or unequal column lengths raise `ValueError` at construction. `TensorDataset([x, y])` supplies one column of length two. If a list `columns` holds several inputs, use `TensorDataset(*columns)`.
- A single column still yields a list. Unpack it with `for (x,) in ds`. Use [set_attrs](dataset-set-attrs.en.md) to configure batch size and shuffling because the constructor accepts only positional arguments.
- Iteration forces `num_workers=0`. This class also handles collation itself, bypassing the base `collate_fn`. To customize collation, implement sample access in a [Dataset](dataset.en.md) subclass.

## Example

Read three samples in batches of two. Check the second feature and label pair and the length-one axis in the final batch.

```python
import jittor as jt
from jittor.dataset import TensorDataset

jt.flags.use_cuda = 0
x = jt.array([[1., 2.], [3., 4.], [5., 6.]])
y = jt.array([0, 1, 2])
ds = TensorDataset(x, y).set_attrs(batch_size=2)
assert ds.total_len == 3 and len(ds) == 2
row, label = ds[1]
assert row.tolist() == [3., 4.] and label.item() == 1
(first_x, first_y), (last_x, last_y) = list(ds)
assert first_x.sync().location() == "cpu"
assert first_x.tolist() == [[1., 2.], [3., 4.]]
assert first_y.tolist() == [0, 1]
assert list(last_x.shape) == [1, 2] and last_x.tolist() == [[5., 6.]]
assert list(last_y.shape) == [1] and last_y.tolist() == [2]
```
