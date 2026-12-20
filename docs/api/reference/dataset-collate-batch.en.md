# jittor.dataset.Dataset.collate_batch

`jittor.dataset.Dataset.collate_batch(batch)`

<!-- implementation -->

Combine samples into one batch by field. Call `ds.collate_batch([ds[0], ds[1]])` directly to inspect field shapes and types. If the base dataset has a `collate_fn`, the method returns `collate_fn(batch)` directly and skips default collation.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `batch` | list | Required | List of individual samples. Default collation requires a nonempty list and dispatches on the first sample's type. Use the same field structure in each sample. |

## Return value and types

For `B` samples, a direct call to the default method produces the following results.

| Sample field | Collated result |
|---|---|
| `jt.Var` or NumPy array | Stacked on axis 0 using `jt.stack` or `np.stack`, respectively. Shapes must agree within each field. |
| PIL image | Converted to an array and stacked, preserving the original axis order. |
| Python booleans, integers or floats of the same type | NumPy array of shape `(B,)`. Booleans use `bool`, integers within signed 32-bit range use `int32` and floats use `float32`. |
| String | The original sequence of strings. |
| Dictionary | Dictionary built by recursively collating the keys of the first item. |
| Tuple or list | Fields collated recursively by position, returned as a tuple or list respectively. |

When iterating over a [Dataset](dataset.en.md), `to_jittor` then converts NumPy arrays to tensors and tuples to lists by default. Set `keep_numpy_array=True` to skip this step. Subclasses can override collation, as [TensorDataset](tensor-dataset.en.md) does.

## Variable-length samples

Arrays of unequal lengths cannot stack directly. Python lists are paired with `zip`, which drops positions beyond the shortest list. To keep every element, use `collate_fn` to pad sequences to the maximum length in each batch. The default method raises `IndexError` when reading the first item of an empty list and `TypeError` for unsupported field types.

## Example

Use equal-length lists for default collation. For unequal lengths, supply a custom function that pads with zeros. Call `to_jittor` separately to check that the converted tensor retains the last element of the longer sequence.

```python
import jittor as jt
import numpy as np
from jittor.dataset import Dataset

jt.flags.use_cuda = 0
ds = Dataset()
fields = ds.collate_batch([[2, 3], [5, 6]])
assert [field.tolist() for field in fields] == [[2, 5], [3, 6]]

def pad(rows):
    width = max(map(len, rows))
    out = np.zeros((len(rows), width), dtype=np.int32)
    for i, row in enumerate(rows):
        out[i, :len(row)] = row
    return out

ds.set_attrs(collate_fn=pad)
padded = ds.collate_batch([[2, 3, 4], [5, 6]])
assert isinstance(padded, np.ndarray)
assert padded.tolist() == [[2, 3, 4], [5, 6, 0]]
tensor = ds.to_jittor(padded)
assert tensor.sync().location() == "cpu"
assert tensor.tolist() == padded.tolist()
```
