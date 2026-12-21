# torch.utils.data.TensorDataset

`class torch.utils.data.TensorDataset(*tensors)`

<!-- implementation -->

Pair tensors by their first dimension to build an indexable [`Dataset`](torch-dataset.en.md). A feature matrix and a label vector can share row indices so shuffling keeps each example paired with its label.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*tensors` | Tensor positional arguments | None supplied | Each tensor should have at least one dimension and the same leading size. Other dimensions and dtypes may differ. Use `TensorDataset(x, y)` or unpack an existing sequence with `TensorDataset(*fields)`. |

## Returns and shapes

The dataset stores the original tensors in the tuple `ds.tensors` without copying their data. The first tensor determines `len(ds)`. The compatibility constructor skips the length check for the remaining fields. A shorter field may fail at lookup, while extra rows in a longer field are unreachable through the default sampler. With no arguments the length is zero.

- An integer lookup `ds[i]` returns `tuple(t[i] for t in ds.tensors)`. Even a single field needs tuple unpacking, as in `(x_i,) = ds[i]`.
- For `x` of shape `(N, D)` and `y` of shape `(N,)`, one sample holds a vector of length `D` and a scalar label. Default batching in [`DataLoader`](torch-data-loader.en.md) produces a list of two tensors with shapes `(B, D)` and `(B,)`, where `B` is the actual batch size.
- With an unmodified `TensorDataset` and default collation, the compatibility layer can gather a batch of rows in one operation per field, preserving order and duplicates. A custom `collate_fn` can receive the original list of sample tuples.

Native [`jittor.dataset.TensorDataset`](tensor-dataset.en.md) requires at least one field, checks lengths at construction, returns each sample as a list and controls its own batch size. The compatibility class returns a tuple per sample and leaves batching to the loader.

## Example with paired features and labels

Select the third row followed by the first and check the order of both fields.

```python
from jittor.compat.shim import activate
activate()
import torch
from torch.utils.data import DataLoader, TensorDataset

x = torch.tensor([[2., 3.], [4., 5.], [6., 7.]], device="cpu")
y = torch.tensor([20, 40, 60], device="cpu")
ds = TensorDataset(x, y)
assert len(ds) == 3 and ds[1][0].tolist() == [4., 5.]
loader = DataLoader(ds, batch_sampler=[[2, 0]], num_workers=0)
features, labels = next(iter(loader))
assert features.sync().location() == labels.sync().location() == "cpu"
assert tuple(features.shape) == (2, 2) and tuple(labels.shape) == (2,)
assert features.tolist() == [[6., 7.], [2., 3.]]
assert labels.tolist() == [60, 20]
print(features.tolist(), labels.tolist())
```

```text
[[6.0, 7.0], [2.0, 3.0]] [60, 20]
```
