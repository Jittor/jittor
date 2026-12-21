# torch.utils.data.Dataset

`class torch.utils.data.Dataset()`

<!-- implementation -->

Define how to look up one sample by index, for example by reading features and a label from a record. Configure order and batch size in a [`DataLoader`](torch-data-loader.en.md) so multiple loaders can share the same dataset.

## Parameters

The base constructor takes no arguments. Store records or paths in the subclass constructor. At runtime `Dataset[T]` resolves to `Dataset` and does not check the sample type.

## Returns and subclass methods

Construction returns a dataset instance. The base implementation of `__getitem__` raises `NotImplementedError` and the base class defines no `__len__`. Implement the following methods as needed.

| Method | Contract |
|---|---|
| `__getitem__(self, index)` | Return one sample. The default samplers use zero-based integer indices. See [`default_collate`](torch-default-collate.en.md) for batching tensors, tuples and dictionaries. |
| `__len__(self)` | Return the number of samples `N`. The default samplers use this to generate indices. For an unsized dataset, supply a custom `sampler` or `batch_sampler` to the loader. |
| `__getitems__(self, indices)` | Optional. During automatic batching the loader prefers this method. Return a list of samples in index order, preserving duplicates. The loader then calls `collate_fn`. |

Use `a + b` to concatenate two sized datasets in order as a `ConcatDataset`, or [`Subset`](torch-subset.en.md) to select positions. For a sequential stream, subclass `torch.utils.data.IterableDataset` and implement `__iter__`.

## Native dataset conventions

Native [`jittor.dataset.Dataset`](dataset.en.md) uses `set_attrs` to configure batching and counts batches in its base length method. The compatibility class has no `set_attrs`. Here `len(ds)` should count samples and `len(loader)` counts batches.

## Example with three records and two batches

Each record holds an integer and its square. Both fields retain a batch dimension even when only one record remains.

```python
from jittor.compat.shim import activate
activate()
import torch
from torch.utils.data import Dataset, DataLoader


class Squares(Dataset):
    def __init__(self, values):
        self.values = values

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        x = self.values[index]
        return {"x": x, "square": x * x}


ds = Squares([2, 3, 4])
loader = DataLoader(ds, batch_size=2, num_workers=0)
assert len(ds) == 3 and len(loader) == 2
assert ds[1] == {"x": 3, "square": 9}
batches = list(loader)
assert all(b["square"].sync().location() == "cpu" for b in batches)
result = [(b["x"].tolist(), b["square"].tolist()) for b in batches]
assert result == [([2, 3], [4, 9]), ([4], [16])]
print(result)
```

```text
[([2, 3], [4, 9]), ([4], [16])]
```
