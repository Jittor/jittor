# torch.utils.data.Subset

`class torch.utils.data.Subset(dataset, indices)`

<!-- implementation -->

Select samples by an ordered collection of indices. Use this to reuse a train or validation split or repeat particular samples. For randomly generated disjoint indices, use [`random_split`](torch-random-split.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `dataset` | Indexable dataset or sequence | Required | Original source. The subset holds a reference and reads samples on demand. |
| `indices` | Iterable of integer indices | Required | Source positions in subset order, with duplicates allowed. The compatibility constructor calls `list(indices)`, consuming an iterator immediately. |

## Returns and indexing rules

Returns a [`Dataset`](torch-dataset.en.md) subclass instance. Its length is `len(part.indices)`, including repeats. Editing the original list of indices leaves the subset unchanged. Editing `part.indices` changes subsequent lookups. Samples are shared, so edits to the source data remain visible.

| Lookup | Behavior |
|---|---|
| `part[i]` | Reads `part.dataset[part.indices[i]]`. A negative `i` counts from the end of the subset. The source interprets negative values inside the index list and checks source positions at lookup time. |
| `part[[i, j]]` or `part[i:j]` | Passes the mapped list of indices to the source as one key. A plain Python list as the source raises `TypeError` here. |
| `part.__getitems__([i, j])` | Used for automatic batching by [`DataLoader`](torch-data-loader.en.md). Delegates to the source's `__getitems__` when available, otherwise builds a list of individual samples. |

Native [`jittor.dataset.Dataset`](dataset.en.md) counts batches by default. If you use it as the source, select individual sample positions and check the sample count separately from the batch count.

## Example with repeated positions

The first and last positions in the subset point to the fourth source record.

```python
from jittor.compat.shim import activate
activate()
import torch
from torch.utils.data import DataLoader, Subset

source = [10, 20, 30, 40]
indices = [3, 0, 3]
part = Subset(source, indices)
indices[0] = 2
assert len(part) == 3 and part[0] == part[-1] == 40
source[0] = 15
loader = DataLoader(part, batch_size=3, num_workers=0)
batch = next(iter(loader))
assert batch.sync().location() == "cpu"
assert batch.tolist() == [40, 15, 40]
print(batch.tolist())
```

```text
[40, 15, 40]
```
