# jittor.dataset.DataLoader

`jittor.dataset.DataLoader(dataset: jittor.dataset.dataset.Dataset, *args, **kargs)`

<!-- implementation -->

Configure batching and sampling on an existing native [Dataset](dataset.en.md) and iterate over it directly. Calling `DataLoader(ds, batch_size=4)` is equivalent to `ds.set_attrs(batch_size=4)`. If the dataset already has the desired settings, use `for batch in ds` directly.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `dataset` | jittor.dataset.Dataset | Required | An indexed dataset that reads individual samples and provides `set_attrs`. |
| `*args` | Positional arguments | Empty tuple | Forwarded to `dataset.set_attrs`. Leave empty because the base method only accepts keywords. |
| `**kargs` | Keyword arguments | Empty dictionary | Update existing attributes by name, for example `batch_size=4`, `shuffle=True`, `drop_last=True` or `num_workers=0`. Omitted attributes keep their values. |

## Return value and scope of settings

Returns the original dataset. `loader[i]` still reads one sample. The base implementation of `len(loader)` counts batches using `total_len`. In a single process, iteration fetches samples by index, collates them and then converts NumPy arrays in the result to tensors. Set `keep_numpy_array=True` to skip the conversion.

Configuring the same dataset a second time changes the object returned by the first call. Create separate instances to keep different training and validation settings. Change options between passes because [set_attrs](dataset-set-attrs.en.md) resets existing workers.

## Common errors

- `DataLoader(ds, 4)` raises `TypeError` with the base method. Use `DataLoader(ds, batch_size=4)`.
- A plain list with just `__len__` and `__getitem__` lacks the required configuration method. To pair rows from several equal-length columns, construct a [TensorDataset](tensor-dataset.en.md) first.
- A `sampler` should yield individual indices and takes precedence over `shuffle`. The native base class has no `batch_sampler` attribute.

## Example

Keep the short final batch, then drop it by reconfiguring the same instance. Both passes start with the first sample.

```python
import jittor as jt
from jittor.dataset import DataLoader, Dataset

jt.flags.use_cuda = 0

class Scores(Dataset):
    def __getitem__(self, i):
        return 10 * (i + 1)

ds = Scores().set_attrs(total_len=5)
loader = DataLoader(ds, batch_size=2, num_workers=0)
assert loader is ds and loader[2] == 30
assert len(loader) == 3
batches = list(loader)
assert batches[0].sync().location() == "cpu"
assert [b.tolist() for b in batches] == [[10, 20], [30, 40], [50]]

full = DataLoader(ds, drop_last=True)
assert full is loader and len(loader) == 2
assert [b.tolist() for b in loader] == [[10, 20], [30, 40]]
```
