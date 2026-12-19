# jittor.dataset.Dataset.set_attrs

`jittor.dataset.Dataset.set_attrs(**kw)`

<!-- implementation -->

Update one or more existing attributes on a dataset in place. A custom [Dataset](dataset.en.md) can use this method to declare its sample count during initialization. During training or evaluation, use it to adjust batch size or decide whether to keep a short final batch.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `**kw` | Keyword arguments | Empty dictionary | Attribute names and new values, for example `total_len=100`, `batch_size=8`, `shuffle=True` or `drop_last=False`. Omitted settings keep their values. |

## Return value and side effects

Returns `self` for chaining. Assignments run in argument order, followed by `reset()` to release existing workers. The next pass starts workers as needed. Even an empty call runs `reset()`. Finish the current pass before changing settings. To change `num_workers` with a pool already running, call `ds.reset()` first so the old pool shuts down using the original worker count.

## Usage notes

- Set `total_len` to a nonnegative sample count and `batch_size` to a positive integer. Changing `total_len` adjusts the index range without changing the underlying data. The base `len(ds)` computes the batch count from these values and `drop_last`.
- Each assignment checks `assert hasattr(self, key)` first. A typo normally raises `AssertionError` and leaves earlier assignments in place. Initialize custom attributes in the subclass constructor before setting them here.
- Assigning `set_attrs(seed=7)` only changes the seed attribute. Follow it with [set_epoch](dataset-set-epoch.en.md) to recreate the shuffle generator with the new seed.

## Example

Keep the short final batch at size two, then switch to size three and drop the short batch. The final sample remains accessible by index.

```python
import jittor as jt
from jittor.dataset import Dataset

jt.flags.use_cuda = 0

class Squares(Dataset):
    def __getitem__(self, i):
        return i * i

ds = Squares()
assert ds.set_attrs(total_len=5, batch_size=2) is ds
assert len(ds) == 3
assert [b.tolist() for b in ds] == [[0, 1], [4, 9], [16]]
ds.set_attrs(batch_size=3, drop_last=True)
assert len(ds) == 1 and ds[4] == 16
batch = next(iter(ds))
assert batch.sync().location() == "cpu"
assert batch.tolist() == [0, 1, 4]
```
