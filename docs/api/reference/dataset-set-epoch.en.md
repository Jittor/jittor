# jittor.dataset.Dataset.set_epoch

`jittor.dataset.Dataset.set_epoch(epoch)`

<!-- implementation -->

Set the epoch number before a pass to restart the index shuffle generator using the dataset's `seed` and this number. When resuming training, use the same seed, epoch, sample count and batch settings to replay the sampling indices for that epoch.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `epoch` | int or np.integer | Required | Nonnegative epoch number, starting at `0` if desired. Negative integers raise `ValueError`. Booleans, floats and other non-integers raise `TypeError`. |

## Return value and side effects

Returns the original dataset. The method resets workers, assigns `int(epoch)` to `epoch_id` and creates a new shuffle generator from `np.random.SeedSequence([seed, epoch_id])`. When workers start again, their seeds also depend on the distributed rank and worker ID.

## Replaying the sample order

- Use `shuffle=True` and keep `sampler=None`. A configured sampler determines the indices independently. This method never invokes the sampler's own `set_epoch`. In distributed runs, use the same seed and epoch on every rank to partition a common global index list.
- A normal finite pass leaves `epoch_id` unchanged. Another pass uses the advanced state of the generator. To replay an epoch from the beginning, call `set_epoch` again before starting the pass. With `endless=True`, single-process iteration reuses its index list.
- Use `num_workers=0` to compare batches in order. Multiple workers can deliver them in different orders. This method also leaves global random state used by transforms in the main process unchanged.

## Example

Read every sample ID for an epoch. Select epoch 4 again after reading another epoch to replay the original order.

```python
import jittor as jt
from jittor.dataset import Dataset

jt.flags.use_cuda = 0

class SampleIDs(Dataset):
    def __getitem__(self, i):
        return i

ds = SampleIDs(batch_size=3, shuffle=True, seed=7, num_workers=0)
ds.set_attrs(total_len=8)

def order(epoch):
    assert ds.set_epoch(epoch) is ds
    batches = list(ds)
    assert batches[0].sync().location() == "cpu"
    return [i for batch in batches for i in batch.tolist()]

original = order(4)
assert sorted(original) == list(range(8))
assert sorted(order(5)) == list(range(8))
assert order(4) == original and ds.epoch_id == 4
```
