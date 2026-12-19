# jittor.dataset.Dataset

`class jittor.dataset.Dataset(batch_size=16, shuffle=False, drop_last=False, num_workers=0, buffer_size=512*1024*1024, stop_grad=True, keep_numpy_array=False, endless=False, collate_fn=None, worker_init_fn=None, pin_memory=False, persistent_workers=_PERSISTENT_WORKERS_UNSET, seed=1)`

<!-- implementation -->

Define how to read one sample and iterate directly over batches. In the subclass constructor, call `super().__init__()` and set the sample count `total_len`. Implement `__getitem__(self, index)` to read a sample. With five samples and a batch size of two, `ds[3]` reads the fourth sample and `for batch in ds` yields three batches.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `batch_size` | int | `16` | Positive number of samples per batch. In distributed runs this is the target global batch size across ranks. |
| `shuffle` | bool | `False` | Read indices in order by default. Set to `True` to permute them with the dataset's random generator. A configured `sampler` takes precedence. |
| `drop_last` | bool | `False` | Keep a short final batch by default. Setting this to `True` drops that batch and yields zero batches if there are fewer samples than the batch size. |
| `num_workers` | int | `0` | Load in the current process with `0`. A positive value starts that many loader processes, each handling whole batches. |
| `buffer_size` | int | `512*1024*1024` | Transfer buffer size in bytes per worker, 512 MiB by default. Allow space for a serialized batch. Each worker has its own buffer. |
| `stop_grad` | bool | `True` | Call `stop_grad()` on tensors converted from NumPy arrays. Set to `False` to differentiate floating-point inputs. Existing `jt.Var` values pass through `to_jittor` with their gradient settings intact. |
| `keep_numpy_array` | bool | `False` | Set to `True` to skip the final tensor conversion and retain the result of collation. Batching still takes place. |
| `endless` | bool | `False` | Iterate for one epoch by default. For continuous iteration, set to `True`, set a stopping condition in the loop and ensure each epoch has at least one batch. |
| `collate_fn` | callable or None | `None` | Override default collation with `collate_fn(samples)`. Receives a list of raw samples and returns a batch for `to_jittor`. Use it to pad variable-length sequences. |
| `worker_init_fn` | callable or None | `None` | Calls `worker_init_fn(worker_id)` once for each new worker after seeding. Skipped for single-process loading. |
| `pin_memory` | bool | `False` | Compatibility option. The loader uses ordinary pageable memory and reports `True` as ignored. |
| `persistent_workers` | bool or omitted | `_PERSISTENT_WORKERS_UNSET` | The internal sentinel in the signature means omitted. Workers persist by default and the attribute is `True`. Passing `False` explicitly reports an ignored option and leaves workers persistent. |
| `seed` | int | `1` | Initializes the shuffle generator and helps derive worker seeds. Use the same nonnegative seed and epoch number to reproduce the index order. |

## Return value and batch shapes

Construction returns a dataset instance. `ds[i]` calls the subclass's sample reader. Iteration gathers samples, collates matching fields and converts arrays. For an actual batch of `B` samples, the defaults produce the following results.

| Field in one sample | Result after collation and conversion |
|---|---|
| NumPy array or `jt.Var` of shape `(C, H, W)` | Stacked along a new axis to form `(B, C, H, W)`. All sample shapes must match |
| Python integer label in signed 32-bit range | `int32` tensor of shape `(B,)` |
| Python float | `float32` tensor of shape `(B,)` |
| Dictionary | Same keys with each field collated recursively |
| Tuple or list | Positions collated separately into a list of fields after default conversion. Unpack with `for x, y in ds` |

If a feature vector is a Python list such as `[1, 2]`, collation treats its positions as separate fields. For a matrix of shape `(B, 2)`, return a NumPy array of shape `(2,)` from `__getitem__`. Unequal lists are truncated to the shortest length, and unequal arrays cannot be stacked directly. Pad them in `collate_fn`.

## Attributes and methods

- `ds.set_attrs(total_len=N, batch_size=b, ...)` updates existing attributes, resets workers and returns `ds`. Set `total_len` here. The constructor does not accept that argument. Native `jittor.dataset.DataLoader(ds, batch_size=b)` also modifies and returns the same instance.
- `ds.total_len` counts samples. The base implementation of `len(ds)` counts batches from that total, using `(N + b - 1) // b` when keeping the final batch or `N // b` when dropping it. A `ds.sampler` can supply individual indices. If it changes the number of samples, inspect `ds.batch_len` after iteration starts for the actual batch count.
- `ds.set_epoch(epoch)` takes a nonnegative integer, resets workers, reseeds shuffling from `seed` and `epoch`, and returns `ds`. When order matters, use `num_workers=0` and call it before each epoch. With single-process `endless=True`, one iterator reuses the same index list.
- `ds.collate_batch(samples)` combines samples. `ds.to_jittor(batch)` recursively converts arrays. `ds.display_worker_status()` displays timing and buffer information for active workers. `ds.reset()` releases workers so the next iteration can recreate them.

## Example

Each sample has two features and a class label. Check an individual sample, inspect the final short batch and then enable `drop_last`.

```python
import numpy as np
import jittor as jt
from jittor.dataset import Dataset

jt.flags.use_cuda = 0

class Points(Dataset):
    def __init__(self):
        super().__init__(batch_size=2)
        self.set_attrs(total_len=5)

    def __getitem__(self, i):
        return np.array([i, i * i], dtype=np.float32), i % 2

points = Points()
assert points[3][0].tolist() == [3.0, 9.0]
assert points.total_len == 5 and len(points) == 3
sizes = []
for features, labels in points:
    assert features.sync().location() == "cpu"
    assert features.is_stop_grad()
    assert list(features.shape) == [labels.shape[0], 2]
    sizes.append(labels.shape[0])
assert sizes == [2, 2, 1]
assert features.tolist() == [[4.0, 16.0]]
assert labels.tolist() == [0]
points.set_attrs(drop_last=True)
assert len(points) == 2
print(sizes, len(points))
```

The program prints `[2, 2, 1] 2`. The list gives the sample count in each batch. The final number gives the batch count after dropping the short batch.

## Common questions

**Why can batches arrive out of order with shuffling off?** Multiple workers deliver batches in completion order. Seeding controls the sampled indices, but worker completion order can vary. Use `num_workers=0` to compare predictions in sample order, or return sample IDs with the data.

**Why do distributed runs repeat some samples?** The global batch size must be at least the number of ranks `W`. Each rank receives `ceil(batch_size / W)` samples. Short slices are padded with the last sample of the global batch. Keep sample IDs to exclude padding from evaluation. Even with `drop_last=True`, full batches can require padding if the batch size is indivisible by `W`. See [distributed APIs](../distributed.en.md).
