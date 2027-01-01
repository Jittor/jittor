# torch.utils.data.DataLoader

`class torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=None, sampler=None, batch_sampler=None, num_workers=0, collate_fn=None, pin_memory=False, drop_last=False, timeout=0, worker_init_fn=None, multiprocessing_context=None, generator=None, *, prefetch_factor=None, persistent_workers=False, pin_memory_device="", in_order=True)`

<!-- implementation -->

Read individual samples or batches from a dataset. For an indexable dataset the sampler controls order and the collation function controls batch structure. Each loader holds its own settings, so training and evaluation can use different batch sizes with the same source.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `dataset` | Indexable or iterable dataset | Required | For example, a [`Dataset`](torch-dataset.en.md) subclass, [`TensorDataset`](torch-tensor-dataset.en.md) or `IterableDataset`. Default index sampling needs the sample count. |
| `batch_size` | int or None | `1` | Positive number of samples per batch. Use `None` to disable automatic batching and yield one sample at a time. |
| `shuffle` | bool or None | `None` | Visit indices in order by default. Set to `True` to reshuffle indices on each pass. |
| `sampler` | Iterable of indices or None | `None` | Supply one index at a time to reorder, repeat or skip samples. Incompatible with `shuffle=True`. |
| `batch_sampler` | Iterable of index groups or None | `None` | Supply a whole batch of indices at a time, such as `[[2, 0], [1]]`. Leave `batch_size`, `shuffle`, `sampler` and `drop_last` at their defaults. |
| `num_workers` | int | `0` | Fetch and collate on the calling thread with `0`. A positive count requests background loading, subject to platform and data constraints. |
| `collate_fn` | Callable or None | `None` | Receives a list of samples during automatic batching and defaults to [`default_collate`](torch-default-collate.en.md). With batching disabled it receives one sample and defaults to `default_convert`, which recursively converts numeric NumPy arrays and scalars to tensors. |
| `pin_memory` | bool | `False` | The loader records the setting but does not copy batches into pinned memory. |
| `drop_last` | bool | `False` | Set to `True` to discard the final incomplete batch. Incompatible with `batch_size=None`. |
| `timeout` | int or float | `0` | Seconds to wait for a background batch. A value of `0` disables the batch timeout. Serial fetching ignores this option. |
| `worker_init_fn` | Callable or None | `None` | Calls `worker_init_fn(worker_id)` on worker initialization with a zero-based ID. Skipped when `num_workers=0`. |
| `multiprocessing_context` | str, context or None | `None` | Selects a start method or context. Requires positive `num_workers` when specified. |
| `generator` | torch.Generator or None | `None` | Supplies the worker base seed and controls the built-in random sampler when provided. |
| `prefetch_factor` | int or None | `None` | Batches to prefetch per worker when background prefetch is active. Defaults to `2` for positive `num_workers`. Leave it unset for single-process loading. |
| `persistent_workers` | bool | `False` | Request process reuse between epochs. Reuse depends on the loading mode and whether the previous pass finished. |
| `pin_memory_device` | str | `""` | Deprecated. A nonempty value with `pin_memory=True` triggers a warning on iteration. |
| `in_order` | bool | `True` | Set to `False` to allow process workers to return batches in completion order. |

## Returns and batch count

Returns a separate iterable loader. Native [`jittor.dataset.DataLoader`](data-loader.en.md) calls [`dataset.set_attrs`](dataset.en.md) to modify and return the dataset itself.

- With default collation, samples of shape `(D,)` form a batch of shape `(B, D)`. The default `batch_size=1` still adds a batch axis. Setting `batch_size=None` preserves `(D,)`.
- For map-style datasets, `len(iter(loader))` reports the total batch count even after consuming batches. Given `M` sampler indices and batch size `b`, `len(loader)` is `(M + b - 1) // b` when keeping the tail and `M // b` when dropping it. With automatic batching disabled, the length is `M`.
- With a custom `batch_sampler`, `loader.batch_size` reads as `None` but automatic collation stays enabled. The batch count is `len(batch_sampler)`. An unsized sampler or stream can support iteration even when `len(loader)` raises `TypeError`.
- Incompatible sampling or batching options listed above raise `ValueError` at construction. An ordinary `IterableDataset` supplies its own order and rejects `shuffle=True`, `sampler` and `batch_sampler`. If several workers each read the same stream, partition it inside the dataset using `torch.utils.data.get_worker_info()` to avoid duplicates.

## Limits on background loading

Setting `num_workers>0` does not guarantee that many independent processes. When platform and serialization requirements are met, the default context or `"spawn"` can use isolated CPU processes. Tensors for process transport must be contiguous CPU tensors with gradients disabled. Thread and serial fallbacks fetch one batch at a time. Each worker keeps its own Python, NumPy and Torch CPU random state. Start with `num_workers=0` when debugging custom sampling, collation or gradients.

## Example with a partial batch and individual samples

Read the same records in batches of two and then individually. The last tensor in the batched pass still has a batch dimension of size one.

```python
from jittor.compat.shim import activate
activate()
import torch
from torch.utils.data import DataLoader

records = [3, 5, 8]
loader = DataLoader(records, batch_size=2, num_workers=0)
batches = list(loader)
assert len(loader) == 2
assert all(b.sync().location() == "cpu" for b in batches)
assert tuple(batches[-1].shape) == (1,)
values = [b.tolist() for b in batches]
assert values == [[3, 5], [8]]
single = DataLoader(records, batch_size=None, num_workers=0)
assert list(single) == [3, 5, 8]
print(values)
```

```text
[[3, 5], [8]]
```
