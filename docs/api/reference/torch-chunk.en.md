# torch.chunk

`torch.chunk(*args, **kwargs)`

<!-- implementation -->

Partition one axis into chunks. Supply a desired count and let the function determine the chunk length from the axis size. For explicit lengths, use [`split`](torch-split.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass `input`, `chunks` and optionally `dim` in order. |
| `**kwargs` | Keyword arguments | None supplied | Accepts the names below. There are no `axis`, `out` or `dtype` options here. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Tensor to partition. Accepts `input=` and is named in [`jittor.chunk`](chunk.en.md) as `x`. |
| `chunks` | int | Required | Desired chunk count. Supply a positive integer. A nonempty axis may yield fewer chunks. |
| `dim` | int | `0` | Axis to partition. Negative axes are supported. An invalid axis raises `IndexError`. |

## Returns and partition rules

Returns a sequence of tensors in input order. The general CPU implementation returns a list. Parts preserve the input dtype, rank and sizes of other axes. Slices can share storage. Copy them before making independent changes.

For a positive axis length L, each chunk has length `ceil(L/chunks)` except for a possibly shorter final chunk. Avoid assuming the result will unpack into exactly `chunks` variables. For a zero-length axis the general implementation returns `chunks` empty slices.

| L | Requested chunks | Actual lengths |
|---|---|---|
| 10 | 3 | 4, 4, 2 |
| 6 | 4 | 2, 2, 2 |
| 2 | 4 | 1, 1 |

## Example requesting four chunks and receiving three

Each chunk takes two entries of the six-element vector, so the third chunk exhausts the input.

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([2, 4, 6, 8, 10, 12], device="cpu")
parts = torch.chunk(x, chunks=4)
assert len(parts) == 3 and all(tuple(p.shape) == (2,) for p in parts)
assert parts[0].sync().location() == "cpu"
values = [p.tolist() for p in parts]
assert values == [[2, 4], [6, 8], [10, 12]]
print(values)
```

```text
[[2, 4], [6, 8], [10, 12]]
```
