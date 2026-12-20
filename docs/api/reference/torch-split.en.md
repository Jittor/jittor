# torch.split

`torch.split(*args, **kwargs)`

<!-- implementation -->

Split a tensor along one axis by length. This is useful for recovering fields of different widths after concatenation. For a target number of chunks, see [`chunk`](torch-chunk.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*args` | Positional arguments | None supplied | Pass the tensor, a chunk size or sequence of sizes, then an optional axis. |
| `**kwargs` | Keyword arguments | None supplied | The first argument accepts `input=`. Use `split_size` for lengths. The current interface rejects `split_size_or_sections`, `axis` and `out`. |

## Supported options

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | Tensor | Required | Tensor to partition. In native [`jittor.split`](split.en.md) this argument is named `d`. |
| `split_size` | int, list or tuple of ints | Required | An integer gives the target length per chunk. A list or tuple gives nonnegative lengths that must sum to the selected axis size. |
| `dim` | int | `0` | Axis to split. Negative axes are supported. |

## Returns and boundary cases

Returns a tuple of tensors in input order. Each preserves dtype and rank, changing only the selected dimension. Slices can share storage with the source. Call `clone()` before modifying them independently. There is no separate `dtype` option.

- An axis of length 7 with size 3 gives chunks of lengths 3, 3 and 1. The size must be positive for a nonempty axis.
- Passing `[2, 0, 5]` retains an empty middle slice. An incorrect total raises `ValueError`.
- For an empty axis and a nonnegative integer chunk size, the general implementation returns a tuple containing one empty slice.

## Example separating five columns into three feature groups

Specify the group widths and rejoin the parts in their original order with [`cat`](torch-cat.en.md).

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([[1., 2., 3., 4., 5.], [6., 7., 8., 9., 10.]], device="cpu")
parts = torch.split(x, [2, 1, 2], dim=-1)
assert [tuple(t.shape) for t in parts] == [(2, 2), (2, 1), (2, 2)]
assert parts[1].sync().location() == "cpu" and parts[1].tolist() == [[3.], [8.]]
assert torch.cat(parts, dim=1).tolist() == x.tolist()
print(parts[1].tolist())
```

```text
[[3.0], [8.0]]
```
