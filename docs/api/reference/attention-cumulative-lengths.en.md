# jittor.nn.attention.cumulative_sequence_lengths

`jittor.nn.attention.cumulative_sequence_lengths(lengths, device=None, tensor_factory=None)`

<!-- implementation -->

Convert individual sequence lengths into cumulative boundaries starting at zero. With sequences packed back to back, sequence i occupies the interval `[offsets[i], offsets[i+1])`. For existing slice descriptions, call [sequence_lengths](attention-lengths.en.md) first.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `lengths` | iterable of nonnegative integers | required | Token count of each sequence in packing order. Negative lengths raise `ValueError`. |
| `device` | device descriptor or None | `None` | Passed only to a custom factory. Without `tensor_factory`, native creation follows the active device settings. This argument alone cannot change placement. |
| `tensor_factory` | callable or None | `None` | Defaults to `jt.array`. A custom factory should accept `factory(values, dtype="int32", device=device)`, where values is a list of cumulative boundaries. |

## Return value and caching

For B sequences, the default result is an `int32` `jt.Var` of shape `(B+1,)`. It starts at zero and ends at the total token count. An empty sequence gives two equal boundaries. An empty batch yields `[0]`. Offsets count tokens. Before calling variable-length attention, check that the last boundary matches the packed token count and that the total fits in `int32`.

With a custom factory, the function returns the factory's result directly. Results are cached by lengths, device and factory identity. Repeated calls can return the same object. Treat it as read-only metadata and copy before making in-place changes.

## Example

The second sequence is empty, so the second and third boundaries both equal 2. The last two tokens belong to the third sequence.

```python
import jittor as jt
from jittor.nn import attention

jt.flags.use_cuda = 0
lengths = (2, 0, 2)
offsets = attention.cumulative_sequence_lengths(lengths)
assert offsets.sync().location() == "cpu" and str(offsets.dtype) == "int32"
assert tuple(offsets.shape) == (4,)
bounds = offsets.tolist()
assert bounds == [0, 2, 2, 4]
tokens = [10, 11, 20, 21]
parts = [tokens[a:b] for a, b in zip(bounds, bounds[1:])]
assert parts == [[10, 11], [], [20, 21]]
print(bounds, parts)
```
