# jittor.nn.attention.sequence_lengths

`jittor.nn.attention.sequence_lengths(layout)`

<!-- implementation -->

Convert start and stop positions into individual sequence lengths. This is useful for extracting token counts from existing slices before building boundaries for variable-length attention. The function reads only interval metadata and leaves token data untouched.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `layout` | iterable | required | Each entry is a Python slice or a `(start, stop)` pair. Zero-based intervals include the start and exclude the stop. |

## Return value and interval rules

Returns a tuple of Python integers in input order. Each entry equals `stop - start`, so matching endpoints give zero. Empty input gives `()`.

- An omitted slice start defaults to 0. Supply a stop and either omit the step or set it to 1. The function has no underlying data from which to infer the length of `slice(3, None)`.
- Each interval must satisfy `0 <= start <= stop`. Negative indices, reversed intervals and non-unit steps raise `ValueError`.
- The function computes each length independently. It does not check for gaps, overlaps or bounds against actual data. [cumulative_sequence_lengths](attention-cumulative-lengths.en.md) gives offsets for the sequences packed back to back. Their original start positions are lost.

## Example

The source has a gap at indices 2 and 3. Select the first two tokens, three later tokens and an empty segment. Check the packed length and token order.

```python
import jittor as jt
from jittor.nn import attention

jt.flags.use_cuda = 0
layout = [slice(None, 2), (4, 7), slice(7, 7)]
lengths = attention.sequence_lengths(layout)
assert lengths == (2, 3, 0)
tokens = jt.array([10, 11, 0, 0, 20, 21, 22])
packed = jt.concat([tokens[:2], tokens[4:7]], dim=0)
assert packed.sync().location() == "cpu"
assert packed.shape[0] == sum(lengths)
assert packed.tolist() == [10, 11, 20, 21, 22]
print(lengths, packed.tolist())
```
