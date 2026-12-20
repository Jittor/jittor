# torch.utils.data.random_split

`torch.utils.data.random_split(dataset, lengths, generator=None)`

<!-- implementation -->

Permute all dataset positions once and divide the permutation into disjoint parts of the requested lengths. The function operates on positions alone. It does not read labels, stratify by class or group records by user.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `dataset` | Sized, indexable dataset or sequence | Required | `len(dataset)` should give the sample count `N`. Native [`jittor.dataset.Dataset`](dataset.en.md) counts batches in the base class, so passing it directly may split only a prefix of the samples. |
| `lengths` | Sequence of counts or fractions | Required | Supply integer sample counts summing to `N`, or fractions in `[0, 1]` summing to `1`. |
| `generator` | torch.Generator or None | `None` | Passed to `torch.randperm` to generate the permutation. Omit to use the default random state, which you can seed with `torch.manual_seed`. |

## Returns and rounding

Returns a list of [`Subset`](torch-subset.en.md) objects in the order of `lengths`. Each subset holds the same source in `.dataset` and its assigned positions in `.indices`. Save these index lists and rebuild the subsets with `Subset` to reuse an exact split across runs.

1. A nonempty sequence is interpreted as fractions if its sum `s` satisfies both `math.isclose(s, 1)` and `s <= 1`. Thus `[1]` selects the entire dataset. Each part starts with `floor(N * fraction)` samples. Distribute leftovers one by one in round-robin order, starting at the first part. Each part that remains empty triggers a warning.
2. Other sequences specify sample counts. An incorrect total raises `ValueError`. Even with a correct total, floating-point counts such as `[7.0, 3.0]` raise `TypeError`. The compatibility layer explicitly rejects negative integer lengths with `ValueError`.

## Example with a reproducible split and a remainder

For ten records, rounding down the shares `[0.33, 0.33, 0.34]` gives `[3, 3, 3]`. The first part receives the extra record. Compare indices using two fresh generators with the same seed. Reusing one generator advances its state.

```python
from jittor.compat.shim import activate
activate()
import torch
from torch.utils.data import random_split

records = torch.tensor([10, 11, 12, 13, 14, 15, 16, 17, 18, 19], device="cpu")
assert records.sync().location() == "cpu"
fractions = [0.33, 0.33, 0.34]
parts = random_split(records, fractions, generator=torch.Generator().manual_seed(7))
again = random_split(records, fractions, generator=torch.Generator().manual_seed(7))
assert [p.indices for p in parts] == [p.indices for p in again]
assert sorted(i for p in parts for i in p.indices) == list(range(10))
sizes = [len(p) for p in parts]
assert sizes == [4, 3, 3]
print(sizes)
```

```text
[4, 3, 3]
```
