# torch.utils.data.default_collate

`torch.utils.data.default_collate(batch)`

<!-- implementation -->

Combine samples field by field into one batch. [`DataLoader`](torch-data-loader.en.md) normally uses this function when automatic batching is enabled and `collate_fn` is omitted. A custom collation function can pad variable-length fields before delegating here.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `batch` | Nonempty sequence of samples | Required | Typically a list of length `B`. The first sample determines the rule, as does the first value of each nested field. Keep structures, corresponding field types and shapes consistent. An empty list raises `IndexError`. |

## Returns, shapes and dtypes

| One sample or field | Default result |
|---|---|
| Tensor of shape `S` | Stacks along a new leading axis to form `(B, *S)`. Mixed dtypes follow Torch promotion rules. |
| Numeric NumPy array or scalar | Forms a tensor with the corresponding dtype. Mixed numeric arrays follow tensor promotion rules. |
| Python `bool`, `int` or `float` | Homogeneous batches yield `torch.bool`, `torch.int64` and `torch.float64` respectively. For an integer or boolean first value, the whole batch determines the dtype. For example, `[1, 2.5]` uses the default floating dtype. |
| Mapping | Batches the first sample’s keys recursively and preserves the mapping type when possible. Missing keys raise `KeyError`. |
| Sequence | Batches each position recursively. Unequal lengths raise `RuntimeError`. Ordinary tuples and ranges become lists. Named tuples and reconstructible sequences keep their type. |
| Strings or bytes | Returns the group unchanged. |
| Unsupported objects or NumPy string and object arrays | Raises `TypeError`. Provide a custom `collate_fn` to handle these samples. |

Native [`jittor.dataset.Dataset`](dataset.en.md) typically batches small Python integers and Python floats as `int32` and `float32`, respectively. Here both default to 64 bits. For `float32` features, return each feature vector as a tensor with that dtype.

## Example comparing a vector with a list of fields

The same values in tensors produce a matrix with two rows. Python lists produce two separate fields. String labels retain sample order.

```python
from jittor.compat.shim import activate
activate()
import torch
from torch.utils.data import default_collate

samples = [
    {"x": torch.tensor([1., 2.], device="cpu"), "ids": [1, 2], "name": "a"},
    {"x": torch.tensor([3., 4.], device="cpu"), "ids": [3, 4], "name": "b"},
]
batch = default_collate(samples)
assert batch["x"].sync().location() == "cpu"
assert batch["x"].tolist() == [[1., 2.], [3., 4.]]
assert all(field.dtype == torch.int64 for field in batch["ids"])
columns = [field.tolist() for field in batch["ids"]]
assert columns == [[1, 3], [2, 4]]
assert batch["name"] == ["a", "b"]
print(batch["x"].tolist(), columns)
```

```text
[[1.0, 2.0], [3.0, 4.0]] [[1, 3], [2, 4]]
```
