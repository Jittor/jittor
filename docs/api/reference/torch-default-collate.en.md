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
| Tensor of shape `S` | Stacks along a new axis zero to form a tensor of shape `(B, *S)`. If no input requires gradients, the output also has gradients disabled. |
| Numeric NumPy array or scalar | Applies `numpy.stack` and converts to a tensor matching the resulting NumPy dtype, with gradients disabled. |
| Python `bool`, `int` or `float` | A tensor of shape `(B,)` with dtype `torch.bool`, `torch.int64` or `torch.float64`, respectively. |
| Dictionary | Returns a dictionary by recursively batching the first sample's keys. Missing keys in later samples raise `KeyError`. Additional keys are ignored. |
| List or ordinary tuple | Returns a list of fields batched recursively by position. Unequal lengths raise `RuntimeError`. Named tuples retain their type. |
| Strings, bytes or objects with no matching rule | Returns the group of values unchanged. Custom objects may remain in a list. Provide a custom `collate_fn` if needed. |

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
