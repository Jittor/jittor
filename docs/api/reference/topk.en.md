# jittor.topk

`jittor.topk(input, k, dim=None, largest=True, sorted=True)`

<!-- implementation -->

Select the largest or smallest `k` values along an axis together with their positions on the original axis. For classification, the first result gives candidate scores and the second gives class IDs.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `input` | jt.Var | Required | Source tensor, for example class scores of shape `(B, C)`. |
| `k` | int | Required | Number of entries per group, normally between zero and the selected axis length inclusive. Booleans and floats raise `TypeError`. |
| `dim` | int or None | `None` | Select along the last axis by default. Negative axes count from the end. |
| `largest` | bool | `True` | Select the largest values by default or the smallest with `False`. |
| `sorted` | bool | `True` | By default return the selected values in descending or ascending order respectively. Results can remain ordered with `False`, as on the current native CPU path. |

## Return value and boundaries

Returns `(values, indices)`. Values retain the input dtype. Positions are zero-based `int64` indices. For a nonscalar input, each result normally replaces the length of `dim` by `k` and keeps the other axes. With `k=1` the length-one axis remains. Avoid relying on any particular ordering for tied values.

- For nonscalar tensors, `k=0` gives two empty tensors. Selecting two entries on the last axis of shape `(0, 4)` gives `(0, 2)`. Exceeding the selected axis length raises `RuntimeError` with one native exception. An empty vector with `k=1` still returns two empty vectors.
- For a scalar, both `k=0` and `k=1` return the scalar value and a scalar index of zero. Omit `dim` or set it to `0` or `-1`. Negative `k` and values above 1 are invalid.
- Floating-point value gradients return to selected input positions. Unselected positions receive zero. Integer indices are not differentiated. For ties at the cutoff, gradients can depend on which indices were selected.

## Example

Select the two highest scores per row. Use [gather](gather.en.md) to retrieve the values by their column indices and differentiate the sum of the selected scores.

```python
import jittor as jt

jt.flags.use_cuda = 0
scores = jt.array([[1., 7., 4.], [5., 2., 9.]])
values, indices = jt.topk(scores, 2, dim=1)
ds = jt.grad(values.sum(), scores)
assert values.sync().location() == "cpu" and str(indices.dtype) == "int64"
assert values.tolist() == [[7., 4.], [9., 5.]]
assert indices.tolist() == [[1, 2], [2, 0]]
assert jt.gather(scores, 1, indices).tolist() == values.tolist()
assert ds.tolist() == [[0., 1., 1.], [1., 0., 1.]]
empty, ids = jt.topk(scores, 0)
assert list(empty.shape) == list(ids.shape) == [2, 0]
```
