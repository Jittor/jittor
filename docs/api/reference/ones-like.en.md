# jittor.ones_like

`jittor.ones_like(x)`

<!-- implementation -->

Create ones matching the shape and dtype of an existing tensor. For instance, initialize one weight per score so that each position retains its original contribution to a weighted sum.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Reference tensor. The result uses `x.shape` and `x.dtype` independently of the original element values. |

## Return value and dtype

Returns a new `jt.Var`. Floating-point references give floating-point ones, integer references give integer ones and boolean references give `True`. A scalar produces a rank-zero scalar and an empty tensor keeps its empty shape.

The function calls [ones](ones.en.md) in the device context of the reference. Native `jt.ones_like` accepts only `x`. Passing `dtype` or `device` raises `TypeError`. To create floating-point weights for integer inputs, use `jt.full_like(x, 1, dtype='float32')` as described in [full_like](full-like.en.md).

## Common pitfall

Using an existing boolean mask as the reference produces an all-true mask. Even previously false entries become true in the result. Use `x.clone()` to preserve the original pattern of true and false values. Creating ones leaves `x` unchanged.

## Example

Build equal weights for integer scores and check the weighted sum. Then use an existing mask to create a new mask with all entries valid.

```python
import jittor as jt

jt.flags.use_cuda = 0
scores = jt.array([4, 0, 7], dtype="int32")
weights = jt.ones_like(scores).sync()
assert weights.location() == "cpu"
assert str(weights.dtype) == "int32" and weights.tolist() == [1, 1, 1]
assert (scores * weights).sum().item() == 11
mask = scores > 0
all_valid = jt.ones_like(mask)
assert str(all_valid.dtype) == "bool"
assert all_valid.tolist() == [True, True, True]
assert mask.tolist() == [True, False, True]
```
