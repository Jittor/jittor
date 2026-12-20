# jittor.masked_fill

`jittor.masked_fill(x, mask, value)`

<!-- implementation -->

Replace entries where a mask is true with one value and retain the others. Use this to zero padded token features or supply a common default for invalid observations. The method form is `x.masked_fill(mask, value)`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Source data tensor. |
| `mask` | jt.Var | Required | Boolean mask. `True` replaces an entry and `False` retains it. Use the input shape or a shape that broadcasts to it. |
| `value` | Number, bool or scalar jt.Var | Required | Constant for true positions. Choose a compatible value representable in the input dtype. |

## Return value and shapes

Returns a new `jt.Var` and leaves the input unchanged. A scalar fill and a mask that broadcasts to the input preserve the input shape. An input with an empty axis and a matching mask yields an empty tensor. Mixed types may cause conversion. For a specific result dtype, align the dtypes of the data and fill value first.

Mask axes align from the right. For features of shape `(B, T, D)` and padding flags of shape `(B, T)`, use `mask.unsqueeze(-1)` to obtain `(B, T, 1)` and replace every feature of each padded token. Passing the original mask can align it with unintended axes. Invert a mask marking positions to keep before using it here. To select between two sets of values, see [where](where.en.md).

## Gradients and example

With a fixed fill, retained positions pass incoming gradients to the floating-point input and replaced positions receive zero. The mask is not differentiated. Here one flag masks both features of a token. A mean after filling still counts the zeroed positions. To average only valid tokens, calculate the denominator from the valid count.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[1., 2.], [3., 4.], [5., 6.]]])
padding = jt.array([[False, True, False]])
out = jt.masked_fill(x, padding.unsqueeze(-1), 0.)
dx = jt.grad(out.sum(), x)
assert out.sync().location() == "cpu" and list(out.shape) == [1, 3, 2]
assert out.tolist() == [[[1., 2.], [0., 0.], [5., 6.]]]
assert dx.tolist() == [[[1., 1.], [0., 0.], [1., 1.]]]
assert x.tolist()[0][1] == [3., 4.]
```
