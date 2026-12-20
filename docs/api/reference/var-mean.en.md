# jittor.Var.mean

`jittor.Var.mean(x, *args, **kwargs)`

<!-- implementation -->

Compute the arithmetic mean along selected axes. For image features of shape `(N, C, H, W)`, reducing height and width gives one average per channel in each sample.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `x` | jt.Var | required | Input tensor. Supplied automatically in `x.mean(...)`. |
| `*args` | axis or sequence of axes, optional bool | none | Specify reduction axes followed by whether to keep them. Omitting the axes averages all elements. |
| `**kwargs` | keyword arguments | none | Use `dim` for one axis or `dims` for several. `keepdims` defaults to `False`. |

## Return value and denominator

Returns a `jt.Var` containing each group sum divided by the number of elements in that group. Boolean inputs give the fraction of true entries. An empty slice has no defined mean and gives NaN for floating-point data.

`x.mean()` gives a scalar of shape `()` by default. For a four-dimensional input, `x.mean(dims=(2, 3))` gives `(N, C)` or `(N, C, 1, 1)` with reduced axes retained. Zero padding also contributes to the denominator. To average valid entries only, use [sum](var-sum.en.md) for the valid values and their count separately, and handle samples whose count is zero.

## Example

Compute spatial means for two channels, then subtract each channel's own mean by broadcasting.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[[1., 3.], [5., 7.]], [[2., 4.], [6., 8.]]]])
means = x.mean(dims=(2, 3), keepdims=True)
centered = x - means
assert means.sync().location() == "cpu"
assert tuple(means.shape) == (1, 2, 1, 1)
assert means.tolist() == [[[[4.]], [[5.]]]]
assert centered.mean(dims=(2, 3)).tolist() == [[0., 0.]]
assert x.mean().item() == 4.5
print(means.tolist())
```
