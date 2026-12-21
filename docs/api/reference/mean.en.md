# jittor.mean

`jittor.mean(x, *args, **kwargs)`

<!-- implementation -->

Compute arithmetic means by group. For global average pooling, reduce both spatial axes together and keep batch and channels. To center entries by their group mean, retain the reduced axes for broadcasting.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Input tensor. You can cast integer observations to floating point first. The mean of a boolean input gives the fraction of true entries. |
| `*args` | Positional arguments | Empty tuple | Supply one axis or an axis sequence followed by an optional retention flag, for example `jt.mean(x, (2, 3), True)`. |
| `**kwargs` | Keyword arguments | Empty dictionary | Use `dim` for one axis or `dims` for several. `keepdims` defaults to `False`. The alias `keepdim` is accepted. |

## Overloads and output shape

Returns a `jt.Var`. Omit axes or use `dims=()` for a global mean, giving a scalar by default. On shape `(N, C, H, W)`, `dim=-1` gives `(N, C, H)`. Using `dims=(2, 3)` gives `(N, C)` with divisor `H * W`. Adding `keepdims=True` gives `(N, C, 1, 1)`.

A lower-level overload `jt.mean(x, dims_mask=..., keepdims_mask=...)` uses bit masks to select reduced and retained axes. Prefer axis numbers for ordinary calls. Cast `x` first to select a computation dtype. The [torch.mean](torch-mean.en.md) compatibility interface also offers `dtype` and `out`.

## Denominator and gradients

An empty floating-point mean is `NaN`. Each floating-point input in a nonempty group receives the incoming gradient divided by the group size. Padding zeros count toward that divisor. To average valid elements only, use [sum](sum.en.md) on valid terms, divide by the valid count and handle a zero count explicitly.

## Example

Each sample has two features. Keep the final axis for row means, subtract them directly and check the gradient of their sum.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[1., 5.], [4., 6.]])
means = jt.mean(x, dim=-1, keepdim=True)
dx = jt.grad(means.sum(), x)
assert means.sync().location() == "cpu" and list(means.shape) == [2, 1]
assert means.tolist() == [[3.], [5.]]
assert (x - means).tolist() == [[-2., 2.], [-1., 1.]]
assert dx.tolist() == [[0.5, 0.5], [0.5, 0.5]]
assert jt.mean(x).item() == 4.
```
