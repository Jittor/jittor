# jittor.sum

`jittor.sum(x, *args, **kwargs)`

<!-- implementation -->

Add all elements or reduce selected axes. Use this to total per-sample losses or count valid positions in a mask. The method form `x.sum(...)` uses the same reduction rules.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Tensor to sum. Boolean input counts true entries. |
| `*args` | Positional arguments | Empty tuple | Supply one axis or an axis sequence, then optionally a flag to retain reduced axes, as in `jt.sum(x, 1, True)`. |
| `**kwargs` | Keyword arguments | Empty dictionary | Use `dim` for one axis or `dims` for several. `keepdims` defaults to `False` and also accepts the spelling `keepdim`. Supply each option once. |

## Call forms and return value

Returns a `jt.Var`. Omit axes or use `dims=()` to reduce all axes. Negative indices count from the end. For input of shape `(B, T, D)`, common calls are as follows.

| Call | Output shape | Computation |
|---|---|---|
| `jt.sum(x)` | `()` | Total of all elements |
| `jt.sum(x, dim=-1)` | `(B, T)` | Feature sum per position |
| `jt.sum(x, dims=(1, 2), keepdims=True)` | `(B, 1, 1)` | Total per sample with both reduced axes retained |

The lower-level overload `jt.sum(x, dims_mask=..., keepdims_mask=...)` uses bit `i` for axis `i`. Prefer axis numbers and boolean flags for routine use.

## Dtypes and gradients

An empty sum is zero. Ordinary boolean mask sums produce `int32` counts. To avoid 32-bit overflow when summing large integers, cast the input first with `jt.sum(x.int64())`. The [torch.sum](torch-sum.en.md) compatibility interface also accepts `dtype` and `out` directly.

Each floating-point input position receives its group's incoming gradient. Use [mean](mean.en.md) to divide each contribution by the group size.

## Example

Each sample contains two pairs of features. Sum each sample, weight the totals by 1 and 2 and check that gradients broadcast within each sample.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]])
totals = jt.sum(x, dims=(1, 2), keepdims=True)
loss = (totals.reshape(-1) * jt.array([1., 2.])).sum()
dx = jt.grad(loss, x)
assert totals.sync().location() == "cpu" and list(totals.shape) == [2, 1, 1]
assert totals.tolist() == [[[10.]], [[26.]]]
assert dx.tolist() == [[[1., 1.], [1., 1.]], [[2., 2.], [2., 2.]]]
assert jt.sum(x > 5).item() == 3
```
