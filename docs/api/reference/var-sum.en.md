# jittor.Var.sum

`jittor.Var.sum(x, *args, **kwargs)`

<!-- implementation -->

Add elements along selected axes. For per-position losses of shape `(B, T)`, `x.sum(1)` gives one total per sample and `x.sum()` gives the total over the batch.

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `x` | jt.Var | required | Input tensor. Supplied automatically in `x.sum(...)`. |
| `*args` | axis or sequence of axes, optional bool | none | First specify the axes to reduce, then whether to keep them. Omitting axes sums all elements. |
| `**kwargs` | keyword arguments | none | Use `dim` for one axis or `dims` for several. `keepdims` defaults to `False`. |

## Return value and shape

Returns a `jt.Var`. Reduced axes disappear by default and the others retain their relative order. With `keepdims=True` each reduced axis has length one, so the result broadcasts against the input. Reducing everything gives a scalar of shape `()`. Read it with [item](var-item.en.md).

Summing a Boolean tensor counts true entries. An empty slice sums to zero. Use [mean](var-mean.en.md) for the arithmetic mean of each group.

## Example

Count valid positions in each row. Keeping the last axis gives shape `(2, 1)`. The two samples contain three valid positions in total.

```python
import jittor as jt

jt.flags.use_cuda = 0
valid = jt.array([[True, False, True], [False, True, False]])
counts = valid.sum(dim=1, keepdims=True)
total = valid.sum()
assert counts.sync().location() == "cpu"
assert tuple(counts.shape) == (2, 1) and counts.tolist() == [[2], [1]]
assert tuple(total.shape) == () and total.item() == 3
print(counts.tolist(), total.item())
```
