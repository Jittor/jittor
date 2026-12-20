# jittor.all

`jittor.all(x, dim=(), keepdims=False, keepdim=None)`

<!-- implementation -->

Check whether every element of a group is true. For example, validate all fields of each sample against a constraint. If one matching element suffices, use [any](any.en.md).

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Boolean or numeric tensor. Numeric truth is determined by `x != 0`, so negative values and `NaN` count as true. |
| `dim` | int, tuple or list | `()` | One or several axes to inspect. The default empty tuple covers all entries. Negative axes are supported. |
| `keepdims` | bool | `False` | Set to `True` to retain the selected axes at length 1 for broadcasting. |
| `keepdim` | bool or None | `None` | Overrides `keepdims` when supplied with a non-`None` value. |

## Return value and boundaries

Returns a boolean `jt.Var`. For shape `(B, T, D)`, `dim=-1` gives `(B, T)` and `dim=(1, 2)` gives `(B,)`. Omitting axes returns a scalar tensor. Read that single boolean with `.item()`.

- A single false entry makes the group `False`. The logical AND of an empty group is `True`. Check its length separately when a group must contain samples.
- To check that every value is finite, use `jt.all(jt.isfinite(x))`. Applying `all` directly to numbers tests whether every entry is nonzero.
- Native `dim=()` means all axes. An explicit `dim=()` in the [torch.all](torch-all.en.md) compatibility interface preserves the input shape. Logical results are not differentiated.

## Example

Check whether every score in each row is in the closed interval from 0 to 1. Retaining the last axis lets row flags broadcast over the score table.

```python
import jittor as jt

jt.flags.use_cuda = 0
scores = jt.array([[0., 0.5, 1.], [0.2, 1.5, 0.3]])
valid = (scores >= 0.) & (scores <= 1.)
rows = jt.all(valid, dim=-1, keepdims=True).sync()
assert rows.location() == "cpu" and list(rows.shape) == [2, 1]
assert str(rows.dtype) == "bool" and rows.tolist() == [[True], [False]]
assert not jt.all(valid).item()
filtered = jt.where(rows, scores, jt.zeros_like(scores))
assert filtered.tolist() == [[0., 0.5, 1.], [0., 0., 0.]]
```
