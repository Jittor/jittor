# jittor.zeros

`jittor.zeros(*shape, dtype='float32')`

<!-- implementation -->

Create a tensor of zeros for accumulators, biases or padding. Both `jt.zeros(2, 3)` and `jt.zeros((2, 3))` create a matrix with two rows and three columns.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `*shape` | int, integer sequence or tensor shape | Empty tuple | Supply dimensions as separate positional arguments or pass a single tuple, list or `x.shape`. Use nonnegative integer sizes. |
| `dtype` | str or Jittor cast function | `'float32'` | Output type, for example `'int32'`, `'bool'` or `jt.float64`. Boolean zeros are `False`. |

## Return value and shapes

Returns a new `jt.Var`. Shape arguments specify axis lengths. Use [array](array.en.md) to store the supplied numbers themselves as data.

| Call | Shape | Element count |
|---|---|---|
| `jt.zeros(())` | `()`, scalar | 1 |
| `jt.zeros(1)` | `(1,)`, vector | 1 |
| `jt.zeros(0, 3)` | `(0, 3)`, empty matrix | 0 |

Negative dimensions raise `RuntimeError`. You cannot infer a length with `-1` here. Supply the shape positionally and prefer an explicit keyword such as `dtype='int32'`. The native interface also recognizes a trailing type, as in `jt.zeros((2, 3), 'int32')`.

## Example

Accumulate two observations per column. `jt.zeros(x.shape)` takes only the shape and defaults to floating point. To keep the reference's integer dtype as well, use [zeros_like](zeros-like.en.md).

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([1, 4, 2], dtype="int32")
total = jt.zeros(x.shape).sync()
assert total.location() == "cpu" and str(total.dtype) == "float32"
assert total.tolist() == [0., 0., 0.]
total = total + x + jt.array([2, 1, 3])
assert total.tolist() == [3., 5., 5.]
scalar = jt.zeros(())
assert list(scalar.shape) == [] and scalar.item() == 0.
empty = jt.zeros(0, 3)
assert list(empty.shape) == [0, 3] and empty.numel() == 0
```
