# jittor.array

`jittor.array(data, dtype=None)`

<!-- implementation -->

Build a `jt.Var` from Python values, NumPy data or an existing tensor. For instance, use `float32` for a matrix of features and keep large sample IDs in a separate `int64` tensor. All elements in a tensor share one dtype.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `data` | number, list, tuple, NumPy scalar or ndarray, jt.Var, or supported iterable | Required | The values to store. Rows of a nested sequence should have equal lengths. Jittor first turns a `range`, generator, `map`, `filter`, `zip` or tensor `shape` into a list, consuming iterators in full. |
| `dtype` | str, Jittor cast function, NanoString or None | `None` | Infer the type when omitted. Examples include `"float32"`, `jt.float32`, `"int64"` and `"bool"`. An explicit type requests a cast for an existing tensor. |

## Return value and shape

Returns a [jt.Var](../var.en.md). Read `x.shape` for the dimensions, `x.numel()` for the number of elements and `x.dtype` for the resulting type. With default settings, these inputs give the following results.

| `data` | Shape | Dtype | Interpretation |
|---|---|---|---|
| `3` | `()` | `int32` | A scalar with one element and zero dimensions |
| `[3]` | `(1,)` | `int32` | A one-element vector that can be indexed along axis 0 |
| `[[1, 2], [3, 4.5]]` | `(2, 2)` | `float32` | Integers and floats share a floating-point type |
| `np.zeros((2, 3), dtype=np.uint8)` | `(2, 3)` | `uint8` | Preserves the pixel type |
| `np.array([1.5], dtype=np.float64)` | `(1,)` | `float32` | Converts double precision by default |

`jt.array((2, 3))` stores two integers and has shape `(2,)`. To create a matrix of zeros with two rows and three columns, use `jt.zeros((2, 3))`. Use `x.item()` for a single value and `x.tolist()` or `x.numpy()` for a collection. Reading values waits for the required computation.

## Precision and storage

- **Large integers and double precision.** With the default `auto_convert_64_to_32` setting, NumPy `int64` and `float64` arrays become `int32` and `float32`. A Python integer scalar outside the signed 32-bit range can infer as `int64`, but placing it in a list changes the inference rules. Specify `dtype` at construction to preserve IDs or double precision. Widening later cannot recover lost bits.
- **Mixed precision.** For non-tensor inputs, `"bfloat16"` uses a `float32` intermediate. When [mixed precision](../amp.en.md) affects array creation, it can apply a further cast to floating-point results with multiple elements. Scalars and one-element tensors skip this step.
- **Copies and gradients.** Jittor copies data from NumPy by default. For an existing tensor `x`, `jt.array(x)` normally creates a new tensor that shares storage and retains a gradient path to `x`. Use `x.clone()` for independent storage, `x.detach()` to disconnect the original gradient path, or `x.detach().clone()` for both.

## Example

Check the shape of a scalar, read back large IDs exactly and differentiate a sum of squares through `jt.array(x)` with respect to the original `x`.

```python
import numpy as np
import jittor as jt

jt.flags.use_cuda = 0
scalar = jt.array(3)
vector = jt.array([3])
assert list(scalar.shape) == []
assert list(vector.shape) == [1]

ids = np.array([2**32 + 1, 2**32 + 2], dtype=np.int64)
keys = jt.array(ids, dtype="int64").sync()
assert keys.location() == "cpu"
assert str(keys.dtype) == "int64"
assert keys.tolist() == ids.tolist()

x = jt.array([[1, 2], [3, 4]], dtype="float32")
y = jt.array(x)
dx = jt.grad((y * y).sum(), x).sync()
assert dx.location() == "cpu"
assert dx.tolist() == [[2.0, 4.0], [6.0, 8.0]]
print(keys.tolist(), dx.tolist())
```

The second group of printed values equals `2 * x`.

```text
[4294967297, 4294967298] [[2.0, 4.0], [6.0, 8.0]]
```

## Common questions

**Why can't I differentiate integer features?** [jt.grad](grad.en.md) requires floating-point or complex targets. For continuous features, choose a floating-point dtype at construction and use that tensor to compute the loss. Labels and indices usually stay integers.

**Why can't I make a matrix from rows of different lengths?** Each row in a dense matrix needs the same number of columns. Pad short rows and keep their valid lengths or a mask. For equal-shaped tensors, use `jt.stack(xs, dim=0)` to add a batch dimension and preserve the gradient paths to the inputs.
