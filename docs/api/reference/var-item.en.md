# jittor.Var.item

`jittor.Var.item()`

<!-- implementation -->

Read a tensor with exactly one element as a Python scalar. Use the value to log a loss, format output or decide whether to exit a loop early.

## Parameters

This method takes no arguments.

## Element count and return type

Requires `x.numel() == 1`. Shapes `()`, `(1,)` and `(1, 1)` all qualify. Empty tensors and tensors with multiple elements raise an error. To read a particular value, index first, as in `scores[0, 1].item()`. For an overall statistic, reduce first, as in `scores.mean().item()`.

| Input dtype | Python return type |
|---|---|
| Boolean | `bool` |
| Signed or unsigned integer | `int` |
| Floating point, including `float16` and `bfloat16` | `float` |
| `complex64`, `complex128` | `complex` |

## Reading values and differentiating

The returned number is independent of the tensor’s storage and has no tensor shape or gradient history. The original tensor remains available for differentiation. When logging a loss, keep `loss` and store `loss.item()` in a separate variable. To keep the shape and obtain a NumPy dtype, use [`numpy()`](var-numpy.en.md).

Reading the value can trigger deferred computation, wait for device work and transfer the value to the host. There is no need to call [`sync()`](var-sync.en.md) first. Reading individual elements in a loop can cause repeated waits. Compute a statistic with tensor operations and read it once when possible.

## Example

Log the mean of two squared errors, then differentiate the original loss. The mean squared error is `(1 + 9) / 2 = 5`.

```python
import jittor as jt

jt.flags.use_cuda = 0
error = jt.array([1.0, 3.0])
loss = (error * error).mean()
value = loss.item()
assert type(value) is float and value == 5.0
assert jt.array([[7]]).item() == 7
grad = jt.grad(loss, error)
assert grad.sync().location() == "cpu"
assert grad.tolist() == [1.0, 3.0]
print(value, grad.tolist())
```

```text
5.0 [1.0, 3.0]
```
