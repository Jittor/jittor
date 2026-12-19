# jittor.Var.detach

`jittor.Var.detach()`

<!-- implementation -->

Create a tensor with the same values and cut the gradient path back to the original tensor. When two branches use the same intermediate result and only one should send gradients upstream, use `x.detach()` in the other branch.

## Parameters

This method takes no arguments.

## Return value and storage

Returns a new `jt.Var` with the original shape, dtype and storage strides. Calling `jt.detach(x)` is equivalent to `x.detach()`. The original tensor and its existing gradient paths stay intact.

Both tensors share the underlying storage. Creating the new object requires no full data copy or host readback. Writing directly to shared memory affects both tensors and may invalidate values needed for backpropagation. For a host copy you can edit independently, use [`x.numpy()`](var-numpy.en.md).

## Cutting a path and freezing a tensor

With native Jittor’s default gradient settings, a detached floating-point tensor can still serve as a new starting point for differentiation. Given `d = x.detach()`, [`jt.grad(loss, d)`](grad.en.md) can compute a gradient with respect to `d` from subsequent operations. That gradient does not flow back to `x` through this path.

To treat the value as a constant on the new branch, use `x.detach().stop_grad()`. To freeze the original object, call [`x.stop_grad()`](var-stop-grad.en.md) directly. Calling `x.detach()` and discarding the result leaves subsequent uses of `x` connected to its original history.

In this release `detach_inplace()` is an alias for `start_grad()`. On a stopped floating-point tensor it enables gradient tracking. Use `detach()` for a separate branch and `stop_grad()` to freeze the current object.

## Example

Let `d = (2 * x).detach()` and compute the loss `(x * d).sum()`. Differentiation treats `x` and `d` as independent inputs. The gradient with respect to `x` is `d`, and the gradient with respect to `d` is `x`. Using `2 * x` directly would make both factors depend on `x`, giving a gradient of `4 * x` with respect to `x`.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([2.0, 3.0])
twice = 2 * x
d = twice.detach()
assert d is not twice
assert d.requires_grad and not d.is_stop_grad()
assert list(d.shape) == list(twice.shape)
dx, dd = jt.grad((x * d).sum(), [x, d])
assert dx.sync().location() == "cpu"
assert dx.tolist() == [4.0, 6.0]
assert dd.tolist() == [2.0, 3.0]
print(dx.tolist(), dd.tolist())
```

```text
[4.0, 6.0] [2.0, 3.0]
```
