# jittor.grad

`jittor.grad(loss, targets, retain_graph=True)`

<!-- implementation -->

Differentiate a quantity with respect to inputs, model parameters or intermediate tensors. Use `jt.grad(loss, x)` to inspect one gradient or `dx, dw = jt.grad(loss, [x, w])` to get several in one backward pass. The function returns gradient tensors and leaves parameter values unchanged.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `loss` | jt.Var | Required | Floating-point quantity to differentiate. For a tensor with multiple elements, each element starts with a gradient of one. |
| `targets` | jt.Var, list or tuple | Required | Tensors to differentiate with respect to. Each must be a floating-point or complex `jt.Var`. Pass the objects used to compute `loss`. Recreating a tensor with equal values cannot recover the dependency. |
| `retain_graph` | bool | `True` | Keep the graph for reuse. On the last backward pass for this forward computation, set it to `False` to allow unused intermediate nodes to be released. |

## Return value and shape

| Call | Result | Shape |
|---|---|---|
| `jt.grad(loss, x)` | A single `jt.Var` | Same as `x` |
| `jt.grad(loss, [x])` | A list of length one | The first element has the shape of `x` |
| `jt.grad(loss, (x, w))` | A list `[dx, dw]` in input order | Shapes of `x` and `w` respectively |

The backward pass applies the chain rule along the dependencies of the forward computation. Contributions from multiple uses of a tensor add up. For example, when a weight of shape `(1,)` broadcasts across a batch, contributions from all samples accumulate at that one position. To train parameters, you can pass the loss directly to an [optimizer](../optim.en.md) with `step(loss)`.

## Differentiating multiple outputs

Suppose `scores` contains one score for each of `N` samples.

- `jt.grad(scores, w)` differentiates the sum of scores with respect to `w`, just like using `scores.sum()`.
- `jt.grad(scores.mean(), w)` scales each contribution by `1 / N`. Using a mean keeps a shorter final batch from scaling the gradient solely because it has fewer samples.
- `jt.grad((scores * v).sum(), w)` weights the scores by `v`. When `v` has the same shape as `scores` and is independent of `w`, this computes a vector–Jacobian product. To isolate one score, set its weight to one and all other weights to zero.

For the derivative of every output with respect to every input, see `jittor.autograd.functional.jacobian` in [automatic differentiation](../autograd.en.md). Passing all outputs directly to `jt.grad` sums the contributions across the output dimensions.

## Example

The same weight `w = [2]` multiplies `1` and `3`. The two scores contribute `1` and `3` to the gradient with respect to the weight. Their sum is `4`, their mean is `2`, and giving the second score half weight yields `1 + 0.5 × 3 = 2.5`. The first two calls retain the graph and the final call allows it to be released.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([1.0, 3.0])
w = jt.array([2.0])
scores = x * w
dx, dw = jt.grad(scores, [x, w])
dw_mean = jt.grad(scores.mean(), w)
weights = jt.array([1.0, 0.5])
dw_weighted = jt.grad((scores * weights).sum(), w, retain_graph=False)

assert dx.sync().location() == "cpu"
assert dx.tolist() == [2.0, 2.0]
assert list(dw.shape) == [1]
assert dw.item() == 4.0
assert dw_mean.item() == 2.0
assert dw_weighted.item() == 2.5
print(dx.tolist(), dw.item(), dw_mean.item(), dw_weighted.item())
```

The program prints the input gradient followed by the three weight gradients.

```text
[2.0, 2.0] 4.0 2.0 2.5
```

## Common questions

**Why is a gradient zero?** The derivative of `x - x` really is zero. A missing differentiable path from a target to the loss gives a warning and a zero tensor by default. To raise an error for missing gradients, call `jt.grad` inside `with jt.runtime.scope(missing_grad_error=1):`. Check the forward pass for `detach()`, `stop_grad()`, `jt.no_grad()` or a conversion to NumPy followed by a new [jt.array](array.en.md).

**Why did my second backward pass report a released graph?** Keep the graph from the first call onward or repeat the forward pass. If you need first derivatives for several parameters, request them together in one list.

**How do I take a second derivative?** For operations that support higher derivatives, compute `g = jt.grad(loss, x)` and then `jt.grad(g.sum(), x)`. For a vector `x` this sums the derivatives of the gradient components. Retaining the graph cannot supply higher-order rules for an operation that only supports first derivatives.
