# jittor.prod

`jittor.prod(x: Var, dim: int, keepdims: bool=False)`

<!-- implementation -->

Multiply the elements along selected axes, producing one product per group. For instance, combine several scale factors into an overall multiplier. For a running product at every step, use `jt.cumprod(x, dim)`.

## Parameters

| Name | Type | Default | Description |
|---|---|---|---|
| `x` | jt.Var | Required | Tensor of factors. Long products can overflow or underflow. |
| `dim` | int | Required for one axis | Axis to multiply over. Negative indices count from the end. Omitting the axis selects the global overload. |
| `keepdims` | bool | `False` | Remove reduced axes by default or keep them at length 1 with `True`. Also accepts `keepdim`. |

## Return value and overloads

Returns a `jt.Var`. `jt.prod(x)` gives the scalar product of all elements. The multi-axis overload `jt.prod(x, dims=(1, 2))` reduces `(B, M, N)` to `(B,)` or `(B, 1, 1)` with retained axes. The default `dims=()` means all axes. A bit-mask overload also accepts `dims_mask` and `keepdims_mask`.

An empty product equals 1. For strictly positive factors, if only the logarithm of the product is needed, use `jt.sum(x.log(), dim)` to avoid losing tiny values when multiplying before taking the logarithm.

## Gradients and zeros

For real inputs, the derivative of the product with respect to each factor is the product of the other factors in the group. A single zero can receive a nonzero gradient. With two or more zeros, all first derivatives in the group are zero. Dividing the product by each factor fails at zero.

## Example

The rows contain zero, one and two zero entries respectively. Check the products and the gradient of their sum.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([[2., 3., 4.], [2., 0., 4.], [0., 0., 4.]])
products = jt.prod(x, dim=1, keepdims=True)
dx = jt.grad(products.sum(), x)
assert products.sync().location() == "cpu" and list(products.shape) == [3, 1]
assert products.tolist() == [[24.], [0.], [0.]]
assert dx.tolist() == [[12., 8., 6.], [0., 8., 0.], [0., 0., 0.]]
```
