# Core concepts

[Contents](../index.en.md) · [中文](index.md)

A Python expression can describe a computation before the runtime finishes it. This explains slow first runs, errors that surface while printing and surprising line-by-line timings.

## From an expression to a graph

```python
import jittor as jt

x = jt.array([1.0, 2.0, 3.0])
y = x * x + 1
loss = y.sum()
dx = jt.grad(loss, x)
assert loss.item() == 17
assert dx.tolist() == [2.0, 4.0, 6.0]
print(loss.item(), dx.tolist())
```

`x` is a `Var` with a shape, dtype, device and dependencies. Both inputs of the multiplication come from `x`. Adding one gives 2, 5 and 10. The sum reduces them to a scalar.

Backward starts at the loss with gradient one. Adding a constant leaves it unchanged. The two multiplication paths each contribute x, giving 2x. `jt.grad` returns a new tensor. An [optimizer](../api/optim.en.md) uses gradients to update parameters during training.

## How the layers fit together

| Layer | What happens here |
| --- | --- |
| Python frontend | Express multiplication, addition and reduction. The Torch frontend translates another API to the same core. |
| Graph and differentiation | Track dependencies and combine derivatives along paths in reverse. |
| Scheduling and compilation | Choose groups of compatible operations. Fusing the multiply and add can avoid a separate store and read of the squares. Reuse existing kernels or compile new ones on demand. |
| Device and memory | Arrange storage and execution on the chosen device. Reading results into Python with `item()` and `tolist()` requires waiting. |

## Read next

- Where work runs · [Tensor placement](device-placement.en.md) · [Inspect the runtime](runtime/runtime-introspection.en.md)
- When work runs · [Lazy execution and synchronization](runtime/pipelined-execution.en.md) · [CUDA caches](runtime/cuda-library-plan-caches.en.md)
- Comparing results · [FP32](numerics/float32-precision-policy.en.md) · [Floating-point differences](numerics/numerics-contract.en.md) · [Complex numbers](numerics/complex-dtype.en.md)
- Extending execution · [Custom operators](runtime/custom-operators.en.md) · [Triton / TileLang](runtime/external-kernels.en.md) · [Attention](runtime/efficient-attention.en.md) · [Source architecture](../development/architecture-overview.en.md)

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 2

device-placement.en
runtime/pipelined-execution.en
runtime/runtime-introspection.en
numerics/float32-precision-policy.en
numerics/numerics-contract.en
numerics/complex-dtype.en
runtime/cuda-library-plan-caches.en
runtime/efficient-attention.en
runtime/custom-operators.en
runtime/external-kernels.en
```
-->
