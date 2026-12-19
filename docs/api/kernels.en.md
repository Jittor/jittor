# jittor.kernels

[Contents](index.en.md) · [中文](kernels.md)

Connect external kernels to the graph.

## Output storage and launches

Choose [TensorSpec](reference/tensor-spec.en.md) when your kernel writes a new tensor. Use [triton_call](reference/triton-call.en.md) to specify which arguments receive the outputs and how many programs to launch.

| Task | API | What to check |
|---|---|---|
| Write a new output | `TensorSpec` | Write every valid element. |
| Start from existing values | `InitializedOutput` | Supply a contiguous source. The launch writes to a fresh copy. |
| Reuse an inference buffer | `BoundOutput` | Supply contiguous CUDA storage and disable gradient recording. |
| Repeat a fixed inference launch | `prepare_triton_call` | Keep the device, shapes, scalar arguments and grid consistent with the prepared plan. |

Follow the [biased ReLU tutorial](../tutorials/triton_bias_relu.en.md) for a forward pass and both input gradients. See the [external kernel guide](../notes/runtime/external-kernels.en.md) for Triton and TileLang installation options.

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 1

reference/tensor-spec.en
reference/triton-call.en
```
-->

:::{apilist} jittor.kernels
:::
