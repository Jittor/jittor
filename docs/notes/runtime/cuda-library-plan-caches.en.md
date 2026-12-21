# How CUDA libraries reuse plans

[Contents](../index.en.md) · [中文](cuda-library-plan-caches.md)

Convolutions, Fourier transforms and transposes may require algorithm selection, workspace planning or layout preparation. A new size can take longer the first time. Compatible calls on the same device can reuse plans. This differs from the on-disk JIT compilation cache.

| Observation | What to check |
| --- | --- |
| First use of each shape is slower | Shape, strides and dtype may affect selection. Warm up common combinations separately. |
| Another device still needs warmup | Plans are device-specific. Time each GPU separately and exclude initialization from steady-state samples. |
| Memory rises with changing sizes | Fix input sizes and compare [live and reserved memory](../../performance/memory-optimization.en.md). Library workspaces and plans may also consume resources. |

cuDNN caches algorithm choices or plans, cuFFT caches transform plans and cuTT transposes may reuse plans. Repeated clearing reintroduces setup costs. Report first use and steady state separately.
