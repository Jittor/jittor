# Reporting third-party library support

[Contents](../index.en.md) · [中文](downstream-scorecards.md)

Describe support in terms of a reproducible task, such as training a classifier on a specific device. Record dependency versions and required options. Separate these forms of evidence.

| Scope | Evidence |
| --- | --- |
| Import and forward | Exercise the real entry point. Specify inputs, shapes, dtypes and outputs. |
| Numerics and gradients | Match weights and inputs with an independent reference and check each required gradient. |
| Training and resume | Compare loss, updated parameters and the next step after restoring state. |
| Accelerators | Check result placement and fallback counts. Report only exercised combinations. |
| Performance | Separate first use, steady state and peak memory under matched workloads and hardware. |

The [JittorEcosystem](https://github.com/JittorEcosystem) repositories maintain library installation, adapters and detailed support tables. Provide a minimal reproducer for shared framework issues. See [benchmarking](../../performance/benchmarking.en.md) and [Ascend testing](npu-validation-templates.en.md).
