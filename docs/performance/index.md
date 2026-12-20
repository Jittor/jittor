# 性能与显存

[返回目录](../index.md) · [English](index.en.md)

先确定要改善的是启动时间、单步耗时、吞吐量还是显存峰值。固定模型、数据、精度和设备，确认输出和梯度正确，再调整一个因素。

| 问题 | 方法 |
| --- | --- |
| 为什么第一步很慢？ | [区分首次执行和预热后耗时](benchmarking.md) |
| 耗时集中在哪里？ | [用 jt.profile 查看算子和时间线](profiling.md) |
| 为什么显存一直上涨？ | [区分活跃张量、缓存与峰值](memory-optimization.md) |
| 优化是否有效？ | [在相同条件下比较两种实现](comparison.md) |

<!-- sphinx-only
```{toctree}
:hidden:
:maxdepth: 2

benchmarking
profiling
memory-optimization
comparison
```
-->
