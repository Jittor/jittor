# 定位 GPU 显存占用

[返回目录](index.md) · [English](memory-optimization.en.md)

先看显存是第一步就不够，还是每一步都在增长。第一种通常要减小峰值。第二种先检查列表、回调或日志是否保留了上一轮张量。

## 读取当前 GPU 的内存池

```python
import jittor as jt

jt.flags.use_cuda = 1
device = jt.current_device()

def report():
    jt.sync_all(True)
    used = jt.core.device_memory_used(device)
    reserved = jt.core.device_memory_reserved(device)
    print(round(used / 2**20, 2), round(reserved / 2**20, 2))

report()
x = jt.ones((2048, 2048), dtype="float32").sync()
assert str(x.device).startswith("cuda")
report()
del x
jt.gc()
report()
```

每行以 MiB 显示使用量和保留量。`2048 × 2048` 个 FP32 元素的数据约为 16 MiB。内存池按块分配，读数的变化还受临时缓冲影响。删除最后一个引用后，池仍可保留空闲块供下次使用。`nvidia-smi` 还包含驱动上下文和其他库的分配。

## 按症状处理

| 现象 | 先尝试 | 代价 |
| --- | --- | --- |
| 第一步就超出显存 | 减小批量或序列长度，检查[混合精度](../guides/mixed-precision.md)。 | 训练统计量或数值精度可能变化。 |
| 每步使用量都增长 | 记录损失时只保留标量，推理用 `jt.no_grad()`。 | 读取标量会等待计算，降低日志频率。 |
| 仅保留量增加 | 固定输入形状再测。用[分析工具](profiling.md)查看峰值时仍存活的张量。 | 频繁清理缓存可能增加分配开销。 |
| 优化器或权重占主导 | 多卡使用 [ZeRO-1](../guides/distributed/native-zero-optimizer.md) 或 [FSDP](../guides/distributed/native-fsdp.md)。 | 需要额外通信。 |

`jt.clean_graph()` 会截断计算图中的梯度路径。如果这次前向还要用于反向传播，不要调用它。

旧教程中的 `JT_SAVE_MEM` 会重新编译核心，启用尚未完成的显存换出实现。它不适合作为常规训练的节省显存方案。优先按上表处理，再用同一批次复测峰值和耗时。
