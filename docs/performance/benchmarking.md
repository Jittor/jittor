# 测量运行时间

[返回目录](index.md) · [English](benchmarking.en.md)

首次运行可能包含内核编译。把首次耗时、稳定运行的中位数和模型输入形状一起报告。下面的 CPU 示例测量从提交到拿到结果的延迟。

```python
from statistics import median
from time import perf_counter
import jittor as jt

jt.flags.use_cuda = 0
x = jt.ones((256, 256)).sync()

def measure():
    start = perf_counter()
    result = (x @ x).mean()
    jt.sync_all(True)
    elapsed = (perf_counter() - start) * 1000
    assert result.item() == 256
    return elapsed

first = measure()
for _ in range(3):
    measure()
print("first (ms)", first, "median (ms)", median(measure() for _ in range(10)))
```

首次调用可能命中已有磁盘缓存。测量新环境的启动成本时，使用单独的 `JITTOR_HOME` 并包含导入时间。测 CUDA 延迟时等待设备完成。若关注吞吐量，可以在一组连续的真实训练步前后同步，用样本总数除以总秒数。
