# 调试 Jittor 程序

[返回目录](index.md) · [English](debugging.en.md)

先把问题缩小到一个输入和一步计算。记录 Jittor 版本、输入的形状、数据类型和设备。CPU 上数值正确但 CUDA 上失败时，在原设备上保留相同的形状与精度。

## 定位报错的算子

Jittor 可以先构建计算图，稍后在读取结果时执行。报错指向 `item()` 时，错误也可能来自之前的运算。在可疑步骤后加 `sync()`，用局部作用域开启同步执行。

```python
import jittor as jt
import numpy as np

x = jt.array([[1.0, 2.0]])
with jt.flag_scope(sync_run=1):
    y = (x * x).sync()
    print(jt.__version__, y.shape, y.dtype, y.device)
    assert np.isfinite(y.numpy()).all()
    assert y.sum().item() == 5
```

把 `x * x` 换成可疑的计算。若中间值已出现 NaN 或无穷值，逐步向前移动检查点。找到第一处异常后检查除数、对数输入、索引范围和精度转换。诊断结束后移除额外的同步和主机读取。

| 现象 | 下一步 |
| --- | --- |
| 导入或首次编译失败 | 从第一条编译器错误开始，核对[工具链](../getting-started/installation.md)和缓存目录的写权限。 |
| 梯度不更新 | 检查参数是否参与损失计算、是否关闭求导、是否调用了优化器。使用 FP16 时检查[梯度缩放](mixed-precision.md)。 |
| 程序运行慢或卡住 | 先区分编译、计算和等待。用 [jt.profile](../performance/profiling.md) 捕获一步。分布式程序另查各进程的第一条异常。 |
| 显存不足 | 从[显存诊断](../performance/memory-optimization.md)区分单步峰值和逐步增长。 |
