# 使用限制与替代方案

[返回目录](index.md) · [English](known-limitations.en.md)

按遇到的现象查找。选择硬件前请看[平台支持](hardware/platform-support.md)。

| 现象 | 可能原因 | 建议 |
| --- | --- | --- |
| 从 NumPy 读入后精度变化 | 默认配置可能将 64 位数值转为 32 位 | 构造时明确给出 dtype，检查结果的 `dtype`，尤其注意大整数索引。 |
| 广播加法比预期慢 | 例如给每行加一个偏置时，内核需要把输出位置换算成偏置下标。形状和内存布局都会影响耗时。 | 用[性能分析](../performance/profiling.md)定位开销。若同一视图重复使用，对比一次连续化的总耗时和峰值内存。不要直接复制成完整矩阵。 |
| 第一次执行很慢 | 新形状或类型可能触发编译或算法选择 | 分别记录首次耗时和预热后的[稳定耗时](../performance/benchmarking.md)。 |
| 释放变量后显存占用仍高 | 内存池会保留已释放的块，也可能仍有张量被引用 | 区分[使用量与保留量](../performance/memory-optimization.md)，检查保存损失的列表。 |
| 复数反向传播或高阶梯度失败 | 支持范围取决于算子、设备和导数阶数 | 查[复数运算](../notes/numerics/complex-dtype.md)，分别检查前向和所需阶数的梯度。 |
| 已有 Torch 扩展加载失败 | 二进制依赖 PyTorch 的运行库 | 用[兼容头文件](../compatibility/cpp-extensions.md)重新编译可移植的源码。 |

如果仍无法定位，请按[调试指南](debugging.md)缩小输入并记录设备、形状、类型和完整报错。
