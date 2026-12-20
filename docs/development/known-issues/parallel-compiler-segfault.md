# 排查编译卡住或异常退出

[返回目录](../index.md) · [English](parallel-compiler-segfault.en.md)

先确定问题发生在哪个阶段。首次导入编译核心文件，运行新形状的算子时则可能即时编译内核。两者使用的并行机制不同。

| 症状 | 优先检查 |
| --- | --- |
| 导入阶段没进度 | 检查磁盘空间、写权限和占用同一构建锁的进程。冷启动时观察编译器是否仍在工作。 |
| 首次执行某个算子时退出 | 保留失败输入、调用栈和已有缓存。用独立的缓存比较串行和并行算子编译。 |
| 仅在多个任务并发时出现 | 为不同任务指定独立缓存。不要关闭文件锁或清除其他进程正在使用的目录。 |

只改变算子编译并行度时使用 `JT_USE_PARALLEL_OP_COMPILER`。值为 0 时关闭并行算子编译，不能据此判断文件编译池的行为。详见[环境变量](../../guides/environment.md)和[JIT 缓存](../testing/jit-cache.md)。

[早期故障调查](https://github.com/Jittor/jittor/blob/7d2d4d3dd47607aea8d639d3e4d9ff5615679fc5/docs/development/known-issues/parallel-compiler-segfault.md)保留当时的复现和结论。判断当前版本时需要重新复现。
