# 常用设置

[使用指南](index.md) · [English](environment.en.md)

**正常安装和训练无需设置 Jittor 环境变量。** 按 [CPU 或 CUDA 快速开始](../getting-started/quickstart.md)运行即可。工具链完整时，Jittor 会查找编译器、创建缓存目录并复用已编译的内核。在程序中先选好设备，再创建模型。

## 什么时候需要改设置

| 遇到的情况 | 设置 | 改了会怎样 |
| --- | --- | --- |
| 有加速卡的机器只想构建 CPU 版本 | `JT_BACKEND=cpu` | 跳过加速器探测。若 CUDA 环境本来就能用，仅想让模型用 CPU 计算，直接在 Python 中选择 CPU 即可。 |
| 默认磁盘空间不足或不可写 | `JITTOR_HOME` | 指向可写的缓存根目录。换到空目录后需要重新编译，第一次运行会变慢。 |
| 机器装有多套 CUDA 工具包 | `JT_BUILD_NVCC_PATH` | 指定要用的 nvcc 可执行文件。没有编译器时要先安装；设置为空字符串会关闭 NVIDIA 编译器探测。 |
| 只想使用一部分 GPU | `CUDA_VISIBLE_DEVICES` | CUDA 限制并重新排列进程可见的卡。若资源由调度器分配，保留它的设置。 |
| 报错显示在实际出错的操作之后 | `JT_SYNC_RUN=1` | 每次发射后等待设备，便于定位出错操作。[计时前](../performance/benchmarking.md)应取消。 |
| 怀疑某个操作回到了 CPU | `JT_BACKEND_FALLBACK=error` | 遇到不支持并请求回退的操作时报错。同时检查同步后结果的存储位置。 |

## 临时生效与恢复

在启动 Python 前选择需要的那一项。例如在 Linux 上，下面的命令只影响这一次 CPU 自检，不改变下一次启动的环境。

```bash
JT_BACKEND=cpu python -m jittor.selftest
```

如果只想改变一段计算，可以优先使用相应的 `jt.flag_scope` 运行时选项，退出后会恢复原值。更改编译环境后要重新启动解释器。使用 Notebook 时，应在新的环境中重启内核。

[多卡启动器](distributed/distributed-training.md)会分配进程编号和通信地址，无需逐个指定。部署或调试时需要查看日志级别、特定设备选项或旧名，请查[完整配置参考](../development/runtime/environment-reference.md)。
