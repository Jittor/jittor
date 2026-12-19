# AMD ROCm

[返回目录](../index.md) · [English](rocm.en.md)

部分支持。ROCm 通过 HIP 编译面向 AMD GPU 的内核。先安装与显卡匹配的 ROCm SDK，并确认当前用户可以访问 GPU。需要 MIOpen 卷积或 RCCL 集合通信的程序无法直接使用这两项集成。

## 检查编译器和库

1. 默认 SDK 目录为 `/opt/rocm`。自定义安装只需设置 `ROCM_HOME`。已有的 `ROCM_PATH` 或 `HIP_PATH` 也可以使用，优先级依次降低。
2. 检查 SDK 下的 `bin/hipcc`、头文件和共享库。遇到 `hipcc is unavailable` 时先检查文件位置与执行权限。
3. 先用小张量检查输出位置和数值，再测试模型所需的反向传播。依赖 NVIDIA 专用库的扩展需要移植。

多种后端共存时，在导入前设置 `JT_BACKEND=rocm`。确认 `jt.compiler.has_rocm` 为真，且 `jt.get_device_count()` 大于零。创建张量前用 `jt.flags.use_rocm = 1` 启用设备。对输出张量 `y` 调用 `y.sync()`，在用 `item()` 或 `numpy()` 读取数值前检查 `y.location() == "device"`，确认输出已存入设备内存。
