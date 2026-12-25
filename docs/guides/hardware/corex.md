# 天数智芯 Corex

[返回目录](../index.md) · [English](corex.en.md)

部分支持。先确认厂商 SDK 是否已安装。Jittor 默认查找 `/usr/local/corex/bin/clang++`。如果 SDK 位于其他目录，在启动 Python 之前将 `COREX_HOME` 指向含有 `bin` 的根目录。

```python
from jittor.backends.corex import discover

info = discover()
print(info.available, info.reason)
```

`False` 时检查路径与编译器的执行权限。`True` 表示找到了编译器。部署模型前还需在目标卡上核对输出设备、数值和所用算子，尤其是自定义 CUDA 扩展。

多种后端共存时，在导入前设置 `JT_BACKEND=corex`。确认 `jt.compiler.has_corex` 为真，且 `jt.get_device_count()` 大于零。创建张量前用 `jt.flags.use_corex = 1` 启用设备。对输出张量 `y` 调用 `y.sync()`，在用 `item()` 或 `numpy()` 读取数值前检查 `y.location() == "device"`，确认输出已存入设备内存。
