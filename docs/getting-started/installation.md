# 安装 Jittor

[返回目录](index.md) · [English](installation.en.md)

下面以 Linux x86-64 和 Python 3.11 为例。请在独立的 Python 环境中执行，确保运行程序时使用同一个解释器。Jittor 首次导入会编译 C++ 代码，需要支持 OpenMP 的 C++ 编译器和可写的缓存目录。已有可用工具链时无需设置环境变量。

新环境建议使用 **Python 3.11 或更新版本**。Jittor 仍支持 Python 3.7 起的旧环境，但这些环境可能无法安装包含安全修复的依赖版本。例如，Pillow 13 和 filelock 4.3 都需要 Python 3.11 或更新版本。

## 安装核心包

本指南面向 Jittor 2.0。以下命令在新环境中从公开仓库安装主线代码，CPU 和 CUDA 共用这一步。需要 Git，已下载源码的用户直接在仓库根目录执行最后两行。

```bash
git clone --depth 1 --branch master https://github.com/Jittor/jittor.git
cd jittor
python -m pip install .
python -m jittor.selftest
```

## CPU

在 Python 里运行下面的程序，检查设备和结果。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = (jt.ones((2, 3)) + 1).sync()
assert x.location() == "cpu"
assert x.sum().item() == 12
print(jt.__version__, x.device)
```

## NVIDIA GPU (CUDA)

两种方式都需要 NVIDIA 驱动。安装核心包前，按本机情况选择一种。

- **已安装系统 CUDA 工具包**：直接使用上面的核心包。用下面两条命令检查驱动与编译器。
- **Linux 上只有驱动**：将安装命令末尾的 `.` 换成 `".[cuda12]"`，安装 CUDA 12 运行库和配套编译工具。CUDA 13.0 可选 `".[cu13]"`。包内的编译器不一定在命令行搜索路径中，可跳过下面的编译器检查，直接用 Python 验证。

```bash
nvidia-smi -L
nvcc --version
```

确认张量确实在 GPU 上：

```python
import jittor as jt

assert jt.compiler.is_cuda and jt.get_device_count() > 0
jt.flags.use_cuda = 1
x = (jt.ones((2, 3)) + 1).sync()
assert x.location() == "device"
assert x.sum().item() == 12
print(jt.__version__, x.device)
```

两个例子都应得到 12。GPU 示例先检查同步后的结果位于 CUDA 设备，再把求和结果读到主机。下一步可[训练模型](quickstart.md)。

## AMD / 海光 GPU (ROCm / HIP)

先安装设备驱动和完整的 HIP 开发工具链（`hipcc`、HIP 运行时、hipBLAS、rocPRIM 及 hipRAND 设备头文件；Python 包不内置这些系统依赖）。海光 DTK 需将 `ROCM_HOME` 指向 SDK 根目录（而非 `hip/` 子目录）。详细配置与可选算子库（MIOpen、hipFFT、rocSOLVER、RCCL）说明见 [AMD ROCm](../guides/hardware/rocm.md) 与[平台支持](../guides/hardware/platform-support.md)。

```bash
export JT_BACKEND=rocm
export ROCM_HOME="${ROCM_HOME:-${ROCM_PATH:-/opt/rocm}}"
python - <<'PYHIP'
import jittor as jt
assert jt.compiler.has_rocm and jt.get_device_count() > 0
with jt.runtime.scope(use_cuda=1, backend_fallback="error"):
    x = (jt.ones((2, 3)) + 1).sync()
    assert x.location() == "device"
    assert x.sum().item() == 12
    print(jt.__version__, x.device)
PYHIP
```

## 安装遇到问题

| 现象 | 先检查 |
| --- | --- |
| 找不到 C++ 编译器 | Linux 安装 g++ 与 OpenMP，macOS 安装 Clang 与 libomp。无管理员权限的 Linux 用户可以使用项目提供的 [jittor-gcc](https://cg.cs.tsinghua.edu.cn/jittor/assets/whl/)。 |
| `cublas.h not found` 或 `curand.h not found` | 仅有编译器不够。补齐与工具包匹配的 cuBLAS、cuRAND 开发库，或使用上面的 pip 安装选项。 |
| 能看到 GPU，找不到 nvcc | 安装 CUDA 编译器。仅在有多套工具链时，使用 `JT_BUILD_NVCC_PATH` 指定可执行文件。重启 Python。 |
| 首次导入较慢 | 等待编译结束。后续进程可复用缓存。磁盘空间不足时再调整 `JITTOR_HOME`。 |

[更多设备](../guides/hardware/platform-support.md) · [配置参考](../guides/environment.md) · [从源码开发](../development/contributing.md)
