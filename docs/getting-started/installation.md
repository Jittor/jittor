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

## 可选 CUDA 扩展

| 预编译包 | 上游内核与导入模块 | 涵盖特性 |
| --- | --- | --- |
| `jittor-flash-attn-cu12` | FlashAttention 2 (`flash_attn_jittor`) | `sm_80`/`sm_90` + PTX，全 `head_dim <= 256`、`fp16`/`bf16`、GQA、sliding window、softcap、ALiBi、`varlen`；自动接管 `import flash_attn` 与 `jt.nn.scaled_dot_product_attention` |
| `jittor-tcnn-cu12` | `NVlabs/tiny-cuda-nn v2.0` (`tcnn_jittor`) | `sm_80`/`86`/`89`/`90` + PTX，`Encoding`（`HashGrid` / `Frequency` / `SphericalHarmonics` 等）、`Network`（`FullyFusedMLP` / `CutlassMLP`）与 `NetworkWithInputEncoding` |
| `jittor-gsplat-cu12` | `nerfstudio-project/gsplat v1.5.3` (`gsplat_jittor`) | `sm_80`/`86`/`89`/`90` + PTX，`rasterization`（RGB / RGB+D / ED / SH / antialiased / `absgrad` / 任意通道）、`fully_fused_projection`、`isect_tiles`、`rasterize_to_pixels`、`spherical_harmonics`、`quat_scale_to_covar_preci` |

按需直接安装：

```bash
python -m pip install jittor-flash-attn-cu12 jittor-tcnn-cu12 jittor-gsplat-cu12 \
  --extra-index-url https://cg.cs.tsinghua.edu.cn/jittor/assets/whl/
```

### 从源码编译 FlashAttention 2 Wheel

如需面向特定 GPU 架构（例如仅编单卡 `sm_89` / `sm_100`）、裁剪 `head_dim` 子集，或在 `aarch64` 平台上自行打包，可使用仓库提供的 [`tools/release/build_flash_attn_wheel.py`](https://github.com/Jittor/jittor/blob/master/tools/release/build_flash_attn_wheel.py)：

1. 克隆上游 FlashAttention 源码（必须带 `--recursive` 拉取 CUTLASS 子模块）：

```bash
git clone --depth 1 --branch v2.8.3 --recursive \
  https://github.com/Dao-AILab/flash-attention.git /path/to/flash-attention
```

2. 使用系统 CUDA（或环境内已装好的 `jittor[cu128]` + `jittor-nvcc-cu128`）编译并生成 `.whl`：

```bash
# 方式 A：使用系统 CUDA Toolkit（CUDA_HOME=/usr/local/cuda）
python tools/release/build_flash_attn_wheel.py \
  --fa-root /path/to/flash-attention \
  --output-dir dist/flash-attn \
  --nvcc-path "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" \
  --cuda-include "${CUDA_HOME:-/usr/local/cuda}/include" \
  --cuda-lib "${CUDA_HOME:-/usr/local/cuda}/lib64" \
  --archs 80,90 \
  --head-dims all \
  --jobs 16

# 方式 B：复用当前环境里的 jittor[cu128] + jittor-nvcc-cu128（无需系统 CUDA）
SITE=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
python tools/release/build_flash_attn_wheel.py \
  --fa-root /path/to/flash-attention \
  --output-dir dist/flash-attn \
  --nvcc-path "$SITE/jittor_nvcc/cu128/bin/nvcc" \
  --cuda-include "$SITE/nvidia/cuda_runtime/include" \
  --cuda-include "$SITE/nvidia/cuda_cccl/include" \
  --cuda-lib "$SITE/nvidia/cuda_runtime/lib" \
  --archs 80,90 \
  --head-dims all \
  --jobs 16
```

常用参数说明：
- `--archs`：单机快速编译可仅传本机 SM（如 RTX 4090 用 `--archs 89`）；多机分发传 `--archs 80,90`（脚本自动附加最高 SM 的 PTX 兼容更新架构）。
- `--head-dims`：默认 `all`（`32,64,96,128,192,256`）；如仅需常见模型维度可传 `--head-dims 64,128` 大幅缩短编译时间。
- `--build-dir`：指定持久化目录复用 `.o` 中间产物；`--ccbin` 可指定兼容的 `g++`（如系统默认 GCC 过新时）。

3. 安装并验证：

```bash
python -m pip install dist/flash-attn/jittor_flash_attn_cu12-*.whl
JT_USE_CUDA=1 python -c "import flash_attn_jittor as fa; print(fa.info())"
```

### 从源码编译 `tiny-cuda-nn` 与 `gsplat` Wheel

同样可用仓库内对应的纯 C-ABI 打包脚本从上游源码编译（同样支持 `--archs`、`--build-dir`、`--ccbin`、`--jobs`）：

```bash
# tiny-cuda-nn (v2.0)
git clone --depth 1 --branch v2.0 --recursive \
  https://github.com/NVlabs/tiny-cuda-nn.git /path/to/tiny-cuda-nn
python tools/release/build_tcnn_wheel.py \
  --tcnn-root /path/to/tiny-cuda-nn \
  --output-dir dist/tcnn \
  --nvcc-path "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" \
  --cuda-include "${CUDA_HOME:-/usr/local/cuda}/include" \
  --cuda-lib "${CUDA_HOME:-/usr/local/cuda}/lib64" \
  --archs 80,86,89,90 --jobs 16

# gsplat (v1.5.3)
git clone --depth 1 --branch v1.5.3 --recursive \
  https://github.com/nerfstudio-project/gsplat.git /path/to/gsplat
python tools/release/build_gsplat_wheel.py \
  --gsplat-root /path/to/gsplat \
  --output-dir dist/gsplat \
  --nvcc-path "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" \
  --cuda-include "${CUDA_HOME:-/usr/local/cuda}/include" \
  --cuda-lib "${CUDA_HOME:-/usr/local/cuda}/lib64" \
  --archs 80,86,89,90 --jobs 16
```

## 需要 Torch 兼容接口时

`jittor-compat` 是独立发行模块。在新建的专用环境中安装配套核心与兼容包：

```bash
# 从 PyPI 安装（正式发布后）
python -m pip install jittor jittor-compat

# 或从本仓源码安装
python -m pip install --config-settings editable_mode=compat -e .
python -m pip install -e ./compat

# 仅供需要额外 stub 的专用环境选用
jittor-torch-shim
jittor-torch-shim --check
```

兼容 wheel 将入口放在独立目录中。若同一虚拟环境还安装了真实 PyTorch，直接导入会优先使用真实 PyTorch。需要 Jittor 前端时，请在导入其他库前按[入口说明](../compatibility/torch-shim.md)显式激活，保留完整的依赖解析。接着阅读[Torch 兼容使用指南](../compatibility/torch.md)。

## 下一步

完成[快速开始](quickstart.md)后，再按[设备与驻留教程](https://github.com/Jittor/jittor/blob/master/examples/notebooks/device_placement.md)配置设备。CUDA 需要对应工具链及驱动，NPU 等后端需要各自的运行环境；CPU 示例成功不代表其它芯片或某个下游库已经通过验收。
