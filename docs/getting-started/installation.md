# 安装

[本栏目目录](index.md) · [English](installation.en.md)

先用 CPU 跑通一个例子，再配置加速设备。Jittor 会在本机即时编译算子，因此除了 Python，还需要 C++ 编译器。当前源码的依赖声明见 [`pyproject.toml`](https://github.com/Jittor/jittor/blob/2.0-refactor/pyproject.toml)。

## Linux：准备环境

以下命令适用于 Debian/Ubuntu，使用本机的 `python3` 创建独立环境。解释器需满足源码中的版本要求；仓库维护环境使用 Python 3.11：

```bash
sudo apt install python3-dev python3-venv libomp-dev g++ build-essential
STATE="${JITTOR_LAB_ROOT:-../jittor-lab}/_state/getting-started"
python3 -m venv "$STATE/venv"
. "$STATE/venv/bin/activate"
```

macOS 需要 clang 和 OpenMP（可通过 `brew install libomp` 安装）；其它平台的验证范围见[平台支持](../guides/hardware/platform-support.md)。上面的 Linux 命令不能直接用于 Windows。

若在 Linux（`x86_64`）容器、集群或无 `sudo` 权限的机器上缺少系统 `g++` / `libgomp1`（或系统 GCC 版本过新导致 `nvcc` 拒绝编译），可直接安装 Jittor 提供的可重定位 GCC 12 wheel，无需 root 权限：

```bash
python -m pip install jittor-gcc --extra-index-url https://cg.cs.tsinghua.edu.cn/jittor/assets/whl/
```

安装后 Jittor 会自动发现环境内的 `jittor-gcc` 与其自带的 `libgomp.so.1`（也可与下面的 `jittor[cu128]`、`jittor-nvcc-cu128` 合并为一条安装命令）。如需强制指定系统编译器，设置 `JT_BUILD_CC_PATH` 即可覆盖。

## 选择安装来源

只使用已发布版本（2.0 发布到 PyPI 之前，PyPI 上仍为 1.3.x；需要本分支 2.0 实现请使用下方源码安装）：

```bash
python -m pip install jittor
```

> 依赖 1.x 原生语义的已有项目请在 2.0 发版前锁定 `python -m pip install "jittor<2"`；2.0 升级清单见[2.0 发布说明](../project/releases/2.0.md)。

阅读本分支文档并需要对应实现时，从已下载的仓库根目录安装源码：

```bash
python -m pip install --config-settings editable_mode=compat -e .
```

这两条是不同的安装方式，选择一条即可。PyPI 发布版不一定包含当前分支的全部功能。

## 验证 CPU 计算

```bash
python - <<'PYCPU'
import jittor as jt
jt.flags.use_cuda = 0
x = jt.array([1.0, 2.0, 3.0])
print((x * 2).numpy())
PYCPU
```

结果应为 `[2. 4. 6.]`。首次运行可能需要编译；若失败，先检查错误中提到的编译器、头文件或依赖。更多安装检查可运行 `python -m jittor.selftest`。

## 配置 ROCm / HIP

先安装设备驱动和完整的 HIP 开发工具链，包括 `hipcc`、HIP 运行时、hipBLAS 和 rocPRIM
的头文件与库，以及 hipRAND 设备头文件。Python 包不会安装这些系统依赖。海光 DTK 环境也应把 SDK 根目录作为
`ROCM_HOME`，而不是只指向其中的 `hip/` 子目录。

```bash
export JT_BACKEND=rocm
export ROCM_HOME="${ROCM_HOME:-${ROCM_PATH:-/opt/rocm}}"
export JITTOR_HOME="${STATE:-../jittor-lab/_state/getting-started}/rocm"
DISABLE_MULTIPROCESSING=1 python - <<'PYHIP'
import jittor as jt
assert jt.compiler.has_rocm
with jt.runtime.scope(use_cuda=1, backend_fallback="error"):
    result = (jt.array([1.0, 2.0, 3.0]) * 2).sum()
    result.sync()
    assert result.location() == "device"
    assert result.item() == 12.0
    print("HIP device computation passed")
PYHIP
```

`use_cuda` 是运行时通用的加速器开关；实际后端由 `JT_BACKEND=rocm` 选择。上面的
检查禁止 CPU 回退。缺少 HIP 运行时开发库时，配置阶段会明确报出 `libamdhip64.so`；
hipBLAS 和 rocPRIM 缺失也会直接报错。ROCm / DTK SDK 同时提供对应头文件和库时，支持可选的 MIOpen（卷积、BatchNorm、RNN 推理）、hipFFT、rocSOLVER 与 RCCL 集成，未安装可选库时原生 hipBLAS / HIP 路径仍可用；此检查不代表
可选算子库、多卡通信或任意模型已经通过验收，后端验证范围见[平台支持](../guides/hardware/platform-support.md)。

## 安装 CUDA 环境（PyPI 一键 wheel）

在 Linux（`x86_64` / `aarch64`）上，只要宿主机具备对应版本的 NVIDIA 驱动与 C++ 编译器，可直接通过 optional dependencies 从 PyPI 一键安装所需 CUDA 运行库、数学库（cuBLAS / cuDNN 9 / NCCL / cuFFT / cuRAND / cuSPARSE）与兜底 `nvcc` 编译器，无需额外安装系统 CUDA Toolkit：

| Extra | 适用场景 | 示例命令（源码安装把 `jittor` 换为 `-e .`） |
| --- | --- | --- |
| `cuda12` | CUDA 12.x 范围依赖，支持与 PyTorch 2.5+ 同环境共存 | `python -m pip install "jittor[cuda12]"` |
| `cu124` / `cu126` / `cu128` / `cu129` | 按需锁定 CUDA 12.4 / 12.6 / 12.8 / 12.9 工具链家族 | `python -m pip install "jittor[cu128]"` |
| `cu13` / `cu130` | 完整 CUDA 13.0 工具链与数学库（需要支持 CUDA 13.0 的驱动） | `python -m pip install "jittor[cu13]"` |

验证 CUDA 计算：

```bash
JT_USE_CUDA=1 python -m jittor.selftest
```

若宿主机仅支持 CUDA 12.x 驱动（或需使用对应小版本的 `nvcc 12.x`，例如老卡 SM < 7.5），可直接在安装命令中附加清华静态 wheel 源一步装齐对应 `nvcc 12.x`（支持 `cu122`/`cu124`/`cu126`/`cu128`/`cu129`）：

```bash
python -m pip install "jittor[cu128]" jittor-nvcc-cu128 --extra-index-url https://cg.cs.tsinghua.edu.cn/jittor/assets/whl/
```

也可单独运行轻量编译器安装命令 `python -m jittor_utils.install_cuda --nvcc-only --cuda 12.8`（约 45 MB，仅包含编译器，与 PyPI 运行库配合使用）。若需要显式指定本机已安装的系统 CUDA，可设置 `CUDA_HOME` 或 `JT_BUILD_NVCC_PATH`；设置 `JITTOR_CUDA_WHEEL_DISABLE=1` 可忽略环境内的 NVIDIA pip wheels。

## 预编译 CUDA 扩展与源码编译

对于常见重型 CUDA 扩展，Jittor 在清华静态 wheel 源提供了零编译、无 PyTorch 依赖的纯 C-ABI 多架构预编译 wheel（`py3-none-manylinux_2_17_x86_64`，跨 Python 3.9+ 与 Jittor 2.x 通用）：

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

如需面向特定 GPU 架构（例如仅编单卡 `sm_89` / `sm_100`）、裁剪 `head_dim` 子集，或在 `aarch64` 平台上自行打包，可使用仓库提供的 [`tools/release/build_flash_attn_wheel.py`](https://github.com/Jittor/jittor/blob/2.0-refactor/tools/release/build_flash_attn_wheel.py)：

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

`jittor-compat` 是独立发行物。在新建的专用环境中安装配套核心与兼容包：

```bash
# 从 PyPI 安装（正式发布后）
python -m pip install jittor jittor-compat

# 或从本仓源码安装
python -m pip install --config-settings editable_mode=compat -e .
python -m pip install -e ./compat

# 部署环境级 torch 入口并校验
jittor-torch-shim
jittor-torch-shim --check
```

兼容包提供 `torch` 入口。为了避免与真实 PyTorch 争用模块名，请把两种运行时放在不同环境中；配套 wheel 的核心版本要求由包元数据约束。接着阅读[Torch 兼容使用指南](../compatibility/torch.md)。

## 下一步

完成[快速开始](quickstart.md)后，再按[设备与驻留教程](https://github.com/Jittor/jittor/blob/2.0-refactor/examples/notebooks/device_placement.md)配置设备。CUDA 需要对应工具链及驱动，NPU 等后端需要各自的运行环境；CPU 示例成功不代表其它芯片或某个下游库已经通过验收。
