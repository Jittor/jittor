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

只使用已发布版本：

```bash
python -m pip install jittor
```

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

若需要零编译的 **FlashAttention 2**（覆盖 `sm_80` / `sm_90` 及 PTX，支持全部 `head_dim <= 256`、`fp16`/`bf16`、GQA、sliding window、softcap、ALiBi 与 `varlen` 训练/推理，自动接管 `import flash_attn` 与 `jt.nn.scaled_dot_product_attention`），可直接安装预编译纯 C-ABI wheel（跨 Python 3.9+ 与 Jittor 2.x 通用）：

```bash
python -m pip install jittor-flash-attn-cu12 --extra-index-url https://cg.cs.tsinghua.edu.cn/jittor/assets/whl/
```

若需要零编译的 **FlashAttention 2**（覆盖 `sm_80` / `sm_90` 及 PTX，支持全部 `head_dim <= 256`、`fp16`/`bf16`、GQA、sliding window、softcap、ALiBi 与 `varlen` 训练/推理，自动接管 `import flash_attn` 与 `jt.nn.scaled_dot_product_attention`），可直接安装预编译纯 C-ABI wheel（跨 Python 3.9+ 与 Jittor 2.x 通用）：

```bash
python -m pip install jittor-flash-attn-cu12 --extra-index-url https://cg.cs.tsinghua.edu.cn/jittor/assets/whl/
```

## 需要 Torch 兼容接口时

`jittor-compat` 是独立发行物。使用本仓源码时，在新建的专用环境中从仓库根目录同时安装两部分：

```bash
python -m pip install --config-settings editable_mode=compat -e .
python -m pip install -e ./compat
```

兼容包提供 `torch` 入口。为了避免与真实 PyTorch 争用模块名，请把两种运行时放在不同环境中；配套 wheel 的核心版本要求由包元数据约束。接着阅读[Torch 兼容使用指南](../compatibility/torch.md)。

## 下一步

完成[快速开始](quickstart.md)后，再按[设备与驻留教程](https://github.com/Jittor/jittor/blob/2.0-refactor/examples/notebooks/device_placement.md)配置设备。CUDA 需要对应工具链及驱动，NPU 等后端需要各自的运行环境；CPU 示例成功不代表其它芯片或某个下游库已经通过验收。
