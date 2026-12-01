# Installation

[Section contents](index.en.md) · [中文](installation.md)

Run a CPU example before configuring an accelerator. Jittor compiles operators on your machine, so it needs a C++ compiler as well as Python. See [`pyproject.toml`](https://github.com/Jittor/jittor/blob/2.0-refactor/pyproject.toml) for this checkout's dependency declarations.

## Prepare a Linux environment

These commands target Debian/Ubuntu and create an environment with the local `python3`. It must meet the source package’s Python requirement; repository maintenance uses Python 3.11:

```bash
sudo apt install python3-dev python3-venv libomp-dev g++ build-essential
STATE="${JITTOR_LAB_ROOT:-../jittor-lab}/_state/getting-started"
python3 -m venv "$STATE/venv"
. "$STATE/venv/bin/activate"
```

macOS needs clang and OpenMP (`brew install libomp`). See [platform support](../guides/hardware/platform-support.en.md) for validation coverage on other platforms. The Linux commands above do not apply directly to Windows.

On Linux (`x86_64`) machines without root access, system `g++` / `libgomp1` (such as slim containers or HPC nodes), or when the host GCC is too new for `nvcc`, install Jittor's relocatable GCC 12 wheel instead:

```bash
python -m pip install jittor-gcc --extra-index-url https://cg.cs.tsinghua.edu.cn/jittor/assets/whl/
```

Once installed in the active environment, Jittor automatically discovers `jittor-gcc` and its bundled `libgomp.so.1` (and you can combine it with `jittor[cu128]` and `jittor-nvcc-cu128` in one `pip install` command). Set `JT_BUILD_CC_PATH` to force a specific host compiler.

## Choose an installation source

To use a published release:

```bash
python -m pip install jittor
```

To use the implementation described by this branch's documentation, run this from an existing repository checkout:

```bash
python -m pip install --config-settings editable_mode=compat -e .
```

Choose one installation method. The PyPI release may not contain every feature in the current branch.

## Verify CPU computation

```bash
python - <<'PYCPU'
import jittor as jt
jt.flags.use_cuda = 0
x = jt.array([1.0, 2.0, 3.0])
print((x * 2).numpy())
PYCPU
```

The result should be `[2. 4. 6.]`. The first run may compile code. If it fails, check the compiler, headers or dependencies named in the error. For further installation checks, run `python -m jittor.selftest`.

## Install CUDA from PyPI wheels

On Linux (`x86_64` and `aarch64`), as long as the host has a compatible NVIDIA driver and C++ compiler, you can install the CUDA runtime, math libraries (cuBLAS, cuDNN 9, NCCL, cuFFT, cuRAND, cuSPARSE), and fallback `nvcc` directly from PyPI without a separate system CUDA toolkit:

| Extra | Intended use | Example command (replace `jittor` with `-e .` for a source checkout) |
| --- | --- | --- |
| `cuda12` | CUDA 12.x ranges; co-installable with PyTorch 2.5+ | `python -m pip install "jittor[cuda12]"` |
| `cu124` / `cu126` / `cu128` / `cu129` | Select CUDA 12.4 / 12.6 / 12.8 / 12.9 toolkit stacks | `python -m pip install "jittor[cu128]"` |
| `cu13` / `cu130` | Full CUDA 13.0 toolchain and math stack (requires a CUDA 13.0 driver) | `python -m pip install "jittor[cu13]"` |

Verify CUDA execution:

```bash
JT_USE_CUDA=1 python -m jittor.selftest
```

If the host driver only supports CUDA 12.x (or you need a matching `nvcc 12.x`, e.g. for SM < 7.5 GPUs), install the matching `jittor-nvcc-cu12*` wheel (`cu122`/`cu124`/`cu126`/`cu128`/`cu129`) in one command via the static wheel index:

```bash
python -m pip install "jittor[cu128]" jittor-nvcc-cu128 --extra-index-url https://cg.cs.tsinghua.edu.cn/jittor/assets/whl/
```

Alternatively, run `python -m jittor_utils.install_cuda --nvcc-only --cuda 12.8` (~45 MB compiler-only archive paired with the PyPI runtime wheels). Set `CUDA_HOME` or `JT_BUILD_NVCC_PATH` to force an explicit system CUDA toolkit, or `JITTOR_CUDA_WHEEL_DISABLE=1` to ignore pip-installed NVIDIA wheels.

For zero-compilation **FlashAttention 2** (multi-arch `sm_80` / `sm_90` + PTX fatbin supporting all `head_dim <= 256`, `fp16`/`bf16`, GQA, sliding window, softcap, ALiBi, and `varlen` forward/backward; automatically picked up by both `import flash_attn` and `jt.nn.scaled_dot_product_attention`), install the prebuilt pure C-ABI wheel (works across Python 3.9+ and Jittor 2.x):

```bash
python -m pip install jittor-flash-attn-cu12 --extra-index-url https://cg.cs.tsinghua.edu.cn/jittor/assets/whl/
```

For zero-compilation **FlashAttention 2** (multi-arch `sm_80` / `sm_90` + PTX fatbin supporting all `head_dim <= 256`, `fp16`/`bf16`, GQA, sliding window, softcap, ALiBi, and `varlen` forward/backward; automatically picked up by both `import flash_attn` and `jt.nn.scaled_dot_product_attention`), install the prebuilt pure C-ABI wheel (works across Python 3.9+ and Jittor 2.x):

```bash
python -m pip install jittor-flash-attn-cu12 --extra-index-url https://cg.cs.tsinghua.edu.cn/jittor/assets/whl/
```

## Add Torch compatibility when needed

`jittor-compat` is a separate distribution. For this checkout, install both projects from the repository root in a new dedicated environment:

```bash
python -m pip install --config-settings editable_mode=compat -e .
python -m pip install -e ./compat
```

The compatibility package provides the `torch` entry point. Keep genuine PyTorch in a separate environment because both runtimes use that module name. Matching wheels declare their core version requirements in package metadata. Continue with the [Torch compatibility guide](../compatibility/torch.en.md).

## Next

Complete the [quickstart](quickstart.en.md), then use the [device placement tutorial](https://github.com/Jittor/jittor/blob/2.0-refactor/examples/notebooks/device_placement.md) to configure a device. CUDA needs a suitable toolkit and driver; NPU and other backends need their own environments. A successful CPU example does not establish support for another chip or a downstream library.
