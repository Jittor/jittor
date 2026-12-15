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

To use a published release (until 2.0 is uploaded to PyPI, PyPI still serves 1.3.x; use the source checkout commands below for this branch's 2.0 implementation):

```bash
python -m pip install jittor
```

> Existing projects relying on legacy 1.x native semantics should pin `python -m pip install "jittor<2"` before 2.0 lands on PyPI; see the [Jittor 2.0 release notes](../project/releases/2.0.en.md).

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

## Configure ROCm / HIP

Install the device driver and the complete HIP development toolchain, including `hipcc`, the HIP
runtime, the hipBLAS and rocPRIM headers and libraries, and the hipRAND device headers. The Python package does not install these
system dependencies. For Hygon DTK, set `ROCM_HOME` to the SDK root, rather than its `hip/` subdirectory.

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

`use_cuda` is the runtime's general accelerator switch; `JT_BACKEND=rocm` selects the actual backend.
This check forbids CPU fallback. Configuration reports a missing HIP runtime development library as
`libamdhip64.so`; missing hipBLAS or rocPRIM dependencies also fail explicitly. When the ROCm/DTK SDK
provides the corresponding headers and libraries, optional MIOpen (convolution, batch norm, RNN inference),
hipFFT, rocSOLVER, and RCCL integrations are supported, with the native hipBLAS/HIP paths still available
when optional libraries are absent.
This check does not establish optional-library, multi-device
communication, or arbitrary-model acceptance; see [platform support](../guides/hardware/platform-support.en.md)
for the validation scope.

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

## Precompiled CUDA extensions and building from source

For heavy CUDA extensions, Jittor publishes zero-compilation, PyTorch-free pure C-ABI multi-arch wheels (`py3-none-manylinux_2_17_x86_64`, compatible across Python 3.9+ and Jittor 2.x) on the static wheel index:

| Prebuilt wheel | Upstream kernels & Python module | Highlights |
| --- | --- | --- |
| `jittor-flash-attn-cu12` | FlashAttention 2 (`flash_attn_jittor`) | `sm_80`/`sm_90` + PTX, all `head_dim <= 256`, `fp16`/`bf16`, GQA, sliding window, softcap, ALiBi, and `varlen`; auto-discovered by `import flash_attn` and `jt.nn.scaled_dot_product_attention` |
| `jittor-tcnn-cu12` | `NVlabs/tiny-cuda-nn v2.0` (`tcnn_jittor`) | `sm_80`/`86`/`89`/`90` + PTX, `Encoding` (`HashGrid` / `Frequency` / `SphericalHarmonics`), `Network` (`FullyFusedMLP` / `CutlassMLP`), and `NetworkWithInputEncoding` |
| `jittor-gsplat-cu12` | `nerfstudio-project/gsplat v1.5.3` (`gsplat_jittor`) | `sm_80`/`86`/`89`/`90` + PTX, `rasterization` (RGB / RGB+D / ED / SH / antialiased / `absgrad` / arbitrary channels), `fully_fused_projection`, `isect_tiles`, `rasterize_to_pixels`, `spherical_harmonics`, `quat_scale_to_covar_preci` |

Install whichever packages you need in one command:

```bash
python -m pip install jittor-flash-attn-cu12 jittor-tcnn-cu12 jittor-gsplat-cu12 \
  --extra-index-url https://cg.cs.tsinghua.edu.cn/jittor/assets/whl/
```

### Build FlashAttention 2 from source

To target a specific GPU architecture (for example single-GPU `sm_89` or `sm_100`), compile a smaller `head_dim` subset, or build on `aarch64`, use [`tools/release/build_flash_attn_wheel.py`](https://github.com/Jittor/jittor/blob/2.0-refactor/tools/release/build_flash_attn_wheel.py):

1. Clone upstream FlashAttention with `--recursive` (required for the CUTLASS submodule):

```bash
git clone --depth 1 --branch v2.8.3 --recursive \
  https://github.com/Dao-AILab/flash-attention.git /path/to/flash-attention
```

2. Build the wheel using either a system CUDA toolkit or pip-installed `jittor[cu128]` + `jittor-nvcc-cu128`:

```bash
# Option A: system CUDA toolkit (CUDA_HOME=/usr/local/cuda)
python tools/release/build_flash_attn_wheel.py \
  --fa-root /path/to/flash-attention \
  --output-dir dist/flash-attn \
  --nvcc-path "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" \
  --cuda-include "${CUDA_HOME:-/usr/local/cuda}/include" \
  --cuda-lib "${CUDA_HOME:-/usr/local/cuda}/lib64" \
  --archs 80,90 \
  --head-dims all \
  --jobs 16

# Option B: reuse pip-installed jittor[cu128] + jittor-nvcc-cu128 (no system CUDA needed)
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

Useful build flags:
- `--archs`: pass a single SM for fast local builds (e.g. `--archs 89` for RTX 4090); `--archs 80,90` produces a portable fatbin and appends PTX for the highest SM to cover newer GPUs.
- `--head-dims`: defaults to `all` (`32,64,96,128,192,256`); pass e.g. `--head-dims 64,128` to cut compile time substantially when only common transformer dims are needed.
- `--build-dir`: keep `.o` files across runs for incremental rebuilds; `--ccbin` selects an explicit host `g++` when the system default GCC is too new for `nvcc`.

3. Install and verify:

```bash
python -m pip install dist/flash-attn/jittor_flash_attn_cu12-*.whl
JT_USE_CUDA=1 python -c "import flash_attn_jittor as fa; print(fa.info())"
```

### Build `tiny-cuda-nn` and `gsplat` from source

Both packages ship matching pure C-ABI wheel builders with the same `--archs`, `--build-dir`, `--ccbin`, and `--jobs` flags:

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

## Add Torch compatibility when needed

`jittor-compat` is a separate distribution. Install matching core and compatibility packages in a new dedicated environment:

```bash
# From PyPI (once published)
python -m pip install jittor jittor-compat

# Or from a repository checkout
python -m pip install --config-settings editable_mode=compat -e .
python -m pip install -e ./compat

# Deploy the environment-wide torch entry point and verify
jittor-torch-shim
jittor-torch-shim --check
```

The compatibility package provides the `torch` entry point. Keep genuine PyTorch in a separate environment because both runtimes use that module name. Matching wheels declare their core version requirements in package metadata. Continue with the [Torch compatibility guide](../compatibility/torch.en.md).

## Next

Complete the [quickstart](quickstart.en.md), then use the [device placement tutorial](https://github.com/Jittor/jittor/blob/2.0-refactor/examples/notebooks/device_placement.md) to configure a device. CUDA needs a suitable toolkit and driver; NPU and other backends need their own environments. A successful CPU example does not establish support for another chip or a downstream library.
