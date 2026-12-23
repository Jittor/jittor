# Install Jittor

[Contents](index.en.md) · [中文](installation.md)

These instructions use Linux x86-64 and Python 3.11. Use a dedicated Python environment and run your scripts with the same interpreter. The first import compiles C++ code and needs an OpenMP-capable C++ compiler and a writable cache. With the tools available on your path, no environment variables are needed.

Use **Python 3.11 or newer** for new environments. Jittor still supports Python versions starting at 3.7, but older interpreters may be unable to install dependencies that include security fixes. For example, Pillow 13 and filelock 4.3 both require Python 3.11 or newer.

## Install the core package

This guide targets Jittor 2.0. Install the main branch from the public repository in a fresh environment. CPU and CUDA use the same package. Git is required. If you already have the source, run just the last two lines at the repository root.

```bash
git clone --depth 1 --branch master https://github.com/Jittor/jittor.git
cd jittor
python -m pip install .
python -m jittor.selftest
```

## CPU

Run this in Python to check placement and values.

```python
import jittor as jt

jt.flags.use_cuda = 0
x = (jt.ones((2, 3)) + 1).sync()
assert x.location() == "cpu"
assert x.sum().item() == 12
print(jt.__version__, x.device)
```

## NVIDIA GPU (CUDA)

Both paths require an NVIDIA driver. Choose one before installing the core package.

- **System toolkit:** use the core package above. Check the driver and compiler with the two commands below.
- **Driver only on Linux:** replace the final `.` in the install command with `".[cuda12]"` for CUDA 12 libraries and a bundled compiler, or `".[cu13]"` for CUDA 13.0. The bundled compiler may be outside your shell path. Skip the command line compiler check and run the Python check directly.

```bash
nvidia-smi -L
nvcc --version
```

Check that the tensor is on the GPU:

```python
import jittor as jt

assert jt.compiler.is_cuda and jt.get_device_count() > 0
jt.flags.use_cuda = 1
x = (jt.ones((2, 3)) + 1).sync()
assert x.location() == "device"
assert x.sum().item() == 12
print(jt.__version__, x.device)
```

Both examples sum to 12. The GPU example checks the synchronized result on CUDA before reading the sum back to the host. Next, [train a model](quickstart.en.md).

## AMD / Hygon GPU (ROCm / HIP)

Install the device driver and complete HIP development toolchain (`hipcc`, HIP runtime, hipBLAS, rocPRIM, and hipRAND device headers; the Python package does not bundle these system dependencies). On Hygon DTK, point `ROCM_HOME` to the SDK root rather than its `hip/` subdirectory. See [AMD ROCm](../guides/hardware/rocm.en.md) and [platform support](../guides/hardware/platform-support.en.md) for optional library integrations (MIOpen, hipFFT, rocSOLVER, RCCL) and validation scope.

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

## Troubleshooting

| Symptom | Check first |
| --- | --- |
| Missing C++ compiler | Install g++ and OpenMP on Linux or Clang and libomp on macOS. Linux users without administrator access can use [jittor-gcc](https://cg.cs.tsinghua.edu.cn/jittor/assets/whl/). |
| `cublas.h not found` or `curand.h not found` | The compiler alone is insufficient. Install the matching cuBLAS and cuRAND development libraries or use the pip extras above. |
| GPU visible but nvcc missing | Install the CUDA compiler. To select between toolkits, set `JT_BUILD_NVCC_PATH` to the executable and restart Python. |
| Slow first import | Allow compilation to finish. Subsequent processes can reuse the cache. Change `JITTOR_HOME` if the default disk is full. |

[Other devices](../guides/hardware/platform-support.en.md) · [Configuration](../guides/environment.en.md) · [Build from source](../development/contributing.en.md)

## Optional CUDA extensions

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

To target a specific GPU architecture (for example single-GPU `sm_89` or `sm_100`), compile a smaller `head_dim` subset, or build on `aarch64`, use [`tools/release/build_flash_attn_wheel.py`](https://github.com/Jittor/jittor/blob/master/tools/release/build_flash_attn_wheel.py):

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

`jittor-compat` is a separately distributed module. Install matching core and compatibility packages in a new dedicated environment:

```bash
# From PyPI (once published)
python -m pip install jittor jittor-compat

# Or from a repository checkout
python -m pip install --config-settings editable_mode=compat -e .
python -m pip install -e ./compat

# Optional deployment for dedicated environments that need extra stubs
jittor-torch-shim
jittor-torch-shim --check
```

The compatibility wheel installs a private fallback entry. If PyTorch is also installed in the same virtual environment, direct imports select PyTorch. To use the Jittor frontend, [activate it explicitly](../compatibility/torch-shim.en.md) before importing other libraries. Keep dependency resolution enabled. Continue with the [Torch compatibility guide](../compatibility/torch.en.md).

## Next

Complete the [quickstart](quickstart.en.md), then use the [device placement tutorial](https://github.com/Jittor/jittor/blob/master/examples/notebooks/device_placement.md) to configure a device. CUDA needs a suitable toolkit and driver; NPU and other backends need their own environments. A successful CPU example does not establish support for another chip or a downstream library.
