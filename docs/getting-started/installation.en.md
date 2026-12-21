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
