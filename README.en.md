# Jittor

[中文](README.md) | English

![Jittor Logo](https://cg.cs.tsinghua.edu.cn/jittor/favicon_package_v0/JittorLogo_Final1220.svg)

**A deep learning framework built on just-in-time compilation and meta-operators.**

Jittor provides Python dynamic graphs, automatic differentiation, and neural network APIs,
compiling operators for the computation at hand. Use the native Jittor API to build models,
or use Torch-style interfaces through `jittor-compat`, with computation executed by Jittor.

[Install](#install) · [Quickstart](#quickstart) · [Torch compatibility and ecosystem](#ecosystem) ·
[Documentation and tutorials](#tutorials) · [Contributing](#contributing)

> This page describes the **`master` branch (Jittor 2.0)** (see the [Jittor 2.0 release notes](docs/project/releases/2.0.en.md) for upgrades and breaking changes).
> This tree is at `2.0.0`. Until 2.0 is published to PyPI, PyPI still serves 1.3.x; install from source below.
> **Once 2.0 is published, `pip install jittor` will install 2.x by default** — pin `pip install "jittor<2"`
> or use the `1.3.11` branch if your project depends on 1.x native semantics.

> [!IMPORTANT]
> **Branch change (2026-12):** `master` now tracks the Jittor 2.0 line; the 1.x line is preserved on [`1.3.11`](https://github.com/Jittor/jittor/tree/1.3.11).
> The two lines have unrelated histories, so **an existing clone cannot simply `git pull`**. Re-clone, or — after confirming you have no uncommitted work — run:
>
> ```bash
> git fetch origin
> git checkout master && git reset --hard origin/master
> ```
>
> Projects that need to stay on 1.x should `git checkout 1.3.11` or keep installing `jittor<2` from PyPI.

## 1. Project components

| Component | Purpose | Start here |
| --- | --- | --- |
| Jittor core | Tensors, automatic differentiation, training, JIT compilation, and device execution | [Quickstart](docs/getting-started/quickstart.en.md) |
| `jittor-compat` | Optional Torch-compatible frontend sharing the core runtime | [Compatibility guide](docs/compatibility/index.en.md) |
| JittorEcosystem | Per-library versions, adapters, upstream examples, and feature/device validation | [Ecosystem repositories](https://github.com/JittorEcosystem) |

Jittor's functional coverage differs across CPU, CUDA, Ascend NPU, and other compute
hardware: see [platform support](docs/guides/hardware/platform-support.en.md) for the
operating systems, Python versions, devices, and distributed capabilities each backend
supports, and review the [known limitations](docs/guides/known-limitations.en.md) first.

<a id="install"></a>
## 2. Install

Jittor compiles kernels locally and needs **Python, a C++ compiler, and OpenMP**.
Dependency version requirements are declared in [`pyproject.toml`](pyproject.toml); repository maintenance
uses Python 3.11. Use a dedicated virtual environment. See the
[installation guide](docs/getting-started/installation.en.md) for Linux, macOS, and compat setup.

> **Linux without system `g++` or `sudo` (slim containers, HPC nodes, or host GCC rejected by `nvcc`)**: install Jittor's relocatable GCC 12 wheel (includes `g++`, `libgomp`, and sysroot; no root required):
> ```bash
> python -m pip install jittor-gcc --extra-index-url https://cg.cs.tsinghua.edu.cn/jittor/assets/whl/
> ```
> Jittor automatically discovers `jittor-gcc` and its bundled OpenMP runtime in the active environment; set `JT_BUILD_CC_PATH` to override with a specific host compiler.

### 2.1 Install from source

```bash
git clone https://github.com/Jittor/jittor.git
cd jittor
python -m pip install --config-settings editable_mode=compat -e .
python -m jittor.selftest
```

### 2.2 Install from PyPI (once 2.0 is published; PyPI currently serves 1.3.x)

```bash
python -m pip install jittor
python -m jittor.selftest
```

> Projects that need legacy 1.x semantics should pin `python -m pip install "jittor<2"`.

### 2.3 Use CUDA

On Linux (`x86_64` and `aarch64`), with a matching NVIDIA driver installed, you can install the full CUDA wheel stack (compiler, runtime, cuBLAS, cuDNN 9, NCCL, and cuDNN frontend) directly from PyPI without a separate system CUDA toolkit:

```bash
# CUDA 12.x (version ranges; co-installable with PyTorch 2.5+)
python -m pip install "jittor[cuda12]"

# Or pick a specific CUDA release (cu124 / cu126 / cu128 / cu129 / cu13 / cu130)
python -m pip install "jittor[cu128]"
python -m pip install "jittor[cu13]"

# From a source checkout:
python -m pip install --config-settings editable_mode=compat -e ".[cu128]"

# With matching nvcc 12.x (cu122/cu124/cu126/cu128/cu129, e.g. CUDA 12 drivers or SM < 7.5)
# and relocatable GCC 12 in one command on a bare Linux container (no system g++ or CUDA toolkit):
python -m pip install "jittor[cu128]" jittor-nvcc-cu128 jittor-gcc \
  --extra-index-url https://cg.cs.tsinghua.edu.cn/jittor/assets/whl/

# Optional: zero-compilation prebuilt pure C-ABI CUDA extensions (CUDA 12, Python 3.9+)
# - FlashAttention 2: jittor-flash-attn-cu12
# - tiny-cuda-nn (HashGrid / FullyFusedMLP): jittor-tcnn-cu12
# - gsplat (3D Gaussian Splatting): jittor-gsplat-cu12
python -m pip install jittor-flash-attn-cu12 jittor-tcnn-cu12 jittor-gsplat-cu12 \
  --extra-index-url https://cg.cs.tsinghua.edu.cn/jittor/assets/whl/
```

Verify CUDA execution:

```bash
JT_USE_CUDA=1 python -m jittor.selftest
```

To target an existing system CUDA toolkit explicitly, set `CUDA_HOME` or `JT_BUILD_NVCC_PATH` (the legacy name `nvcc_path` is still recognized). Set `jt.flags.use_cuda = 1` in model code; install a CUDA extra or toolkit explicitly because importing Jittor **does not download one**.

### 2.4 Use Ascend

For Ascend, see the [910B guide](docs/guides/hardware/ascend-910b.en.md) and
[310P guide](docs/guides/hardware/ascend-310p.en.md).

### 2.5 Offline install

Run `python -m nox -s prefetch` in an online source development environment,
copy the prepared dependency directory to the target machine, and point `JITTOR_OFFLINE_PATH`
at it. Then run `python -m jittor_utils.preflight` to check for missing dependencies.

### 2.6 What the first run does

The first import and first use of operators compile the C++ core and kernels (typically several minutes for the core build, and up to 10–20 minutes on a cold cache for large diffusion or vision models, depending on machine and workload); subsequent runs reuse the cache. Depending on the enabled backend, the build may download third-party dependencies. Reserve disk space (at least 2 GB recommended) as the cache grows with models and build configurations.

- `JITTOR_HOME`: choose the cache root; isolate parallel validation with separate roots or `cache_name` values.
- `python -m jittor_utils.preflight`: check compilers, dependencies, and runtime prerequisites.
- `python -m jittor_utils.clean_cache help`: list cache cleanup options.

<a id="quickstart"></a>
## 3. Quickstart

Train a linear model on CPU, including forward computation, backward computation, and parameter
updates. No dataset download is needed.

```python
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
jt.set_global_seed(0)

x = jt.array([[0.0], [1.0], [2.0], [3.0]])
y = 2 * x + 1
model = nn.Linear(1, 1)
optimizer = jt.optim.SGD(model.parameters(), lr=0.05)

for step in range(100):
    loss = ((model(x) - y) ** 2).mean()
    optimizer.step(loss)
    if step % 20 == 0:
        print(step, loss.item())

print(model(x).numpy())
```

Predictions approach `1, 3, 5, 7`. Native training uses `optimizer.step(loss)` to backpropagate gradients and update model
parameters; reading `.item()` or `.numpy()` synchronizes computation.
Continue with the [complete introductory tutorial](examples/notebooks/getting_started.md).

<a id="ecosystem"></a>
## 4. Torch compatibility and ecosystem

`jittor-compat` is a separately distributed module, with source under [`compat/`](compat/).
In a dedicated environment with the matching `jittor` core installed, run:

```bash
# From PyPI (once published)
python -m pip install jittor-compat

# Or from a source checkout
python -m pip install -e ./compat

# Deploy the environment-wide import torch entry point and verify
jittor-torch-shim
jittor-torch-shim --check
```

Follow the [Torch compatibility guide](docs/compatibility/torch.en.md) for a training example.
On CUDA, when the input shape stays the same on every step, compile inference modules with
`torch.compile(model, mode="reduce-overhead")`, which replays the captured graph under `no_grad`;
or wrap an entire training step (forward, backward, and `optimizer.step()`) in a function and compile it with `torch.compile(train_step, mode="reduce-overhead")` for whole-step device graph capture (see [static graph replay](docs/development/runtime/static-graph-replay.en.md)).
See [installation and deployment](docs/compatibility/torch-shim.en.md) for setup and troubleshooting.
The `torch` entry point provided by `jittor-compat` and real PyTorch claim the same module name, so install them in separate Python environments.

Downstream integrations such as vLLM, Transformers, and verl are maintained independently in
**[JittorEcosystem](https://github.com/JittorEcosystem)**. Each repository owns its upstream
versions, adapters, tests, tutorial links, and feature/device support scope.
Use the target repository's pinned versions and validation records: a successful import does
not establish support for every training, inference, or distributed path.

<a id="tutorials"></a>
## 5. Documentation and Tutorials

| Task | Start here |
| --- | --- |
| Review Jittor 2.0 upgrade and migration notes | [2.0 release notes](docs/project/releases/2.0.en.md) |
| Install and train a first model | [Getting started](docs/getting-started/index.en.md) |
| Learn native Jittor or Torch-compatible APIs | [Tutorial catalog](examples/notebooks/README.md) |
| Look up APIs, devices, precision, and execution | [API reference](docs/api/index.en.md) · [Core concepts](docs/notes/index.en.md) |
| Configure distributed training or debug errors | [User guides](docs/guides/index.en.md) |
| Investigate speed and memory | [Performance](docs/performance/index.en.md) · [Benchmark repository](https://github.com/JittorEcosystem/jittor-benchmark) |
| Find runnable examples and community models | [Examples](examples/README.md) · [Community projects](docs/project/community/projects.en.md) |

Full entry point: [Jittor 2.0 documentation](docs/index.en.md). Tutorials are maintained as Markdown;
see the [examples guide](examples/README.md) to generate notebooks. Website resources and historical
tutorials are available on the [Jittor website](https://cg.cs.tsinghua.edu.cn/jittor/).

<a id="contributing"></a>
## 6. Contributing

Contributions of reproductions, code, tests, documentation, and performance improvements are welcome.
Read the [contribution guide](CONTRIBUTING.en.md), then use the
[development documentation](docs/development/index.en.md) to find the relevant modules and checks.
Report issues with versions, device details, a minimal script, and the full error output on
[GitHub Issues](https://github.com/Jittor/jittor/issues).

| Directory | Contents |
| --- | --- |
| `python/`, `src/`, `backends/` | Python interfaces, C++ core, and device backends |
| `compat/` | Optional Torch-compatible module and its tests |
| `tests/` | Core tests and repository contracts |
| `docs/`, `examples/` | Documentation and examples |
| `tools/` | Maintenance tools |

See [repository layout](docs/development/repository-layout.en.md) for directory and packaging rules.
Participation follows the [code of conduct](CODE_OF_CONDUCT.en.md) and
[governance rules](docs/project/community/governance.en.md).

## 7. Citation

```bibtex
@article{hu2020jittor,
  title={Jittor: a novel deep learning framework with meta-operators and unified graph execution},
  author={Hu, Shi-Min and Liang, Dun and Yang, Guo-Ye and Yang, Guo-Wei and Zhou, Wen-Yang},
  journal={Science China Information Sciences},
  volume={63},
  number={222103},
  pages={1--21},
  year={2020}
}
```

## 8. License

[Apache License 2.0](LICENSE.txt).
