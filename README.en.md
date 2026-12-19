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
> The two lines have unrelated histories. Keep your existing checkout and clone `master` into a new directory for 2.0.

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

Install the main branch in a separate Python environment with Git, an OpenMP-capable C++ compiler and a writable cache directory. Python 3.11 on Linux is a good starting point.

```bash
git clone --depth 1 --branch master https://github.com/Jittor/jittor.git
cd jittor
python -m pip install .
python -m jittor.selftest
```

CPU and CUDA use this same installation. GPU execution requires an NVIDIA driver and a CUDA toolkit. Importing Jittor does not download one. With multiple compilers, select one with `JT_BUILD_NVCC_PATH` (formerly `nvcc_path`). See the [device checks](docs/getting-started/installation.en.md), [platforms](docs/guides/hardware/platform-support.en.md) and [environment variables](docs/guides/environment.en.md).

### 2.1 Offline install

Run `python -m nox -s prefetch` in an online source development environment,
copy the prepared dependency directory to the target machine, and point `JITTOR_OFFLINE_PATH`
at it. Then run `python -m jittor_utils.preflight` to check for missing dependencies.

### 2.2 What the first run does

The first import and first use of operators compile the C++ core and kernels (typically several minutes for the core build, and up to 10–20 minutes on a cold cache for large diffusion or vision models, depending on machine and workload); subsequent runs reuse the cache. Depending on the enabled backend, the build may download third-party dependencies. Reserve disk space (at least 2 GB recommended) as the cache grows with models and build configurations.

- `JITTOR_HOME`: choose the cache root; isolate parallel validation with separate roots or `cache_name` values.
- `python -m jittor_utils.preflight`: check compilers, dependencies, and runtime prerequisites.
- `python -m jittor_utils.clean_cache help`: list cache cleanup options.

<a id="quickstart"></a>
## 3. Quickstart

This CPU example learns a line from four examples. The prediction for 4 should be close to 9. For an NVIDIA GPU run the complete [CUDA quickstart](docs/getting-started/quickstart.en.md).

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

prediction = model(jt.array([[4.0]])).sync()
assert str(prediction.device) == "cpu"
value = prediction.item()
print(prediction.device, value)
assert abs(value - 9.0) < 0.1
```

<a id="ecosystem"></a>
## 4. Torch compatibility and ecosystem

If your application imports torch, follow the [setup guide](docs/compatibility/torch-shim.en.md) to add `jittor-compat` in a separate environment. See [Python migration](docs/compatibility/torch.en.md), [C++ extensions](docs/compatibility/cpp-extensions.en.md) and the [compatibility reference](docs/api/torch.en.md).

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
