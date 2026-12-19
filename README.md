# 计图 Jittor

中文 | [English](README.en.md)

![Jittor Logo](https://cg.cs.tsinghua.edu.cn/jittor/favicon_package_v0/JittorLogo_Final1220.svg)

**基于即时编译与元算子的深度学习框架。**

Jittor 提供 Python 动态图、自动微分和神经网络接口，按实际计算需求编译算子。
你可以用原生 Jittor API 编写模型，也可以通过 `jittor-compat` 使用 Torch 风格的接口，
计算由 Jittor 运行时执行。

[安装](#install) · [快速开始](#quickstart) · [Torch 兼容与生态](#ecosystem) ·
[文档与教程](#tutorials) · [贡献](#contributing)

> 本页对应 **`master` 主分支（Jittor 2.0）**（升级变化与破坏性变更见 [Jittor 2.0 发布说明](docs/project/releases/2.0.md)）。
> 当前源码树版本为 `2.0.0`。2.0 正式发版到 PyPI 之前，PyPI 上仍为 1.3.x，请按下方源码步骤安装。
> **2.0 发布到 PyPI 后，`pip install jittor` 将默认安装 2.x**；依赖 1.x 原生语义的项目请锁定 `pip install "jittor<2"` 或改用 `1.3.11` 分支。

> [!IMPORTANT]
> **分支调整（2026-12）**：`master` 已指向 Jittor 2.0 代码线；原 1.x 代码线保留在 [`1.3.11`](https://github.com/Jittor/jittor/tree/1.3.11) 分支。
> 两条线历史不同源。请保留已有工作目录，在新目录中克隆 `master` 使用 2.0。

## 1. 项目组成

| 部分 | 用途 | 入口 |
| --- | --- | --- |
| Jittor 核心 | 张量、自动微分、模型训练、JIT 编译与设备执行 | [快速开始](docs/getting-started/quickstart.md) |
| `jittor-compat` | 可选的 Torch 兼容前端，与核心共享计算运行时 | [兼容指南](docs/compatibility/index.md) |
| JittorEcosystem | 各下游库的版本组合、适配、官方用例与功能/芯片验证 | [生态仓库](https://github.com/JittorEcosystem) |

计图在 CPU、CUDA、昇腾 NPU 及其它计算硬件上的功能覆盖范围各有不同：各后端支持的操作系统、
Python 版本、设备与分布式能力见[平台支持](docs/guides/hardware/platform-support.md)，
使用前也请查看[已知限制](docs/guides/known-limitations.md)。

<a id="install"></a>
## 2. 安装

在独立 Python 环境中安装主线版本，需要 Git、支持 OpenMP 的 C++ 编译器和可写的缓存目录。Linux 用户可从 Python 3.11 开始。

```bash
git clone --depth 1 --branch master https://github.com/Jittor/jittor.git
cd jittor
python -m pip install .
python -m jittor.selftest
```

CPU 和 CUDA 共用这份安装。GPU 用户还需要 NVIDIA 驱动和 CUDA 工具链，导入时不会自动下载。通常无需指定路径，有多套编译器时再设 `JT_BUILD_NVCC_PATH`（旧名 `nvcc_path`）。参阅[设备自检](docs/getting-started/installation.md)、[平台支持](docs/guides/hardware/platform-support.md)和[环境变量](docs/guides/environment.md)。

### 2.1 离线安装

在联网的源码开发环境运行 `python -m nox -s prefetch`，
将准备好的依赖目录复制到目标机器，并设置 `JITTOR_OFFLINE_PATH` 指向它。
再运行 `python -m jittor_utils.preflight` 确认依赖齐全。

### 2.2 首次运行与缓存

首次导入和首次使用算子时会编译 C++ 核心与算子内核（核心首次构建通常需要数分钟，大型扩散/视觉模型冷编译可达 10–20 分钟，视机器与模型规模而定）；后续运行直接复用缓存。
按启用的后端，构建过程可能下载第三方依赖。缓存也会随模型和编译配置增长，
请为它预留磁盘空间（通常建议预留 2 GB 以上）。

- `JITTOR_HOME`：调整缓存根位置；并行验证可用不同目录或 `cache_name` 隔离。
- `python -m jittor_utils.preflight`：检查编译器、依赖与运行条件。
- `python -m jittor_utils.clean_cache help`：查看缓存清理选项。

<a id="quickstart"></a>
## 3. 快速开始

下面的 CPU 示例只用四个样本学习直线，输入 4 时预测值应接近 9。使用 NVIDIA GPU 时，请直接运行[CUDA 快速开始](docs/getting-started/quickstart.md)中的完整程序。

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
## 4. Torch 兼容与生态

需要 `import torch` 的项目请在独立环境中按[安装说明](docs/compatibility/torch-shim.md)添加 `jittor-compat`。参阅 [Python 迁移示例](docs/compatibility/torch.md)、[C++ 扩展](docs/compatibility/cpp-extensions.md)和[兼容接口参考](docs/api/torch.md)。

vLLM、Transformers、verl 等下游集成在
**[JittorEcosystem](https://github.com/JittorEcosystem)** 独立维护。
每个仓库负责上游版本、适配代码、测试、教程入口，以及功能和芯片支持范围。
请以目标仓库的固定版本与验收记录为准：导入成功不代表训练、推理和分布式路径均可用。

<a id="tutorials"></a>
## 5. 文档与教程

| 你要做什么 | 从这里开始 |
| --- | --- |
| 了解 Jittor 2.0 升级变更与迁移清单 | [2.0 发布说明](docs/project/releases/2.0.md) |
| 安装并训练第一个模型 | [入门指南](docs/getting-started/index.md) |
| 系统学习原生 Jittor 或 Torch 兼容接口 | [教程目录](examples/notebooks/README.md) |
| 查 API、设备、精度与执行机制 | [API 参考](docs/api/index.md) · [核心概念](docs/notes/index.md) |
| 配置分布式训练或排查错误 | [使用指南](docs/guides/index.md) |
| 分析性能和显存 | [性能优化](docs/performance/index.md) · [基准仓库](https://github.com/JittorEcosystem/jittor-benchmark) |
| 查看可运行示例和社区模型 | [示例](examples/README.md) · [社区项目](docs/project/community/projects.md) |

完整入口：[Jittor 2.0 文档](docs/index.md)。教程以 Markdown 维护，生成 notebook 的方法见
[示例说明](examples/README.md#怎么跑教程)。官网资源与历史教程见
[Jittor 官网](https://cg.cs.tsinghua.edu.cn/jittor/)。

<a id="contributing"></a>
## 6. 贡献

欢迎提交缺陷复现、代码、测试、文档和性能改进。先阅读[贡献指南](CONTRIBUTING.md)，
再按[开发文档](docs/development/index.md)选择相关模块与验证方式。
问题报告请附版本、设备、最小脚本及完整错误信息，提交到
[GitHub Issues](https://github.com/Jittor/jittor/issues)。

| 目录 | 内容 |
| --- | --- |
| `python/`、`src/`、`backends/` | Python 接口、C++ 核心与设备后端 |
| `compat/` | 可选 Torch 兼容模块及其测试 |
| `tests/` | 核心与仓库契约测试 |
| `docs/`、`examples/` | 文档与示例 |
| `tools/` | 维护工具 |

目录和打包规则见[仓库布局](docs/development/repository-layout.md)。参与项目请遵守
[行为准则](CODE_OF_CONDUCT.md)与[治理规则](docs/project/community/governance.md)。

## 7. 引用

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

## 8. 许可证

[Apache License 2.0](LICENSE.txt)。
