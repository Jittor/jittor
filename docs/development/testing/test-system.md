# 测试体系

[返回目录](../index.md) · [English](test-system.en.md)

从仓库根目录运行。测试工具会把原生接口和 Torch 兼容接口放在独立进程中，隔离导入状态和编译缓存。第一次运行需要编译，耗时不能直接和缓存预热后的运行比较。

## 修改后快速检查

```bash
python tools/run_test_suite.py --tier core
```

`core` 选择覆盖常用张量、求导、网络层和前端行为的一组文件。还要运行与本次改动直接相关的测试。

## 提交前扩大范围

```bash
python tools/run_test_suite.py --tier smoke
```

`smoke` 排除已知耗时较长的文件。需要检查整个测试树时才用 `full`。文件选择集中在 `tests/_helpers/tiers.py`。检查失败、跳过和实际运行数，尤其注意没有执行任何测试的文件。

## 硬件检查的触发方式

| 会话 | CI 状态 | Runner 与触发 |
| --- | --- | --- |
| `cuda` | 自动 | 使用 CUDA 运行器，PR 可通过 `ci:cuda` 标签触发。 |
| `optional` | 手动 | 需要已安装相关依赖的 GPU 环境。 |
| `rocm` | 手动 | 需要 AMD GPU 和 ROCm。 |
| `mpi` | 手动 | 需要 MPI 启动器和编译器。 |
| `nccl` | 手动 | 需要至少两张可见的 NVIDIA GPU。 |

测试如何调度与功能支持程度是两件事。另见[进程隔离](test-isolation.md)、[结果核对](test-evidence.md)和[平台支持](../../guides/hardware/platform-support.md)。

## 进程模式隔离

原生接口和 Torch 兼容接口会注册不同的类型、默认设置和导入入口。在新进程中分别加载它们，避免某个测试的注册行为改变下一项测试。需要用原版 PyTorch 对照时，请用单独的环境确认导入文件来自 PyTorch，再比较相同的权重和输入。
