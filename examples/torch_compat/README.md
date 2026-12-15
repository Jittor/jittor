# Torch 兼容与整步图捕获示例（Jittor 2.0）

本目录包含可直接运行的独立脚本，展示 Jittor 2.0 `jittor-compat` 前端在 CPU 与 CUDA 上的常用工作流，不需要下载外部数据集或权重。

所有脚本均遵守仓库示例约定：**在 `import` 阶段不产生任何副作用**（不导入 `jittor`/`torch`、不初始化设备、不建缓存），逻辑全部封装在 `main()` 中。

## 1. Drop-in Torch 训练脚本：`train_compat_demo.py`

演示通过 `jittor.compat.shim.activate()` 激活独立 `torch` 命名空间，用标准 PyTorch 训练循环（`zero_grad()` / `backward()` / `step()`）训练残差 MLP，并可选开启 `torch.compile(..., mode="reduce-overhead")`：

```bash
# CPU 离线快速验证
python examples/torch_compat/train_compat_demo.py --device cpu --steps 60

# CUDA + 整步设备图捕获（StepCapture）
python examples/torch_compat/train_compat_demo.py --device cuda --compile --steps 60
```

## 2. Jittor 内部 Eager vs `StepCapture` 对拍与稳态测速：`step_capture_benchmark.py`

本脚本对比的是 **Jittor 内部纯 eager（`auto_graph_replay=0`）与 Jittor `torch.compile(fn, mode="reduce-overhead")`**（而非 Jittor 对比 PyTorch），按[性能对比指南](../../docs/performance/comparison.md)的测量规范演示：
- 在计时区间外用独立前向核对 eager 与 `torch.compile(..., mode="reduce-overhead")` 的数值一致性（`max_abs_diff`）；
- 使用 4 组轮换输入 batch（避免固定输入掩盖输入拷贝错误）；
- 每阶段测速前执行 `jt.gc()` + `torch.cuda.empty_cache()` 隔离显存池统计，分开记录冷编译/预热耗时、稳态中位每步耗时与 CUDA 峰值显存，并在结束时调用 `invalidate()` + `jt.gc()` 释放图池。

```bash
# CPU 对拍与计时自检
python examples/torch_compat/step_capture_benchmark.py --device cpu --iters 20

# CUDA 上对比 Eager 与 reduce-overhead（CUDA Graph）
python examples/torch_compat/step_capture_benchmark.py --device cuda --iters 50
```
