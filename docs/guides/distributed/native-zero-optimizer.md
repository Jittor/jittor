# ZeRO-1：分摊优化器状态

[返回目录](../index.md) · [English](native-zero-optimizer.en.md)

Adam 通常为每个参数保存两组与参数同形状的统计量。普通数据并行在每张卡上各存一份。ZeRO-1 将参数更新任务分给各进程，每个进程只保管自己负责的统计量。更新后，进程把新参数广播给其他进程。模型和梯度仍各有一份。

例如四个大小相同的参数分给两张卡，每张卡的 Adam 状态约减半。分配以完整参数为单位，单个大参数占多数时收益会小得多。若主要开销是激活值，先调整批量或[精度](../mixed-precision.md)。

## 两卡示例

按[多卡指南](distributed-training.md)准备 NCCL，保存为 `zero.py`。两张卡处理不同的输入，DDP 同步梯度。`step(loss)` 包含反向计算。


```python
import jittor as jt
from jittor import distributed as dist
from jittor.distributed import ZeroRedundancyOptimizer
from jittor.nn.parallel import DistributedDataParallel

jt.flags.use_cuda = 1
jt.set_global_seed(42, different_seed_for_mpi=False)
dist.init_process_group("nccl", init_method="env://")
try:
    model = DistributedDataParallel(jt.nn.Linear(3, 2))
    opt = ZeroRedundancyOptimizer(model.parameters(), jt.optim.Adam, lr=0.01)
    x = jt.ones((4, 3)) * (dist.get_rank() + 1)
    loss = (model(x) ** 2).mean()
    opt.step(loss)
    weight = model.module.weight.sync()
    assert str(weight.device).startswith("cuda")
    print(dist.get_rank(), weight.sum().item())
finally:
    dist.destroy_process_group()
```

```bash
jtrun --nproc-per-node=2 zero.py
```

两份日志中的权重和应相同。可选择原生 Adam、AdamW 或 SGD。保持相同的参数顺序和超参数，不要在初始化后添加参数组。多进程使用 CUDA/NCCL 全局进程组。保存和恢复时保持相同进程数，并让所有进程参与[检查点读写](native-sharded-checkpoint.md)。
