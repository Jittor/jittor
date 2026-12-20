# FSDP：分片保存参数

[返回目录](../index.md) · [English](native-fsdp.en.md)

当每张卡都保存完整参数的代价太高时，FSDP 将参数分片存储，计算前再收集。训练仍要为临时完整参数和激活值留出空间。若只是优化器状态过大，先试通信更少的 [ZeRO-1](native-zero-optimizer.md)。

下面是原生 CUDA/NCCL 两进程示例。保存为 `fsdp.py`。各进程用相同种子创建相同的初始参数，包装模型后再构造优化器，这样优化器更新本地分片。


```python
import jittor as jt
from jittor import distributed as dist
from jittor.distributed.fsdp import FullyShardedDataParallel

jt.flags.use_cuda = 1
jt.set_global_seed(42, different_seed_for_mpi=False)
dist.init_process_group("nccl", init_method="env://")
try:
    net = jt.nn.Sequential(jt.nn.Linear(5, 7), jt.nn.Tanh(), jt.nn.Linear(7, 3))
    model = FullyShardedDataParallel(net)
    opt = jt.optim.AdamW(model.parameters(), lr=0.001)
    x = jt.ones((3, 5))
    loss = (model(x) ** 2).mean()
    opt.step(loss)
    assert str(loss.sync().device).startswith("cuda")
    print(dist.get_rank(), loss.item())
finally:
    dist.destroy_process_group()
```

```bash
jtrun --nproc-per-node=2 fsdp.py
```

每个进程以相同顺序执行前向、反向和更新。此例使用 FP32。恢复训练时保持分片方式和进程数一致。Torch 的 FSDP 接口请从[Torch 兼容指南](../../compatibility/index.md)进入。
