# FSDP parameter sharding

[Contents](../index.en.md) · [中文](native-fsdp.md)

FSDP stores parameter shards and gathers parameters for computation when full replicas are too expensive. Budget memory for temporary full parameters and activations. If optimizer state alone is too large, try [ZeRO-1](native-zero-optimizer.en.md) first.

Save this native two-rank CUDA/NCCL program as `fsdp.py`. Use the same seed on all ranks for identical initial parameters. Build the optimizer after wrapping the model so it updates the local shards.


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

Keep forward, backward and update order identical across ranks. This example uses FP32. Preserve the sharding layout and world size when resuming. For the Torch frontend see [Torch compatibility](../../compatibility/index.en.md).
