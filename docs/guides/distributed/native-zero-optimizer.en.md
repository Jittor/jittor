# ZeRO-1 for optimizer state

[Contents](../index.en.md) · [中文](native-zero-optimizer.md)

Adam normally keeps two statistics with the shape of each parameter. Ordinary data parallelism keeps both on every GPU. ZeRO-1 assigns parameter updates to ranks. Each rank stores statistics only for its own parameters and broadcasts updated parameters to its peers. Model parameters and gradients remain replicated.

With four equally sized parameters and two GPUs, each GPU keeps roughly half of the Adam state. Assignment uses whole parameters, so one dominant tensor limits savings. If activations dominate, adjust the batch size or [precision](../mixed-precision.en.md) first.

## Two-GPU example

Prepare NCCL as in the [multi-GPU guide](distributed-training.en.md) and save as `zero.py`. The GPUs receive different inputs. DDP synchronizes gradients and `step(loss)` includes backward.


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

The weight sums in both logs should agree. Choose native Adam, AdamW or SGD. Use identical parameter order and hyperparameters and keep groups fixed after initialization. Use the CUDA/NCCL world group for multiple processes. Keep the world size fixed when saving and restoring and involve all ranks in [checkpoint I/O](native-sharded-checkpoint.en.md).
