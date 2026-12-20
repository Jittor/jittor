# Tensor parallel linear layers

[Contents](../index.en.md) · [中文](native-tensor-parallel.md)

Data parallelism splits samples. Tensor parallelism processes different features of the same samples. Here each GPU computes 8 of the 16 hidden features and feeds them directly through an activation to the next layer, avoiding a gather followed by a split.

Save as `tp.py` and run on two GPUs with NCCL.


```python
import jittor as jt
from jittor import distributed as dist
from jittor.distributed.tensor_parallel import ColumnParallelLinear, RowParallelLinear

jt.flags.use_cuda = 1
dist.init_process_group("nccl", init_method="env://")
try:
    jt.set_global_seed(42 + dist.get_rank(), different_seed_for_mpi=False)
    up = ColumnParallelLinear(8, 16, gather_output=False)
    down = RowParallelLinear(16, 8, input_is_parallel=True)
    x = jt.ones((4, 8))
    hidden = up(x).tanh()
    out = down(hidden).sync()
    assert list(hidden.shape) == [4, 8] and list(out.shape) == [4, 8]
    assert str(out.device).startswith("cuda")
    print(dist.get_rank(), out.sum().item())
finally:
    dist.destroy_process_group()
```

```bash
jtrun --nproc-per-node=2 tp.py
```

The split dimension must be divisible by the world size. `gather_output=False` keeps output shards. `input_is_parallel=True` consumes them directly. The second layer sums contributions to produce the full output on each rank. Use `gather_output=True` when the first layer feeds an ordinary layer requiring all features.
