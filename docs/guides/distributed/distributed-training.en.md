# Multi-GPU training and MPI

[Contents](../index.en.md) · [中文](distributed-training.md)

In data parallel training each process owns a full model, processes different samples and synchronizes gradients. Choose one launch method.

| Scenario | Launcher | Gradient synchronization |
| --- | --- | --- |
| New NVIDIA multi-GPU jobs | `jtrun` | `DistributedDataParallel` (DDP) + NCCL |
| Existing MPI scripts and schedulers | `mpirun` | Native MPI optimizer path |

## Train one model on two GPUs

Prepare two visible NVIDIA GPUs and NCCL. Save the program as `train.py` and run the following command in the same directory. `jtrun` assigns a GPU and an integer rank to each process. Enable CUDA before creating the model.


```python
import jittor as jt
from jittor import distributed as dist
from jittor.nn.parallel import DistributedDataParallel

jt.flags.use_cuda = 1
jt.set_global_seed(0)
dist.init_process_group(backend="nccl")
try:
    rank = dist.get_rank()
    model = DistributedDataParallel(jt.nn.Linear(1, 1))
    opt = jt.optim.SGD(model.parameters(), lr=0.05)
    x = jt.array([[0.0], [1.0]]) + 2 * rank
    for step in range(100):
        loss = ((model(x) - (2 * x + 1)) ** 2).mean()
        opt.backward(loss)
        opt.step()
    result = model(jt.array([[4.0]])).sync()
    assert str(result.device).startswith("cuda")
    value = result.item()
    print(rank, value)
    assert abs(value - 9.0) < 0.2
finally:
    dist.destroy_process_group()
```

```bash
jtrun --nproc-per-node=2 train.py
```

Rank 0 trains on 0 and 1, rank 1 on 2 and 3. DDP averages their gradients each step. Check `jt_dist_logs/rank0.log` and `rank1.log` for matching predictions near 9. For `nccl_all_reduce on cpu`, check the CUDA setting and parameter placement.

## Existing MPI jobs

Install Open MPI and its development headers. Use `mpicc` and `mpirun` from the same installation. MPI programs get process information from `jt.rank` and `jt.world_size`. Avoid nesting `jtrun` or reducing the same gradients twice in an MPI job.

Save this CPU version as `mpi_train.py` and run it with Open MPI installed. Disable the per-rank seed offset so both processes start with identical weights.

```python
import jittor as jt

assert jt.in_mpi and jt.world_size == 2
jt.set_global_seed(0, different_seed_for_mpi=False)
model = jt.nn.Linear(1, 1)
opt = jt.optim.SGD(model.parameters(), lr=0.05)
x = jt.array([[0.0], [1.0]]) + 2 * jt.rank
for step in range(100):
    loss = ((model(x) - (2 * x + 1)) ** 2).mean()
    opt.step(loss)
y = model(jt.array([[4.0]])).item()
assert abs(y - 9.0) < 0.2
if jt.rank == 0:
    print(y)
```

```bash
mpirun -np 2 python mpi_train.py
```

## Use your own dataset

- Native `Dataset.batch_size` is global. A batch of 32 on two GPUs gives each process 16 samples. Call `set_epoch(epoch)` each epoch. Set `drop_last=True` to discard an incomplete final global batch. If the global batch size is not divisible by the number of processes, even a full batch repeats its last sample so each process receives the same number of samples.
- Run collectives in the same order on each rank. Print ordinary logs on rank 0. All ranks must participate when saving [sharded checkpoints](native-sharded-checkpoint.en.md).
- For large optimizer state, try [ZeRO-1](native-zero-optimizer.en.md).
