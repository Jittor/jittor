# 单机多卡训练与 MPI

[返回目录](../index.md) · [English](distributed-training.en.md)

数据并行让每个进程保存一份完整模型，分别处理一部分样本，再同步梯度。下表中的两种启动方式选一种。

| 场景 | 启动方式 | 梯度同步 |
| --- | --- | --- |
| 新建 NVIDIA 多卡任务 | `jtrun` | `DistributedDataParallel` (DDP) + NCCL |
| 已有 MPI 脚本与集群调度 | `mpirun` | 原生 MPI 优化器路径 |

## 两张 GPU 训练一个模型

准备两张可见的 NVIDIA GPU 和 NCCL。把下面的程序保存成 `train.py`，在同一目录运行紧接着的命令。`jtrun` 为每个进程分配一张卡并设置进程编号（rank）。先打开 CUDA，再创建模型。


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

进程 0 处理 0 和 1，进程 1 处理 2 和 3。每步 DDP 对两份梯度求平均。查看 `jt_dist_logs/rank0.log` 和 `rank1.log`，两个预测值应一致且接近 9。若提示 `nccl_all_reduce on cpu`，检查 CUDA 开关和模型参数的设备。

## 已有 MPI 程序

安装 Open MPI 及其开发头文件，确保 `mpicc` 与 `mpirun` 来自同一套安装。MPI 程序用 `jt.rank` 和 `jt.world_size` 读取进程信息。已有脚本通过 MPI 同步时，不要再嵌套启动 `jtrun` 或对同一批梯度重复归约。

以下程序改用两个 CPU 进程训练同一个模型。保存为 `mpi_train.py`，在已安装 Open MPI 的环境中运行。两个进程需要一致的初始权重，所以关闭随机种子的进程偏移。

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

## 换成自己的数据

- 原生 `Dataset` 的 `batch_size` 是全局批量。两张卡、全局批量 32，每个进程处理 16 个样本。每轮调用 `set_epoch(epoch)`。`drop_last=True` 会丢弃最后一个不完整的全局批次。如果全局批量不能被进程数整除，每个完整批次也会重复最后一个样本，使各进程分到相同数量的样本。
- 每个进程执行相同顺序的集合通信。普通日志由进程 0 打印。保存[分片检查点](native-sharded-checkpoint.md)时所有进程都要参与。
- 当优化器状态占用过多显存时，尝试 [ZeRO-1](native-zero-optimizer.md)。
