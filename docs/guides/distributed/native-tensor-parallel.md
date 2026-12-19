# 张量并行：拆分线性层

[返回目录](../index.md) · [English](native-tensor-parallel.en.md)

数据并行切分样本。张量并行让多个进程处理同一批样本的不同特征。下面将 16 个隐藏特征分给两张 GPU。每张卡计算其中 8 个，经过激活函数后直接交给下一层，避免先合并再拆开。

保存为 `tp.py`，用两张 GPU 和 NCCL 运行。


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

切分的特征数必须能被进程数整除。`gather_output=False` 保留输出分片，`input_is_parallel=True` 让下一层直接接受分片。第二层把部分结果相加，每个进程得到完整输出。若独立使用第一层且下一层需要完整特征，改用 `gather_output=True`。
