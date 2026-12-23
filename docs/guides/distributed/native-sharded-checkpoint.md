# 保存和恢复分片检查点

[返回目录](../index.md) · [English](native-sharded-checkpoint.en.md)

检查点把训练状态写入文件，供下次启动时恢复。分片保存可以把写入工作分给多个进程。要降低训练时参数或优化器的常驻显存，选择 [FSDP](native-fsdp.md) 或 [ZeRO-1](native-zero-optimizer.md)。

## 先用单进程检查恢复结果

以下 CPU 程序完成一次更新，保存模型参数和自定义步数，再把状态加载到新对象，比较预测值。临时目录在程序结束时清理，实际训练时改用持久目录。

```python
import tempfile
from pathlib import Path
import jittor as jt
from jittor.distributed import checkpoint

jt.flags.use_cuda = 0
model = jt.nn.Linear(3, 2)
opt = jt.optim.Adam(model.parameters(), lr=0.01)
x = jt.ones((4, 3))
opt.step((model(x) ** 2).mean())
expected = model(x).numpy()
with tempfile.TemporaryDirectory() as root:
    path = str(Path(root) / "step-1")
    checkpoint.save({"weights": model.state_dict(), "step": 1}, path)
    restored = jt.nn.Linear(3, 2)
    state = checkpoint.load(path)
    restored.load_state_dict(state["weights"])
    assert state["step"] == 1
    assert (restored(x).numpy() == expected).all()
    print(state["step"])
```

## 恢复权重和继续训练的区别

上例保存了权重和步数，适用于推理，也可用这些权重和新初始化的 Adam 开始训练。精确续跑还需要 Adam 的一阶和二阶矩、随机数生成器状态以及数据读取位置。
用 `checkpoint.save_training_state` 保存模型、优化器和随机数状态，另行记录数据读取位置。

在完成一次优化器 step 或 `zero_grad()` 之后保存。不能保存尚在累积的梯度。
原生优化器的 `_zero_grad` 必须为 `True`，`_absent_grads` 必须为空。
如在清零后改写了梯度，请先完成更新或再次清零。恢复时仍支持旧检查点和原生
ZeRO 使用的仅含 `defaults` 的格式。字段不完整或含有未知字段时，加载会在
修改模型、优化器和随机数状态前失败。

恢复要求模型 FQN、形状与 dtype，优化器类与有序的
FQN/分组绑定，执行后端与可见的 CUDA RNG 设备数，以及全局 rank 集合都匹配。
模型/优化器元数据与全部载荷文件都在改动目标所有者之前完成校验。非法的生成器状态会回滚
当前 RNG 状态。自定义优化器加载钩子与对目标所有者的并发修改不是事务性扩展点。

## 多进程训练

先创建带 `Store` 的原生进程组。普通张量按副本处理，各进程的值必须一致。若各进程持有不同的切片，用 `TensorShard` 描述全局形状和以元素为单位的偏移；各进程独有的状态用 `RankLocal` 保存。

1. 完成一次参数更新再保存。未提交的累积梯度无法通过优化器状态恢复。
2. 所有进程使用同一个共享目录和相同的调用顺序，保留元数据与全部分片文件。
3. 按相同的模型结构、参数顺序、精度、优化器和进程数重建对象。恢复后从 `state` 读取进度，并恢复应用自己管理的数据读取位置。
