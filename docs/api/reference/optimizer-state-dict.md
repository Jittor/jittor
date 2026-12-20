# jittor.optim.Optimizer.state_dict

`jittor.optim.Optimizer.state_dict()`

<!-- implementation -->

取得优化器的超参数、更新历史和当前梯度累积状态，用于稍后[恢复训练](optimizer-load-state-dict.md)。通常在一次 [`step`](optimizer-step.md) 完成后，与模型权重一起保存。若在多个小批次之间保存，字典也会包含尚未应用的梯度。

## 参数

无需参数。

## 返回值与数据结构

返回一个新的 Python 字典。调用不会更新参数、清空梯度或推进计数器。各项含义如下。

| 键 | 含义 |
|---|---|
| `state["defaults"]` | 优化器的公开配置与状态，例如全局学习率 `lr`、反向传播次数 `n_step` 和参数组列表 `param_groups`。具体字段取决于算法。 |
| `state["_zero_grad"]` | 布尔值，标记梯度缓冲是否处于尚未写入的初始状态或清零后未改写的状态。计算所得的梯度即使恰好全为零，仍可能有待应用的更新。 |
| `state["_absent_grads"]` | 用 `(组下标, 组内参数下标)` 记录本轮始终缺失梯度的参数。恢复后可据此跳过这些参数的动量或衰减更新。 |

在 `state["defaults"]["param_groups"][i]` 中，`params` 给出第 `i` 组参数，`grads` 在分配后保存相应的梯度。其他状态也按同一顺序排列。例如 [SGD](sgd.md) 的 `values` 存放动量，[AdamW](adamw.md) 的 `m` 和 `values` 分别存放一阶矩和二阶矩。

## 哪些值可以留在内存中

优化器复制状态容器、NumPy 数组和梯度、动量等张量。复制的张量停止求导，保存这些副本可能占用额外设备内存。**每组的 `params` 只复制列表，其中仍是原参数对象。** 继续训练会改变通过这些引用读到的参数值。

保存可恢复的检查点时，可在同一时刻执行 `jt.save({"model": model.state_dict(), "optim": opt.state_dict()}, path)`。如果使用学习率调度器或损失缩放器，也要另存它们的状态。

## 示例：对比梯度副本与参数引用

更新前参数为 2，梯度为 4。执行一次更新后，优化器里的梯度已清零，快照中的梯度仍是 4。通过快照的 `params` 读取的则是新参数值 1。

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0])
opt = jt.optim.Optimizer([p], lr=0.25)
opt.backward((p * p).sum())
state = opt.state_dict()
group = state["defaults"]["param_groups"][0]
assert state["_zero_grad"] is False
assert state["defaults"]["n_step"] == 1
assert group["params"][0] is p
opt.step()

saved_grad = group["grads"][0]
assert saved_grad.sync().location() == "cpu"
assert saved_grad.item() == 4.0 and p.opt_grad(opt).item() == 0.0
assert group["params"][0].item() == 1.0
print(saved_grad.item(), p.opt_grad(opt).item(), p.item())
```

```text
4.0 0.0 1.0
```

## 常见问题

- 字典使用原生格式。参数组位于 `defaults` 内，不能按 [Torch 优化器](../torch-optim.md) 的顶层 `param_groups` 读取。
- 仅保存优化器字典不足以回滚模型。加载时优化器会沿用当前参数对象，模型权重须单独恢复。
- 在累积中途保存时，另存已经处理的样本数和数据位置，以便继续使用同一个归一化分母，并避免重复计算同一批梯度。
