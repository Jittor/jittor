# jittor.optim.Optimizer.step

`jittor.optim.Optimizer.step(loss=None, retain_graph=False)`

<!-- implementation -->

用梯度更新优化器管理的参数，然后清空梯度。每批只需更新一次时，直接调用 `opt.step(loss)`。需要先看梯度、裁剪或合并多个小批次时，把求导和更新拆开，最后调用不带参数的 `opt.step()`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `loss` | jt.Var 或 None | `None` | 浮点损失张量，通常为标量。传入时先计算梯度并加到现有梯度上。省略时只使用已经累积的梯度。传入多元素张量等价于对元素求和后求导，希望求平均时显式调用 `.mean()`。 |
| `retain_graph` | bool | `False` | 控制本次求导结束后是否保留计算图。多个损失共用前向结果且需要分别求导时，在最后一次求导之前保留图。`loss=None` 时不会发起求导，此参数也不起作用。 |

## 返回值与副作用

返回 `None`。调用方持有的参数对象会得到新值，形状和数据类型保持不变。更新前若需要记录损失，另行读取 `loss.item()`。在延迟执行模式下，读取数值可能触发计算和同步。

基类 `jt.optim.Optimizer(params, lr)` 直接使用 `p ← p - lr * g`，其中 `g` 与参数 `p` 形状相同，`lr` 优先读取参数组的设置。冻结的参数不更新。[SGD](sgd.md) 和 [Adam](adam.md) 使用相同的调用方式，各自实现更新公式并保留动量或矩。

| 目的 | 调用顺序 |
|---|---|
| 处理一个批次 | `opt.step(loss)` 完成求导、更新和清梯度。 |
| 查看或裁剪梯度 | `opt.backward(loss)` 后用 `p.opt_grad(opt)` 查看梯度，按需调用 `opt.clip_grad_norm(1.0)`，最后 `opt.step()`。 |
| 分别求导两个共用前向结果的损失 | `opt.backward(loss_a, retain_graph=True)`，再 `opt.backward(loss_b)`，最后 `opt.step()`。只关心梯度之和时，可直接用 `opt.step(loss_a + loss_b)`。 |
| 放弃本轮累积 | `opt.zero_grad()` 清空梯度，保留参数和优化器历史。 |
| 使用动态损失缩放 | `opt.backward(scaler.scale(loss))` 后交给 [`scaler.step(opt)`](grad-scaler.md) 处理，再调用 `scaler.update()`。 |

`opt.param_groups` 按组保存参数和梯度。要记录梯度值，在 `step()` 前读取 `p.opt_grad(opt).tolist()`。只保存对梯度张量的引用，之后再查看可能读到清零后的内容。`opt.n_step` 统计反向传播次数，一次更新可对应多次反向传播。

## 示例：两次反向传播，一次更新

从 `p = 2` 出发，两个样本的目标值分别为 0 和 1。平方误差对 `p` 的梯度分别是 4 和 2。每个损失除以 2 再累加，得到平均梯度 3。按学习率 0.25 更新一次后，参数为 `2 - 0.25 * 3 = 1.25`。

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0])
opt = jt.optim.Optimizer([p], lr=0.25)
for target in (0.0, 1.0):
    error = p - target
    opt.backward((error * error).mean() / 2)

grad = p.opt_grad(opt).item()
assert grad == 3.0 and p.item() == 2.0
result = opt.step()
assert result is None
assert p.sync().location() == "cpu"
assert p.item() == 1.25
assert p.opt_grad(opt).item() == 0.0
print(grad, p.item(), p.opt_grad(opt).item())
```

```text
3.0 1.25 0.0
```

当每个小批次使用平均损失且样本数不同时，应将第 `i` 批的平均损失乘以 `n_i / N`。其中 `n_i` 是该批样本数，`N` 是本次更新实际包含的样本总数。这样最后一个较小的批次也能得到正确的权重。

## 常见问题

- 调用 `opt.backward(loss)` 之后又执行 `opt.step(loss)` 会再次求导。若图已释放可能报错，保留图时则会重复累积同一个损失的梯度。
- 没有新的梯度时不要额外调用 `opt.step()`。首次求导之前没有梯度可用，但之前的更新可能已经留下清零的梯度缓冲，带动量或权重衰减的优化器仍可能改变参数。
- 梯度累积本身无需保留前一个小批次的图。每个小批次重新执行前向即可。若多个损失共享同一计算图，应在更新参数之前完成全部求导。
- [Torch 兼容接口](../torch-optim.md) 通常由 `loss.backward()` 求导并由调用者清梯度。原生接口的 `step` 首个参数接收损失张量，不接受计算损失的闭包。
