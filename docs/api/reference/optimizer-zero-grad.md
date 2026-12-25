# jittor.optim.Optimizer.zero_grad

`jittor.optim.Optimizer.zero_grad()`

<!-- implementation -->

丢弃这个优化器所有参数组中已累积的梯度。需要放弃某轮更新，例如发现训练样本有误时，调用 `opt.zero_grad()`，然后从下一次前向计算重新开始。原生 [`opt.step()`](optimizer-step.md) 在更新结束时会自动清梯度。

## 参数

无需参数。原生方法不接受 `set_to_none`。

## 返回值与副作用

返回 `None`。已有梯度缓冲会变成同形状、同数据类型、同设备的零张量。优化器同时清除本轮缺失梯度的记录。下一次 [`backward`](optimizer-backward.md) 从新的梯度开始累积。

| 场景 | 调用后的结果 |
|---|---|
| 首次求导前 | 可以安全调用。若尚无梯度缓冲，清零不会创建缓冲。此时用 `p.opt_grad(opt)` 查找梯度可能引发 `RuntimeError`。 |
| 已调用一次或多次 `backward` | 当前累积结果全部清零。若要保留记录，在清零前调用 `p.opt_grad(opt).tolist()`，直接保存梯度张量的引用可能读到后来的零值。 |
| 已执行 `step` | 再次清零不会撤销参数更新。未被改写的零缓冲可以复用。 |

参数值、学习率、[SGD](sgd.md) 动量、[Adam](adam.md) 的矩和各种计数器都会保留。要完全重新开始优化，可用当前参数重新构造优化器。

## 示例：放弃一次求导，保留动量

第一步的梯度为 2，动量为 2，参数由 3 变成 2.5。第二次求导得到 8，随后将它清零。下一步只用新梯度 1 和历史动量，得到 `0.5 * 2 + 1 = 2`，参数再减少 0.5。

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([3.0])
opt = jt.optim.SGD([p], lr=0.25, momentum=0.5)
opt.step((2 * p).sum())
assert p.sync().item() == 2.5
opt.backward((8 * p).sum())
discarded = p.opt_grad(opt).item()
result = opt.zero_grad()
assert result is None and discarded == 8.0
assert p.opt_grad(opt).item() == 0.0
assert p.item() == 2.5 and opt.n_step == 2
assert opt.param_groups[0]["values"][0].item() == 2.0

opt.step(p.sum())
assert p.sync().location() == "cpu"
assert p.item() == 2.0 and p.opt_grad(opt).item() == 0.0
print(discarded, p.item(), opt.n_step)
```

```text
8.0 2.0 3
```

## 常见问题

- 合并多个小批次时，中途调用 `zero_grad()` 会丢掉此前小批次的贡献。应在最后一个小批次求导完后统一更新。
- 希望跳过一次更新时，清零后直接开始下一批。紧接着调用无参数的 `step()` 仍可能借助历史动量或权重衰减改变参数。
- 从 [Torch 优化器](../torch-optim.md) 迁移时，注意原生接口由优化器累积梯度。多个优化器即使管理同一个参数，也各自持有自己的梯度缓冲。
