# jittor.optim.Optimizer.load_state_dict

`jittor.optim.Optimizer.load_state_dict(state)`

<!-- implementation -->

把检查点中的超参数、优化器历史和待应用梯度恢复到当前优化器。加载时沿用当前参数对象，参数的数值由模型检查点恢复。先加载模型权重，再按保存时的参数分组和顺序构造同类优化器，最后调用 `opt.load_state_dict(state)`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `state` | dict | 必填 | 原生 [`opt.state_dict()`](optimizer-state-dict.md) 返回的字典，或从检查点读回的对应部分。若检查点包含 `"model"` 和 `"optim"` 两项，传入 `checkpoint["optim"]`。 |

## 返回值与副作用

返回 `None`。不要把返回值赋给 `opt`。恢复按组下标和组内位置配对，跳过保存的 `params` 对象。两个形状相同的参数交换顺序时，动量或矩可能被分配给错误的参数，加载过程无法通过名称识别这种情况。

- 保存的全局学习率、组内配置和计数器等会覆盖构造时相应的值。若要重新指定学习率，在加载后修改 `opt.lr`，同时检查每个组显式设置的 `"lr"`。
- 状态张量会复制并停止求导，NumPy 数组会转成停止求导的 `jt.Var`。梯度查找缓存会按需重建，加载后重新用 `p.opt_grad(opt)` 获取已恢复的梯度。
- 如果是在更新后保存的，从下一批开始。如果在梯度累积中途保存，可继续调用 [`backward`](optimizer-backward.md) 处理剩余样本。若求导已全部完成，直接调用 [`step()`](optimizer-step.md)。调用 [`zero_grad()`](optimizer-zero-grad.md) 会丢弃已恢复的待用梯度。

## 示例：从梯度累积中途继续

第一批贡献梯度 2，恢复后第二批再贡献 4。构造新优化器时故意使用不同的学习率，加载后恢复为 0.25。一次更新得到 `3 - 0.25 * (2 + 4) = 1.5`。本例用 Python 数值单独保存模型的唯一权重。

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([3.0])
opt = jt.optim.Optimizer([p], lr=0.25)
opt.backward((2 * p).sum())
weight = p.item()
state = opt.state_dict()

q = jt.array([weight])
resumed = jt.optim.Optimizer([q], lr=0.01)
result = resumed.load_state_dict(state)
assert result is None and resumed.lr == 0.25
assert resumed.param_groups[0]["params"][0] is q
assert q.opt_grad(resumed).item() == 2.0
resumed.backward((4 * q).sum())
grad = q.opt_grad(resumed).item()
assert grad == 6.0 and resumed.n_step == 2
resumed.step()
assert q.sync().location() == "cpu"
assert q.item() == 1.5 and p.item() == 3.0
print(resumed.lr, grad, q.item())
```

```text
0.25 6.0 1.5
```

## 格式检查与旧检查点

- `state` 及其中的 `defaults` 都必须是字典。若提供参数组，组数、各组参数数量以及动量、矩、计数等逐参数列表的长度须匹配。错误的长度或越界的 `_absent_grads` 坐标会引发 `ValueError`。
- 结构检查不能保证每个状态张量的形状和参数含义匹配。更换模型结构、参数顺序或优化算法时，请先核对对应关系。原生接口无法直接读取 [Torch 优化器](../torch-optim.md) 的状态格式。
- 对缺少 `_zero_grad` 的旧检查点，加载时会检查梯度是否含非零值，用来推断是否正在累积。这可能触发设备同步，也无法区分刚清零与恰好得到全零梯度两种情况。
