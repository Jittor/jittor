# jittor.optim.Optimizer.backward

`jittor.optim.Optimizer.backward(loss, retain_graph=False)`

<!-- implementation -->

计算损失相对于优化器中可训练参数的梯度，累加到各参数的梯度缓冲中。参数值保持不变。需要分批处理大批量数据，或想在更新前检查、裁剪梯度时，先调用 `opt.backward(loss)`，最后用一次 [`opt.step()`](optimizer-step.md) 应用梯度。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `loss` | jt.Var | 必填 | 与参数有可微路径的浮点损失张量。多元素损失按各元素之和求导。若要取平均，显式使用 `.mean()`。保留张量本身，`.item()` 得到的 Python 数值无法用于反向传播。 |
| `retain_graph` | bool | `False` | 是否保留本次前向计算的图，以便再次通过同一张图求导。缺省时允许释放已用完的图节点。 |

## 返回值与累积规则

返回 `None`。首次求导或[清空梯度](optimizer-zero-grad.md)后的第一次求导写入新梯度，后续调用将同形状的梯度逐元素相加。每次成功求导都使 `opt.n_step` 加 1。单独调用 `backward` 时，在默认的非捕获执行模式下，优化器会同步累积梯度，使前面小批次的中间结果可以释放。

- 要看参数 `p` 的当前梯度，在求导后、更新前读取 `p.opt_grad(opt)`。要保留数值记录，可用 `.tolist()`。要取得用于继续求导的梯度张量，使用 [`jt.grad`](grad.md)，优化器保存的梯度已停止求导。
- 每个小批次独立做前向计算时，无需保留上一批的图。若两个损失复用同一个前向结果，则先调用 `opt.backward(a, retain_graph=True)`，再调用 `opt.backward(b)`。只需要合计梯度时也可以一次调用 `opt.backward(a + b)`。
- 完成所有累积后可[裁剪梯度](optimizer-clip-grad-norm.md)，再调用 `opt.step()`。此时传入 `loss` 会再次求导，可能重复计入同一批数据，或因图已释放而失败。

## 示例：合并大小不同的批次

用参数 `p = 2` 拟合三个目标，分两批计算平均平方误差的梯度。第一批两个样本的梯度是 4 和 2，第二批一个样本的梯度是 6。每批都用平方误差之和除以总样本数 3，因此两次累积后得到 `(4 + 2 + 6) / 3 = 4`。

```python
import jittor as jt

jt.flags.use_cuda = 0
p = jt.array([2.0])
opt = jt.optim.Optimizer([p], lr=0.25)
for targets in ([0.0, 1.0], [-1.0]):
    error = p - jt.array(targets)
    result = opt.backward((error * error).sum() / 3)
    assert result is None

g = p.opt_grad(opt)
assert g.sync().location() == "cpu"
grad = g.item()
assert abs(grad - 4.0) < 1e-6
assert p.item() == 2.0 and opt.n_step == 2
opt.step()
assert abs(p.item() - 1.0) < 1e-6
print(opt.n_step, round(grad, 4), round(p.item(), 4))
```

```text
2 4.0 1.0
```

若每批已经取了平均值，把第 `i` 批的损失乘以该批样本占比 `n_i / N` 再求导。直接对两个批次的平均损失各乘以 0.5，会让较小批次中的每个样本占更大权重。

## 排查缺失梯度

普通单进程训练中，若可训练参数与损失没有可微路径，默认会发出警告。可在 `with jt.runtime.scope(missing_grad_error=1):` 中调用 `backward`，把警告变成错误。检查前向计算是否用了错误的参数对象、`detach()` 或 NumPy 转换。数值为零的导数与缺失梯度含义不同。若本轮所有小批次都未涉及某个参数，[AdamW](adamw.md) 会跳过该参数的衰减。
