# jittor.Var.detach

`jittor.Var.detach()`

<!-- implementation -->

新建一个与原张量数值相同的张量，从这里切断反向传播到原张量的路径。一个中间结果要在两个分支中使用，只有其中一个分支需要向上游传递梯度时，可在另一个分支使用 `x.detach()`。

## 参数

无需参数。

## 返回值与存储

返回新的 `jt.Var`，保留原张量的形状、数据类型和存储步长。`jt.detach(x)` 等价于 `x.detach()`。原张量和它已有的梯度路径保持不变。

两者共享底层存储，创建新对象无需复制整份数据或将值读回主机。直接改写共享的内存也会影响另一方，还可能破坏反向传播需要的值。要保留一份可以独立编辑的主机副本，可用 [`x.numpy()`](var-numpy.md)。

## 切断路径与冻结张量

在原生 Jittor 的默认求导模式下，分离出的浮点张量自身仍可作为新的求导起点。对 `d = x.detach()` 而言，[`jt.grad(loss, d)`](grad.md) 可以得到后续运算对 `d` 的梯度，而这条路径的梯度不会回传给 `x`。

如果希望新分支把该值当作常量，可用 `x.detach().stop_grad()`。如果要冻结原对象，直接调用 [`x.stop_grad()`](var-stop-grad.md)。仅写 `x.detach()` 并丢弃返回值，后续使用的 `x` 仍沿原路径求导。

本版本的 `detach_inplace()` 是 `start_grad()` 的别名。在已停止求导的浮点张量上，它会重新开启梯度跟踪。要分出独立的计算路径，用 `detach()`；要冻结当前对象，用 `stop_grad()`。

## 示例

设 `d = (2 * x).detach()`，损失为 `(x * d).sum()`。求导时把 `x` 和 `d` 看作两个独立输入。因此对 `x` 的梯度为 `d`，对 `d` 的梯度为 `x`。若直接使用 `2 * x`，乘积两项都依赖 `x`，对 `x` 的梯度会变成 `4 * x`。

```python
import jittor as jt

jt.flags.use_cuda = 0
x = jt.array([2.0, 3.0])
twice = 2 * x
d = twice.detach()
assert d is not twice
assert d.requires_grad and not d.is_stop_grad()
assert list(d.shape) == list(twice.shape)
dx, dd = jt.grad((x * d).sum(), [x, d])
assert dx.sync().location() == "cpu"
assert dx.tolist() == [4.0, 6.0]
assert dd.tolist() == [2.0, 3.0]
print(dx.tolist(), dd.tolist())
```

```text
[4.0, 6.0] [2.0, 3.0]
```
