# torch.Tensor.detach

`torch.Tensor.detach()`

<!-- implementation -->

从当前数值开始一条独立的计算分支，停止该分支向原计算传播梯度。常见用法是把模型产生的目标值固定下来，只让预测分支参与反向传播。

## 参数

无需参数。

## 返回值与存储

`x.detach()` 返回新的叶子张量，形状、数据类型和设备与 `x` 一致。Torch 兼容模式下，结果的 `requires_grad` 为 `False`，`grad_fn` 为 `None`。原张量的求导状态不变。

结果与原张量共享底层存储。原地修改其中一方可能改变另一方的值，还可能影响反向传播所需的数据。若需要可以独立修改的副本，使用 `x.detach().clone()`。只调用 [clone](torch-tensor-clone.md) 会保留梯度路径。

若想从当前值重新开始求导，可以对分离后的张量调用 [requires_grad_](torch-tensor-requires-grad.md)。新梯度会累积到这个叶子上，之前的计算历史仍然断开。

若紧接着要通过另一个分离视图改写原张量，先用 `x.detach().clone().sync()` 完成快照。当前兼容层中尚未执行的复制可能读到修改后的值。参见[快照示例](../../tutorials/gradient_branches.md)。

## 示例

计算 `x * x.detach()` 的和。第二个因子的值与 x 相同，求导时按常量处理，因此梯度为 x。

```python
from jittor.compat.shim import activate
activate()
import torch

x = torch.tensor([2., 3.], device="cpu", requires_grad=True)
target = x.detach()
assert target.sync().location() == "cpu"
assert target.is_leaf and not target.requires_grad and target.grad_fn is None
assert target.data_ptr() == x.data_ptr()
loss = (x * target).sum()
loss.backward()
assert loss.item() == 13.0
assert x.grad.tolist() == [2., 3.]
assert target.grad is None
print(loss.item(), x.grad.tolist())
```
