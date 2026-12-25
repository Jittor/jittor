# torch.nn.ModuleList

`class torch.nn.ModuleList(*args)`

<!-- implementation -->

按位置保存子模块，同时让父模型能够发现这些子模块的参数和缓冲区。适合重复的网络块、并行预测头或按条件选择的层。把容器赋给父模块的属性，便于统一保存和切换训练模式。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 模块或模块可迭代对象 | 无 | 通常传入一个模块列表或生成器。无参数时为空，可用 `append`、`extend` 或 `insert` 添加模块。 |

## 访问与注册

`layers[i]` 返回第 i 个模块，支持负索引。遍历时按存放顺序返回各个模块。数字索引也用于命名参数，例如第一层的权重可出现在 `state_dict()` 的 `0.weight` 中。插入或删除模块可能改变后面各层的编号，加载检查点时应保持结构一致。

此兼容层与原生 Jittor 都沿用 [Sequential](sequential.md) 实现 `ModuleList`。这里直接调用容器可以串行执行层。为了使控制流在其他 Torch 环境也保持清晰，请显式取出模块执行，需要固定串联时使用 [torch.nn.Sequential](torch-sequential.md)。

列表重复表达式 `[layer] * 3` 会共享同一组参数。若要三个独立的层，在循环中分别构造。

## 示例

两个线性层独立读取同一对特征，分别计算和与差。它们的输出都只有一列，因此不能直接把第一层的输出传给需要两列输入的第二层。

```python
from jittor.compat.shim import activate
activate()
import torch

heads = torch.nn.ModuleList([
    torch.nn.Linear(2, 1, bias=False, device="cpu") for _ in range(2)
])
with torch.no_grad():
    heads[0].weight.copy_(torch.tensor([[1., 1.]], device="cpu"))
    heads[1].weight.copy_(torch.tensor([[1., -1.]], device="cpu"))
x = torch.tensor([[5., 2.]], device="cpu")
outputs = [head(x) for head in heads]
assert all(y.sync().location() == "cpu" for y in outputs)
assert [y.item() for y in outputs] == [7., 3.]
assert set(heads.state_dict()) == {"0.weight", "1.weight"}
print([y.item() for y in outputs])
```
