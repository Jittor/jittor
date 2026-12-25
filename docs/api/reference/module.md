# jittor.Module

`class jittor.Module(*args, **kw)`

<!-- implementation -->

神经网络层和模型的基类。把重复使用的参数和子层保存在 `__init__` 中，把每次输入要执行的计算写在 `execute` 中。这样可以把整个模型当作函数调用，也能一次取出所有参数交给优化器。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 任意位置参数 | 空元组 | 基类接受额外的位置参数，当前实现不使用它们。子类应自行解释输入特征数等构造选项。 |
| `**kw` | 任意关键字参数 | 空字典 | 基类接受额外的关键字参数，不会自动把它们保存成属性。请在子类中声明并保存所需配置。 |

通常在子类的构造函数开头写 `super().__init__()`，初始化子模块、参数和缓冲区的管理结构。构造时传给模型的配置与每次调用时传给 `execute` 的数据相互独立。

## 调用与返回

`layer(*args, **kw)` 把本次输入传给子类的 `execute(self, *args, **kw)`，返回它的计算结果。输入和输出形状由子类规定，可以返回单个 `jt.Var` 或多个结果。基类没有默认前向运算，直接调用未实现 `execute` 的模块会抛出 `NotImplementedError`。

例如逐特征缩放层接受形状 `(..., D)` 的输入，每个特征一个权重，形状为 `(D,)`。广播使所有样本共享同一组权重，输出保持 `(..., D)`。输入前面可以有任意多个维度。

## 怎样保存子层、参数与缓冲区

| 在构造函数中的写法 | 角色 | 访问与保存 |
|---|---|---|
| `self.proj = jt.nn.Linear(4, 2)` | 子模块 | 递归查找参数时可见 `proj.weight`、`proj.bias`，模式切换也会传给子层 |
| `self.weight = jt.ones((4,))` | 参数 | 普通公开 `jt.Var` 属性默认列入 `parameters()` 和 `state_dict()` |
| `self.register_buffer("center", value)` | 持久缓冲区 | 可用 `self.center` 读取，列入 `named_buffers()` 和 `state_dict()`，优化器通过 `parameters()` 取不到它 |
| `self.register_buffer("mask", value, persistent=False)` | 非持久缓冲区 | 随模块移动设备，保存模型时省略。适合可重建的掩码 |

`register_buffer(key, value=None, persistent=True, **kwargs)` 返回注册的值。`None` 可用于预留位置。注册决定张量的归属，常量是否参与求导由张量本身控制。固定常量可在注册前调用 `value.stop_grad()`。

- `parameters(recurse=True)` 返回参数列表。`named_parameters(recurse=True)` 返回 `(名称, 张量)` 列表。两者都只返回一次共享权重，带名称时使用首次遇到的路径。传 `recurse=False` 只看本层。
- `named_buffers(recurse=True)` 列出持久和非持久缓冲区。`children()` 仅列直接子层，`modules()` 包含模块自身与所有后代。对应的 `named_children()` 和 `named_modules()` 同时提供名称。
- `add_module(name, module)` 动态添加子层。`apply(func)` 递归调用 `func(module)`，先访问子层，再访问父层，适合统一初始化。两个方法均返回当前模块。

## 训练、评估与求导

| 目标 | 调用 | 效果 |
|---|---|---|
| 查看当前模式 | `model.training` 或 `model.is_training()` | 默认为 `True` |
| 切换整棵模型的模式 | `model.train()` 或 `model.eval()` | 返回模型本身。影响 Dropout、BatchNorm 等层的行为，保留参数原有的梯度设置 |
| 冻结或解冻参数 | `model.requires_grad_(False)` 或 `model.requires_grad_(True)` | 递归修改参数并返回模型。冻结后仍可对参与运算的可微输入求导 |
| 推理时跳过梯度记录 | 先 `model.eval()`，再在 `with jt.no_grad():` 中调用模型 | 让层使用评估行为，同时省去这段计算的梯度记录 |

`model.cpu()` 或 `model.to(device=..., dtype=...)` 原地转换参数和缓冲区，并返回同一个模块。为 `to` 指定类型时只接受浮点或复数目标类型，整数缓冲区保留原类型。输入张量需另行准备到相应设备。

## 导出和恢复状态

`state_dict(to=None, recurse=True, destination=None, prefix="", keep_vars=None)` 按路径保存参数和持久缓冲区。共享权重会出现在每个注册名称下。`recurse=False` 只导出本层，`prefix` 添加键名前缀，`destination` 可指定写入并返回的映射。

默认字典持有模型当前的张量。显式传 `keep_vars=False` 会分离求导关系，但张量仍可共享存储。要在训练中保留某一步的数值，使用 `state_dict(to="numpy")` 导出独立数组，或调用 `save(path)` 写入文件。

先构造结构和形状匹配的模型，再用 `load_state_dict(params)` 或 `load(path)` 载入。两者都会更新已有模型，形状不匹配会抛出 `RuntimeError`。恢复模型权重后仍需设置训练或评估模式。精确续训时还需单独保存和恢复[优化器](../optim.md)等状态。

## 示例

给两个特征分别减去固定中心值，再乘上可学习的权重。两条样本减去中心值后是 `[1, 2]` 和 `[4, 4]`，所以输出总和对权重的梯度为 `[5, 6]`。示例在评估模式下验证梯度，并把状态载入另一个初始权重为零的模型。

```python
import jittor as jt

jt.flags.use_cuda = 0

class CenteredScale(jt.Module):
    def __init__(self, scale):
        super().__init__()
        self.weight = jt.array(scale, dtype="float32")
        self.register_buffer("center", jt.array([1.0, 2.0]).stop_grad())

    def execute(self, x):
        return (x - self.center) * self.weight

layer = CenteredScale([2, 3])
assert [name for name, _ in layer.named_parameters()] == ["weight"]
assert [name for name, _ in layer.named_buffers()] == ["center"]
assert set(layer.state_dict()) == {"weight", "center"}

x = jt.array([[2.0, 4.0], [5.0, 6.0]])
layer.eval()
assert not layer.training
y = layer(x).sync()
assert y.location() == "cpu"
assert y.tolist() == [[2.0, 6.0], [8.0, 12.0]]
dw = jt.grad(y.sum(), layer.weight)
assert dw.tolist() == [5.0, 6.0]

restored = CenteredScale([0, 0])
restored.load_state_dict(layer.state_dict())
restored.eval()
with jt.no_grad():
    assert restored(x).tolist() == y.tolist()
print(y.tolist(), dw.tolist())
```

程序会打印预测值和权重梯度。

```text
[[2.0, 6.0], [8.0, 12.0]] [5.0, 6.0]
```

## 常见问题

**为什么优化器漏掉了某个子层？** 普通 Python 列表中的模块不会作为直接子层登记。改用 `jt.nn.ModuleList`、`jt.nn.Sequential` 或逐个调用 `add_module`。在创建优化器前用 `named_parameters()` 核对参数路径。每次调用临时生成的张量宜保存在局部变量中，避免误作参数。

**为什么前向钩子没有运行？** 使用 `layer(x)` 进入模块调用流程。直接调用 `layer.execute(x)` 会绕过钩子。`register_forward_hook(func)` 默认在前向后调用 `func(module, args, output)`。只观察输出时让回调返回 `None`，其他返回值会替换输出。用返回的句柄执行 `handle.remove()` 可单独移除该钩子。
