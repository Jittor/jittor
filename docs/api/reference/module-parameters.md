# jittor.Module.parameters

`jittor.Module.parameters(recurse=True) -> List`

<!-- implementation -->

收集模型的参数张量，常用于创建优化器或统计参数量。先完成模型构造和权重共享设置，再调用 `model.parameters()`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `recurse` | bool | `True` | 默认包含当前模块和所有已登记的子模块。设为 `False` 只返回当前模块直接持有的参数。 |

## 返回值和筛选规则

返回由 `jt.Var` 对象组成的 Python 列表。列表中的元素就是模型当前持有的参数。没有参数时返回空列表。同一个对象即使挂在多个名称下也只出现一次。`len(params)` 是张量个数，`sum(p.numel() for p in params)` 才是所有参数的元素总数。

- 原生 [Module](module.md) 通常把公开的 `jt.Var` 属性当作参数。用于统计量或掩码的张量应通过 [register_buffer](module-register-buffer.md) 注册。缓冲区不进入参数列表。
- 冻结只改变求导设置。`stop_grad()` 或 `requires_grad_(False)` 不会把已有参数移出列表。若只统计允许求导的参数，可按 `p.requires_grad` 筛选。
- 收集结果不会随模型新增子层而自动扩展。改变模型结构后，重新调用 [named_parameters](module-named-parameters.md) 核对路径，并确认优化器持有正确的对象。

## 示例

父模块有一个偏置，子模块有一组两个元素的权重。加上共享别名和缓冲区后，仍只有两个参数张量、三个参数元素。

```python
import jittor as jt

jt.flags.use_cuda = 0
model = jt.Module()
model.bias = jt.array([1.])
model.block = jt.Module()
model.block.weight = jt.array([2., 3.])
model.block.shared = model.block.weight
model.register_buffer("count", jt.array([4]))
params = model.parameters()
assert len(params) == 2 and sum(p.numel() for p in params) == 3
assert model.parameters(recurse=False)[0] is model.bias
assert {id(p) for p in params} == {id(model.bias), id(model.block.weight)}
total = (model.block.weight + model.bias).sum().sync()
assert total.location() == "cpu" and total.item() == 7.
```
