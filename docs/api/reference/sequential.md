# jittor.nn.Sequential

`class jittor.nn.Sequential(*args)`

<!-- implementation -->

把一串操作组合成一个可调用的模块。`nn.Sequential(a, b, c)(x)` 按顺序计算 `c(b(a(x)))`。例如两层感知机可以写成 `nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))`。

## 参数

| 名称 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `*args` | 模块实例、可调用对象、可迭代对象或 OrderedDict | 可省略 | 按传入顺序加入各层。列表、元组或生成器按元素展开，`collections.OrderedDict` 保留自定义名称。 |

## 调用与返回

`model(x)` 接收一个对象，依次用各层的返回值替换它，最终返回最后一层的结果。空容器原样返回输入。容器本身不改变形状或类型。上面的感知机将 `(N, 8)` 依次变成 `(N, 16)`、`(N, 16)`、`(N, 2)`。检查相邻层能否衔接时，对照前一层的输出形状和后一层的输入要求。

如果一层返回元组，下一层收到整个元组作为一个参数。需要拆分多个参数、保留中间特征做残差相加或根据输入选择路径时，可以在自定义 [Module](module.md) 的 `execute` 中明确写出数据流。

## 访问、共享与修改

- 按位置用 `model[0]`、`model[-1]` 取层。默认名称为 `"0"`、`"1"` 等。使用 `OrderedDict` 命名后，也可以按名称取层。普通 `dict` 迭代产生键，不能直接用作这里的命名映射。
- `model[:2]` 创建新容器，保留原名称并共享原子层。替换切片容器中的一层不会替换原容器中的对应层，修改共享层的权重则对两边都生效。
- `append(layer)` 追加一层，`extend(layers)` 追加多层。`insert(i, layer)` 会按位置重建所有数字名称，包括先前自定义的名称。模型按名称保存参数时要留意这一变化。
- 传入 `nn.ReLU()` 这样的实例。普通函数也可参与前向计算，但容器遍历参数时只递归进入 `jt.Module` 子层。若函数闭包引用了可训练参数，请用模块显式持有它们。

## 示例

按名称取出投影层，并用切片得到只做投影的子网络。投影结果中的负数在完整网络中经过 ReLU 变为零。

```python
from collections import OrderedDict
import jittor as jt
from jittor import nn

jt.flags.use_cuda = 0
model = nn.Sequential(OrderedDict([
    ("project", nn.Linear(2, 1, bias=False)),
    ("activate", nn.ReLU()),
]))
prefix = model[:1]
assert prefix[0] is model["project"]
prefix[0].weight.assign(jt.array([[1., -1.]]))
x = jt.array([[1., 4.], [5., 2.]])
raw = prefix(x).sync()
y = model(x).sync()
assert y.location() == "cpu"
assert list(y.shape) == [2, 1]
assert raw.tolist() == [[-3.], [3.]]
assert y.tolist() == [[0.], [3.]]
print(raw.tolist(), y.tolist())
```

预期输出

```text
[[-3.0], [3.0]] [[0.0], [3.0]]
```

## 常见错误

直接传入的 `None` 位置参数会被跳过，但列表中的 `None` 或 `append(None)` 会留下占位项，执行到那里就会尝试调用 `None`。组装可选层时应先过滤占位项。
