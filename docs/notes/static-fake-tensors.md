# 静态 CPU FakeTensor

FakeTensor 使用真实原生 metadata-only Var 作为 backing。逻辑设备是 CPU，
存储设备是 meta；它不拥有数据缓冲区，不能读取、迁移或执行该存储。
`FakeTensorMode.from_tensor(..., static_shapes=True)` 缓存对象转换，保留同一
存储的别名、shape、stride、storage offset、dtype 和 requires-grad 元数据。
原生 `meta_strided_view` 使用图边保留源的生命周期并校验窗口与整数溢出。

模式调用注册的 fake/Meta kernel，禁止落入真实 CPU kernel。对于非内置、
至少有一个可变 Tensor 参数且无返回值的自定义算子，使用 PyTorch 的通用
空返回值推导：仅模型化数据修改，不执行数值核或替代真实执行。不可变或
有返回值的算子必须提供真实 fake 实现。模式退出及异常恢复线程局部状态。

`torch.library.opcheck(..., test_utils="test_faketensor")` 独立执行 fake 与真实
CPU 路径，比较输出形状、dtype、逻辑设备、requires-grad、offset 和有效 stride，
以及输入/输出存储别名、返回输入对象和输出之间别名三个整体谓词。
调用方样本通过真实复制保护；数值比较不能替代此检查，schema 修改检查也单独执行。

当前范围是静态 CPU 样本。重叠输入样本、复杂布局复制、嵌套模式组合、数据依赖
标量/输出形状、符号形状、加速器模拟、functionalization 和 AOT 仍明确报错。
`test_aot_dispatch_dynamic` 不会因前三项通过而返回成功。本能力不证明真实 NPU
计算、完整官方 RMSNorm 节点或完整 Support 工作流通过。

当前静态范围不包含带梯度输入的自定义 autograd 包装、反向算术快捷运算、内存格式迁移或 inplace-view 检查；这些路径明确报错。注册算子与已接入的正向算术在 mode 外会按 FakeTensor 的真实 owner 重新进入模式，内部 metadata kernel 单独抑制重入。

## 自定义算子的 eager mutation lowering

`torch._higher_order_ops.auto_functionalize.auto_functionalized(op, **kwargs)`
现在提供有界的真实 CPU eager 实现。它按 schema 顺序复制声明为可写的 Tensor，
保留可表达的 shape、stride、storage offset、dtype 与设备；执行真实注册算子一次，
返回原输出，随后是更新后的可写参数。无返回值算子的首项是 `None`。调用方输入不
写回，未声明可写的参数保持对象身份；kernel 必须遵守真实 schema，未声明 mutation
仍由独立 `test_schema` 检查，不能由此 lowering 替代。

支持静态、非空、无梯度的普通 CPU Tensor，以及可通过真实 slice/reshape/permute
表达的非重叠 padded/permuted 布局。可选可写 Tensor 为 `None` 时保留 `None`。
只读参数与可写参数之间或可写参数之间共享存储、重叠/未知布局、Tensor 列表、
符号形状、Tensor 子类、autograd、FakeTensor/proxy/dispatch-mode、选择性 reinplacing
都明确拒绝；输出不得与输入或其他输出共享存储，kernel 不得更改可写输入元数据。

这只是后续 functionalization 的 eager 基础，不建立图，不产生编译产物，
不提供 FunctionalTensor、输入 mutation commit 或动态 AOT。
`torch.func.functionalize` 原来的 identity 返回已改为明确拒绝，避免把原函数当作
完成变换的函数。`test_aot_dispatch_dynamic` 与 `test_aot_dispatch_static` 仍失败。
本阶段不能作为 23 个 RMSNorm 官方 AOT 节点或 NPU 执行通过的证据。

## 已捕获 CPU FX 图的 functionalization

`jittor.compat.torch.functionalization.functionalize_graph(graph_module)` 将已有
FX 图中支持的原地更新转为可执行 SSA Tensor 表达式。基本切片、连续 reshape、
transpose 和 permute 保留逻辑别名根；写入通过非原地算术与公有的表达式
`jittor.setitem` 重建根，后续读取和返回视图使用最新根，先前计算保留旧值。
可变 custom op 使用 schema 约束的 `auto_functionalized` 高阶操作。

结果是真实新 `GraphModule`，返回 `(outputs, updated_inputs)`，并以
`mutated_input_indices` 标明更新输入的位置。调用者输入不变，返回视图可与返回的
更新根共享存储。这里没有实现 `torch.func.functionalize` 的输入 copy-back，
也没有实现 `remove='mutations_and_views'`。生成图执行不重新进入原 Python 函数，
不调用原普通 inplace 方法；它不是 CPU 设备 capture 或机器码编译产物。

外部输入存储别名、未知节点副作用、`out=` 写入、元数据变更、符号视图参数、
非基本索引、非连续 reshape、autograd、Tensor 子类、meta/空张量及加速器均明确
拒绝。支持图可用于兼容的具体形状和新数据，但本阶段没有符号形状求解器、自动
捕获或 dynamic AOT checker；两个 AOT opcheck 选择项仍明确报错。
