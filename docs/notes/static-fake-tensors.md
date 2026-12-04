# 静态 FakeTensor 元数据

FakeTensor 使用真实原生 metadata-only Var 作为 backing。逻辑设备可为 CPU、meta 或显式 `npu:N` ordinal，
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

已执行验收范围是静态 CPU 样本；新增有守卫 ACL 准入见下文。重叠输入样本、复杂布局复制、嵌套模式组合、数据依赖
标量/输出形状、符号形状和未支持的物理 placement 仍明确报错。下文有界 inference AOT
独立执行真实图，不会因前三项通过而返回成功。本能力不证明真实 NPU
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

此 eager 基础本身不建立图或产生编译产物；下文独立图编译器消费它。
该 leaf 不提供 FunctionalTensor 包装或调用方输入 mutation commit。
`torch.func.functionalize` 原来的 identity 返回已改为明确拒绝，避免把原函数当作
完成变换的函数。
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

外部输入存储别名、未知节点副作用、未声明的 `out=` 写入、元数据变更、符号视图参数、
非基本索引、非连续 reshape、autograd、Tensor 子类、meta/空张量及未支持的物理 placement 均明确
拒绝。支持图可用于兼容的具体形状和新数据，但该 pass 没有符号形状求解器或
任意 Python tracer。schema 声明的 custom `out` 参数使用相同的显式 mutation lowering。

## 有界 inference 算子 AOT

`jittor.compat.torch.aot_inference.compile_operator` 将一次已注册 opaque
可变 custom-op dispatch 捕获为真实 FX `GraphModule`，再通过 functionalization
pass 转换，后续输入执行这一固定图。捕获不执行数值 kernel，不保留样本 Tensor。
每次图调用通过高阶操作执行原 opaque kernel 一次，不追踪其内部实现，也不以
数值参考替代。schema 位置参数按位置调用，允许 Python kernel 使用不同形参名；
keyword-only 参数仍保留 schema 名称。

`dynamic=True` 时正维度大小是运行时输入，rank、dtype、标量与可选参数受守卫。
opaque 算子负责维度间约束；同一图执行新兼容形状和数值而不重新捕获，这不是
通用 SymInt 约束求解器。static 变体另检查精确 shape 与 stride。全部 mutation
元数据验证后，定向公有 `jittor.sync` 在任何 copy-back 前求值全部图返回值与
更新值，保护 lazy 表达式的旧输入读取，不进行全局同步或 Host 数据搬运。

两个 AOT opcheck 选择项均执行该编译器，独立验证 fake 元数据，并比较真实 eager
和图返回值及所有 mutation 后的参数。void 不能仅比较 `None` 就通过；图损坏、
缺失 copy-back、错误 fake 元数据都会失败。训练、未支持的物理 placement、外部共享存储
输入、数据依赖输出形状、随机副作用、列表、多返回值及不支持的 dispatch mode
仍明确拒绝。`torch.func.functionalize` 仍不支持。CPU 图执行不代表加速器执行
或完整官方 RMSNorm 测试矩阵通过。

底层 FX 代码生成器尚不支持默认参数签名，因此可识别的显式默认值 placeholder
明确拒绝。既有 placeholder API 无法区分显式 `None` 默认值与无默认值，这一旧签名
缺口仍不支持；节点 type 与元数据保留。算子编译器在捕获前已绑定包括 `None` 在内
的全部 schema 默认值。

custom fake 返回值在 dispatcher schema 边界校验：void 必须是 `None`，单 Tensor
不能套 list/tuple，多返回值接受数量和各项类型匹配的 list/tuple 并规范为 tuple。
fake 元数据检查不比较标量的数据值。

## 显式逻辑 NPU 元数据

`FakeTensorMode` 内的工厂与 `mode.empty_strided` 接受非负的显式 `npu:N`
元数据，不查询当前设备，也不初始化后端。底层仍是真实原生 Meta Var
（`_is_meta`、`location() == "meta"`、零指针），公开逻辑设备则是 `npu:N`。
元数据存储绑定逻辑类型与 ordinal：view 保留该身份，clone 创建独立存储，
别名不能重新标记到另一 ordinal。混合逻辑设备运算会明确拒绝。

无 ordinal 的 `npu`、CUDA/其他加速器标签、设备迁移和 fake 数据读取仍不支持。
ordinal 仅为元数据，不证明物理设备存在。逻辑元数据支持不授权实际 ACL 执行，
物理准入独立按下文验证；逻辑设备 Host 测试仅验证真实 Meta 存储。Native 的 Meta backing 与逻辑设备分离实现
作为机制参考；此处未运行 Native NPU 或官方 ACL 验收。

当前有界 custom-op provider 要求输入逻辑设备一致，即使 schema 包含名为
`device` 的参数也不例外。Native Torch 可能支持的跨设备 custom fake kernel
在此仍明确报 `NotImplementedError`；仅已有分配工厂允许显式指定新的输出逻辑设备。


## 原生物理 placement 准入

真实转换与有界 inference lowering 保留 CPU 路径，并加入 ACL 准入分支。
Meta 状态、placement backend、ordinal 与分配位置直接读取原生 Var descriptor，
不相信可覆盖的 Python 属性。ACL 要求显式 backend 2、与逻辑 `npu:N` 一致的
非负 ordinal、已加载且 source-current 的 ACL Core 及其后端注册；不请求设备
枚举或 SDK 初始化。lazy 分配可经本安装拥有的公开 pointer 方法物化，Host/disk
驻留、FollowRuntime placement 及自定义 ACL 子类明确拒绝。
Fake 构造在创建子类前后均验证原生 Meta backing。

存储身份含 backend 与 ordinal；输入、可写副本、更新和返回 Tensor 必须同设备。
捕获产物绑定物理设备并在执行时复核；全部更新经共同定向同步后、写回前再检查。
真实转换在 memo 命中前完成物理核验。逻辑 NPU Fake 的 `is_cuda` 为 True，以匹配
本 frontend 既有加速器 API 分类；`device` 仍为 `npu:N`，backing 仍为 Meta。
`get_device()` 返回显式 ordinal，CPU/meta 返回 -1。这些属性不启用 CUDA，
也不证明实际设备驻留。

CPU 执行、真实 Meta 与拒绝用例验证 Host 合同。实际 ACL 执行为 NOT_RUN，
仍需要经过整合审查且源码匹配的 Framework/Core cohort 和真实设备验收。
新增准入不证明 SDK 物理映射、设备算子覆盖或官方 RMSNorm 节点通过。


## 独立 strided 分配

`torch.empty_strided` 与 `Tensor.new_empty_strided` 为可由 basic slice 和
permute 表达、正 stride 逐级整除的非重叠布局分配独立真实存储。结果检查精确
shape、stride 与零 offset；矩形 backing 可含超过 Native 最小 storage span 的
末尾 padding，不以数据复制或 gather 冒充 view。方法继承接收者 dtype/device，
不受全局默认设备变更影响；`requires_grad` 默认 False，显式 True 创建 leaf。
Meta 布局使用无 bytes 的 `meta_strided_view`。真实重叠、零 stride、无法表达及
非规范空布局、pinned memory 和非 strided layout 明确拒绝。Native 支持其中部分
被拒绝布局；本实现是有界分配合同，不是一般 `as_strided` 改写。
