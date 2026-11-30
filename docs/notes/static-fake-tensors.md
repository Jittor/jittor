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
