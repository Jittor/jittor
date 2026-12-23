# ACL 后端契约

[本栏目目录](../index.md) · [English](acl-backend-contracts.en.md)

- 状态：已接受。仅主机契约已实现并有门禁；昇腾 910B3/CANN 上的设备验收是另一项仍需完成的
  门禁。
- Owner：ACL 后端维护者
- 复查触发：某个 runner 不再使用 `BaseOpRunner::launch`、属性 schema 变化、描述符缓存被挂到
  某个 runner 上，或 `BackendOps` 改变 ABI 时

本页是 ACL（Ascend/CANN）后端的开发者契约：runner 如何发射、算子属性如何从 Python 传到
C++、描述符缓存外壳保证什么，以及什么才算设备证据。构建布局、注册与
`jt.code(..., backend="acl")` 的源码规则见[算子分派](../runtime/operator-dispatch.md)（"ACL kernel 注册"与
"后端回退策略"）；安装与日常使用见[昇腾 910B 指南](../../guides/hardware/ascend-910b.md)。

## 仅主机证据能证明什么

没有硬件也可以推进代码组织。仅主机证据（stub SDK 语法检查、纯 CPU 解码器探测、静态源码契约）
可以确立一条代码边界，但**不得**被报告为 NPU 验证。真实的昇腾 910B3/CANN 验收仍是独立的设备
门禁，且每次此类运行都必须证明没有 CPU 回退。

## 标准归属者的共享发射器迁移已关闭

标准的 ACL workspace/查询/执行尾部集中在 `BaseOpRunner::launch`
（`backends/acl/kernels/native/base_op_acl.cc`）。最后几个自己直接调用 aclnn 执行的标准归属者
——SWhere、Sigmoid 反向、BatchNorm 前向与 BatchNorm 反向——都已改为经过它，各自保留其同步执行
策略；BatchNorm 反向仍然在发射完成同步之后才释放它的输出掩码。因此一次失败的 `aclnn` 执行会
带上算子名和解码后的 ACL 状态抛出，而不是打印一行日志、让输出保持未定义、图却继续跑下去。

收口时的清点是"全部 71 个 `executeOp` 归属者都不再有尾部"；此后新增的归属者直接按 `launch`
编写，`tests/_helpers/acl_launch_tails.py` 的普查仍然找不到手写的尾部（现在统计到 91 个归属
者）。Reduce prod 的三条路径——整张量、单轴、以及跨中间张量的分阶段多轴归约——都调用
`launch`，分阶段那条异步调用，使其无条件屏障仍然落在中间张量被释放之前。有两个归属者出于共享
尾部无法表达的原因保留了自己的 `syncRun()`：AdamW 循环在最后一步之后同步一次，而不是每个张量
同步一次；分阶段 product 路径在释放其中间张量之后同步。KVCacheMemcpy 从来没有尾部；它是一条
逐 token 的 `aclrtMemcpyAsync` 路径，没有 aclnn workspace 执行器，也不在下面的属性与描述符契约
之内。

同一次转换也关闭了静默失败：过去失败的 product 会把未改动的输出缓冲当作归约结果返回，失败的
`aclnnMaxDim`/`aclnnMinDim` workspace 查询则让值与索引都保持未初始化。现在两者都会抛出。这条不
变量（没有任何族自己发起执行调用、自己分配 workspace 或自己处理查询失败）由
`tests/structure/backends/acl/test_acl_launcher_contract.py` 与
`test_acl_runner_failure_contract.py` 断言，而不是靠站点计数。
`tools/build/acl_launch_program.py <old-tree> <new-tree>` 把每个归属者化简成它的（workspace 查询、
执行入口、同步策略）token 流，因此可以证明一次发射器重构没有改变任何设备可见的序列。

在 sourced CANN 并确认设备之后，在昇腾 910B3 上验证：

用 `npu-smi info` 核对设备，运行 `tests/backends/acl/test_acl.py` 与 `test_aclop.py`。由资源调度器分配可见卡，启用同步诊断并拒绝回退。

只有归属者确实在 NPU 上执行、并有独立的结果/梯度检查时，这次运行才作数。每个归属者都必须在
`forbid_backend_fallbacks()` 内同步，并记录 `backend_fallback_count()` 增量为零。回退尝试**不是**
NPU 验证，即使该请求被拒绝并被测试捕获也一样。保留 `execute launcher failed` 与
`aclrtSynchronizeStream failed` 诊断用于失败归因；日志匹配不是回退验收门禁。用 `sync_run=0`
重跑一次，确认异步路径在同样的检查下仍然在 ACL 上发射。没有 CANN 与昇腾设备的主机不得为发射器
改动报告硬件验证。

## 没有 CANN 时对 ACL 源码做语法检查

没有 CANN 的主机仍可以针对生成的 stub SDK 解析 ACL 翻译单元；见
[jittor-ascend-acl](https://github.com/JittorEcosystem/jittor-dev-skills/blob/main/skills/jittor-ascend-acl/SKILL.md)。该检查能抓到解析错误、未知标识符，以及把 workspace 查询传
到了本该是发射器的位置。它无法检查 `aclnnXxxGetWorkspaceSize` 调用的实参，因为不装 SDK 就无从
得知那些签名。它不是硬件验证。

## 结构边界

- `AclOpFunctions` 的类型擦除已实现：一个统一的查询回调和一个带检查的执行指针取代了按签名区分
  的槽位（`backends/acl/include/acl_op_registry.h`）。分组的一元/cast/二元/add 查询族保留其参数
  适配；其它 runner 保留其带类型的直接查询。`backends/acl/src/acl_jittor.cc` 中有一份不可变的
  注册表，跨翻译单元共享，所有消费者与预检签名检查都使用它。
- 属性数据管道已为属性归属者接通：Softmax 及其反向、Triu、Flip、Cumsum、Gather 与 Scatter，以及
  卷积、归一化、池化、索引、注意力与 matmul 各族，都在 `acl_code_attributes.h` 中声明 schema，
  它们的 Python 构造器改为通过 `_code.py` 发送值，而不是把值插值进生成的源码。数据通道契约见
  下文。
- 描述符缓存仍然是仅主机的壳体。目前没有 runner 缓存 `aclTensor` 描述符；在挂上任何按形状索引的
  缓存之前，必须先接通归属与失效机制，而且在地址仍可变时不得按形状缓存描述符。

属性归属者与它的 Python 调用方、前向/反向属性构造、wire schema 和 key 契约一起迁移。只改一处
生成的赋值，留下的是一个不完整的边界。

## 原子属性迁移门禁

| 字段 | 必需的不变量 | 静态证据 |
| --- | --- | --- |
| `schema_version`/`op` | 解码之前校验版本与注册归属者 | 解码器拒绝未知版本或归属者 |
| 标量/向量值 | 保留类型标签、必需/默认规则与规范向量顺序 | schema 契约覆盖合法与畸形记录 |
| 生成的 `OpAttr` | C++ 接收解码后的值，不解析生成的源码文本 | 该归属者没有属性字符串插值 |
| JIT/缓存 key | 编译代码标识归属者/schema 与张量签名；属性标识使用排序后的类型化值与 schema 版本 | 不同属性共享源码但保持不同的数据；规范 key 排除指针/对象标识 |
| 失败路径 | 畸形数据抛 `UserError`；内部 schema 不匹配抛 `InternalInvariantError` | 负向用例在任何 ACL 调用之前断言 |

JIT 源码包含一个固定的解码器调用，而不是插值进去的属性值。CodeOp 持有每次调用的数据映射。解码
后的规范 key 不是编译后的 kernel key：改变运行时维度不会重新编译解码器。
`apply_acl_code_attributes` 在有界线程局部表中按不同的 payload 记忆化解码，因此每次执行都会变化
的 payload（例如带种子的 dropout）无法让它无界增长。描述符缓存与注册表改动仍与属性切片分成独立
的原子改动，以便各自评审和回滚。

## 数据通道 schema 与解码器

wire schema 是一张带版本、以算子为作用域映射：

- `schema_version`：整数，当前为 `1`，必需；
- `op`：与已注册 ACL 归属者匹配的不可变字符串，必需；
- 标量字段：带类型的 `int64`、`float64` 或 `bool`；缺失字段使用算子文档化的默认值，绝不隐式取
  零；
- 向量字段：类型一致的同质 `int64[]`/`float64[]`/`bool[]`；缺失向量使用显式的空/默认值；
- `cache_key`：排序后的 `(field_name, type_tag, value)` 元组加上 schema 版本；禁止指针地址与
  Python 对象 id。

非有限浮点值被拒绝。C++ key 序列化器始终使用 `std::locale::classic()`，因此使用逗号小数分隔符的
主机与使用句点的主机把同一个 float 序列化成相同结果，图在一台主机上准备、在另一台主机上执行时
key 也保持稳定。

共享的 C++ 解码器边界是 `backends/acl/include/aclops/acl_data_channel.h`。生产适配器
`acl_code_attributes.h` 是一个消费者；解码器在归属者构造 `OpAttr` 之前校验算子名、schema 版本、
类型标签与必需字段。该头文件不包含 ACL/CANN 头，可以在纯 CPU 主机上编译。它的 CodeOp wire 桥是
`acl_code_data.h`；属性类与 runner 赋值仍留在感知 CANN 的适配器里。

`AclDecodedData decode_acl_data` 接收 `const AclDataRecord& record`、预期算子名和属性模式，返回解码后的字段，并写入 `canonical_cache_key`。

Python 那一半是 `backends/acl/kernels/ops/acl_data.py`，不依赖 CANN。`validate_acl_data()` 应用
schema 默认值、拒绝未知或类型错误的字段，并给出与地址无关的 `canonical_cache_key`。
`encode_code_data()` 通过既有的字符串到 double 的 DataMap 发送记录：有符号 int64 值使用两个精确
的 uint32 通道，因此超过 2^53 的值不会被舍入。保留前缀内的未知键被拒绝；其它 CodeOp 数据不受
影响。

`AclDataOwner` 持有不可变的算子名与 schema 副本，并暴露 `op()`、`schema()`、
`decode(record, canonical_cache_key)` 与 `consume(record, canonical_cache_key, consumer)`。构造
归属者时会校验其 schema（包括某个没有默认值的字段上的非法类型标签），并拒绝空算子名为
`InternalInvariantError`，因此错误的注册表声明永远不会被误判成调用方数据。畸形的用户数据——未知
字段、错误类型、缺少必需值、非规范的向量表示，或不受支持的 schema 版本——在任何 ACL 调用之前抛
`UserError`。

`consume()` 把 `AclDataView` 传给回调：一个借用、不可拷贝、不可移动的视图，带类型化访问器
（`int64`、`float64`、`boolean` 以及三种向量形式）、`has(name)` 和已校验的元数据。消费者请求错误
类型或不存在的字段会得到 `InternalInvariantError`。视图只在回调期间有效：发射器把值拷贝进自己的
属性对象，不得保留该视图。`AclAttrRunnerContract` 在其上再加一份固定的 `AclAttrBinding` 列表；
构造时拒绝重复、未声明或类型不兼容的绑定，其视图拒绝绑定之外的字段。

## 描述符标识与缓存外壳

仅有属性 key 不构成描述符标识。描述符 key 还包含完整形状（空形状是合法的零维情形）、dtype、
layout 与 device；字符串在固定的 key 版本下带长度前缀，负维度、空元数据、指针值与 Python 对象
id 在查找之前就被拒绝。为另一个设备、layout 或形状准备的描述符不能因为算子与属性匹配就被复用。

`AclDescriptorKey`、`canonical_descriptor_key()` 与 `make_descriptor_key()` 在
`acl_data_channel.h` 中实现这一点；`descriptor_cache_key()` 与 `DescriptorCache` 在
`acl_data.py` 中与之对应，在每个修改或查找入口之前校验完整 key。`AclDescriptorCache<T>` 是一个
生命周期外壳：调用方提供值和构造器，外壳从不创建、别名或保留裸的 `aclTensor`。两半都提供：

- 只构建一次的 `get_or_create`，以及在已有条目上租用的 `acquire(key)`；
- `is_current(handle)`/`get(handle)`，在租约过期或畸形时以内部错误失败关闭，以及
  `release(handle)`，对过期租约是 no-op（`false`），因此迟到的回调无法擦掉一个重建的等价条目；
- 归属者释放或替换设备分配之前的 `erase(key)`（逐 key 的墓碑 epoch 让更旧的租约即使在同一 key
  被重建后仍然过期）、用于分配器/上下文拆除的 `erase_device(device)`（即使该设备没有条目也推进
  其代号），以及用于全局拆除的 `clear()`；
- `device_size(device)`，一个只读的拆除诊断，统计某个设备的存活条目。

代号是生命周期记账，不出现在规范 key 中，因此在拆除之后重建的等价描述符具有相同标识，而旧句柄
仍可被检测为过期。将来的 CANN runner 可以用一个 RAII `aclTensor` 归属者替换该值；它必须在让 key
失效之前释放该值，并保留 schema 检查、key 字段、代号失效与用户/内部错误的划分。

## 迁移顺序

1. **已实现：**数据通道 schema、CodeOp wire 编码与 C++ 解码器。
2. **已实现：**属性归属者通过该通道消费运行时属性，前向与反向一起。
3. **仅主机前提已定义：**上面的描述符标识与缓存外壳。下一步：设备侧地址重绑与失效，然后把外壳
   挂到真实的 ACL runner 上。按形状的缓存绝不能复用地址已过期的描述符。
4. **已实现：**`AclOpFunctions` 的擦除查询加带检查的执行 ABI、一份不可变注册表、带类型的 runner
   实参，以及保留的同步/异步发射策略。

## 仅主机门禁

```bash
JITTOR_TORCH_SHIM=1 PYTHONPATH=python python -m pytest -q tests/structure/backends/acl
```

`test_acl_data_channel_contract.py` 在纯 CPU 主机上编译并运行一个消费者探针（默认值、向量顺序、
缓存 key 标识、错误类型失败、绑定白名单与注册失败）。通过这些并不构成昇腾设备执行过任何东西的
证据。

## 设备验收

在 sourced CANN 之后于昇腾 910B3 上运行：

先核对 `npu-smi info`，在 NPU 环境运行 `tests/backends/acl/test_acl.py`。

只有预期的 ACL 算子确实执行、独立的值/梯度与驻留检查通过、原生
`backend_fallback_count()` 增量为零，且 `npu-smi info` 确认目标卡时，这次运行才被接受。
`tests/backends/acl` 的 autouse fixture 在 Jittor 已加载时施加 `forbid_backend_fallbacks()`；
每个测试都必须在该作用域内同步或取回数据。独立探针与该目录之外的测试需要显式导入该作用域：

```python
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks

if not jt.compiler.has_acl:
    print("ACL unavailable")
else:
    jt.flags.use_acl = 1
    with forbid_backend_fallbacks():
        y = jt.ones((2, 3)) + 1
        jt.sync_all(True)
        assert y.sum().item() == 12
        print(y.device)
```

`run_owner()` 是被验证的操作；也要在该作用域内构造它的设备输入。该作用域不做隐式同步。
`jt.runtime.backend_fallback` 接受 `error`、`warn` 与 `allow`；只有 `error` 是验收策略。计数器
包含被拒绝的尝试，因此捕获一个不支持操作的异常并不能让测试通过。只有预检阶段的不支持决策可以
请求回退；执行异常在清理之后向上传播，且不得在 CPU 上重试。`warn` 与 `allow` 是显式的调试策略。
SDK/发射器日志仍有助于失败归因，但没有回退日志行并不是没有 CPU 回退的证据。

对属性归属者，还要跑它确切的节点，例如：

在 `tests/backends/acl/test_aclop.py` 查找 `softmax` 和 `triu` 对应的测试，确认实际执行的用例数。

把卡型号、CANN 版本、所选节点、设备驻留与零回退尝试增量随结果一起记录（见
[NPU 验证模板](../testing/npu-validation-templates.md)）。仅主机或静态通过永远不能关闭设备验收。


## 显式算子 workspace 观察与释放

`jt.core.acl_workspace_info(device)` 在 executor 锁内读取一个逻辑设备已有的
ACL scratch owner。查询不提交图、不初始化 ACL、不分配 workspace，也不读取张量值。
返回的独立记录包含 current bytes/address、allocator 名称/地址/设备/类型、allocation ID、
stream、全局 retired workspace 数量/字节数，以及仍存活的 device graph 数量。
workspace 本身不是 Var，因此 allocator-used 可能包含无法在 Var graph dump 中找到的空间。
指针值不能证明物理驻留、其他 allocation 的归属或 allocator 峰值。

`jt.core.acl_release_workspace(device)` 是显式执行边界，与普通同步和垃圾回收分开。
它在 flush 前拒绝任何正在捕获或仍存活的可执行 device graph，强同步并清空待执行工作，
取得 executor 锁后再次检查 graph guard，并要求所请求的逻辑设备已被选中。
随后等待 scratch owner 记录的 stream，仅通过原 allocator 和 allocation ID 释放该 scratch。
参数、梯度、optimizer state 和执行策略均不改变；后续算子可以重新分配 workspace。
普通同步不会因此自动丢弃每次 workspace。

两个接口都要求 ACL build，不支持的 build 会报错，不伪造空的加速器统计。
Host 生命周期测试用 fake ACL/allocator 编译实际 owner 与公开边界，不构成 NPU 资格。
真实设备资格须观察 scratch 增长、查询与释放，核实仍存活张量的值与 owner 未变，
以独立数值检查复算原算子，并验证 live capture 期间释放被拒绝。
单独降低 pool 计数不能证明 card-wide free memory 已增加。


## 公共 NPU Stream/Event 的第一阶段源码合同

本节记录待构建、待真实设备验收的源码实现，不扩大旧组件、模型或完整场景资格。
公共 Torch 对象由 `compat/torch/installers/npu_streams.py` 唯一持有，安装器将同一
类对象发布到 `torch.npu` 与 `torch.npu.streams`，不复用 CUDA 的逻辑流实现。

Core 持有真实 ACL stream、借用的默认流和按设备惰性创建的 event。原生句柄仅供
观察，不作为调用者可伪造的能力参数。公共对象、已记录事件和排队 wait 保留相应
真实资源的所有权。切流先按旧选择提交 pending lazy 图，再发布新选择；ACL kernel
launch 及 compute/copy 入口使用实际选中流。流 context 在正常和异常退出时恢复
源设备、目标设备各自原有选择。

首期明确要求 `async_execution=0`、单一公共调用线程、启用可共享 SFRL 且关闭 NFEF；
不满足时拒绝，不偷偷改 flag。仅支持 priority0、blockingFalse、IPCFalse、同设备
wait 和计时；选中公共流时拒绝图捕获/重放。priority getter 按真实 Native 的不支持
行为报错，不填数字。未记录 event 的 query/wait 保留真实 true/None 合同；已记录
查询调用 CANN，严格区分编码相反的 stream/event 完成枚举，错误与未知状态都报错。

`record_stream` 将真实 stream lease 登记在 allocation owner，覆盖全部 view/share；
最后一个 owner 释放时才录完成事件，直到所有真实 event 完成才释放保存的原始
allocator/pointer/span/token。因此登记后继续提交的工作也受保护。缓存策略池按
选中流隔离，避免跨流提前复用；回收不猜测完成状态。

BackendOps ABI6 尾部新增可选 native query 回调，并保留 ABI5 的
`copy_strided_from_dense`。所有 backend provider/Core DSO 必须配套重建。未提供
query 的其他 backend 仍可注册，公共 ACL 查询则明确拒绝缺失的回调。

每设备内存接口读取真实 Jittor 池计数和峰值，相对 PyTorch allocator 仍标近似：
不同流的池分别保留峰值。`memory_stats` 仅导出 Core 真正记录的计数，不伪造流同步
次数。设备属性仅提供实际 CANN name 和驱动 total_memory，旧 cached 别名绑定同一
真实 reservation/reset owner。

新增通用 NPU 回归源码覆盖嵌套/异常/跨设备恢复、真实 producer/event/wait/consumer
数值、计时、登记后仍有工作时的 view 生命周期、每设备内存和显式拒绝分支。Host
owner/status 合约与语法检查不能替代实卡；计时事件改用
`aclrtCreateEventExWithFlag(TIME_LINE)` 尤须在 CANN8.5 实测 timing 与重复 record。

DeepSpeed 的整体准入仍独立。`initial_seed`、`default_generators`、
`_lazy_call(callback)` 和七类 NPU Tensor typed constructor 本阶段未实现，不能为其
捏造 seed、丢弃 callback、返回假 tensor 或声称 ZeRO/engine 已支持。


## NPU 公共初始化、全局 RNG 与 typed constructors

BackendOps ABI7 在 ABI6 query 回调之后增加可选的原生 initialize 和被动
initialization_state 回调。所有后端表和相关二进制必须完整重建；ABI5
copy_strided、ABI6 stream/event query 的字段和语义保留。只有 ACL 提供此
生命周期 owner，其他后端的空回调明确表示未实现。

ACL 唯一的 initialize_locked 在真实 aclInit、设备发现和初始选择成功后发布
本 PID；shutdown 撤回 ready。被动 snapshot 不调用 CANN、不取驱动锁、不初始化。
torch.npu.is_initialized 还必须满足 canonical Python owner 在本 PID 完成了所有
deferred callbacks。原生 ready 不等于 Python 初始化完成，回调期间仍返回 false。

首次 Python 初始化当前只接受 async_execution=0；async1 明确拒绝，不修改 flag。
安全路径是 Python facade/显式 NPU factory → 原 async_exec_wait → ExecutorEntryScope
→ Python initialization lock → 原生初始化 → 发布真实 global Generators → FIFO 回调
→ Python complete → native frontend-complete PID。成功正常路径只执行一次；回调失败时
保留整个队列、保留原异常 cause、initialized 仍 false，重试从第一条回调重新执行。
回调自己重入 lazy_init 会返回；回调的实际 NPU 工作在同线程初始化作用域内允许。

真实 ACL allocation、copy、compute-stream、stream/event 创建与提交入口会检查
frontend pending。纯设备发现不会 drain。无 GIL 的首次 native worker、以及已经进入
Executor 的首次 direct Core batch，均在设备工作之前明确拒绝，保留 pending；必须先在
安全 Python 边界显式 torch.npu.init。不会从任意 C++ worker 获取 GIL 或在半个执行图中
调用 Python，也不会通过强制初始化、修改调度或丢弃 callback 绕过此限制。
未安装 Torch facade 的原生 Jittor 没有 Python 队列，原路径保持。

default_generators 初始为 ()，实际 native 初始化之后、回调之前发布同一 canonical
Generator 类的每设备 ACL global-state view。initial_seed 读取真实 rng_initial_seed；
manual_seed、state save/restore 使用原 ACL RNG owner。随机数算法与状态格式属于
Jittor，不能宣称与 PyTorch 的随机序列或原生 RNG state 字节相同。私有
torch.Generator('npu') 及 global view pickle 当前明确未实现，不能借 CUDA handle。

七种 legacy NPU typed constructors 绑定 canonical npu_types 类，使用共享真实 typed
factory 的显式 npu placement；不改变 CPU/CUDA 默认路径。它们接受位置参数；
关键字当前拒绝。dtype/设备不获支持时保留真实运行错误，不转 CPU 或降精度。
这些接口源码不构成设备、双 rank HCCL、DeepSpeed Zero2 或模型支持证据；需要独立
Native/Candidate 初始化失败重试、回调内实际工作、两设备 RNG 与 typed 数值门禁。
