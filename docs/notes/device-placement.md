# 设备与放置

[本栏目目录](index.md) · [English](device-placement.en.md)

这篇讲清楚三件事：一个张量到底在哪张卡上、怎么让它换一张卡、以及什么时候
Jittor 会拒绝你。

## 张量的设备是它自己的属性

每个 `Var` 带一个 `device_id`，表示它所在（或将被计算于）的加速器编号，创建时
确定：

- 算子的输出**继承输入的设备**；
- 源算子（`array`、`random`、`zeros` 等）落在**当前设备**上；
- 被搬到主机内存的 Var 仍记得自己的设备，回到设备时用的还是它。

**当前设备**是 `jt.current_device()`，用 `jt.set_device(i)` 设置，或用
`jt.flag_scope(device_id=i)` 限定作用域。设置它会调用 `cudaSetDevice` 并让各库句柄
切到该设备。**进程不会重启**，其它卡照常可见可用。

`jt.flags.device_id` 是它背后的原始状态，两者不是同一个读数：进程启动时
`jt.flags.device_id == -1`，表示"还没有人选过"，而 `jt.current_device()` 在有加速器
可见时把这个哨兵值解析为 `0`。一旦调用过 `jt.set_device(i)`，两者都是 `i`。要判断
"当前在哪张卡上"一律读 `jt.current_device()`；`jt.flags.device_id` 只在需要区分
"未设置"与"显式设为 0"时才有意义（`tests/runtime/test_runtime_device_state.py`
直接写它）。

**没有加速器的构建**（`jt.get_device_count() == 0`，CPU-only 会话）里
`jt.current_device()` 返回 **-1**，不是 0：`src/runtime/device.h` 的契约是"当前
设备，没有可见加速器时为 -1"，回答 0 会声称存在一张 `get_device_count()` 说不
存在的卡。任何跨两种构建的代码都要按这个写，`tools/run_test_suite.py --backend
cpu|cuda` 两侧都要过。

`Var.device` 给出 `"cpu"` / `"cuda:N"` 这一对，`Var.device_id` 只给编号。一个还没
被执行的 Var 没有分配可问，于是 `device` 报告它*将会*落在哪里；唯一需要特别处理的
是待定的 `.cpu()`——它的目的地已经定了，但 `device_id` 故意保留来源设备（这样它才
能回去），所以 `x.cuda(3).cpu().device` 在同步前也读作 `"cpu"`，不是 `"cuda:3"`。

算子在**它的输出所在的设备**上执行：执行器先把该设备设为当前，再分配输出、发射
kernel。一次运行结束时会等待它触及过的每一张卡，并恢复调用者原本的当前设备。

显式放置也约束数组的构造阶段。此时算子输出的图边尚未连接，数组构造器通过
`construction_target_backend()` 读取构造上下文，选择主机或设备实现及暂存缓冲。
全局 CUDA 开关和 host allocator 选项不改变显式 CPU 数组的执行设备。

## 换设备只有一条路：`device_copy`

`Var.to_device(i)` 就是 `device_copy` 算子，是数据改变设备的唯一途径。它：

- 在**目标设备的流**上执行，等待源设备上生产者的 event；源设备的流也要等这次拷贝
  完成才能复用那块显存；
- **可导**，梯度是一次反向拷贝；
- 在硬件允许的设备对上，每对只启用一次 peer access。

面向用户的写法：

```python
b = a.cuda(3)            # 复制到 3 号卡；已带显式放置且驻留于 3 号卡则返回自身
b = a.cuda("cuda:3")     # 同上，也接受带 .type/.index 的设备对象
b = a.to("cuda:3")       # 同上
b = a.to(device="cuda:3")
b = a.to("cuda:3", "float16")   # 换设备顺带换 dtype，顺序无关
b = a.to(other)          # 取 other 的 dtype 和设备，other 未同步也算数
c = b.cpu()              # 取回主机内存，返回带显式 CPU 放置的新 Var，源不变
```

原生 `jt.Module` 同样提供原地生效的 `m.cpu()`、`m.cuda(device=None)`、`m.npu(device=None)` 与 `m.to(*args, **kwargs)`：保持参数对象标识不变，对已注册视图缓冲区以分离方式重绑而不回写源张量，并仅接受浮点或复数目标 dtype（整型/布尔缓冲区保持原 dtype）。

`.cpu()` 的目标缓冲分配在**主机侧**，不会在设备上再占一份等大显存，并写上显式 CPU 放置，因此在 `use_cuda=1` 下也不会被后续算子悄悄上传；原生 `device_id` 仍保留来源卡亲和，供 `x.cpu().cuda()` 回到原卡。`.cuda()` / `.npu()` 会先校验设备类型与后端可用性，且不再改写全局 `jt.flags.use_cuda`。

不接受的写法，每一条都会**报错**而不是悄悄不动：

```python
a.to(1)            # TypeError：裸整数不是设备，torch 在这里同样报错
a.to("cuda1")      # TypeError：拼错的设备名不会被当成 dtype
a.cuda(-1)         # RuntimeError：设备编号不能为负
a.cuda(99)         # RuntimeError：超出可见设备数
```

（torch 兼容层比这里宽一点：`Tensor.to(1)` / `Module.to(1)` 在那边读作
`cuda:1`，因为在多卡推理栈里裸编号很常见，见
[历史记录](https://github.com/Jittor/jittor/blob/866d5d3e721e9f1d101742b8fe4f97106651491e/docs/results/2026-09-14-vllm-omni-h3-enablement.md) 第 31 节。宽是可以的，
悄悄丢掉不行。）

**不带编号的 `cuda` 在两层里含义不同**，这是有意的：

| 写法 | 原生 `jt.Var` | torch 兼容层（`torch.Tensor`） |
| --- | --- | --- |
| `x.cuda()` / `x.to("cuda")` | 它**自己那张卡**（`device_id`），即"确保它在设备上"，host-park 的 Var 由此回到它原本的卡 | **当前设备**，与 torch 相同 |
| `x.cuda(1)` / `x.to("cuda:1")` | 1 号卡 | 1 号卡 |

原生这一条不是疏漏：`.cuda()` 在这里读作"把它放回它所属的加速器"，而 Var 一直
记得那是哪张卡。同一个进程里两种 Var 各按各自的规则走——`type(x) is jt.Var` 的走
上面这列，`torch.Tensor` 的走右边这列。

## 混设备是构图期的错误

一个算子的输入落在不同卡上会**在建图时**报错，和 torch 一致：

```
Expected all inputs to be on the same CUDA device
```

这条检查在 `Op::init` 里，所以 `jt.grad` 新建的反向算子走同一条规则——**前向被拒绝
的组合，不会出现一个悄悄混设备的反向**。

唯一的例外对应 torch 的 CPU 标量：**既未完成计算、又带 `_is_scalar` 或
`_is_constant` 标记**的 Var（`x * 2` 里的 `2`、梯度起始的 `1`）会跟随它遇到的
操作数，连同它背后那一小段待定子图一起走。`_is_scalar` 是"按标量参与 dtype 提升"
的位，`_is_constant` 是只给放置用的位：工厂结果在完整形状上清掉前者、保留后者，
所以 `jt.ones(4)` 按张量提升，未同步时仍然可以跟随操作数。两个
条件缺一不可——只看元素个数会放过用户真实存放在某张卡上的单元素张量；只看
"未完成"会把用户特意建在 `cuda:0` 上、只是还没同步的 `jt.array` 悄悄挪走，而
torch 在这里是报错的。

已知边界：`jt.zeros(n)` / `jt.ones(n)` 实现为 `unary(0).broadcast(n)`。工厂结果在
广播上清掉 `_is_scalar`，但 `_is_constant` 穿过 broadcast，因此一个未同步的
`jt.zeros(1000)` **仍然会**跟随另一张卡上的操作数，而 torch 会报错。这一条是
**接受**而非修补：它是编译期常量，任何一张卡上按位一致地产生，没有用户算出来的
数据被搬动。凡是真正携带数据的路径（多于一个元素的 `jt.array`，或任何已经算出来
的值）仍然被拒绝。

这条豁免**不越过一次显式的 `device_copy`**。`device_copy` 的输出带
`_placement_published`：调用者已经点名了它的设备，它就不再是"可以跟着别人走"的
待定标量。在此之前 `jt.ones(3).cuda(2)` 的输出继承了 `_is_scalar`，于是

```python
a = jt.ones(3).cuda(1); b = jt.ones(3).cuda(2)   # 两个都没同步
(a + b).sync()      # 整段跑在 cuda:1 上，而且 b.device 读作 "cuda:1"
```

——一次显式的 `.cuda(2)` 被无声地改写了，而同一个表达式只要先同步就会报错；
`.cpu()` 也一样丢。`_is_scalar` 本身保留在拷贝输出上，因为 dtype 提升要用它
（`x.cuda(1) * 2` 必须和 `x * 2` 提升得一样）。

## 每张卡各有一份的状态

| 资源 | 粒度 |
| --- | --- |
| 显存池 | 每设备一个；全局那个实例是 0 号卡的。用量按设备查：`jt.core.device_memory_used(i)`（在用字节）与 `jt.core.device_memory_reserved(i)`（池持有字节，含缓存空闲块），`i == -1` 是主机侧。`MemInfo.total_cuda_used` 是**所有卡之和**，回答不了"第 i 张卡上有多少" |
| 优化器状态 | 跟随它那个参数所在的设备：构造时按 `zeros_like(param)` 分配，`step()` 前再对齐一次，所以 `Module.to("cuda:1")` 之后原有的 optimizer 继续可用（torch 靠"第一次 step 才建状态"达到同样效果） |
| cuDNN / cuBLAS / cuSPARSE 句柄 | 每设备一个；全局名字始终指当前设备的句柄 |
| cuRAND 生成器 | 每设备一个，统一种子 |
| cuFFT plan 缓存 | 每设备一个缓存 |
| 同步 | 等待本次运行发射过的每一张卡 |
| NCCL | 走同一套设备切换，句柄与显存池保持一致 |

## Torch 兼容写法

以下都按 torch 的语义工作：`torch.cuda.device_count()`、`current_device()`、
`set_device()`（非 CUDA 设备按 torch 报 `ValueError`）、`torch.cuda.device(i)` 与
`device_of(tensor)` 上下文、`with torch.device("cuda:1")` 作为新张量的默认设备、
带真实编号的 `Tensor.device`、`Tensor.get_device()`、`.to("cuda:N")` 与 `.cuda(N)`
（编号不同则复制，就是本卡则返回自身）、工厂函数的 `device="cuda:N"`（**直接在 N
上创建**，不是先建后搬）、`x.new_*` 与 `*_like` 继承参考张量的设备、以及原地生效
且保持参数对象标识的 `Module.to("cuda:N")`。不带编号的 `.to("cuda")` 表示当前设备，
与 torch 相同。

`torch.device` 自身也按 torch 解析：`torch.device(1)` 是 `cuda:1`（**不是 cpu**），
负编号和不存在的设备类型都报错，`torch.device("cuda")` 与 `torch.device("cuda:0")`
是两个不同的对象。`torch.cuda` 的每设备查询——`get_device_name(i)`、
`get_device_capability(i)`、`get_device_properties(i)`、`mem_get_info(i)`、
`memory_allocated(i)` 一族、`current_stream(i)`/`default_stream(i)`、
`can_device_access_peer(a, b)`——都按传入的编号回答，不带参数时是**当前设备**而不是
0 号卡。`with torch.cuda.stream(s)` 同时也是一个设备上下文：块内当前设备是
`s.device`。

两处有意与 torch 不同，都写在这里而不是留给人去撞：

- `with torch.device("cuda:3"):` 会把 jittor 的当前设备也切到 3（torch 只改新张量
  的默认设备，`torch.cuda.current_device()` 不变）。这样块内那些不经过前端的原生
  分配也落在 3 上，否则它们会散到 0 号卡去。
- `Tensor.pin_memory()` 对已经在加速器上的张量返回一份**主机**拷贝而不是报错
  （torch 报错）。在这里一个没写 `device=` 的张量本来就在加速器上，报错会打断在
  torch 上跑得好好的暂存代码。缓冲区不是 page-locked，所以 `non_blocking` 的
  H2D 仍是同步的；`is_pinned()` 与之一致地返回 True。

## 张量的后端放置

上面讲的是"在哪张卡上"；Torch 独立前端还要回答"在哪个后端上"——一个显式的 `cpu`
张量在全局 `use_cuda=1` 时也必须留在 CPU。这是**原生图约束**，不是 Python 侧的标记：
Var/Op 图与元算子仍与原生 Jittor 共用，没有单独的 Torch 执行器。

- **两种放置状态。** `Var::placement` 要么是 `FollowRuntime`（原生构造的默认，沿用原生
  Jittor 现有的后端策略），要么是显式放置（`BackendId` 加设备号）。显式放置在主机暂存、
  实体化和 Runtime 默认后端变化之后依然保留。`Var::device_id` 仍表示原生的加速器亲和，
  显式放在 CPU 上的 Var 为 `-1`。物理驻留以**分配**为准。
- **构图期的作用域。** `TensorPlacementScope` 只改线程局部的构图元数据：不调用 Runtime 的
  flag setter、不同步、不分配、不执行 kernel。Python 绑定的放置 ContextVar 携带显式的工厂
  设备，前端绑定作用域在每次 C++ 调用时把它转进原生构造状态并在退出时恢复。没有工厂覆盖
  时，前端输入的放置优先于 Runtime 默认。
- **传播与冲突。** `Op::propagate_device` 让输出采用输入的显式放置；显式的后端或设备冲突
  需要显式拷贝。同一算子里只靠 `device_id` 放置的输入（原生模式下的 Python 数字）若在别的
  卡上，待定标量随显式放置一起重定向，其余张量按"不同 CUDA 设备"拒绝；此前它会原样留在
  当前卡上，目标卡上的 kernel 读到另一张卡的指针而非法访问。Python 发布会给原生 Var 打上 `_placement_published`，已发布张量的放置不能被
  标量重定向改变。二元/三元构造允许 CPU 上的 0 维张量与加速器操作数同用：生成的构造适配器
  在建立成员、广播子图或节点边之前插入可微的 DeviceCopy，源仍留在 CPU、梯度拷回 CPU；判定用
  实际的 0 维形状，原有的 `_is_scalar` 提升位保留而不是凭空制造。显式的加速器标量配 CPU
  向量被拒绝。
- **选择与执行。** 原生分派查询与构造期的能力选择先看放置、再看 Runtime 默认（Random、
  Array、Where、Transpose、Argsort、ArgReduce 与归约 dtype 策略都如此）。融合**不合并**请求了
  不同后端的算子，每个段的编译、图优化与 runner 作用域使用它的图放置；runner 按段选择
  后端/设备分配器。显式 CPU 输出永远不会被旧的 CPU 回退尾部上传；真正的加速器回退保留原有
  的回退策略。DeviceCopy 自己负责传输，不在 runner 里迁移源，它的梯度拷回输入的显式放置。
- **前端入口。** `tensor_frontend(type, device=..., like=...)` 在不改 Runtime 默认的情况下
  限定构造。工厂函数、`Tensor`/`new_*` 构造、clone/deepcopy/pickle、`to`/`cpu`/`cuda`、
  序列化的 `map_location` 都走这条边界；设备报告与数据 owner 路由读的是原生放置。
- **模块 forward。** 放置参考是第一个带显式放置的张量参数；没有这样的参数时，用它自己
  显式放置的张量（参数/缓冲区）而不是 Runtime 默认（`nn_frontend._placement_reference`，
  原生快路径同名逻辑在 `first_placed_module_var`）。默认 CPU 放置的模块配未放置的加速器
  输入时，forward 因此留在参数所在的 CPU；否则中间结果会落在加速器而参数留在主机，便携
  卷积路径（autocast 下会走它）的第一个二元算子就拒绝混放置。显式放置
  冲突仍按上面的规则报错，这条只决定"没有任何输入放置时"的默认。

`BackendId` 让 ACL、ROCm、Corex 构建也有同样的 CPU/加速器划分，但运行时每个构建/进程仍只
选一种加速器，**不提供跨加速器族的拷贝**，也不声称缺失硬件上的验证。定向用例在
`compat/tests/torch/test_native_tensor_placement.py`、
`compat/tests/torch/test_kernel_select_frontend_placement.py` 与
`tests/structure/runtime/test_tensor_placement_scope.py`；主机侧作用域嵌套/线程隔离与翻译
单元语法检查只是前提，不证明张量在所请求的硬件上执行。

## 不在范围内

- **流与事件**：只有每设备的默认流。`torch.cuda.Stream` 有设备身份并且
  `with torch.cuda.stream(s)` 会切设备，但所有逻辑流都序列化在同一条物理流上，
  `wait_stream`/`wait_event` 因此是诚实的空操作而不是缺失的实现。
- **异构架构**：kernel 按 `query_cuda_cc` 探测到的计算能力编译，同一进程里混用不同
  架构的卡未做处理。
- **显存换出**（`save_mem`）仍假定 0 号卡。
- **非 CUDA 后端**：设备放置与后端选择是两个维度；后端一侧见上文
  "张量的后端放置"一节，构建时如何选择后端见
  [源码架构](../development/source-architecture.md)的"后端构建配置"。
