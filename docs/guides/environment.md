# 环境变量

[返回目录](index.md) · [English](environment.en.md)

安装和第一次训练通常不用设置环境变量。需要调整时，在启动 Python **之前**只设置所需项。仅改变一段计算的行为时优先使用 `jt.flag_scope`，退出后会自动恢复。重新启动进程后再判断构建选项是否生效。

| 目的 | 选择 |
| --- | --- |
| 只用 CPU | 设置 `JT_BACKEND=cpu` 可跳过加速器后端的自动探测。单独将 `JT_BUILD_NVCC_PATH` 设为空字符串只会跳过 NVIDIA 工具链探测。 |
| 使用 NVIDIA GPU | 从 [CUDA 安装检查](../getting-started/installation.md) 开始。需要限制可见设备时才设置 `CUDA_VISIBLE_DEVICES`。 |
| 换缓存位置 | `JITTOR_HOME` 指向可写目录。只需区分不同编译配置时用 `JT_BUILD_CACHE_NAME`。 |
| 定位异步错误 | 临时设置 `JT_SYNC_RUN=1`，找到错误后取消，再[测量性能](../performance/benchmarking.md)。 |
| 确认设备执行 | 用 `JT_BACKEND_FALLBACK=error` 拒绝不支持的内核，并检查结果设备和数值。 |

## 查看已安装版本的选项

```bash
python -m jittor_utils.env_manifest --json
```

输出包含注册选项的环境变量名、类型、声明默认值和旧名称。下表使用当前名称，`—` 表示未声明固定默认值。`""` 是声明的空字符串，启动时可能按工具链自动探测。计数器用于观察状态，无需手工修改。

## 构建选项

| 环境变量 | 声明默认值 | 作用 |
| --- | --- | --- |
| `JT_BUILD_BLAS_ILP64` | — | 指定 CBLAS 是否使用 64 位整数接口 |
| `JT_BUILD_BLAS_LIB_PATH` | — | 指定 CPU 复数矩阵乘法使用的 CBLAS 动态库 |
| `JT_BUILD_CACHE_NAME` | — | 编译缓存子目录名，可隔离不同的构建配置 |
| `JT_BUILD_CACHE_PATH` | `""` | 构建时自动填入实际缓存路径。用 JITTOR_HOME 更改根目录，或用 JT_BUILD_CACHE_NAME 更改子目录 |
| `JT_BUILD_CC_FLAGS` | `""` | 传给 C++ 编译器的选项 |
| `JT_BUILD_CC_PATH` | `""` | 选择 C++ 编译器的可执行文件 |
| `JT_BUILD_CC_TYPE` | `""` | 构建时从编译器路径推断。用 JT_BUILD_CC_PATH 选择编译器 |
| `JT_BUILD_CONV_OPT` | — | 构建实验性的 cuDNN 卷积实现 |
| `JT_BUILD_CUDA_ARCHS` | `{}` | 编译 CUDA 内核的目标架构列表 |
| `JT_BUILD_CUDA_DEBUG` | — | 向 nvcc 添加设备端调试信息，可能明显降低性能 |
| `JT_BUILD_CUTT_INCLUDE_PATH` | — | 本地 cuTT 头文件目录 |
| `JT_BUILD_CUTT_LIB_PATH` | — | 本地 cuTT 库路径 |
| `JT_BUILD_DEBUG` | — | 编译带调试信息和断言的核心，关闭优化 |
| `JT_BUILD_DISABLE_LOCK` | `0` | 关闭编译文件锁。多进程共用缓存时应保持关闭此选项 |
| `JT_BUILD_ENABLE_LTO` | — | 使用链接期优化构建核心 |
| `JT_BUILD_JITTOR_PATH` | `""` | 构建时根据已导入的计图包自动填入源码路径 |
| `JT_BUILD_KERNEL_FLAGS` | — | 仅对即时编译的算子附加编译选项 |
| `JT_BUILD_MKL_INCLUDE_PATH` | — | 指定 oneDNN 头文件目录 |
| `JT_BUILD_MKL_LIB_PATH` | — | 指定 oneDNN 动态库路径 |
| `JT_BUILD_NCCL_INCLUDE_PATH` | — | 指定 NCCL 头文件目录 |
| `JT_BUILD_NCCL_LIB_PATH` | — | 指定 NCCL 库路径 |
| `JT_BUILD_NVCC_FLAGS` | `""` | 传给 CUDA 编译器的额外选项 |
| `JT_BUILD_NVCC_PATH` | `""` | nvcc 可执行文件路径。显式置空可跳过 CUDA 工具链探测 |
| `JT_BUILD_PYTHON_CONFIG_PATH` | — | 用于获取 Python 头文件路径的 python3-config |
| `JT_BUILD_PYTHON_PATH` | `""` | 构建时根据当前 Python 自动填入。请用目标解释器启动程序 |
| `JT_BUILD_TIKCC_PATH` | — | 构建昇腾后端使用的 tikcc 编译器路径 |
| `JT_BUILD_USE_AUTO_DIFF` | — | 为自动对比工具记录每个算子 |
| `JT_BUILD_USE_BLAS` | — | 为 CPU 复数矩阵乘法链接 CBLAS |
| `JT_BUILD_USE_CUTT` | — | 构建并链接 cuTT |
| `JT_BUILD_USE_MKL` | — | 构建并链接 oneDNN |
| `JT_BUILD_USE_MPI` | — | 构建时启用 MPI 通信 |
| `JT_BUILD_USE_NCCL` | — | 构建时启用 NCCL 通信 |

## 运行时选项

| 环境变量 | 声明默认值 | 作用 |
| --- | --- | --- |
| `JT_ACL_ALLOW_HF32` | `0` | 允许昇腾在 FP32 矩阵乘法、批量乘法和卷积中降低内部计算精度 |
| `JT_ADDR2LINE_PATH` | `""` | 把堆栈地址转换为源码行号的 addr2line 工具路径 |
| `JT_AMP_REG` | `0` | 混合精度的位标志，普通训练优先使用 AMP 上下文 |
| `JT_ASYNC_EXECUTION` | `1` | 允许工作线程执行已提交的前向计算，同时 Python 继续构图 |
| `JT_ASYNC_FLUSH_OPS` | `64` | 异步模式下，模块调用达到多少个算子时尝试提交 |
| `JT_ASYNC_MIN_CALLER_US` | `150` | 启用异步执行所需的调用方最短工作时间，单位为微秒 |
| `JT_ASYNC_RELEASE_LAG_BYTES` | `16<<20` | 异步线程延迟释放内存的字节阈值 |
| `JT_AUTO_COMPILE_SHAPES_RANK` | `8` | 跨步或广播输入将形状编入内核的最低维数 |
| `JT_AUTO_CONVERT_64_TO_32` | `1` | 自动把 64 位 NumPy 数据转为 32 位。需要保留精度时检查此项 |
| `JT_AUTO_FLUSH_BYTES` | `8<<20` | 自动提交计算所需的待输出字节数 |
| `JT_AUTO_FLUSH_OPS` | `128` | CUDA 累积到多少个算子后尝试提交计算 |
| `JT_AUTO_GRAPH_REPLAY` | `1` | 自动重放符合条件的重复推理图 |
| `JT_AUTO_GRAPH_REPLAY_BYTES` | `4<<20` | 自动重放允许的输入字节上限 |
| `JT_AUTO_GRAPH_REPLAY_RETAIN_BYTES` | `256<<20` | 自动重放允许保留的图内存字节上限 |
| `JT_AUTO_MIXED_PRECISION_LEVEL` | `0` | 混合精度优化等级，0 关闭。优先使用训练脚本里的局部设置 |
| `JT_BACKEND_FALLBACK` | `"warn"` | 缺少原生算子时如何处理。error 报错，warn 警告，allow 允许回退 |
| `JT_BATCH_SLICE_GRADS` | `4` | 同一变量的单元素整数切片梯度达到此数量后尝试合并 |
| `JT_CHECK_GRAPH` | `0` | 检查计算图内部一致性 |
| `JT_COMPILE_OPTIONS` | `{}` | 覆盖默认的循环变换编译选项 |
| `JT_CPU_MEM_LIMIT` | `-1` | 仅在构建时启用 JT_SAVE_MEM 后生效。主机内存换出阈值（字节），负值不限 |
| `JT_CUDA_ALLOW_CUDNN_TF32` | `0` | 旧版 cuDNN TF32 开关，优先使用 JT_FLOAT32_CUDNN_PRECISION |
| `JT_CUDA_ALLOW_TF32` | `0` | 旧版矩阵乘法 TF32 开关，优先使用 JT_FLOAT32_MATMUL_PRECISION |
| `JT_CUDA_DEVICE_ALLOCATOR_MANAGED_FALLBACK` | `0` | 显存不足时尝试使用统一内存，可能导致频繁换页 |
| `JT_CUDA_KERNEL_MATH` | `"strict"` | strict 使用严格数学选项，fast 允许快速数学近似，backend 移除 CUDA 专用的严格选项 |
| `JT_DEVICE_ID` | `-1` | 新张量使用的设备编号，不搬移已有张量 |
| `JT_DEVICE_MEM_LIMIT` | `-1` | 仅在构建时启用 JT_SAVE_MEM 后生效。设备内存换出阈值（字节），负值不限 |
| `JT_EAGER_OTHER_OP_DISPATCH` | `0` | 允许就绪的部分 CUDA 算子在初始化时直接提交 |
| `JT_ENABLE_TUNER` | `1` | 启用内核策略调优 |
| `JT_EXCLUDE_PASS` | `""` | 排除指定编译优化步骤 |
| `JT_EXEC_CALLED` | `0` | 内部状态，记录执行器同步调用 |
| `JT_EXTRA_GDB_CMD` | `""` | 附加给 GDB 的命令，多条命令用分号分隔 |
| `JT_FLOAT32_CUDNN_PRECISION` | `"high"` | 控制 FP32 卷积和循环网络的内部精度，highest 使用完整 FP32 |
| `JT_FLOAT32_MATMUL_PRECISION` | `"highest"` | 控制 FP32 矩阵乘法的内部精度，highest 使用完整 FP32 |
| `JT_FUSE_INTO_REDUCE` | `1` | 允许把逐元素计算融合到归约算子中 |
| `JT_FUSE_OP_HARD_LIMIT` | `128` | 任意精度下单个内核允许融合的算子数上限，0 不限 |
| `JT_FUSE_OP_LIMIT` | `16` | 半精度中间张量的融合算子数限制 |
| `JT_FUSE_SCALAR_CHAINS` | `1` | 允许融合单元素张量上的逐元素运算链 |
| `JT_FUSE_TINY_OP_LIMIT` | `64` | 小张量逐元素链的融合算子数上限 |
| `JT_GDB_ATTACH` | `0` | 使 GDB 附加到当前进程 |
| `JT_GDB_PATH` | `""` | GDB 可执行文件路径 |
| `JT_GDB_TRACE_TIMEOUT` | `30` | 等待 GDB 输出调用栈的秒数，非正值表示一直等待 |
| `JT_GOPT_DISABLE` | `0` | 停用计算图优化器，用于定位优化导致的差异 |
| `JT_HAS_PYBT` | `0` | 标记 GDB 是否支持 Python 调用栈 |
| `JT_JIT_CACHE_SIZE` | `4096` | 各内核缓存允许保留的条目数 |
| `JT_JIT_KEY_MAX_SIZE` | `2*1024*1024` | 单个 JIT 缓存键的字节上限，超出时抛错 |
| `JT_JIT_SEARCH_KERNEL` | `0` | 实际计时比较候选内核并选择较快实现 |
| `JT_JIT_SEARCH_MAX_CANDIDATES` | `1024` | 内核搜索允许的最大候选组合数 |
| `JT_JIT_SEARCH_RERUN` | `10` | 每个候选内核的计时运行次数 |
| `JT_JIT_SEARCH_TIMEOUT` | `0` | 内核搜索的时间预算，单位为秒，0 不限 |
| `JT_JIT_SEARCH_WARMUP` | `2` | 候选内核开始计时前的预热次数 |
| `JT_JIT_TIER` | `"1"` | 1 使用标准 JIT，0 优先用预编译算子，2 或 auto 为频繁执行的算子异步编译 |
| `JT_JIT_TIER1_THRESHOLD` | `2` | 自动分层模式下，触发标准编译所需的运行次数 |
| `JT_KEEP_GRAPH` | `0` | 保留可重执行的计算图节点，可能增加内存占用 |
| `JT_L1_CACHE_SIZE` | `32768` | 用于调优的一级缓存大小，单位为字节 |
| `JT_LAZY_EXECUTION` | `1` | 延迟执行开关，关闭后更容易定位具体出错位置 |
| `JT_LOG_FILE` | `""` | 日志文件路径，MPI 下可能追加进程编号 |
| `JT_LOG_OP_HASH` | `""` | 输出指定算子哈希对应的编译步骤 |
| `JT_LOG_SILENT` | `0` | 静默日志输出，排错时应保持关闭 |
| `JT_LOG_SYNC` | `1` | 同步写日志，便于对照执行顺序 |
| `JT_LOG_V` | `0` | 详细日志级别，数值越大输出越多 |
| `JT_LOG_VPREFIX` | `""` | 按源码前缀指定详细日志级别，例如 op=1,node=2 |
| `JT_MISSING_GRAD_ERROR` | `0` | 目标完全没有梯度时抛错，便于发现意外断开的计算图 |
| `JT_MP_LOG_V` | — | 数据加载进程的日志详细程度 |
| `JT_NODE_ORDER` | `0` | 按节点编号决定执行优先级 |
| `JT_NO_FUSE` | `0` | 关闭算子融合，便于对比单个算子的结果 |
| `JT_NO_GRAD` | `0` | 停止对新建张量记录梯度，局部推理优先用 no_grad |
| `JT_PARA_OPT_LEVEL` | `JT_DEFAULT_PARA_OPT_LEVEL` | 并行优化等级，通常由构建配置选择 |
| `JT_PROFILER_ENABLE` | `0` | 启用算子耗时统计 |
| `JT_PROFILER_HIDE_RELAY` | `0` | 在报告中隐藏中转算子 |
| `JT_PROFILER_RECORD_PEEK` | `0` | 记录峰值内存带宽信息 |
| `JT_PROFILER_RECORD_SHAPE` | `0` | 为每个算子记录输入输出形状 |
| `JT_PROFILER_RERUN` | `0` | 性能分析中额外重复运行的次数 |
| `JT_PROFILER_WARMUP` | `0` | 性能分析计时前的预热次数 |
| `JT_PROFILE_MEMORY_ENABLE` | `0` | 记录内存分配的性能信息 |
| `JT_PROPAGATE_STORAGE_LAYOUT` | `1` | 允许逐元素计算保留输入的存储布局 |
| `JT_REUSE_ARRAY` | `0` | 尝试让张量复用 NumPy 数组内存，修改时注意共享 |
| `JT_REUSE_DYING_INPUTS` | `1` | 允许逐元素结果复用不再被读取的输入存储 |
| `JT_REWRITE_OP` | `1` | 是否重写 JIT 算子源码 |
| `JT_SFRL_LARGE_BLOCK_SIZE_DEVICE` | `20971520` | 设备分配器的大块分段大小，单位为字节 |
| `JT_SFRL_TRIM_BEFORE_GROW` | `1` | 扩充设备内存池前尝试归还空闲分段 |
| `JT_STAT_ALLOCATOR_TOTAL_ALLOC_BYTE` | `0` | 内部计数，累计已分配字节数 |
| `JT_STAT_ALLOCATOR_TOTAL_ALLOC_CALL` | `0` | 内部计数，累计分配调用数 |
| `JT_STAT_ALLOCATOR_TOTAL_FREE_BYTE` | `0` | 内部计数，累计已释放字节数 |
| `JT_STAT_ALLOCATOR_TOTAL_FREE_CALL` | `0` | 内部计数，累计释放调用数 |
| `JT_STREAM_DYING_INPUTS` | `1 << 20` | 对最后一次读取的 CUDA 输入优先逐出缓存的字节门槛 |
| `JT_SYNC_RUN` | `0` | 每次启动加速器算子后等待完成，用于定位异步报错，不适合计时 |
| `JT_TRACE_DEPTH` | `10` | GDB 调用栈最大深度 |
| `JT_TRACE_PY_VAR` | `0` | 追踪张量创建时的 Python 调用栈深度，0 关闭 |
| `JT_TRACE_VAR_DATA` | `0` | 调试时跟踪张量数据 |
| `JT_TRANSPOSE_STORAGE_VIEW` | `0` | 允许转置共享原存储。写入视图可能影响原值 |
| `JT_TRY_USE_32BIT_INDEX` | `0` | 在不会溢出时尝试使用 32 位下标 |
| `JT_USE_CUDA` | `0` | 0 使用 CPU。1 和 2 均请求已编译的加速器后端。纯 CPU 构建会报错，加速器构建没有可见设备时会发出警告并退回 CPU |
| `JT_USE_CUDA_HOST_ALLOCATOR` | `1` | 用 CUDA 主机分配器分配 CPU 内存 |
| `JT_USE_CUDA_MANAGED_ALLOCATOR` | `0` | 使用 CUDA 统一内存分配器 |
| `JT_USE_JIT_PCH` | `1` | CPU 即时编译时使用预编译头文件 |
| `JT_USE_NFEF_ALLOCATOR` | `0` | 启用按精确尺寸匹配且不主动释放的分配器 |
| `JT_USE_NVRTC` | `1` | 允许符合条件的 CUDA 内核使用进程内 NVRTC 编译 |
| `JT_USE_PARALLEL_OP_COMPILER` | `16` | 并行算子编译线程数，0 禁用并行编译 |
| `JT_USE_SFRL_ALLOCATOR` | `1` | 启用分段空闲链表内存池 |
| `JT_USE_STAT_ALLOCATOR` | `0` | 启用内存分配统计 |
| `JT_USE_TEMP_ALLOCATOR` | `1` | 启用临时内存分配器 |
| `JT_USE_TENSORCORE` | `0` | 旧版 Tensor Core 开关，改用两项 FP32 精度设置 |
| `JT_USE_THREADING` | `0` | 允许 Python 多线程调用框架 |
| `JT_VECTORIZE_FLAT_LOOPS` | `1` | 指针对齐时为线性逐元素 CUDA 循环选用向量化访问 |

以下变量由启动器、兼容层、设备工具链或特定模块直接读取，查询命令不列出它们。除非需要调试或指定自定义安装目录，否则请保留自动配置。

## 构建、缓存与设备

| 变量 | 作用 |
| --- | --- |
| `JITTOR_HOME` | 框架缓存的用户根目录，通常无需更改 |
| `JITTOR_SHARED_CACHE` | 跨构建共享编译产物的缓存目录 |
| `JITTOR_NO_BUILD` | 要求复用已有构建，缺少产物时可能无法导入 |
| `JITTOR_OFFLINE_PATH` | 离线依赖文件的查找目录 |
| `JITTOR_CORE_BUILD_STAMP_PATH` | 记录或读取核心构建标记的路径 |
| `JITTOR_SRC` | 工具使用的框架源码目录 |
| `JITTOR_NO_DEEPBIND` | 关闭动态库的优先内部符号绑定 |
| `JITTOR_NVCC_BASE_URL` | 下载 CUDA 工具链的基础地址 |
| `JTCUDA_AUTO_INSTALL` `JTCUDA_VERSION` | 前者设为 1 允许未找到 nvcc 时下载工具链。后者覆盖下载包选择所依据的 CUDA 版本，不会升级驱动 |
| `JTCUDA` | Torch 兼容启动器查找已安装 CUDA 工具链的候选根目录 |
| `JITTOR_CUDA_WHEEL_DISABLE` | 禁用从已安装的 CUDA wheel 查找依赖 |
| `JITTOR_CUDA_WHEEL_STRICT` | 严格检查 CUDA wheel 提供的依赖 |
| `JT_BACKEND` | 显式选择硬件后端，例如 rocm。自动识别正常时不用设 |
| `ROCM_HOME` `ROCM_PATH` `HIP_PATH` `hipcc_path` | ROCm 或 HIP 的 SDK 位置，最后一项可指定编译器 |
| `ASCEND_TOOLKIT_HOME` `ASCEND_HOME_PATH` `COREX_HOME` | 昇腾 CANN 或 CoreX 工具链根目录 |
| `CUDA_HOME` `CUDA_PATH` `CUDA_VISIBLE_DEVICES` | 前两项用于定位 CUDA，最后一项限制并重排进程可见的 GPU |
| `HIP_VISIBLE_DEVICES` `ROCR_VISIBLE_DEVICES` `ASCEND_RT_VISIBLE_DEVICES` | 分别限制 HIP、ROCr 和昇腾运行时可见的设备，计图会据此刷新设备探测结果 |
| `JT_ACL_DISABLE_P2P` | 1 跳过昇腾 P2P 内存池，直接分配普通 HBM。设备间复制仍可用 |
| `JT_AUTO_BUILD_ONEDNN` `JT_AUTO_INSTALL_CUTT` | 允许构建工具自动准备 oneDNN 或 cuTT |
| `CUTT_PATH` | 用本地 cuTT 源码目录构建，避免下载源码包 |
| `JT_BUILD_NCCL_FROM_SOURCE` | 选择从源码构建 NCCL |
| `JT_ONEDNN_BUILD_JOBS` | 构建 oneDNN 的并行任务数 |
| `JT_CCACHE` | 1 在非 Windows 平台优先使用 ccache，其次使用 sccache。两者均未安装则照常编译 |
| `dumpbin_path` `EXPORT_ALL` | Windows 构建时指定 dumpbin 的位置，第二项设为 1 可扩大导出符号范围 |
| `JT_DEFAULT_PARA_OPT_LEVEL` | 构建时指定默认的并行优化等级 |
| `JT_FAST_DEV` | 使用适合本地开发的快速构建模式 |
| `JT_HAS_HALF_SIMD` `JT_MPI_HALF_SIMD` | 前者是编译宏，后者设为 0 可在运行时禁用 MPI 的半精度向量加法 |
| `JT_LOCK_REPORT_AFTER` `JT_LOCK_TIMEOUT` | 等待编译锁时，默认 30 秒后报告持有者，1800 秒后超时。超时设为 0 则一直等待 |
| `JT_MIN_FREE_SPACE_MB` | 编译前要求的最少可用空间，默认 512 MB，0 跳过检查 |
| `JT_PROBE_CACHE` | 复用工具链探测结果，0 为重新探测 |
| `JT_SAVE_MEM` | 编译尚未完成的内存换出功能，日常训练不建议启用 |
| `JT_SYNC` `JT_CHECK_NAN` | 构建时加入同步或异常数值检查，会影响性能 |
| `DUMP_NAN_INPUT` | 1 令 CUDA 的 NaN 检查器在发现异常时将该算子的输入输出张量写入 /tmp |
| `JT_GRAPH_BUILD_PROFILE` | 收集构图开销 |
| `JT_bfs_executor` | 构建时选择广度优先的执行计划，名称区分大小写 |
| `JT_NO_SIGNAL_HANDLER` | 关闭框架信号处理 |
| `NO_COLOR` `FORCE_COLOR` `CLICOLOR_FORCE` | 非空 NO_COLOR 禁止日志着色，优先于后两项的强制着色设置 |
| `H3_FUSE_DUMP` `KI007_TRACE` | 内部诊断，分别记录算子输出移除和内存释放事件。只要设置就生效，关闭时需删除变量 |
| `JITTOR_CUPTI_LIB` | 性能分析所需的 CUPTI 库路径 |
| `JITTOR_EXECUTION_PIPELINING` | 控制计算图的流水执行 |
| `JITTOR_CHECKPOINT_REPLAY` | 控制激活重算时的重放策略 |
| `JITTOR_CUDNN3D_HALF_NATIVE` | 选择 cuDNN 三维半精度原生路径 |
| `DISABLE_MULTIPROCESSING` | 1 让原生 Dataset 在当前进程取数据，便于定位加载错误 |
| `CHECK_MEMORY` | 原生 Dataset 每隔指定批次数打印内存信息，默认 0 关闭 |

## 昇腾算子选项

这些选项用于排查特定算子的差异。保持默认值时，后端根据芯片、输入和工具链选择可用实现。

| 变量 | 作用 |
| --- | --- |
| `ACL_FUSED_ADD_LAYERNORM` | 0 禁用残差加法与层归一化融合 |
| `ACL_LAYERNORM_ASCENDC` | 0 禁用加法与层归一化的 AscendC 内核 |
| `ACL_CE_SANITIZE_ASCENDC` | 0 改用 ACLNN 处理交叉熵的目标标签 |
| `ACL_DROPOUT_ASCENDC` `ACL_MAXPOOL_ASCENDC` | 分别设为 0 可禁用 Dropout 或最大池化的 AscendC 内核 |
| `ACL_REDUCE_SUM_ASCENDC` `ACL_PERMUTE_ASCENDC` | 分别设为 0 可禁用求和或维度置换的 AscendC 内核 |
| `ACL_FUSED_ADAMW_ASCENDC` `ACL_FUSED_SGD_ASCENDC` | 分别设为 0 可禁用 AdamW 或 SGD 的 AscendC 融合更新 |
| `ACL_WEIGHT_NZ_CACHE` | 自动判断是否缓存 NZ 布局的矩阵乘法权重，0 禁用；Ascend 310 系列不启用 |
| `acl_ascendc_report` | 设置后统计跳过 AscendC 融合的原因，取消设置后关闭 |

## 多进程启动器管理的变量

| 变量 | 作用 |
| --- | --- |
| `RANK` `LOCAL_RANK` `WORLD_SIZE` `LOCAL_WORLD_SIZE` | 全局编号、本机编号、进程总数和本机进程数 |
| `OMPI_COMM_WORLD_SIZE` `OMPI_COMM_WORLD_RANK` `OMPI_COMM_WORLD_LOCAL_RANK` | Open MPI 设置的进程总数、全局编号和本机编号 |
| `PMI_SIZE` `MV2_COMM_WORLD_SIZE` `PMIX_RANK` `SLURM_NTASKS` `SLURM_NPROCS` | 自动识别 MPI 作业。Slurm 仅在任务数大于 1 时触发此检测 |
| `RAY_JOB_ID` `RAY_LOCAL_WORLD_SIZE` | Ray 作业标识与本机进程数，用于分布式初始化 |
| `MASTER_ADDR` `MASTER_PORT` | 会合服务地址与端口 |
| `JT_GLOO_ADDR` | Gloo 使用的通信地址 |
| `JT_RENDEZVOUS_TIMEOUT_S` | 初始化通信的等待秒数 |
| `JT_MPI` `JT_HCCL` `JT_NCCL` | 通信后端启用标志 |
| `JT_NCCL_NO_MPI` `JT_HCCL_NO_MPI` | 由启动器直接建立通信，不依赖 MPI |
| `JT_NCCL_RANK` `JT_HCCL_RANK` `JT_NCCL_LOCAL_RANK` `JT_HCCL_LOCAL_RANK` | 后端的全局进程编号和节点内编号 |
| `JT_NCCL_WORLD_SIZE` `JT_HCCL_WORLD_SIZE` `JT_NCCL_LOCAL_WORLD_SIZE` `JT_HCCL_LOCAL_WORLD_SIZE` `JT_NCCL_LOCAL_WORLD_RANKS` | 通信进程总数、节点内数量与本地进程列表 |
| `JT_NCCL_ROOTINFO_FILE` `JT_HCCL_ROOTINFO_FILE` | 交换通信初始化信息的文件路径 |
| `NCCL_P2P_DISABLE` `NCCL_SHM_USE_CUDA_MEMCPY` | 前者设为 1 禁用 GPU 直连传输。后者控制 NCCL 的共享内存传输是否使用 CUDA 拷贝 |
| `JT_NCCL_WATCHDOG_GRACE_S` `JT_NCCL_WATCHDOG_INTERVAL_S` `JT_NCCL_WATCHDOG_STALE_S` | NCCL 监控的宽限时间、检查间隔和停滞阈值，单位为秒 |
| `JITTOR_DIST_RENDEZVOUS_DIR` `JITTOR_LAUNCHER_RUN_ID` `JITTOR_LAUNCHER_EXTERNAL_STORE` | 会合目录、任务标识和是否使用外部协调存储 |
| `JITTOR_FSDP2_FLAT` `JITTOR_FSDP2_FLAT_MAX_NUMEL` `JITTOR_FSDP2_FLAT_MAX_WORLD_SIZE` | FSDP2 展平路径及其元素数和进程数上限 |
| `JT_HCCL_COLLECTIVE_SYNC` | 默认 stream-order 按设备流顺序执行，full 让主机同步等待，便于排错 |

## Torch 兼容和扩展构建

| 变量 | 作用 |
| --- | --- |
| `JITTOR_TORCH_SHIM` | 启用 Torch 兼容入口，通常使用兼容启动器 |
| `FIX_TORCH_ERROR` | 1 在导入时启用旧版 PyTorch 动态库加载兼容处理，默认关闭 |
| `TORCH_HOME` `TORCH_CUDA_ARCH_LIST` | Torch Hub 缓存根目录和 CUDA 扩展编译目标架构列表 |
| `OMP_NUM_THREADS` | 未显式设置线程数时，Torch 兼容层以该正整数作为查询线程数的默认值 |
| `JITTOR_COMPAT_DEBUG` `JITTOR_TORCH_PERMISSIVE_AUDIT` | 兼容层调试信息及宽松处理记录 |
| `JITTOR_ALLOW_UNSUPPORTED_ARGS` `JITTOR_TORCH_ALLOW_STUB` | 放宽不支持的参数或占位接口检查。不能使缺少的功能生效 |
| `JITTOR_TORCH_INFERENCE` | 兼容层推理设置 |
| `JITTOR_TORCH_INDEPENDENT` | 旧前端选择已移除，升级时取消设置 |
| `JITTOR_TORCH_QUIET` `JITTOR_TORCH_STRICT_BOOTSTRAP` | 控制启动信息和初始化错误处理 |
| `JITTOR_TORCH_PROJECT_ROOT` `JITTOR_TORCH_RUNTIME_ROOT` `JITTOR_TORCH_CACHE_ROOT` `JITTOR_TORCH_HOME` | 项目、运行目录、缓存和用户数据的位置 |
| `JITTOR_TORCH_ISOLATE_HOME` `JITTOR_TORCH_KEEP_HOME` `JITTOR_TORCH_KEEP_TMPDIR` | 隔离用户目录或沿用原用户目录和临时目录 |
| `JITTOR_TORCH_KEEP_CUDA` `JITTOR_TORCH_KEEP_FAST_MATH` | 保留当前 CUDA 或快速数学选项 |
| `JITTOR_TORCH_CUDA_EMPTY_CACHE` | 控制兼容层清理 CUDA 缓存的行为 |
| `JITTOR_TORCH_DISTRIBUTED_AUTO_INIT` `JITTOR_TORCH_SHIM_CHOSE_MPI` `JITTOR_TORCH_SHIM_CHOSE_NCCL` | 自动初始化通信和记录启动器选中的通信后端 |
| `JITTOR_CPP_EXTENSION_JOBS` `JITTOR_TORCH_EXTENSIONS_DIR` `JITTOR_TORCH_EXT_BUILD_TIMEOUT` | 扩展构建并行度、产物目录和超时 |
| `JITTOR_TORCH_AUTO_BUILD_EXT` `JITTOR_TORCH_FORCE_EXT_BUILD` `JITTOR_TORCH_SKIP_EXT_BUILD` | 自动、强制或跳过扩展构建的策略 |
| `JITTOR_TORCH_EXT_COPY_INPUTS` `JITTOR_TORCH_EXT_COPY_SCOPE` `JITTOR_TORCH_EXT_BORROW_INPUTS` | 控制跨扩展边界时复制或借用输入存储 |
| `JITTOR_TORCH_EXT_READONLY_ARG_BORROW` `JITTOR_TORCH_EXT_READONLY_BORROW` `JITTOR_TORCH_EXT_READONLY_BORROW_MODE` `JITTOR_TORCH_EXT_SCRATCH_BORROW` | 只读参数和临时缓冲区的借用策略，沿用默认值 |
| `JITTOR_TORCH_EXT_SYNC_BOUNDARY` `JITTOR_SHIM_LEGACY_STREAM` | 扩展的同步点和旧版流处理 |
| `JITTOR_TORCH_EXT_SYNC_DATA_PTR` `JITTOR_TORCH_EXT_ASYNC_DATA_PTR` | 前者设为 1 或后者设为 0，在读取扩展张量指针时同步 |
| `JITTOR_TORCH_EXT_SYNC_RETURN` `JITTOR_TORCH_EXT_ASYNC_RETURN` | 前者设为 1 或后者设为 0，在扩展返回时同步 |
| `JITTOR_TORCH_EXT_SYNC_METADATA` | 1 关闭异步读取元数据的快速路径 |
| `JITTOR_TORCH_EXT_NATIVE_ATEN` `JITTOR_TORCH_EXT_HOST_ATEN` | 选择兼容扩展的原生或主机 ATen 实现，主机选项优先 |
| `JITTOR_TORCH_EXT_NATIVE_INDEX` `JITTOR_TORCH_EXT_HOST_INDEX` `JITTOR_TORCH_EXT_DTYPE_VIEW_NATIVE` | 前两项选择标量索引的原生或主机实现，第三项选择数据类型视图的原生实现 |
| `JITTOR_TORCH_EXT_STATS` `JITTOR_TORCH_EXT_PROFILE` `JITTOR_TORCH_EXT_STATS_FILE` | 前两项任选其一启用扩展统计，第三项指定追加写入的文件，默认输出到标准错误 |
| `JITTOR_TORCH_EXT_FAST_METADATA` `JITTOR_TORCH_EXT_UNSAFE_BORROW_INPUTS` `JITTOR_TORCH_EXT_UNSAFE_FAST_METADATA` | 内部元数据和存储实验选项，可能破坏别名或生命周期假设 |

## 注意力和外部内核

| 变量 | 作用 |
| --- | --- |
| `JITTOR_EFFICIENT_ATTN_SRC` | 提供高效注意力所需的上游 CUDA 头文件树 |
| `JITTOR_CUTLASS_PATH` | 指定 CUTLASS 源码根目录或头文件目录 |
| `JITTOR_LAYERNORM_SCALAR_FAST` | 选择层归一化的标量优化路径 |
| `JITTOR_FLASH_ATTN_JITTOR_SRC` `JITTOR_FLASH_ATTN_SRC` | FlashAttention 源码位置 |
| `JITTOR_FLASH_ATTN_JITTOR_PROJECT_ROOT` `JITTOR_FLASH_ATTN_JITTOR_MODULE` | 查找外部注意力实现的目录和模块名 |
| `JITTOR_FLASH_ATTN_JITTOR` `JITTOR_FLASHATTN_JITTOR` | 选择 Jittor 的 FlashAttention 接入路径 |
| `JITTOR_FLASH_ATTN_REQUIRED` `JITTOR_FLASH_ATTN_JITTOR_REQUIRED` `JITTOR_FLASHATTN_JITTOR_REQUIRED` | 要求使用指定实现，缺少依赖时报告错误 |
| `JITTOR_FLASH_ATTN_FORCE_BUILD` `JITTOR_FLASH_ATTN_JITTOR_FORCE_BUILD` `JITTOR_FLASH_ATTN_JITTOR_VERBOSE` | 强制重建或打印构建详情 |
| `JITTOR_FLASH_ATTN_DTYPES` `JITTOR_FLASH_ATTN_HEAD_DIMS` | 选择编译的数据类型和注意力头宽度 |
| `FLASH_ATTN_DTYPES` `FLASH_ATTN_HEAD_DIMS` | 未指定上面两项时，分别使用这两个兼容名称 |
| `JITTOR_FLASH_ATTN_CAST_FLOAT32` | 允许把 FP32 输入转换为低精度，可能改变精度 |
| `JITTOR_FLASH_ATTN_FA3` `JITTOR_FLASH_ATTN_DIRECT_ADAPTER` `JITTOR_FLASH_ATTN_DIRECT_PACKED` `JITTOR_FLASH_ATTN_FUSED_PACKED_SPLIT` | 内部实现选择，包括打包数据和拆分策略 |
| `JITTOR_FLASH_ATTN_TRAINING_MIN_SCORES` | 训练时选择融合注意力的分数矩阵规模阈值 |
| `JT_TRITON_DEBUG` `JT_TRITON_PTRTRACE` `JITTOR_TRITON_STATS` | 记录 Triton 调试信息、指针跟踪和运行统计 |
| `CC` | 用于构建 Triton 快速启动扩展的 C 编译器 |
| `JITTOR_TRITON_AUTOTUNE_CACHE` | 是否复用 Triton 调优结果 |
| `JITTOR_TRITON_FASTLAUNCH` `JITTOR_TRITON_GRAPH_NODE` `JITTOR_TRITON_LEGACY_STREAM` | 选择内核发射、图节点与旧版执行流路径 |
| `JITTOR_TRITON_FAST_SYNC` `JITTOR_TRITON_SYNC_BEFORE_LAUNCH` `JITTOR_TRITON_SYNC_AFTER_LAUNCH` | 选择同步策略，定位启动前或启动后错误 |
| `JITTOR_TRITON_GUARD_BYTES` `JITTOR_TRITON_GUARD_ENABLE` `JITTOR_TRITON_GUARD_MAX_PAYLOAD` | 越界检查的保护区大小、开关和最大数据量 |
| `JITTOR_TRITON_COPY_BOUNCED_INPUTS_BACK` | 控制临时输入缓冲区是否写回 |
