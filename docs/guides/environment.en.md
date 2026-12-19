# Environment variables

[Contents](index.en.md) · [中文](environment.md)

Installation and first runs usually require no environment changes. Set only the option you need **before** starting Python. For a temporary runtime change use `jt.flag_scope`, which restores settings on exit. Restart the process to apply build options.

| Goal | Setting |
| --- | --- |
| Use CPU only | Set `JT_BACKEND=cpu` to skip accelerator backend detection. Setting `JT_BUILD_NVCC_PATH` to an empty string by itself skips only NVIDIA toolchain detection. |
| Use NVIDIA GPUs | Start with the [CUDA installation check](../getting-started/installation.en.md). Only set `CUDA_VISIBLE_DEVICES` to restrict visible devices. |
| Relocate caches | Point `JITTOR_HOME` at writable storage. Use `JT_BUILD_CACHE_NAME` to separate build configurations. |
| Locate asynchronous errors | Temporarily set `JT_SYNC_RUN=1`. Unset it before [timing](../performance/benchmarking.en.md). |
| Verify device execution | Use `JT_BACKEND_FALLBACK=error` to reject unsupported kernels. Check output placement and values. |

## Check the installed version

```bash
python -m jittor_utils.env_manifest --json
```

The output lists registered names, types, declared defaults and legacy aliases. The tables use current names. A dash means no fixed default was declared. An empty string may be replaced by a detected toolchain value. Counters report internal state and need no configuration.

## Build settings

| Variable | Declared default | Effect |
| --- | --- | --- |
| `JT_BUILD_BLAS_ILP64` | — | Use a CBLAS library with 64-bit integer arguments |
| `JT_BUILD_BLAS_LIB_PATH` | — | CBLAS library for complex CPU matrix multiplication |
| `JT_BUILD_CACHE_NAME` | — | Subdirectory for cached build products |
| `JT_BUILD_CACHE_PATH` | `""` | Filled with the resolved cache path during the build. Use JITTOR_HOME to change the root or JT_BUILD_CACHE_NAME to change the subdirectory |
| `JT_BUILD_CC_FLAGS` | `""` | C++ compiler flags |
| `JT_BUILD_CC_PATH` | `""` | Path to the C++ compiler executable |
| `JT_BUILD_CC_TYPE` | `""` | Inferred from the compiler path during the build. Select the compiler with JT_BUILD_CC_PATH |
| `JT_BUILD_CONV_OPT` | — | Build experimental cuDNN convolution support |
| `JT_BUILD_CUDA_ARCHS` | `{}` | Target CUDA architectures |
| `JT_BUILD_CUDA_DEBUG` | — | Include device debug information in CUDA builds |
| `JT_BUILD_CUTT_INCLUDE_PATH` | — | Local cuTT header directory |
| `JT_BUILD_CUTT_LIB_PATH` | — | Local cuTT library path |
| `JT_BUILD_DEBUG` | — | Build the core with debugging, assertions and no optimization |
| `JT_BUILD_DISABLE_LOCK` | `0` | Disable file locking. Leave this off with a shared cache |
| `JT_BUILD_ENABLE_LTO` | — | Use link-time optimization |
| `JT_BUILD_JITTOR_PATH` | `""` | Filled during the build from the location of the imported Jittor package |
| `JT_BUILD_KERNEL_FLAGS` | — | Extra flags for JIT kernels only |
| `JT_BUILD_MKL_INCLUDE_PATH` | — | Local oneDNN header directory |
| `JT_BUILD_MKL_LIB_PATH` | — | Local oneDNN library path |
| `JT_BUILD_NCCL_INCLUDE_PATH` | — | Local NCCL header directory |
| `JT_BUILD_NCCL_LIB_PATH` | — | Local NCCL library path |
| `JT_BUILD_NVCC_FLAGS` | `""` | CUDA compiler flags |
| `JT_BUILD_NVCC_PATH` | `""` | Path to nvcc. Set explicitly to an empty string to skip CUDA detection |
| `JT_BUILD_PYTHON_CONFIG_PATH` | — | python3-config used for Python headers |
| `JT_BUILD_PYTHON_PATH` | `""` | Filled during the build from the running Python interpreter. Launch the program with the desired interpreter |
| `JT_BUILD_TIKCC_PATH` | — | Path to the Ascend tikcc compiler |
| `JT_BUILD_USE_AUTO_DIFF` | — | Record operators for automatic comparison |
| `JT_BUILD_USE_BLAS` | — | Link CBLAS for complex CPU matrix multiplication |
| `JT_BUILD_USE_CUTT` | — | Build and link cuTT |
| `JT_BUILD_USE_MKL` | — | Build and link oneDNN |
| `JT_BUILD_USE_MPI` | — | Build with MPI communication support |
| `JT_BUILD_USE_NCCL` | — | Build with NCCL communication support |

## Runtime settings

| Variable | Declared default | Effect |
| --- | --- | --- |
| `JT_ACL_ALLOW_HF32` | `0` | Allow reduced precision for Ascend FP32 matmul and convolution |
| `JT_ADDR2LINE_PATH` | `""` | Path to addr2line for translating stack addresses to source lines |
| `JT_AMP_REG` | `0` | Mixed precision bit mask. Prefer the AMP API |
| `JT_ASYNC_EXECUTION` | `1` | Let a worker run eligible forward batches while Python builds the graph |
| `JT_ASYNC_FLUSH_OPS` | `64` | Operator threshold for submitting work at module return |
| `JT_ASYNC_MIN_CALLER_US` | `150` | Minimum useful caller work for asynchronous execution, in microseconds |
| `JT_ASYNC_RELEASE_LAG_BYTES` | `16<<20` | Bytes of delayed releases tolerated by the worker |
| `JT_AUTO_COMPILE_SHAPES_RANK` | `8` | Minimum strided or broadcast rank to specialize kernel shapes |
| `JT_AUTO_CONVERT_64_TO_32` | `1` | Convert 64-bit NumPy arrays to 32-bit tensors automatically |
| `JT_AUTO_FLUSH_BYTES` | `8<<20` | Pending output bytes needed for automatic submission |
| `JT_AUTO_FLUSH_OPS` | `128` | CUDA operator count for automatic submission |
| `JT_AUTO_GRAPH_REPLAY` | `1` | Replay eligible repeated inference graphs |
| `JT_AUTO_GRAPH_REPLAY_BYTES` | `4<<20` | Input byte limit for automatic replay |
| `JT_AUTO_GRAPH_REPLAY_RETAIN_BYTES` | `256<<20` | Retained graph byte limit for automatic replay |
| `JT_AUTO_MIXED_PRECISION_LEVEL` | `0` | Mixed precision level. Zero disables the optimization |
| `JT_BACKEND_FALLBACK` | `"warn"` | Missing kernel policy. Use error to reject, warn to report or allow to permit fallback |
| `JT_BATCH_SLICE_GRADS` | `4` | Minimum number of individual slice gradients to combine |
| `JT_CHECK_GRAPH` | `0` | Check internal graph consistency |
| `JT_COMPILE_OPTIONS` | `{}` | Override compilation options for loop transformations |
| `JT_CPU_MEM_LIMIT` | `-1` | Host swap threshold in bytes, only in builds with JT_SAVE_MEM. Negative disables the limit |
| `JT_CUDA_ALLOW_CUDNN_TF32` | `0` | Legacy TF32 switch. Prefer JT_FLOAT32_CUDNN_PRECISION |
| `JT_CUDA_ALLOW_TF32` | `0` | Legacy TF32 switch. Prefer JT_FLOAT32_MATMUL_PRECISION |
| `JT_CUDA_DEVICE_ALLOCATOR_MANAGED_FALLBACK` | `0` | Try managed memory after a CUDA allocation failure. May cause paging |
| `JT_CUDA_KERNEL_MATH` | `"strict"` | strict uses strict math flags, fast allows approximations, backend removes the CUDA-specific strict flags |
| `JT_DEVICE_ID` | `-1` | Select a device for new tensors without moving existing ones |
| `JT_DEVICE_MEM_LIMIT` | `-1` | Device swap threshold in bytes, only in builds with JT_SAVE_MEM. Negative disables the limit |
| `JT_EAGER_OTHER_OP_DISPATCH` | `0` | Dispatch certain ready CUDA operations during initialization |
| `JT_ENABLE_TUNER` | `1` | Enable kernel tuning |
| `JT_EXCLUDE_PASS` | `""` | Skip selected optimization passes |
| `JT_EXEC_CALLED` | `0` | Internal executor synchronization state |
| `JT_EXTRA_GDB_CMD` | `""` | Extra debugger commands separated by semicolons |
| `JT_FLOAT32_CUDNN_PRECISION` | `"high"` | FP32 convolution and RNN precision. Use highest for full FP32 |
| `JT_FLOAT32_MATMUL_PRECISION` | `"highest"` | FP32 matrix multiplication precision. Use highest for full FP32 |
| `JT_FUSE_INTO_REDUCE` | `1` | Allow elementwise operations to fuse into reductions |
| `JT_FUSE_OP_HARD_LIMIT` | `128` | Operator limit per fused kernel across dtypes. Zero means unlimited |
| `JT_FUSE_OP_LIMIT` | `16` | Fusion limit for half precision intermediates |
| `JT_FUSE_SCALAR_CHAINS` | `1` | Fuse chains of scalar elementwise operations |
| `JT_FUSE_TINY_OP_LIMIT` | `64` | Operator limit for tiny elementwise kernels |
| `JT_GDB_ATTACH` | `0` | Attach GDB to the current process |
| `JT_GDB_PATH` | `""` | Path to GDB |
| `JT_GDB_TRACE_TIMEOUT` | `30` | Backtrace timeout in seconds. Nonpositive values wait indefinitely |
| `JT_GOPT_DISABLE` | `0` | Disable graph optimization for comparisons |
| `JT_HAS_PYBT` | `0` | Whether GDB has Python backtrace support |
| `JT_JIT_CACHE_SIZE` | `4096` | Entries retained by each kernel cache |
| `JT_JIT_KEY_MAX_SIZE` | `2*1024*1024` | Maximum JIT key length in bytes |
| `JT_JIT_SEARCH_KERNEL` | `0` | Time candidate kernels and select a fast implementation |
| `JT_JIT_SEARCH_MAX_CANDIDATES` | `1024` | Maximum tuning candidates |
| `JT_JIT_SEARCH_RERUN` | `10` | Timed repetitions for each candidate |
| `JT_JIT_SEARCH_TIMEOUT` | `0` | Kernel search budget in seconds, zero for unlimited |
| `JT_JIT_SEARCH_WARMUP` | `2` | Untimed candidate runs before measurements |
| `JT_JIT_TIER` | `"1"` | 1 uses standard JIT, 0 prefers precompiled operations, 2 or auto compiles hot operations asynchronously |
| `JT_JIT_TIER1_THRESHOLD` | `2` | Executions before promotion to standard compilation |
| `JT_KEEP_GRAPH` | `0` | Retain nodes for graph reuse, potentially using more memory |
| `JT_L1_CACHE_SIZE` | `32768` | L1 cache size in bytes for tuning |
| `JT_LAZY_EXECUTION` | `1` | Defer execution. Disable to help locate failures |
| `JT_LOG_FILE` | `""` | Log destination, possibly suffixed with an MPI rank |
| `JT_LOG_OP_HASH` | `""` | Print compiler passes for an operator hash |
| `JT_LOG_SILENT` | `0` | Silence logging |
| `JT_LOG_SYNC` | `1` | Write logs synchronously |
| `JT_LOG_V` | `0` | Verbosity level. Larger values produce more output |
| `JT_LOG_VPREFIX` | `""` | Set verbosity by source prefix, for example op=1,node=2 |
| `JT_MISSING_GRAD_ERROR` | `0` | Raise an error for completely missing gradients |
| `JT_MP_LOG_V` | — | Data worker log verbosity |
| `JT_NODE_ORDER` | `0` | Prioritize nodes by identifier |
| `JT_NO_FUSE` | `0` | Disable fusion to inspect individual operators |
| `JT_NO_GRAD` | `0` | Disable gradient recording for new tensors. Prefer a no_grad scope |
| `JT_PARA_OPT_LEVEL` | `JT_DEFAULT_PARA_OPT_LEVEL` | Parallel optimization level selected by the build |
| `JT_PROFILER_ENABLE` | `0` | Enable operator timing |
| `JT_PROFILER_HIDE_RELAY` | `0` | Hide relayed operations in profiles |
| `JT_PROFILER_RECORD_PEEK` | `0` | Record peak memory bandwidth |
| `JT_PROFILER_RECORD_SHAPE` | `0` | Include operator shapes |
| `JT_PROFILER_RERUN` | `0` | Extra timing repetitions |
| `JT_PROFILER_WARMUP` | `0` | Warmup iterations before timing |
| `JT_PROFILE_MEMORY_ENABLE` | `0` | Profile memory allocations |
| `JT_PROPAGATE_STORAGE_LAYOUT` | `1` | Preserve input storage layout through elementwise computations |
| `JT_REUSE_ARRAY` | `0` | Try to share NumPy storage. Watch for shared writes |
| `JT_REUSE_DYING_INPUTS` | `1` | Reuse input storage after its final read |
| `JT_REWRITE_OP` | `1` | Enable JIT operator source rewriting |
| `JT_SFRL_LARGE_BLOCK_SIZE_DEVICE` | `20971520` | Large segment size for device allocations in bytes |
| `JT_SFRL_TRIM_BEFORE_GROW` | `1` | Release unused segments before growing the device pool |
| `JT_STAT_ALLOCATOR_TOTAL_ALLOC_BYTE` | `0` | Counter for cumulative bytes allocated |
| `JT_STAT_ALLOCATOR_TOTAL_ALLOC_CALL` | `0` | Counter for allocation calls |
| `JT_STAT_ALLOCATOR_TOTAL_FREE_BYTE` | `0` | Counter for cumulative bytes freed |
| `JT_STAT_ALLOCATOR_TOTAL_FREE_CALL` | `0` | Counter for release calls |
| `JT_STREAM_DYING_INPUTS` | `1 << 20` | Byte threshold for evict-first loads on final CUDA reads |
| `JT_SYNC_RUN` | `0` | Wait after each accelerator launch for debugging. Avoid for timing |
| `JT_TRACE_DEPTH` | `10` | Maximum GDB stack depth |
| `JT_TRACE_PY_VAR` | `0` | Python stack depth for tensor creation, zero disables tracing |
| `JT_TRACE_VAR_DATA` | `0` | Trace tensor data for debugging |
| `JT_TRANSPOSE_STORAGE_VIEW` | `0` | Allow transposes to share storage. Writes may affect the original |
| `JT_TRY_USE_32BIT_INDEX` | `0` | Try 32-bit indexing where it will not overflow |
| `JT_USE_CUDA` | `0` | 0 selects CPU. Both 1 and 2 request the compiled accelerator backend. A CPU-only build raises an error. An accelerator build warns and switches to CPU if no device is visible |
| `JT_USE_CUDA_HOST_ALLOCATOR` | `1` | Use the CUDA host allocator for CPU storage |
| `JT_USE_CUDA_MANAGED_ALLOCATOR` | `0` | Use managed CUDA memory |
| `JT_USE_JIT_PCH` | `1` | Use precompiled headers for CPU JIT |
| `JT_USE_NFEF_ALLOCATOR` | `0` | Enable exact-fit allocation without eager release |
| `JT_USE_NVRTC` | `1` | Allow in-process NVRTC compilation of eligible CUDA kernels |
| `JT_USE_PARALLEL_OP_COMPILER` | `16` | Parallel kernel compiler threads, zero disables parallel compilation |
| `JT_USE_SFRL_ALLOCATOR` | `1` | Use a segregated free-list pool |
| `JT_USE_STAT_ALLOCATOR` | `0` | Track allocation statistics |
| `JT_USE_TEMP_ALLOCATOR` | `1` | Use the temporary allocator |
| `JT_USE_TENSORCORE` | `0` | Legacy Tensor Core option. Prefer the FP32 precision controls |
| `JT_USE_THREADING` | `0` | Allow Python threads to call the runtime |
| `JT_VECTORIZE_FLAT_LOOPS` | `1` | Use vectorized CUDA elementwise loads and stores on aligned data |

The following variables are read directly by launchers, toolchains, individual modules or the compatibility layer. They are outside the command output. Keep automatic settings unless debugging or using a custom installation path.

## Build, cache and device selection

| Variable | Effect |
| --- | --- |
| `JITTOR_HOME` | Base directory for user caches |
| `JITTOR_SHARED_CACHE` | Location for sharing compiled artifacts |
| `JITTOR_NO_BUILD` | Require existing build products. Missing files may prevent import |
| `JITTOR_OFFLINE_PATH` | Location of offline dependencies |
| `JITTOR_CORE_BUILD_STAMP_PATH` | Path used for the core build stamp |
| `JITTOR_SRC` | Framework source tree used by tooling |
| `JITTOR_NO_DEEPBIND` | Disable deep symbol binding for shared libraries |
| `JITTOR_NVCC_BASE_URL` | Base URL for CUDA toolchain downloads |
| `JTCUDA_AUTO_INSTALL` `JTCUDA_VERSION` | Set the first to 1 to allow downloads when nvcc is missing. The second overrides the CUDA version used to select a bundle, without changing the driver |
| `JTCUDA` | Candidate CUDA toolkit root used by the Torch compatibility launcher |
| `JITTOR_CUDA_WHEEL_DISABLE` | Disable discovery of installed CUDA wheel dependencies |
| `JITTOR_CUDA_WHEEL_STRICT` | Apply strict CUDA wheel dependency checks |
| `JT_BACKEND` | Select a backend such as rocm if detection needs an override |
| `ROCM_HOME` `ROCM_PATH` `HIP_PATH` `hipcc_path` | ROCm or HIP SDK location, or explicit compiler path for hipcc_path |
| `ASCEND_TOOLKIT_HOME` `ASCEND_HOME_PATH` `COREX_HOME` | Ascend CANN or CoreX toolkit root |
| `CUDA_HOME` `CUDA_PATH` `CUDA_VISIBLE_DEVICES` | Locate CUDA with the first two. The last filters and reorders visible GPUs |
| `HIP_VISIBLE_DEVICES` `ROCR_VISIBLE_DEVICES` `ASCEND_RT_VISIBLE_DEVICES` | Restrict visible devices for HIP, ROCr and Ascend respectively. Jittor tracks these settings when probing device capabilities |
| `JT_ACL_DISABLE_P2P` | 1 bypasses the Ascend peer memory pool and allocates ordinary HBM. Peer copies remain available |
| `JT_AUTO_BUILD_ONEDNN` `JT_AUTO_INSTALL_CUTT` | Allow automatic provisioning of oneDNN or cuTT |
| `CUTT_PATH` | Build cuTT from a local source directory instead of downloading the archive |
| `JT_BUILD_NCCL_FROM_SOURCE` | Build NCCL from source |
| `JT_ONEDNN_BUILD_JOBS` | Parallel jobs for building oneDNN |
| `JT_CCACHE` | 1 uses ccache or, if unavailable, sccache outside Windows. Compilation continues without either tool |
| `dumpbin_path` `EXPORT_ALL` | Select the Windows dumpbin executable and set the second option to 1 to export additional symbols |
| `JT_DEFAULT_PARA_OPT_LEVEL` | Set the compiled default parallel optimization level |
| `JT_FAST_DEV` | Select a faster development build |
| `JT_HAS_HALF_SIMD` `JT_MPI_HALF_SIMD` | The first is a build macro. Set the second to 0 to disable vectorized half-precision MPI addition at runtime |
| `JT_LOCK_REPORT_AFTER` `JT_LOCK_TIMEOUT` | Report the build lock holder after 30 seconds and time out after 1800 seconds by default. A timeout of 0 waits indefinitely |
| `JT_MIN_FREE_SPACE_MB` | Minimum free space before compilation, 512 MB by default. Set to 0 to skip the check |
| `JT_PROBE_CACHE` | Reuse toolchain probe results, or set 0 to probe again |
| `JT_SAVE_MEM` | Build unfinished swapping support. Avoid for normal training |
| `JT_SYNC` `JT_CHECK_NAN` | Compile in synchronization or NaN checks at a performance cost |
| `DUMP_NAN_INPUT` | 1 makes the CUDA NaN checker write the failing operation’s input and output tensors to /tmp |
| `JT_GRAPH_BUILD_PROFILE` | Collect graph construction timing |
| `JT_bfs_executor` | Select breadth-first execution planning at build time. The name is case sensitive |
| `JT_NO_SIGNAL_HANDLER` | Disable runtime signal handling |
| `NO_COLOR` `FORCE_COLOR` `CLICOLOR_FORCE` | A nonempty NO_COLOR disables colored logs, overriding both options that force color |
| `H3_FUSE_DUMP` `KI007_TRACE` | Internal diagnostics for removed operator outputs and storage releases respectively. Unset these variables to disable them, as mere presence enables them |
| `JITTOR_CUPTI_LIB` | CUPTI library path for profiling |
| `JITTOR_EXECUTION_PIPELINING` | Configure pipelined execution |
| `JITTOR_CHECKPOINT_REPLAY` | Control replay during activation checkpointing |
| `JITTOR_CUDNN3D_HALF_NATIVE` | Select the native half precision cuDNN 3D path |
| `DISABLE_MULTIPROCESSING` | 1 makes native Dataset load in the current process to simplify debugging |
| `CHECK_MEMORY` | Native Dataset prints memory information every N batches. The default 0 disables this |

## Ascend operator settings

Use these options to isolate differences in specific operations. By default the backend chooses implementations based on the chip, inputs and toolchain.

| Variable | Effect |
| --- | --- |
| `ACL_FUSED_ADD_LAYERNORM` | 0 disables fusion of residual addition with layer normalization |
| `ACL_LAYERNORM_ASCENDC` | 0 disables the AscendC add and layer normalization kernel |
| `ACL_CE_SANITIZE_ASCENDC` | 0 uses ACLNN to prepare cross-entropy targets |
| `ACL_DROPOUT_ASCENDC` `ACL_MAXPOOL_ASCENDC` | Set either to 0 to disable its AscendC kernel for dropout or max pooling respectively |
| `ACL_REDUCE_SUM_ASCENDC` `ACL_PERMUTE_ASCENDC` | Set either to 0 to disable its AscendC kernel for summation or permutation respectively |
| `ACL_FUSED_ADAMW_ASCENDC` `ACL_FUSED_SGD_ASCENDC` | Set either to 0 to disable fused AscendC updates for AdamW or SGD respectively |
| `ACL_WEIGHT_NZ_CACHE` | Automatically decide whether to cache matrix multiplication weights in NZ layout. 0 disables caching. Disabled on Ascend 310 devices |
| `acl_ascendc_report` | Collect reasons for skipping AscendC fusion. Unset to disable |

## Variables managed by distributed launchers

| Variable | Effect |
| --- | --- |
| `RANK` `LOCAL_RANK` `WORLD_SIZE` `LOCAL_WORLD_SIZE` | Global rank, local rank, total workers and local workers |
| `OMPI_COMM_WORLD_SIZE` `OMPI_COMM_WORLD_RANK` `OMPI_COMM_WORLD_LOCAL_RANK` | Open MPI worker count, global rank and local rank |
| `PMI_SIZE` `MV2_COMM_WORLD_SIZE` `PMIX_RANK` `SLURM_NTASKS` `SLURM_NPROCS` | Detect MPI jobs. Slurm triggers detection only for more than one task |
| `RAY_JOB_ID` `RAY_LOCAL_WORLD_SIZE` | Ray job ID and local worker count for distributed initialization |
| `MASTER_ADDR` `MASTER_PORT` | Rendezvous address and port |
| `JT_GLOO_ADDR` | Address used for Gloo communication |
| `JT_RENDEZVOUS_TIMEOUT_S` | Rendezvous timeout in seconds |
| `JT_MPI` `JT_HCCL` `JT_NCCL` | Communication backend selection flags |
| `JT_NCCL_NO_MPI` `JT_HCCL_NO_MPI` | Initialize accelerator communication without MPI |
| `JT_NCCL_RANK` `JT_HCCL_RANK` `JT_NCCL_LOCAL_RANK` `JT_HCCL_LOCAL_RANK` | Backend global and local worker indices |
| `JT_NCCL_WORLD_SIZE` `JT_HCCL_WORLD_SIZE` `JT_NCCL_LOCAL_WORLD_SIZE` `JT_HCCL_LOCAL_WORLD_SIZE` `JT_NCCL_LOCAL_WORLD_RANKS` | Backend world size, local size and local membership |
| `JT_NCCL_ROOTINFO_FILE` `JT_HCCL_ROOTINFO_FILE` | Files for exchanging initialization data |
| `NCCL_P2P_DISABLE` `NCCL_SHM_USE_CUDA_MEMCPY` | Set the first to 1 to disable direct GPU transfers. The second controls CUDA copies for NCCL shared-memory transport |
| `JT_NCCL_WATCHDOG_GRACE_S` `JT_NCCL_WATCHDOG_INTERVAL_S` `JT_NCCL_WATCHDOG_STALE_S` | NCCL watchdog grace, polling interval and stale threshold in seconds |
| `JITTOR_DIST_RENDEZVOUS_DIR` `JITTOR_LAUNCHER_RUN_ID` `JITTOR_LAUNCHER_EXTERNAL_STORE` | Rendezvous directory, job ID and external store selection |
| `JITTOR_FSDP2_FLAT` `JITTOR_FSDP2_FLAT_MAX_NUMEL` `JITTOR_FSDP2_FLAT_MAX_WORLD_SIZE` | FSDP2 flattening policy and limits on elements and world size |
| `JT_HCCL_COLLECTIVE_SYNC` | The default stream-order relies on device stream ordering. Use full for synchronous host waits when debugging |

## Torch compatibility and extension builds

| Variable | Effect |
| --- | --- |
| `JITTOR_TORCH_SHIM` | Activate the Torch compatibility frontend, normally via the launcher |
| `FIX_TORCH_ERROR` | 1 opts into the legacy PyTorch library loader workaround at import. Disabled by default |
| `TORCH_HOME` `TORCH_CUDA_ARCH_LIST` | Torch Hub cache root and target architectures for compiling CUDA extensions |
| `OMP_NUM_THREADS` | Positive integer used by the Torch compatibility layer when querying thread count without an explicit setting |
| `JITTOR_COMPAT_DEBUG` `JITTOR_TORCH_PERMISSIVE_AUDIT` | Compatibility debug output and auditing of permissive behavior |
| `JITTOR_ALLOW_UNSUPPORTED_ARGS` `JITTOR_TORCH_ALLOW_STUB` | Relax checks for unsupported arguments or stubs. This does not implement missing behavior |
| `JITTOR_TORCH_INFERENCE` | Compatibility inference settings |
| `JITTOR_TORCH_INDEPENDENT` | Legacy frontend selection was removed. Unset this variable on upgrade |
| `JITTOR_TORCH_QUIET` `JITTOR_TORCH_STRICT_BOOTSTRAP` | Control startup messages and bootstrap error handling |
| `JITTOR_TORCH_PROJECT_ROOT` `JITTOR_TORCH_RUNTIME_ROOT` `JITTOR_TORCH_CACHE_ROOT` `JITTOR_TORCH_HOME` | Project, runtime, cache and user data roots |
| `JITTOR_TORCH_ISOLATE_HOME` `JITTOR_TORCH_KEEP_HOME` `JITTOR_TORCH_KEEP_TMPDIR` | Isolate the user directory or keep existing home and temporary paths |
| `JITTOR_TORCH_KEEP_CUDA` `JITTOR_TORCH_KEEP_FAST_MATH` | Preserve existing CUDA or fast math settings |
| `JITTOR_TORCH_CUDA_EMPTY_CACHE` | Control CUDA cache release in compatibility mode |
| `JITTOR_TORCH_DISTRIBUTED_AUTO_INIT` `JITTOR_TORCH_SHIM_CHOSE_MPI` `JITTOR_TORCH_SHIM_CHOSE_NCCL` | Automatic communication initialization and backend selection markers |
| `JITTOR_CPP_EXTENSION_JOBS` `JITTOR_TORCH_EXTENSIONS_DIR` `JITTOR_TORCH_EXT_BUILD_TIMEOUT` | Extension build concurrency, output directory and timeout |
| `JITTOR_TORCH_AUTO_BUILD_EXT` `JITTOR_TORCH_FORCE_EXT_BUILD` `JITTOR_TORCH_SKIP_EXT_BUILD` | Policies for automatic, forced or skipped extension builds |
| `JITTOR_TORCH_EXT_COPY_INPUTS` `JITTOR_TORCH_EXT_COPY_SCOPE` `JITTOR_TORCH_EXT_BORROW_INPUTS` | Control copying or borrowing inputs at extension boundaries |
| `JITTOR_TORCH_EXT_READONLY_ARG_BORROW` `JITTOR_TORCH_EXT_READONLY_BORROW` `JITTOR_TORCH_EXT_READONLY_BORROW_MODE` `JITTOR_TORCH_EXT_SCRATCH_BORROW` | Read-only input and scratch buffer borrowing policies. Keep defaults |
| `JITTOR_TORCH_EXT_SYNC_BOUNDARY` `JITTOR_SHIM_LEGACY_STREAM` | Extension synchronization boundaries and legacy stream handling |
| `JITTOR_TORCH_EXT_SYNC_DATA_PTR` `JITTOR_TORCH_EXT_ASYNC_DATA_PTR` | Set the first to 1 or the second to 0 to synchronize when accessing extension tensor pointers |
| `JITTOR_TORCH_EXT_SYNC_RETURN` `JITTOR_TORCH_EXT_ASYNC_RETURN` | Set the first to 1 or the second to 0 to synchronize on return from an extension |
| `JITTOR_TORCH_EXT_SYNC_METADATA` | 1 disables the fast path for asynchronous metadata access |
| `JITTOR_TORCH_EXT_NATIVE_ATEN` `JITTOR_TORCH_EXT_HOST_ATEN` | Choose native or host ATen implementations in compatible extensions. The host option takes priority |
| `JITTOR_TORCH_EXT_NATIVE_INDEX` `JITTOR_TORCH_EXT_HOST_INDEX` `JITTOR_TORCH_EXT_DTYPE_VIEW_NATIVE` | Select native or host scalar indexing with the first two options and native dtype views with the third |
| `JITTOR_TORCH_EXT_STATS` `JITTOR_TORCH_EXT_PROFILE` `JITTOR_TORCH_EXT_STATS_FILE` | Either of the first two enables extension counters. The third appends them to a file instead of standard error |
| `JITTOR_TORCH_EXT_FAST_METADATA` `JITTOR_TORCH_EXT_UNSAFE_BORROW_INPUTS` `JITTOR_TORCH_EXT_UNSAFE_FAST_METADATA` | Internal metadata and storage experiments that can violate aliasing or lifetime assumptions |

## Attention and external kernels

| Variable | Effect |
| --- | --- |
| `JITTOR_EFFICIENT_ATTN_SRC` | Upstream CUDA header tree for memory-efficient attention |
| `JITTOR_CUTLASS_PATH` | Root or include directory of CUTLASS |
| `JITTOR_LAYERNORM_SCALAR_FAST` | Select the scalar fast path for layer normalization |
| `JITTOR_FLASH_ATTN_JITTOR_SRC` `JITTOR_FLASH_ATTN_SRC` | Source location for FlashAttention |
| `JITTOR_FLASH_ATTN_JITTOR_PROJECT_ROOT` `JITTOR_FLASH_ATTN_JITTOR_MODULE` | Project path and module name for external attention implementations |
| `JITTOR_FLASH_ATTN_JITTOR` `JITTOR_FLASHATTN_JITTOR` | Select the Jittor FlashAttention integration |
| `JITTOR_FLASH_ATTN_REQUIRED` `JITTOR_FLASH_ATTN_JITTOR_REQUIRED` `JITTOR_FLASHATTN_JITTOR_REQUIRED` | Require the selected implementation and report missing prerequisites |
| `JITTOR_FLASH_ATTN_FORCE_BUILD` `JITTOR_FLASH_ATTN_JITTOR_FORCE_BUILD` `JITTOR_FLASH_ATTN_JITTOR_VERBOSE` | Force a rebuild or print build details |
| `JITTOR_FLASH_ATTN_DTYPES` `JITTOR_FLASH_ATTN_HEAD_DIMS` | Select compiled dtypes and head dimensions |
| `FLASH_ATTN_DTYPES` `FLASH_ATTN_HEAD_DIMS` | Fallback names for the preceding dtype and head dimension settings |
| `JITTOR_FLASH_ATTN_CAST_FLOAT32` | Allow lower precision for FP32 inputs, potentially changing accuracy |
| `JITTOR_FLASH_ATTN_FA3` `JITTOR_FLASH_ATTN_DIRECT_ADAPTER` `JITTOR_FLASH_ATTN_DIRECT_PACKED` `JITTOR_FLASH_ATTN_FUSED_PACKED_SPLIT` | Internal implementation selection including packing and splitting policies |
| `JITTOR_FLASH_ATTN_TRAINING_MIN_SCORES` | Attention score count threshold for fused training execution |
| `JT_TRITON_DEBUG` `JT_TRITON_PTRTRACE` `JITTOR_TRITON_STATS` | Triton debugging, pointer tracing and statistics |
| `CC` | C compiler for the Triton fast launch extension |
| `JITTOR_TRITON_AUTOTUNE_CACHE` | Reuse Triton tuning results |
| `JITTOR_TRITON_FASTLAUNCH` `JITTOR_TRITON_GRAPH_NODE` `JITTOR_TRITON_LEGACY_STREAM` | Kernel launch, graph node and legacy stream policies |
| `JITTOR_TRITON_FAST_SYNC` `JITTOR_TRITON_SYNC_BEFORE_LAUNCH` `JITTOR_TRITON_SYNC_AFTER_LAUNCH` | Control synchronization for isolating errors before or after launch |
| `JITTOR_TRITON_GUARD_BYTES` `JITTOR_TRITON_GUARD_ENABLE` `JITTOR_TRITON_GUARD_MAX_PAYLOAD` | Guard region size, enablement and maximum payload for bounds diagnostics |
| `JITTOR_TRITON_COPY_BOUNCED_INPUTS_BACK` | Control whether temporary input buffers are copied back |
