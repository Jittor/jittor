"""Publish the stable CUDA API objects on an explicit installation target."""

from contextlib import AbstractContextManager
from contextvars import ContextVar

from .api import (
    CUDAGraph,
    _CUDAGraphContext,
    CUDAPluggableAllocator,
    CudaRuntimeState,
    DisableTorchFunctionSubclass,
    _EnableTorchFunction,
    _DisableAutocast,
    _DisableTorchDispatch,
    EXPECTED,
    OutOfMemoryError,
    TensorType,
    TorchFunctionMode,
    _CUDA_TENSOR_TYPES,
    _CudaDeviceContext,
    _CudaDeviceOf,
    _CudnnBackendModule,
    _QuantizedBackendModule,
    _Event,
    _MatmulBackend,
    _PrecisionBackend,
    _ExternalStream,
    _Stream,
    _StreamContext,
    _api_accelerator_current_accelerator,
    _api_accelerator_current_device_index,
    _api_accelerator_is_available,
    _api_accelerator_set_device_index,
    _api_accelerator_set_stream,
    _api_c_mod__accelerator_setAllocatorSettings,
    _api_c_mod__cuda_clearCublasWorkspaces,
    _api_c_mod__cuda_getCurrentRawStream,
    _api_c_mod__cuda_setAllocatorSettings,
    _api_c_mod__disabled_torch_function_impl,
    _api_c_mod__get_tracing_state,
    _api_c_mod__is_tracing,
    _api_c_mod__cpu_is_amx_tile_supported,
    _api_c_mod__cpu_is_vnni_supported,
    _api_c_mod__log_api_usage_once,
    _api_c_nn_linear,
    _api_c_nn_avg_pool2d,
    _api_c_nn_avg_pool3d,
    _api_cpu_get_cpu_capability,
    _api_cuda__is_in_bad_fork,
    SDPAParams,
    SDPBackend as _SDPBackend,
    _api_c_get_sdp_priority_order,
    _api_c_set_sdp_priority_order,
    _api_cuda_backend_enable_cudnn_sdp,
    _api_cuda_backend_enable_overrideable_sdp,
    _api_cuda_backend_flash_sdp_enabled,
    _api_cuda_backend_mem_efficient_sdp_enabled,
    _api_cuda_backend_math_sdp_enabled,
    _api_cuda_backend_cudnn_sdp_enabled,
    _api_cuda_backend_overrideable_sdp_enabled,
    _api_cuda_backend_enable_flash_sdp,
    _api_cuda_backend_enable_math_sdp,
    _api_cuda_backend_enable_mem_efficient_sdp,
    _api_cuda_backend_sdp_kernel,
    allow_fp16_bf16_reduction_math_sdp,
    fp16_bf16_reduction_math_sdp_allowed,
    can_use_cudnn_attention,
    can_use_efficient_attention,
    can_use_flash_attention,
    is_flash_attention_available,
    _api_cuda_can_device_access_peer,
    _api_cuda_default_stream,
    _api_cuda_get_device_capability,
    _api_cuda_get_device_properties,
    _api_cuda_get_rng_state,
    _api_cuda_get_rng_state_all,
    _api_cuda_initial_seed,
    _api_cuda_ipc_collect,
    _api_cuda_is_bf16_supported,
    _api_cuda_is_initialized,
    _api_cuda_manual_seed,
    _api_cuda_manual_seed_all,
    _api_cuda_memory__dump_snapshot,
    _api_cuda_memory__record_memory_history,
    _api_cuda_memory__set_allocator_settings,
    _api_cuda_memory__snapshot,
    _api_cuda_memory_snapshot,
    _api_cuda_memory_stats,
    _api_cuda_reset_accumulated_memory_stats,
    _api_cuda_seed,
    _api_cuda_seed_all,
    _api_cuda_set_rng_state,
    _api_cuda_set_rng_state_all,
    _api_cuda_synchronize,
    _api_cudnn_flags,
    _api_cudnn_is_available,
    _api_cudnn_version,
    _api_functorch_c__add_batch_dim,
    _api_functorch_c__remove_batch_dim,
    _api_functorch_c_get_unwrapped,
    _api_functorch_c_is_batchedtensor,
    _api_functorch_c_is_functionaltensor,
    _api_g__C__autograd__pop_saved_tensors_default_hooks,
    _api_g__C__autograd__push_saved_tensors_default_hooks,
    _api_mkldnn_is_available,
    _api_mod_current_device,
    _api_mod_device_count,
    _api_mod_empty_cache,
    _api_mod_ipc_collect,
    _api_mod_is_available,
    _api_mod_is_initialized,
    _api_mod_manual_seed,
    _api_mod_manual_seed_all,
    _api_mod_max_memory_allocated,
    _api_mod_memory_allocated,
    _api_mod_reset_max_memory_allocated,
    _api_mod_reset_peak_memory_stats,
    _api_mod_seed,
    _api_mod_set_device,
    _api_mod_synchronize,
    _api_mps_current_allocated_memory,
    _api_mps_driver_allocated_memory,
    _api_mps_is_available,
    _api_mps_is_built,
    _api_overrides_get_default_nowrap_functions,
    _current_stream,
    _device_name,
    _empty_cache,
    _get_float32_matmul_precision,
    _handle_torch_function,
    _has_torch_function,
    _has_torch_function_unary,
    _has_torch_function_variadic,
    _mem_get_info,
    _mem_max,
    _mem_max_reserved,
    _mem_reserved,
    _mem_summary,
    _mem_used,
    _nvtx_mark,
    _nvtx_range,
    _nvtx_range_end,
    _nvtx_range_pop,
    _nvtx_range_push,
    _nvtx_range_start,
    _parse_to,
    _preferred_blas_library,
    _register_cuda_fidelity,
    _reset_peak,
    _set_float32_matmul_precision,
    _set_stream,
    _types,
    current_device,
    device_count,
    get_install_context,
    is_available,
    jt,
    set_device,
    swallowed,
)
from ...context import InstallContext, registry_for
from ...fidelity import Fidelity, register_fidelity


class _LinAlgError(RuntimeError):
    """Shim-side counterpart of torch._C._LinAlgError."""

    __module__ = "torch._C"


def _install_cuda(g, registry=None):
    context = get_install_context(g, required=False)
    if context is None:
        context = InstallContext.for_module(g)
    if "cuda_runtime" not in context.state:
        context.state["cuda_runtime"] = CudaRuntimeState()
    _modules = registry_for(g, registry).module_map
    cuda = _types.ModuleType("torch.cuda")

    cuda.is_available = is_available
    cuda.device_count = device_count
    # Whether torch itself was built with CUDA, as distinct from whether a
    # device is present. Here the two are the same question.
    cuda._is_compiled = is_available
    # torch counts devices twice: once through the driver and once through
    # NVML, so that it can answer before CUDA is initialised. Here both
    # questions go to the same place.
    cuda._device_count_nvml = device_count
    # Devices are real: every Var carries the CUDA device it lives on and
    # jittor keeps a current device that new tensors are placed on -- torch's
    # model exactly. This used to be `lambda: 0` next to a set_device that
    # refused anything but 0.


    cuda.current_device = current_device
    cuda.set_device = set_device

    cuda.device = _CudaDeviceContext

    cuda.device_of = _CudaDeviceOf
    cuda.is_initialized = _api_cuda_is_initialized
    cuda._is_in_bad_fork = _api_cuda__is_in_bad_fork
    cuda.empty_cache = _empty_cache
    cuda.synchronize = _api_cuda_synchronize
    cuda.manual_seed = _api_cuda_manual_seed
    cuda.manual_seed_all = _api_cuda_manual_seed_all
    cuda.is_bf16_supported = _api_cuda_is_bf16_supported
    cuda.get_device_capability = _api_cuda_get_device_capability
    cuda.can_device_access_peer = _api_cuda_can_device_access_peer
    cuda.get_device_name = _device_name
    cuda.get_device_properties = _api_cuda_get_device_properties
    # torch.cuda.amp is built as a real module (with autocast_mode/grad_scaler/
    # common submodules) by the utilities installer, which runs after this one.
    # OpenMMLab imports these legacy CUDA tensor classes in type annotations.
    # Keep them distinct from the top-level CPU classes: a direct alias would
    # make a host tensor pass ``isinstance(x, torch.cuda.LongTensor)``.

    for _tensor_name, _cuda_tensor_type in _CUDA_TENSOR_TYPES.items():
        if getattr(g, _tensor_name, None) is not None:
            setattr(cuda, _tensor_name, _cuda_tensor_type)
    # stub classes referenced in annotations / guarded paths
    cuda.CUDAGraph = CUDAGraph
    cuda.graph = _CUDAGraphContext
    cuda.Stream = _Stream
    cuda.ExternalStream = _ExternalStream
    cuda.Event = _Event
    streams = _types.ModuleType("torch.cuda.streams")
    streams.Stream = cuda.Stream
    streams.ExternalStream = cuda.ExternalStream
    streams.Event = cuda.Event
    cuda.streams = streams
    _modules["torch.cuda.streams"] = streams
    g.Stream = cuda.Stream
    g.Event = cuda.Event
    g.CUDAGraph = cuda.CUDAGraph
    # Jittor currently launches CUDA/ACL work on one physical backend stream.
    # Keep the Python-visible current-stream identity coherent while all logical
    # streams remain serialized on that physical stream.
    cuda.StreamContext = _StreamContext
    cuda.stream = cuda.StreamContext
    cuda.set_stream = _set_stream
    cuda.current_stream = _current_stream
    cuda.default_stream = _api_cuda_default_stream
    nvtx = _types.ModuleType("torch.cuda.nvtx")


    nvtx.range_push = _nvtx_range_push
    nvtx.range_pop = _nvtx_range_pop
    nvtx.range_start = _nvtx_range_start
    nvtx.range_end = _nvtx_range_end
    nvtx.mark = _nvtx_mark
    nvtx.range = _nvtx_range
    nvtx.__all__ = [
        "range_push", "range_pop", "range_start", "range_end", "mark", "range"
    ]
    cuda.nvtx = nvtx
    _modules["torch.cuda.nvtx"] = nvtx
    # report REAL device memory from jittor's MemInfo (was a 0-stub, so training-code
    # memory logging printed 0). total_cuda_used on an accelerator, else total_cpu_used.
    # jittor doesn't expose a per-reset peak, so max_* track a process-lifetime high-water
    # mark we maintain here (still real, monotone -- better than a flat 0).
    # Per device, not process-wide: MemInfo.total_cuda_used sums every card's
    # pool, so this family used to give the same number for every ordinal.
    # `allocated` is live bytes and `reserved`/`cached` is what the pools hold,
    # which is the distinction torch draws and which these aliases used to
    # flatten onto one reading.
    cuda.memory_allocated = _mem_used
    cuda.max_memory_allocated = _mem_max
    cuda.memory_reserved = _mem_reserved
    cuda.max_memory_reserved = _mem_max_reserved
    cuda.memory_cached = _mem_reserved
    cuda.max_memory_cached = _mem_max_reserved
    cuda.memory_summary = _mem_summary
    cuda.reset_peak_memory_stats = _reset_peak
    cuda.reset_max_memory_allocated = _reset_peak
    cuda.memory_stats = _api_cuda_memory_stats
    cuda.reset_accumulated_memory_stats = _api_cuda_reset_accumulated_memory_stats
    # torch's mem_get_info is cudaMemGetInfo: the DRIVER's free/total for the whole
    # device, counting other processes, the CUDA context and every byte jittor's
    # pool holds -- not just the bytes currently live in Vars. Serving stacks size
    # their weight/activation/KV budget from it (vLLM plans the KV cache as
    # `total*util - (total-free) - peak_activation`), so the flat 64GiB stub that
    # used to stand here made them plan against a device that does not exist.

    cuda.mem_get_info = _mem_get_info
    cuda.ipc_collect = _api_cuda_ipc_collect
    cuda.memory = _types.ModuleType("torch.cuda.memory")
    cuda.memory._set_allocator_settings = _api_cuda_memory__set_allocator_settings
    cuda.memory.empty_cache = cuda.empty_cache
    cuda.memory.memory_allocated = cuda.memory_allocated
    cuda.memory.max_memory_allocated = cuda.max_memory_allocated
    cuda.memory.memory_reserved = cuda.memory_reserved
    cuda.memory.max_memory_reserved = cuda.max_memory_reserved
    cuda.memory.memory_stats = cuda.memory_stats
    cuda.memory.memory_summary = cuda.memory_summary
    cuda.memory.reset_accumulated_memory_stats = cuda.reset_accumulated_memory_stats
    cuda.memory.reset_peak_memory_stats = cuda.reset_peak_memory_stats
    cuda.memory.CUDAPluggableAllocator = CUDAPluggableAllocator
    cuda.memory._record_memory_history = _api_cuda_memory__record_memory_history
    cuda.memory._snapshot = _api_cuda_memory__snapshot
    cuda.memory._dump_snapshot = _api_cuda_memory__dump_snapshot
    cuda.memory.memory_snapshot = cuda.memory_snapshot = _api_cuda_memory_snapshot
    cuda.CUDAPluggableAllocator = CUDAPluggableAllocator
    # rng state (trainer checkpoints save/restore it). jittor has no portable
    # CUDA rng-state handle, so use a small placeholder Var round-trip.
    cuda.get_rng_state = _api_cuda_get_rng_state
    cuda.get_rng_state_all = _api_cuda_get_rng_state_all
    cuda.set_rng_state = _api_cuda_set_rng_state
    cuda.set_rng_state_all = _api_cuda_set_rng_state_all
    cuda.initial_seed = _api_cuda_initial_seed
    cuda.seed = _api_cuda_seed
    cuda.seed_all = _api_cuda_seed_all
    import types as _types_cuda
    _curandom = _types_cuda.ModuleType("torch.cuda.random")
    _curandom.get_rng_state = cuda.get_rng_state
    _curandom.get_rng_state_all = cuda.get_rng_state_all
    _curandom.set_rng_state = cuda.set_rng_state
    _curandom.set_rng_state_all = cuda.set_rng_state_all
    _curandom.manual_seed = cuda.manual_seed
    _curandom.manual_seed_all = cuda.manual_seed_all
    _curandom.initial_seed = cuda.initial_seed
    cuda.random = _curandom
    _modules["torch.cuda.random"] = _curandom
    g.cuda = cuda
    _modules["torch.cuda"] = cuda
    _modules["torch.cuda.memory"] = cuda.memory
    # Create our CPU namespace before adding generic device helpers. Never
    # attach compatibility methods to an ambient torch.cpu module.
    cpu = _types.ModuleType("torch.cpu")
    cpu.__path__ = []
    _modules["torch.cpu"] = cpu
    for _dev_ns in ("mps", "cpu", "npu", "xpu", "mtia"):
        _mod = _modules.get("torch." + _dev_ns)
        if _mod is None:
            _mod = _types.ModuleType("torch." + _dev_ns)
            _modules["torch." + _dev_ns] = _mod
        if _dev_ns == "mps":
            _mod.current_allocated_memory = getattr(
                _mod, "current_allocated_memory", _api_mps_current_allocated_memory)
        _mod.is_available = getattr(_mod, "is_available", _api_mod_is_available)
        _mod.is_initialized = getattr(_mod, "is_initialized", _api_mod_is_initialized)
        _mod.device_count = getattr(_mod, "device_count", _api_mod_device_count)
        _mod.current_device = getattr(_mod, "current_device", _api_mod_current_device)
        _mod.set_device = getattr(_mod, "set_device", _api_mod_set_device)
        _mod.empty_cache = getattr(_mod, "empty_cache", _api_mod_empty_cache)
        _mod.synchronize = getattr(_mod, "synchronize", _api_mod_synchronize)
        _mod.ipc_collect = getattr(_mod, "ipc_collect", _api_mod_ipc_collect)
        _mod.manual_seed = getattr(_mod, "manual_seed", _api_mod_manual_seed)
        _mod.manual_seed_all = getattr(_mod, "manual_seed_all", _api_mod_manual_seed_all)
        _mod.seed = getattr(_mod, "seed", _api_mod_seed)
        _mod.reset_peak_memory_stats = getattr(_mod, "reset_peak_memory_stats", _api_mod_reset_peak_memory_stats)
        _mod.reset_max_memory_allocated = getattr(_mod, "reset_max_memory_allocated", _api_mod_reset_max_memory_allocated)
        _mod.memory_allocated = getattr(_mod, "memory_allocated", _api_mod_memory_allocated)
        _mod.max_memory_allocated = getattr(_mod, "max_memory_allocated", _api_mod_max_memory_allocated)
        if _dev_ns == "mps":
            _mod.current_allocated_memory = getattr(
                _mod, "current_allocated_memory", _api_mps_current_allocated_memory)
            _mod.driver_allocated_memory = getattr(
                _mod, "driver_allocated_memory", _api_mps_driver_allocated_memory)
        setattr(g, _dev_ns, _mod)

    if "torch.overrides" not in _modules:
        overrides = _types.ModuleType("torch.overrides")


        overrides.TorchFunctionMode = TorchFunctionMode
        overrides.BaseTorchFunctionMode = TorchFunctionMode
        overrides.get_default_nowrap_functions = _api_overrides_get_default_nowrap_functions
        overrides.has_torch_function = _has_torch_function
        overrides.has_torch_function_unary = _has_torch_function_unary
        overrides.has_torch_function_variadic = _has_torch_function_variadic
        overrides.handle_torch_function = _handle_torch_function
        _modules["torch.overrides"] = overrides
    g.overrides = _modules["torch.overrides"]

    if "torch._C" not in _modules:
        c_mod = _types.ModuleType("torch._C")
        c_mod._TensorMeta = type(getattr(g, "Tensor", jt.Var))
        c_mod._has_xpu = "xpu" in jt.core.registered_backends()
        # TorchScript/ONNX symbolic functions annotate their arguments and
        # return values with these C++ types. Several transformers models
        # define such annotations at class-creation time (for example
        # sew_d.modeling_sew_d.XDropout.symbolic), so the names must resolve
        # even though Jittor has no TorchScript or ONNX graph exporter.
        c_mod.Graph = type("Graph", (), {})
        c_mod.Value = type("Value", (), {})
        c_mod.TensorType = TensorType
        c_mod.ScriptFunction = _types.FunctionType
        if hasattr(g, "device"):
            c_mod.DeviceObjType = g.device
        c_mod._get_tracing_state = _api_c_mod__get_tracing_state
        c_mod._is_tracing = _api_c_mod__is_tracing
        c_mod._log_api_usage_once = _api_c_mod__log_api_usage_once
        c_mod._cuda_clearCublasWorkspaces = _api_c_mod__cuda_clearCublasWorkspaces
        c_mod._cuda_getCurrentRawStream = _api_c_mod__cuda_getCurrentRawStream
        c_mod.DisableTorchFunctionSubclass = DisableTorchFunctionSubclass
        c_mod._EnableTorchFunction = _EnableTorchFunction
        c_mod._DisableAutocast = _DisableAutocast
        c_mod._DisableTorchDispatch = _DisableTorchDispatch
        c_mod._disabled_torch_function_impl = _api_c_mod__disabled_torch_function_impl
        for _cls in (getattr(g, "Tensor", None), getattr(getattr(g, "nn", None), "Parameter", None)):
            if _cls is not None and not hasattr(_cls, "__torch_function__"):
                try:
                    _cls.__torch_function__ = staticmethod(_api_c_mod__disabled_torch_function_impl)
                except TypeError as exc:
                    swallowed("torch/installers/cuda/bindings.py _install_cuda: _cls.__torch_function__", exc)
        if hasattr(g, "Size"):
            c_mod.Size = g.Size
        functorch_c = _types.ModuleType("torch._C._functorch")
        functorch_c.get_unwrapped = _api_functorch_c_get_unwrapped
        functorch_c.is_batchedtensor = _api_functorch_c_is_batchedtensor
        functorch_c.is_functionaltensor = _api_functorch_c_is_functionaltensor
        functorch_c._add_batch_dim = _api_functorch_c__add_batch_dim
        functorch_c._remove_batch_dim = _api_functorch_c__remove_batch_dim
        c_mod._distributed_c10d = _types.SimpleNamespace(Reducer=type("Reducer", (), {}))
        nn_c = _types.ModuleType("torch._C._nn")
        nn_c._parse_to = _parse_to
        nn_c.linear = _api_c_nn_linear
        nn_c.avg_pool2d = _api_c_nn_avg_pool2d
        nn_c.avg_pool3d = _api_c_nn_avg_pool3d
        c_mod._nn = nn_c
        cpu_c = _types.ModuleType("torch._C._cpu")
        cpu_c._is_amx_tile_supported = _api_c_mod__cpu_is_amx_tile_supported
        cpu_c._is_vnni_supported = _api_c_mod__cpu_is_vnni_supported
        c_mod._cpu = cpu_c
        c_mod._functorch = functorch_c
        # Allocator tuning arrives as a settings string that the caching
        # allocator parses. Jittor manages its own pool, so there is nothing to
        # tune -- but the call has to exist, because the caller makes it before
        # asking whether it could have had any effect.
        c_mod._accelerator_setAllocatorSettings = _api_c_mod__accelerator_setAllocatorSettings
        c_mod._cuda_setAllocatorSettings = getattr(
            c_mod, "_cuda_setAllocatorSettings", _api_c_mod__cuda_setAllocatorSettings)
        _modules["torch._C"] = c_mod
        _modules["torch._C._nn"] = nn_c
        _modules["torch._C._cpu"] = cpu_c
        _modules["torch._C._functorch"] = functorch_c
    g._C = _modules["torch._C"]
    if not hasattr(g._C, "_LinAlgError"):
        g._C._LinAlgError = _LinAlgError
    if not hasattr(g, "TensorType"):
        g.TensorType = TensorType
    if not hasattr(g, "DeviceObjType") and hasattr(g, "device"):
        g.DeviceObjType = g.device
    if not hasattr(g._C, "ScriptFunction"):
        g._C.ScriptFunction = _types.FunctionType
    if not hasattr(g._C, "DeviceObjType") and hasattr(g, "device"):
        g._C.DeviceObjType = g.device
    if not hasattr(g._C, "_DisableAutocast"):
        g._C._DisableAutocast = _DisableAutocast
    if not hasattr(g._C, "_DisableTorchDispatch"):
        g._C._DisableTorchDispatch = _DisableTorchDispatch
    if not hasattr(g._C, "_EnableTorchFunction"):
        g._C._EnableTorchFunction = _EnableTorchFunction
    if not hasattr(g._C, "Size") and hasattr(g, "Size"):
        g._C.Size = g.Size
    if not hasattr(g._C, "_autograd"):
        g._C._autograd = _types.SimpleNamespace()
    g._C._autograd._push_saved_tensors_default_hooks = _api_g__C__autograd__push_saved_tensors_default_hooks
    g._C._autograd._pop_saved_tensors_default_hooks = _api_g__C__autograd__pop_saved_tensors_default_hooks
    _modules["torch._C._autograd"] = g._C._autograd
    g._C._get_sdp_priority_order = _api_c_get_sdp_priority_order
    g._C._set_sdp_priority_order = _api_c_set_sdp_priority_order
    g._C._get_flash_sdp_enabled = _api_cuda_backend_flash_sdp_enabled
    g._C._set_sdp_use_flash = _api_cuda_backend_enable_flash_sdp
    g._C._get_mem_efficient_sdp_enabled = _api_cuda_backend_mem_efficient_sdp_enabled
    g._C._set_sdp_use_mem_efficient = _api_cuda_backend_enable_mem_efficient_sdp
    g._C._get_math_sdp_enabled = _api_cuda_backend_math_sdp_enabled
    g._C._set_sdp_use_math = _api_cuda_backend_enable_math_sdp
    g._C._get_cudnn_sdp_enabled = _api_cuda_backend_cudnn_sdp_enabled
    g._C._set_sdp_use_cudnn = _api_cuda_backend_enable_cudnn_sdp
    g._C._get_overrideable_sdp_enabled = _api_cuda_backend_overrideable_sdp_enabled
    g._C._set_sdp_use_overrideable = _api_cuda_backend_enable_overrideable_sdp
    g._C._SDPBackend = _SDPBackend
    g._C._SDPAParams = SDPAParams
    g._C._can_use_cudnn_attention = can_use_cudnn_attention
    g._C._set_math_sdp_allow_fp16_bf16_reduction = allow_fp16_bf16_reduction_math_sdp
    g._C._get_math_sdp_allow_fp16_bf16_reduction = fp16_bf16_reduction_math_sdp_allowed

    backends = _modules.get("torch.backends")
    if backends is None:
        backends = _types.ModuleType("torch.backends")
        _modules["torch.backends"] = backends
    cudnn = _modules.get("torch.backends.cudnn")
    if cudnn is None:
        cudnn = _types.ModuleType("torch.backends.cudnn")
        _modules["torch.backends.cudnn"] = cudnn
    if type(cudnn).__name__ != "_CudnnBackendModule":
        cudnn.__class__ = _CudnnBackendModule
    cudnn._jittor_cudnn_init = True
    cudnn.enabled = getattr(cudnn, "enabled", True)
    cudnn._jittor_benchmark = bool(
        cudnn.__dict__.pop("benchmark", getattr(cudnn, "_jittor_benchmark", False))
    )
    cudnn.deterministic = getattr(cudnn, "deterministic", False)
    cudnn.benchmark_limit = getattr(cudnn, "benchmark_limit", 10)
    cudnn.fp32_precision = getattr(cudnn, "fp32_precision", "none")
    cudnn.is_available = _api_cudnn_is_available
    cudnn.version = getattr(cudnn, "version", _api_cudnn_version)
    if not hasattr(cudnn, "flags"):
        # Bound to this module, so the implementation never has to look
        # itself up in the interpreter's module registry.
        from functools import partial as _partial
        cudnn.flags = _partial(_api_cudnn_flags, cudnn)
    if not isinstance(getattr(cudnn, "conv", None), _PrecisionBackend):
        cudnn.conv = _PrecisionBackend("cudnn", "torch.backends.cudnn.conv")
    if not isinstance(getattr(cudnn, "rnn", None), _PrecisionBackend):
        cudnn.rnn = _PrecisionBackend("cudnn", "torch.backends.cudnn.rnn")
    cudnn._jittor_cudnn_init = False
    cuda_backend = _modules.get("torch.backends.cuda")
    if cuda_backend is None:
        cuda_backend = _types.ModuleType("torch.backends.cuda")
        _modules["torch.backends.cuda"] = cuda_backend
    cuda_backend.sdp_kernel = getattr(cuda_backend, "sdp_kernel", _api_cuda_backend_sdp_kernel)
    cuda_backend.enable_flash_sdp = getattr(cuda_backend, "enable_flash_sdp", _api_cuda_backend_enable_flash_sdp)
    cuda_backend.enable_mem_efficient_sdp = getattr(cuda_backend, "enable_mem_efficient_sdp", _api_cuda_backend_enable_mem_efficient_sdp)
    cuda_backend.enable_math_sdp = getattr(cuda_backend, "enable_math_sdp", _api_cuda_backend_enable_math_sdp)
    cuda_backend.enable_cudnn_sdp = getattr(cuda_backend, "enable_cudnn_sdp", _api_cuda_backend_enable_cudnn_sdp)
    cuda_backend.flash_sdp_enabled = getattr(cuda_backend, "flash_sdp_enabled", _api_cuda_backend_flash_sdp_enabled)
    cuda_backend.mem_efficient_sdp_enabled = getattr(cuda_backend, "mem_efficient_sdp_enabled", _api_cuda_backend_mem_efficient_sdp_enabled)
    cuda_backend.math_sdp_enabled = getattr(cuda_backend, "math_sdp_enabled", _api_cuda_backend_math_sdp_enabled)
    cuda_backend.cudnn_sdp_enabled = getattr(cuda_backend, "cudnn_sdp_enabled", _api_cuda_backend_cudnn_sdp_enabled)
    cuda_backend.allow_fp16_bf16_reduction_math_sdp = allow_fp16_bf16_reduction_math_sdp
    cuda_backend.fp16_bf16_reduction_math_sdp_allowed = fp16_bf16_reduction_math_sdp_allowed
    cuda_backend.can_use_cudnn_attention = can_use_cudnn_attention
    cuda_backend.SDPBackend = getattr(cuda_backend, "SDPBackend", _SDPBackend)
    cuda_backend.SDPAParams = getattr(cuda_backend, "SDPAParams", SDPAParams)
    cuda_backend.is_flash_attention_available = getattr(cuda_backend, "is_flash_attention_available", is_flash_attention_available)
    cuda_backend.can_use_flash_attention = getattr(cuda_backend, "can_use_flash_attention", can_use_flash_attention)
    cuda_backend.can_use_efficient_attention = getattr(cuda_backend, "can_use_efficient_attention", can_use_efficient_attention)
    if not hasattr(cuda_backend, "matmul") or not isinstance(cuda_backend.matmul, _MatmulBackend):
        cuda_backend.matmul = _MatmulBackend()
    from .api import _BlasBackend
    previous_blas = getattr(cuda_backend, "_preferred_blas_library", _BlasBackend.Cublas)
    if isinstance(previous_blas, str):
        previous_blas = {"cublas": _BlasBackend.Cublas,
                         "cublaslt": _BlasBackend.Cublaslt}.get(
                             previous_blas, _BlasBackend.Cublas)
    cuda_backend._preferred_blas_library = previous_blas
    cuda_backend.preferred_blas_library = _preferred_blas_library
    from .backend_exports import install_cuda_exports
    install_cuda_exports(cuda_backend)
    mps = _modules.get("torch.backends.mps")
    if mps is None:
        mps = _types.ModuleType("torch.backends.mps")
        _modules["torch.backends.mps"] = mps
    mps.is_available = getattr(mps, "is_available", _api_mps_is_available)
    mps.is_built = getattr(mps, "is_built", _api_mps_is_built)
    cpu = _modules.get("torch.backends.cpu")
    if cpu is None:
        cpu = _types.ModuleType("torch.backends.cpu")
        _modules["torch.backends.cpu"] = cpu
    cpu.get_cpu_capability = getattr(cpu, "get_cpu_capability", _api_cpu_get_cpu_capability)
    mkldnn = _modules.get("torch.backends.mkldnn")
    if mkldnn is None:
        mkldnn = _types.ModuleType("torch.backends.mkldnn")
        _modules["torch.backends.mkldnn"] = mkldnn
    mkldnn.is_available = getattr(mkldnn, "is_available", _api_mkldnn_is_available)
    mkldnn.enabled = getattr(mkldnn, "enabled", False)
    backends.cudnn = cudnn
    backends.cuda = cuda_backend
    backends.mps = mps
    backends.cpu = cpu
    quantized = _modules.get("torch.backends.quantized")
    if quantized is None:
        quantized = _QuantizedBackendModule("torch.backends.quantized")
        _modules["torch.backends.quantized"] = quantized
    backends.quantized = quantized
    backends.mkldnn = mkldnn
    g.backends = backends
    # The third spelling of the matmul switch. torch offers a three-step
    # ladder; jittor has one tf32 flag, so "high" and "medium" both mean it is
    # on. Only that refinement is remembered -- the on/off half is *derived*
    # from the flag, which is what keeps this from drifting away from
    # `torch.backends.cuda.matmul.allow_tf32`. It used to be an independent
    # string, so after `matmul.allow_tf32 = True` this still answered
    # "highest", and after `set_float32_matmul_precision("high")` a reader of
    # `cudnn.conv.fp32_precision` still saw "ieee".
    g.get_float32_matmul_precision = _get_float32_matmul_precision
    g.set_float32_matmul_precision = _set_float32_matmul_precision


def _install_version(g, registry=None):
    """Install torch.version for libraries that probe torch.cuda/hip versions."""
    from ...core_install_api import TorchVersion

    registry = registry_for(g, registry)
    torch_api_version = "2.11.0"
    jittor_version = getattr(g, "__jittor_version__", getattr(g, "__version__", getattr(jt, "__version__", None)))
    compiler = getattr(jt, "compiler", None)
    config = getattr(compiler, "build_config", None)
    cuda = hip = None
    if getattr(config, "has_rocm", False):
        hip = config.resources.get("hip_version")
        if not isinstance(hip, str) or not hip:
            raise RuntimeError("ROCm build metadata is missing the HIP SDK version")
    else:
        try:
            nv = getattr(compiler, "nvcc_version", None)
            cuda = ".".join(map(str, nv[:2])) if nv else None
        except EXPECTED as exc:
            swallowed("torch.version.cuda", exc)

    # Resolve build metadata and require positive registry ownership before
    # reusing any pre-existing module (rejecting foreign modules even when
    # bound on both the target attribute and the registry module map).
    for attr in ("version", "torch_version", "__config__"):
        fq = "torch." + attr
        current = registry.get(fq)
        target_val = vars(g).get(attr)
        if current is not None:
            if not registry.owns(fq, current) or (target_val is not None and target_val is not current):
                raise RuntimeError("torch.%s already belongs to a different target" % attr)
        elif target_val is not None and not registry.owns(fq, target_val):
            raise RuntimeError("torch.%s already belongs to a different target" % attr)

    from ....transaction import current_transaction, _MISSING

    tx = current_transaction()

    def _set_attr(obj, name, value):
        # Assign a single ledger owner per mutation: the outer installation
        # transaction snapshots and records root namespace (`g`) attributes via
        # `record_object_diffs(g, ...)`, while reused child modules record
        # directly on `vars(obj)` so rollback never double-undoes root attrs.
        if tx is not None and obj is not g:
            d = vars(obj)
            old = d.get(name, _MISSING)
            setattr(obj, name, value)
            tx.record(d, name, old, value)
        else:
            setattr(obj, name, value)

    _set_attr(g, "__jittor_version__", jittor_version)
    _set_attr(g, "__torch_version__", torch_api_version)
    version = registry.ensure("torch.version")
    _set_attr(version, "__version__", torch_api_version)
    _set_attr(version, "jittor", jittor_version)
    _set_attr(version, "cuda", cuda)
    _set_attr(version, "hip", hip)
    _set_attr(version, "xpu", None)
    _set_attr(version, "git_version", "jittor")
    _set_attr(g, "version", version)
    torch_version_mod = registry.ensure("torch.torch_version")
    _set_attr(torch_version_mod, "TorchVersion", TorchVersion)
    _set_attr(torch_version_mod, "internal_version", torch_api_version)
    _set_attr(torch_version_mod, "__version__", TorchVersion(torch_api_version))
    _set_attr(torch_version_mod, "__all__", ("TorchVersion",))
    _set_attr(g, "torch_version", torch_version_mod)
    register_fidelity("torch.torch_version.TorchVersion", TorchVersion, Fidelity.APPROXIMATE,
                      "PEP 440 comparisons with string fallback and unchanged version text.")
    # Configuration queries describe the actual Jittor build behind the
    # Torch namespace. Do not advertise PyTorch's MKL sparse implementation
    # based on Jittor's optional oneDNN/BLAS libraries.
    build_info = vars(g).get("__config__")
    if build_info is None:
        build_info = _types.ModuleType("torch.__config__")
    if not hasattr(build_info, "show"):
        def _show_config():
            toolkit = (f"HIP Runtime {version.hip}" if version.hip else
                       f"CUDA {version.cuda}" if version.cuda else "CPU")
            return (f"Jittor {jittor_version} (Torch API {torch_api_version})\n"
                    f"  - {toolkit}\n"
                    "  - Torch native backend: USE_MKL=OFF")
        _set_attr(build_info, "show", _show_config)
    if not hasattr(build_info, "parallel_info"):
        _set_attr(build_info, "parallel_info", lambda: (
            f"Jittor parallel backend (HIP {version.hip})" if version.hip
            else f"Jittor parallel backend (CUDA {version.cuda})" if version.cuda
            else "Jittor parallel backend (CPU)"
        ))
    if not hasattr(build_info, "_cxx_flags"):
        _set_attr(build_info, "_cxx_flags", lambda: "")
    published_cfg = registry.publish("torch.__config__", build_info)
    _set_attr(g, "__config__", published_cfg)


def _install_accelerator(g, registry=None):
    """torch.accelerator: the device-agnostic surface newer torch code uses.

    A serving stack that has moved off the torch.cuda names (vLLM's V1 worker,
    for one) reaches for these instead. They are the same handles the cuda
    module already exposes, so this is a rename layer rather than a second
    implementation -- and torch.OutOfMemoryError, which allocation-failure
    handlers catch by name.
    """
    import types as _types_acc

    cuda = getattr(g, "cuda", None)
    if cuda is None:
        return

    if not hasattr(g, "OutOfMemoryError"):
        g.OutOfMemoryError = OutOfMemoryError
    if not hasattr(cuda, "OutOfMemoryError"):
        cuda.OutOfMemoryError = g.OutOfMemoryError

    # Build once, but publish on every install: a failed install restores the
    # module table while this attribute survives on the jittor module, so an
    # early return would leave torch.accelerator out of the registry the second
    # time through.
    accelerator = getattr(g, "accelerator", None)
    if accelerator is not None:
        if registry is not None:
            registry.publish("torch.accelerator", accelerator)
        return
    accelerator = _types_acc.ModuleType("torch.accelerator")
    accelerator.is_available = _api_accelerator_is_available
    accelerator.device_count = cuda.device_count
    accelerator.current_device_index = _api_accelerator_current_device_index
    accelerator.set_device_index = _api_accelerator_set_device_index
    accelerator.device_index = getattr(cuda, "device", None)
    accelerator.current_stream = cuda.current_stream
    accelerator.set_stream = getattr(cuda, "set_stream", _api_accelerator_set_stream)
    accelerator.synchronize = cuda.synchronize
    accelerator.empty_cache = cuda.empty_cache
    accelerator.memory_allocated = cuda.memory_allocated
    accelerator.memory_reserved = cuda.memory_reserved
    accelerator.max_memory_allocated = cuda.max_memory_allocated
    accelerator.memory_stats = cuda.memory_stats
    accelerator.get_memory_info = cuda.mem_get_info
    accelerator.reset_peak_memory_stats = cuda.reset_peak_memory_stats
    accelerator.current_accelerator = _api_accelerator_current_accelerator
    g.accelerator = accelerator
    if registry is not None:
        registry.publish("torch.accelerator", accelerator)


class Stream:
    """CPU stream handle matching torch.cpu.Stream."""

    def __init__(self, priority: int = -1) -> None:
        pass

    def wait_stream(self, stream) -> None:
        pass

    def record_event(self) -> None:
        pass

    def wait_event(self, event) -> None:
        pass


class Event:
    def query(self) -> bool:
        return True

    def record(self, stream=None) -> None:
        pass

    def synchronize(self) -> None:
        pass

    def wait(self, stream=None) -> None:
        pass


_current_cpu_stream = ContextVar("torch.cpu.current_stream", default=Stream())
_cpu_stream_entries = ContextVar("torch.cpu.stream_entries", default=())


class StreamContext(AbstractContextManager):
    """Select a synchronous stream in the current Python context."""

    def __init__(self, stream):
        self.stream = stream

    def __enter__(self):
        if self.stream is not None:
            token = _current_cpu_stream.set(self.stream)
            _cpu_stream_entries.set(_cpu_stream_entries.get() + ((id(self), token),))

    def __exit__(self, exc_type, exc_value, traceback):
        if self.stream is not None:
            entries = _cpu_stream_entries.get()
            self_id = id(self)
            for idx in range(len(entries) - 1, -1, -1):
                if entries[idx][0] == self_id:
                    token = entries[idx][1]
                    _current_cpu_stream.reset(token)
                    _cpu_stream_entries.set(entries[:idx] + entries[idx + 1:])
                    return
            raise RuntimeError("CPU StreamContext exited without entering in this context")


def _cpu_is_available():
    return True


def _cpu_is_initialized():
    return True


def _cpu_synchronize(device=None):
    # CPU streams expose no asynchronous scheduling.
    return None


def _cpu_current_device():
    return "cpu"


def _cpu_current_stream(device=None):
    return _current_cpu_stream.get()


def _cpu_stream(stream):
    return StreamContext(stream)


def _cpu_set_device(device):
    return None


def _cpu_device_count():
    return 1


def _cpu_flag_intersection(cpuinfo, allowed):
    """Only expose instructions available on every CPU in the affinity set."""
    features = {}
    for block in cpuinfo.split("\n\n"):
        fields = {}
        for line in block.splitlines():
            name, separator, value = line.partition(":")
            if separator:
                fields[name.strip()] = value.strip()
        index = fields.get("processor")
        if index and index.isdecimal():
            features[int(index)] = set(fields.get("flags", "").split())
    selected = features.keys() if allowed is None else allowed
    if not selected or not all(index in features for index in selected):
        return set()
    return set.intersection(*(features[index] for index in selected))


def _cpu_has_feature(name):
    import os
    try:
        affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
        with open("/proc/cpuinfo", encoding="ascii", errors="replace") as stream:
            return name in _cpu_flag_intersection(stream.read(), affinity)
    except OSError:
        return False


def _cpu_avx2():
    return _cpu_has_feature("avx2")


def _cpu_avx512():
    return _cpu_has_feature("avx512f")


def _cpu_avx512_bf16():
    return _cpu_has_feature("avx512_bf16")


def _cpu_amx_tile():
    return _cpu_has_feature("amx_tile")


def _install_cpu(cpu):
    cpu.__all__ = (
        "is_available", "is_initialized", "synchronize", "current_device",
        "current_stream", "stream", "set_device", "device_count", "Stream",
        "StreamContext", "Event",
    )
    cpu.is_available = _cpu_is_available
    cpu.is_initialized = _cpu_is_initialized
    cpu.synchronize = _cpu_synchronize
    cpu.current_device = _cpu_current_device
    cpu.current_stream = _cpu_current_stream
    cpu.stream = _cpu_stream
    cpu.set_device = _cpu_set_device
    cpu.device_count = _cpu_device_count
    for query, func in (
        ("_is_avx2_supported", _cpu_avx2),
        ("_is_avx512_supported", _cpu_avx512),
        ("_is_avx512_bf16_supported", _cpu_avx512_bf16),
        ("_is_amx_tile_supported", _cpu_amx_tile),
    ):
        setattr(cpu, query, func)
        register_fidelity(
            "torch.cpu." + query,
            func,
            Fidelity.APPROXIMATE,
            "Linux CPU flags intersected over process affinity. "
            "Unavailable or incomplete flag data reports unsupported.",
        )
    cpu.Stream = Stream
    cpu.StreamContext = StreamContext
    cpu.Event = Event
    detail = (
        "Native-compatible logical CPU stream/device API. Stream/Event waiting, "
        "recording, and CPU synchronize are no-ops; StreamContext only swaps "
        "and restores a logical current stream. No asynchronous scheduling or "
        "torch.compile equivalence is claimed."
    )
    for name in cpu.__all__:
        register_fidelity(
            "torch.cpu." + name,
            getattr(cpu, name),
            Fidelity.APPROXIMATE,
            detail,
        )


def install(ctx):
    g = ctx.jittor_module
    _install_cuda(g, ctx.registry)
    _install_cpu(g.cpu)
    _install_version(g, ctx.registry)
    _install_accelerator(g, ctx.registry)
    _register_cuda_fidelity(ctx)
