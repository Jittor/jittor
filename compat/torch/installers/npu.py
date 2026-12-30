"""Torch NPU discovery, initialization and tensor operations over native ACL.

Public streams use the current device's shared allocator and an explicit
handoff between streams. Unsupported driver options fail before allocation.
"""
from collections import namedtuple
import contextlib
from operator import index
import types

import jittor as jt

from ..fidelity import Fidelity, register_api_bindings
from ..types import device as TorchDevice
from . import npu_lifecycle
from .npu_lifecycle import _acl_build


def device_count():
    if not _acl_build():
        return 0
    if npu_lifecycle._is_in_bad_fork():
        raise RuntimeError("Cannot re-initialize NPU in forked subprocess. Use spawn")
    # Ask the runtime, not the environment: a CANN or driver failure has to
    # surface, never be rounded down to "no devices".
    return int(jt.core.backend_device_count("acl"))


def is_available():
    return device_count() > 0


def _require_acl():
    npu_lifecycle._lazy_init()
    if not is_available():
        raise RuntimeError("The Jittor ACL/NPU backend has no available devices")


def current_device():
    _require_acl()
    return int(jt.core.current_device())


def _index(value=None):
    _require_acl()
    if value is None:
        return current_device()
    if isinstance(value, bool):
        raise TypeError("NPU device index must not be bool")
    if isinstance(value, int):
        index = value
    else:
        parsed = TorchDevice(value)
        if parsed.type != "npu":
            raise ValueError("Expected an npu device, got {}".format(value))
        index = current_device() if parsed.index is None else parsed.index
    if index < 0 or index >= device_count():
        raise ValueError("NPU device index out of range: {}".format(index))
    return int(index)


def set_device(value):
    # The native setter owns the ACL context and the device-switch hooks.
    jt.core.set_device(_index(value))


@contextlib.contextmanager
def device(value=None):
    previous = current_device()
    selected = _index(value)
    if selected != previous:
        set_device(selected)
    try:
        yield
    finally:
        if selected != previous:
            set_device(previous)


def synchronize(value=None):
    _index(value)
    # Jittor's work is lazy, so a device wait alone would wait for nothing.
    # This submits what is pending and waits for every device it touched,
    # which is stronger than the per-device wait torch documents.
    jt.sync_all(True)
    jt.core._public_stream_reap_completed()


def empty_cache():
    _require_acl()
    jt.sync_all(True)
    jt.core._public_stream_reap_completed()
    jt.gc()


def is_bf16_supported():
    _require_acl()
    return True


def manual_seed(seed):
    """Seed random operations on the current ACL device."""
    seed = int(seed)
    if not device_count():
        return
    from .core import _normalize_seed
    jt.core.rng_manual_seed("acl", _normalize_seed(seed), current_device())


def manual_seed_all(seed):
    """Seed random operations on every visible ACL device."""
    seed = int(seed)
    if not device_count():
        return
    from .core import _normalize_seed
    jt.core.rng_manual_seed_all("acl", _normalize_seed(seed))


def npu_rms_norm(input, weight, epsilon=1e-6):
    """``torch_npu.npu_rms_norm``, dispatched to fused ACL RMSNorm when eligible.

    Returns the pair torch_npu returns, with None for the reciprocal-norm
    output the fused kernel also produces and callers rarely read.
    """
    _require_acl()
    if isinstance(input, jt.Var) and input.ndim >= 1:
        from .nn.extra_api import _try_acl_rms_norm
        fused = _try_acl_rms_norm(input, (int(input.shape[-1]),), weight, epsilon)
        if fused is not None:
            return fused, None
    mean_square = jt.mean(input * input, dim=-1, keepdims=True)
    out = input * jt.rsqrt(mean_square + epsilon)
    if weight is not None:
        out = out * weight
    return out, None


def npu_rotary_mul(input, cos, sin):
    _require_acl()
    from jittor._runtime.dispatch import try_dispatch
    fused = try_dispatch("nn.neox_rope.inference", input, cos, sin)
    if fused is not None:
        return fused
    half = input.shape[-1] // 2
    rotated = jt.concat((-input[..., half:], input[..., :half]), dim=-1)
    return input * cos + rotated * sin


def npu_swiglu(input, dim=-1):
    _require_acl()
    if isinstance(input, jt.Var) and input.ndim > 0:
        axis = int(dim) % int(input.ndim)
        if axis == input.ndim - 1:
            from jittor._runtime.dispatch import try_dispatch
            fused = try_dispatch("nn.silu_and_mul", input)
            if fused is not None:
                return fused
        elif int(input.shape[axis]) > 0 and int(input.shape[axis]) % 2 == 0:
            from jittor._core.dtypes import dtype_name as _dtype_name
            from jittor._runtime.dispatch import dispatch_context
            if (_dtype_name(input.dtype) in ("float16", "bfloat16", "float32")
                    and dispatch_context((input,)).backend == "acl"):
                from jittor.backends.acl.kernels.ops.silu_op import SwiGluACL
                from jittor.backends.acl.kernels._soc import kernel_available
                if getattr(jt.flags, "no_grad", 0) or kernel_available("SwiGluBackward"):
                    return SwiGluACL()(input, axis)
    gate, value = jt.chunk(input, 2, dim=dim)
    return (gate * jt.sigmoid(gate)) * value


def get_rng_state(device=None):
    """Snapshot the native ACL stream as an opaque CPU ByteTensor."""
    from .cuda.api import _acl_rng_state_pack
    return _acl_rng_state_pack(jt.core.rng_state("acl", _index(device)))


def set_rng_state(state, device=None):
    """Restore the selected native ACL stream, including its draw position."""
    from .cuda.api import _acl_rng_state_unpack
    selected = _index(device)
    payload = _acl_rng_state_unpack(state)
    jt.core.set_rng_state("acl", payload, selected)


def get_rng_state_all():
    """Snapshot every visible ACL stream using the shared snapshot format."""
    from .cuda.api import _acl_rng_state_pack
    if not device_count():
        return []
    return [_acl_rng_state_pack(payload) for payload in jt.core.rng_states("acl")]


def set_rng_state_all(states):
    """Validate every snapshot before restoring any native ACL stream."""
    from .cuda.api import _acl_rng_state_unpack
    _require_acl()
    payloads = [_acl_rng_state_unpack(state) for state in states]
    jt.core.set_rng_states("acl", payloads)


def memory_allocated(device=None):
    return int(jt.core.device_memory_used(_index(device)))


def memory_reserved(device=None):
    return int(jt.core.device_memory_reserved(_index(device)))


def max_memory_allocated(device=None):
    return int(jt.core.device_memory_peak(_index(device)))


def max_memory_reserved(device=None):
    return int(jt.core.device_memory_reserved_peak(_index(device)))


def reset_peak_memory_stats(device=None):
    jt.core.reset_device_memory_peak(_index(device))


def mem_get_info(device=None):
    from .cuda.api import _acl_mem_get_info_fn

    selected = _index(device)
    query = _acl_mem_get_info_fn()
    if query is None:
        raise RuntimeError("ACL memory query is unavailable")
    previous = current_device()
    try:
        if selected != previous:
            set_device(selected)
        result = query()
        if result is None:
            raise RuntimeError("aclrtGetMemInfo failed")
        return result
    finally:
        if selected != previous:
            set_device(previous)


def _read_device_name(value):
    with device(value):
        name = jt.core.backend_device_name("acl")
    if not name:
        raise RuntimeError("The ACL runtime returned an empty device name")
    return name


def get_device_name(device=None):
    """Query the selected device's SoC name from the native ACL runtime."""
    return _read_device_name(device)


NPUDeviceProperties = namedtuple("NPUDeviceProperties", ("name", "total_memory"))


def get_device_properties(device=None):
    selected = _index(device)
    return NPUDeviceProperties(get_device_name(selected), mem_get_info(selected)[1])


def memory_stats(device=None):
    from collections import OrderedDict
    from jittor.profiling._memory_stats import _STATS, _POOLS, _PARTS, _COUNTERS
    selected = _index(device)
    if not jt.flags.use_sfrl_allocator or jt.flags.use_nfef_allocator:
        raise NotImplementedError("NPU pool statistics require the sharing SFRL allocator")
    jt.sync_all(False)
    values = list(jt.core.device_memory_stats(selected))
    if not values:
        return OrderedDict()
    # Publish only the native counters. The CUDA summary adds extra synthetic
    # fields which are not measurements of the ACL runtime.
    names = ["{}.{}.{}".format(stat, pool, part)
             for stat in _STATS for pool in _POOLS for part in _PARTS] + list(_COUNTERS)
    if len(values) != len(names):
        raise RuntimeError("Unexpected native NPU allocator statistics schema")
    return OrderedDict(sorted(zip(names, map(int, values))))


def initial_seed():
    return int(jt.core.rng_initial_seed("acl", current_device()))


def _unsupported(*args, **kw):
    raise NotImplementedError(
        "This NPU API is outside the Jittor ACL device facade")


def _packed_sequence_ends(values, tokens):
    ends = tuple(index(value) for value in values)
    if (not ends or ends[-1] != tokens
            or any(a >= b for a, b in zip((0,) + ends, ends))):
        raise ValueError("Packed attention requires increasing sequence ends covering all tokens")
    return ends


def npu_fusion_attention(
    query=None, key=None, value=None, head_num=None, input_layout=None, pse=None, padding_mask=None,
    atten_mask=None, scale=1.0, keep_prob=1.0, pre_tockens=2147483647,
    next_tockens=2147483647, inner_precise=0, prefix=None, actual_seq_qlen=None,
    actual_seq_kvlen=None, sparse_mode=0, *, softmax_layout=None, sync=False,
):
    """Run the ACL FlashAttention2 subset used by Transformers."""
    if (input_layout not in ("BSND", "TND") or keep_prob != 1.0
            or sparse_mode not in (0, 2, 3) or pse is not None
            or padding_mask is not None or prefix is not None
            or sync or (softmax_layout is not None and
                        (input_layout != "TND" or softmax_layout != "TND"))):
        raise NotImplementedError("Unsupported NPU FlashAttention layout or options")
    _require_acl()
    from jittor.backends.acl.kernels.ops.flashattention_op import FlashAttentionACL
    from jittor.backends.acl.kernels._soc import kernel_available
    from ..context import get_install_context
    from ..frontend import tensor_frontend
    from ..types import _dtype_to_str

    if not kernel_available("FlashAttention"):
        raise NotImplementedError("FlashAttention is unavailable on this NPU")
    if not all(isinstance(t, jt.Var) for t in (query, key, value)):
        raise TypeError("NPU FlashAttention requires query, key and value tensors")
    head_num = index(head_num)
    rank = 3 if input_layout == "TND" else 4
    if (any(t.ndim != rank or t.device.type != "npu" or t.device != query.device
            or t.dtype != query.dtype for t in (query, key, value))
            or _dtype_to_str(query.dtype) not in ("float16", "bfloat16")
            or key.shape != value.shape or query.shape[-1] != key.shape[-1]
            or head_num <= 0 or head_num != query.shape[-2] or key.shape[-2] <= 0
            or head_num % key.shape[-2]):
        raise ValueError("Incompatible NPU FlashAttention inputs")
    if ((atten_mask is None) != (sparse_mode == 0)
            or (atten_mask is not None and (
                atten_mask.device != query.device or _dtype_to_str(atten_mask.dtype) != "bool"
                or tuple(atten_mask.shape) != (2048, 2048)))):
        raise ValueError("Causal NPU FlashAttention requires a 2048 by 2048 boolean mask")
    if input_layout == "TND":
        if actual_seq_qlen is None or actual_seq_kvlen is None:
            raise ValueError("TND attention requires both sequence endpoints")
        actual_seq_qlen = _packed_sequence_ends(actual_seq_qlen, query.shape[0])
        actual_seq_kvlen = _packed_sequence_ends(actual_seq_kvlen, key.shape[0])
        if len(actual_seq_qlen) != len(actual_seq_kvlen):
            raise ValueError("TND attention requires matched query and key sequence counts")
    elif actual_seq_qlen is not None or actual_seq_kvlen is not None or query.shape[0] != key.shape[0]:
        raise ValueError("BSND attention requires aligned batches")
    kernel = FlashAttentionACL(
        int(head_num), input_layout, scale=float(scale), pretokens=int(pre_tockens),
        nexttokens=int(next_tockens), innerprecise=int(inner_precise), sparsemode=int(sparse_mode),
        actual_seq_qlen=actual_seq_qlen, actual_seq_kvlen=actual_seq_kvlen,
    )
    with tensor_frontend(get_install_context(jt).state["Var"], like=query):
        result, maximum, denominator = kernel(
            query, key, value, attenMask=atten_mask, return_statistics=True)
    return result, maximum, denominator, None, 0, 0, 0


#: Published as refusals rather than left to the shared placeholders, which
#: answer a question they cannot answer: a zero peak or an absent stream reads
#: as a measurement, and a caller cannot tell it from one.
_REFUSED = (
    "reset_max_memory_allocated",
    "set_compile_mode", "ipc_collect",
)

_MEMORY = ("memory_allocated", "memory_reserved", "max_memory_allocated",
           "max_memory_reserved", "reset_peak_memory_stats", "mem_get_info")

_SUPPORTED = _MEMORY + ("is_available", "device_count", "current_device", "set_device",
              "device", "get_device_name", "synchronize", "empty_cache", "is_bf16_supported",
              "manual_seed", "manual_seed_all",
              'get_rng_state', 'set_rng_state', 'get_rng_state_all',
              'set_rng_state_all',
              "npu_rms_norm", "npu_rotary_mul", "npu_swiglu")


def install(ctx):
    target, registry = ctx.target_namespace, ctx.registry
    npu = types.ModuleType("torch.npu")
    npu.__path__ = []
    for name in _SUPPORTED:
        setattr(npu, name, globals()[name])
    for name in _REFUSED:
        setattr(npu, name, _unsupported)
    registry.publish("torch.npu", npu, replace=True)
    target.npu = npu

    register_api_bindings(
        npu, "torch.npu",
        ("is_available", "device_count", "current_device", "set_device",
         "device", "is_bf16_supported"),
        Fidelity.EXACT,
        "Native ACL discovery and selection; the index accepts an int, a "
        "string, a torch.device or None, as torch's does.")
    register_api_bindings(
        npu, "torch.npu", ("manual_seed", "manual_seed_all"),
        Fidelity.EXACT,
        "Seeds the ACL random generator used by Jittor device operations.")
    register_api_bindings(
        npu, "torch.npu", ("get_device_name",), Fidelity.EXACT,
        "Query the actual selected ACL device and restore the previous device.")
    register_api_bindings(
        npu, "torch.npu",
        (
              'get_rng_state', 'set_rng_state', 'get_rng_state_all',
              'set_rng_state_all',
        ), Fidelity.EXACT,
        'Opaque CPU ByteTensor snapshots of native ACL streams and counter positions.')
    register_api_bindings(
        npu, "torch.npu", ("synchronize", "empty_cache"), Fidelity.APPROXIMATE,
        "Submits Jittor's pending work and waits for every device it "
        "touched, which is stronger than torch's per-device wait.")
    register_api_bindings(
        npu, "torch.npu", ("npu_rms_norm", "npu_rotary_mul", "npu_swiglu"),
        Fidelity.APPROXIMATE,
        "Executed as ACL tensor graphs rather than the fused CANN kernels; "
        "npu_rms_norm does not produce the auxiliary reciprocal-norm output.")
    register_api_bindings(
        npu, "torch.npu", _MEMORY, Fidelity.EXACT,
        "Native per-device allocator statistics and ACL driver free/total memory.")
    register_api_bindings(
        npu, "torch.npu", _REFUSED, Fidelity.UNIMPLEMENTED,
        "Unsupported driver controls and legacy reset aliases are refused.")

    from . import npu_streams, npu_types
    streams = types.ModuleType("torch.npu.streams")
    for name in npu_streams.PUBLIC:
        value = getattr(npu_streams, name)
        setattr(npu, name, value)
        setattr(streams, name, value)
    registry.publish("torch.npu.streams", streams, replace=True)
    npu.streams = streams
    for module in (npu, streams):
        register_api_bindings(
            module, module.__name__, npu_streams.PUBLIC, Fidelity.APPROXIMATE,
            "Owned ACL streams and events with ordered same-device handoffs. Requires one "
            "calling thread, async_execution=0, sharing SFRL, priority zero and no capture.")
    npu.get_device_properties = get_device_properties
    npu.memory_stats = memory_stats
    register_api_bindings(
        npu, "torch.npu", ("get_device_properties", "memory_stats"), Fidelity.APPROXIMATE,
        "Reports the SoC name, driver total memory and native allocator counters only.")
    npu_lifecycle._bind_namespace(npu)
    lifecycle = ("init", "is_initialized", "_lazy_call", "_lazy_init", "_is_in_bad_fork")
    for name in lifecycle:
        setattr(npu, name, getattr(npu_lifecycle, name))
    for name in npu_types.PUBLIC:
        setattr(npu, name, getattr(npu_types, name))
    register_api_bindings(
        npu, "torch.npu", lifecycle, Fidelity.APPROXIMATE,
        "Lazy initialization runs on explicit NPU entry. A readiness query never starts ACL.")
    register_api_bindings(
        npu, "torch.npu", npu_types.PUBLIC, Fidelity.APPROXIMATE,
        "Typed constructors place inputs on the current ACL device. Keyword arguments are unsupported.")
    npu.initial_seed = initial_seed
    random = registry.get("torch.npu.random")
    if random is None:
        random = types.ModuleType("torch.npu.random")
        random.__all__ = ()
        registry.publish("torch.npu.random", random, replace=True)
    random.initial_seed = initial_seed
    random.__all__ += ("initial_seed",)
    for module in (npu, random):
        register_api_bindings(
            module, module.__name__, ("initial_seed",), Fidelity.EXACT,
            "The initial seed of the current native ACL generator.")

    if not _acl_build():
        return
    # `import torch_npu` is what a Torch model does before calling any of the
    # three primitives above. Publishing a facade is only safe where no real
    # one is loaded -- otherwise the native extension and this would both
    # claim the name and the model would get whichever imported last.
    if registry.get("torch_npu") is not None:
        return
    facade = types.ModuleType("torch_npu")
    facade.__file__ = __file__
    facade.__jittor_acl_facade__ = True
    facade.__jittor_provider__ = "jittor.backends.acl"
    facade.npu = npu
    facade.npu_rms_norm = npu_rms_norm
    facade.npu_rotary_mul = npu_rotary_mul
    facade.npu_swiglu = npu_swiglu
    facade.npu_fusion_attention = npu_fusion_attention
    register_api_bindings(
        facade, "torch_npu",
        ("npu_rms_norm", "npu_rotary_mul", "npu_swiglu"), Fidelity.APPROXIMATE,
        "The same ACL tensor graphs torch.npu publishes.")
    register_api_bindings(
        facade, "torch_npu", ("npu_fusion_attention",), Fidelity.APPROXIMATE,
        "ACL BSND and TND attention without dropout. Unsupported options are rejected.")
    registry.publish("torch_npu", facade, bind_parent=False)
