"""A Torch NPU device facade over the native ACL runtime.

``torch.npu`` is one of the device namespaces the CUDA installer creates, and
until now every one of them got the same placeholders: ``is_available()``
answered False and ``device_count()`` answered 0 on a machine with eight
910Bs. A downstream library that asks before choosing a device -- which is
what Transformers, ms-swift and DeepSpeed all do -- was told there was no NPU
and went to the host.

The facade provides device discovery, selection, synchronization, native RNG
seeding, memory statistics, and Torch-facing tensor kernels.
"""
import contextlib
from collections import namedtuple
from operator import index
import types

import jittor as jt
import numpy as np

from ..context import get_install_context
from ..fidelity import Fidelity, register_api_bindings
from ..types import _dtype_to_str, device as TorchDevice
from . import npu_lifecycle
from .npu_lifecycle import _acl_build, _lazy_call, _lazy_init


def device_count():
    if not _acl_build():
        return 0
    # Ask the runtime, not the environment: a CANN or driver failure has to
    # surface, never be rounded down to "no devices".
    return int(jt.core.backend_device_count("acl"))


def is_available():
    return device_count() > 0


def _require_acl():
    if not is_available():
        raise RuntimeError("The Jittor ACL/NPU backend has no available devices")


def current_device():
    _lazy_init()
    _require_acl()
    return int(jt.core.current_device())


def _pack_rng_state(payload):
    ctx = get_install_context(jt)
    torch = ctx.target_namespace
    return torch.tensor(np.frombuffer(payload.encode("ascii"), dtype=np.uint8).copy(),
                        dtype=torch.uint8, device="cpu")


def _unpack_rng_state(state):
    if (not isinstance(state, jt.Var) or state.device.type != "cpu"
            or _dtype_to_str(state.dtype) != "uint8" or state.ndim != 1):
        raise TypeError("NPU RNG state must be a one-dimensional CPU ByteTensor")
    try:
        return state.numpy().tobytes().decode("ascii")
    except UnicodeDecodeError as error:
        raise ValueError("NPU RNG state is not a native ACL generator snapshot") from error


def get_rng_state(device=None):
    _lazy_init()
    return _pack_rng_state(jt.core.rng_state("acl", _index(device)))


def get_rng_state_all():
    _lazy_init()
    return [_pack_rng_state(value) for value in jt.core.rng_states("acl")] if is_available() else []


def set_rng_state(state, device=None):
    # Own a clone now; later mutation of the caller's ByteTensor cannot change
    # what the deferred native callback restores.
    state = state.clone()
    def callback():
        jt.core.set_rng_state("acl", _unpack_rng_state(state), _index(device))
    _lazy_call(callback)


def set_rng_state_all(states):
    """Restore all native ACL streams atomically through one lazy callback."""
    # Keep the existing deferred-init ownership rule: callers may mutate their
    # ByteTensors after this call without changing the queued snapshots.
    states = [state.clone() for state in states]
    def callback():
        _require_acl()
        payloads = [_unpack_rng_state(state) for state in states]
        # Native set_rng_states validates every payload/count/backend before
        # mutating any stream, including the empty-list failure case.
        jt.core.set_rng_states("acl", payloads)
    _lazy_call(callback)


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
    _lazy_init()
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


def empty_cache():
    _require_acl()
    jt.sync_all(True)
    jt.gc()


def mem_get_info(device=None):
    """Return driver-reported free and total bytes on the selected NPU."""
    free, total = jt.core.device_memory_info(_index(device))
    return int(free), int(total)


def max_memory_reserved(device=None):
    """Return the native per-device caching-pool reservation peak in bytes."""
    index = _index(device)
    if not jt.flags.use_sfrl_allocator or jt.flags.use_nfef_allocator:
        raise NotImplementedError("The active Jittor allocator does not record NPU reservation peaks")
    return int(jt.core.device_memory_reserved_peak(index))


def _pool_device(value):
    selected = _index(value)
    if not jt.flags.use_sfrl_allocator or jt.flags.use_nfef_allocator:
        raise NotImplementedError("The active allocator does not record NPU pool statistics")
    # Submit lazy allocations before reading real native counters; this is not
    # a device-wide synchronization and does not change stream/async flags.
    jt.sync_all(False)
    jt.core._public_stream_reap_completed()
    return selected


def memory_allocated(device=None):
    return int(jt.core.device_memory_used(_pool_device(device)))


def memory_reserved(device=None):
    return int(jt.core.device_memory_reserved(_pool_device(device)))


def max_memory_allocated(device=None):
    return int(jt.core.device_memory_peak(_pool_device(device)))


def reset_peak_memory_stats(device=None):
    jt.core.reset_device_memory_peak(_pool_device(device))


def memory_stats(device=None):
    from collections import OrderedDict
    from jittor.profiling._memory_stats import _STATS, _POOLS, _PARTS, _COUNTERS
    values = list(jt.core.device_memory_stats(_pool_device(device)))
    # Only export counters Core actually records. In particular do not invent
    # a num_sync_all_streams counter for the new public streams.
    if not values:
        return OrderedDict()
    names = ["{}.{}.{}".format(stat, pool, part)
             for stat in _STATS for pool in _POOLS for part in _PARTS] + list(_COUNTERS)
    if len(values) != len(names):
        raise RuntimeError("Unexpected native NPU allocator statistics schema")
    return OrderedDict(sorted(zip(names, map(int, values))))


def get_device_name(value=None):
    with device(_index(value)):
        name = str(jt.core.backend_device_name("acl"))
    if not name:
        raise RuntimeError("The ACL backend did not report its actual device name")
    return name


NPUDeviceProperties = namedtuple("NPUDeviceProperties", ("name", "total_memory"))


def get_device_properties(value=None):
    selected = _index(value)
    return NPUDeviceProperties(get_device_name(selected), mem_get_info(selected)[1])


# Deprecated aliases retain the same genuine pool-counter/reset owner.
memory_cached = memory_reserved
max_memory_cached = max_memory_reserved
reset_max_memory_allocated = reset_peak_memory_stats
reset_max_memory_cached = reset_peak_memory_stats


def is_bf16_supported():
    _require_acl()
    return True


def manual_seed(seed):
    seed = int(seed)
    def callback():
        npu_lifecycle.default_generators[current_device()].manual_seed(seed)
    _lazy_call(callback)


def manual_seed_all(seed):
    seed = int(seed)
    def callback():
        for generator in npu_lifecycle.default_generators:
            generator.manual_seed(seed)
    _lazy_call(callback)


def seed():
    def callback():
        npu_lifecycle.default_generators[current_device()].seed()
    _lazy_call(callback)


def seed_all():
    def callback():
        generators = npu_lifecycle.default_generators
        if generators:
            value = generators[0].seed()
            for generator in generators[1:]:
                generator.manual_seed(value)
    _lazy_call(callback)


def initial_seed():
    _lazy_init()
    return npu_lifecycle.default_generators[current_device()].initial_seed()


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
    query, key, value, head_num, input_layout, pse=None, padding_mask=None,
    atten_mask=None, scale=1.0, keep_prob=1.0, pre_tockens=2147483647,
    next_tockens=2147483647, inner_precise=0, prefix=None, actual_seq_qlen=None,
    actual_seq_kvlen=None, sparse_mode=0,
):
    """Run the ACL FlashAttention2 subset used by Transformers."""
    from jittor.backends.acl.kernels.ops.flashattention_op import FlashAttentionACL
    from jittor.backends.acl.kernels._soc import kernel_available
    from ..frontend import tensor_frontend

    if (input_layout not in ("BSND", "TND") or keep_prob != 1.0
            or sparse_mode not in (0, 2, 3) or pse is not None
            or padding_mask is not None or prefix is not None
            or not kernel_available("FlashAttention")):
        raise NotImplementedError("Unsupported NPU FlashAttention layout or options")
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
    "set_compile_mode", "ipc_collect",
)

_SUPPORTED = ("is_available", "device_count", "current_device", "set_device",
              "device", "synchronize", "empty_cache", "mem_get_info", "max_memory_reserved",
              "is_bf16_supported", "manual_seed", "manual_seed_all", "npu_rms_norm",
              "npu_rotary_mul", "npu_swiglu")

_MEMORY = ("get_device_name", "get_device_properties", "memory_allocated",
           "memory_reserved", "max_memory_allocated", "reset_peak_memory_stats",
           "memory_stats", "memory_cached", "max_memory_cached",
           "reset_max_memory_allocated", "reset_max_memory_cached")

_RNG_STATE = ("get_rng_state", "get_rng_state_all", "set_rng_state", "set_rng_state_all")


def install(ctx):
    target, registry = ctx.target_namespace, ctx.registry
    npu = types.ModuleType("torch.npu")
    npu.__path__ = []
    npu_lifecycle._bind_namespace(npu)
    for name in ("init", "_lazy_init", "_lazy_call", "is_initialized", "_is_in_bad_fork"):
        setattr(npu, name, getattr(npu_lifecycle, name))
    from . import npu_types
    for name in npu_types.PUBLIC:
        setattr(npu, name, getattr(npu_types, name))
    for name in _SUPPORTED + _RNG_STATE + _MEMORY:
        setattr(npu, name, globals()[name])
    for name in _REFUSED:
        setattr(npu, name, _unsupported)
    registry.publish("torch.npu", npu, replace=True)
    target.npu = npu
    for name in ("seed", "seed_all", "initial_seed"):
        setattr(npu, name, globals()[name])
    random = types.ModuleType("torch.npu.random")
    for name in _RNG_STATE + ("manual_seed", "manual_seed_all", "seed", "seed_all", "initial_seed"):
        setattr(random, name, globals()[name])
    registry.publish("torch.npu.random", random, replace=True)
    npu.random = random
    register_api_bindings(
        npu, "torch.npu", ("init", "_lazy_init", "_lazy_call", "is_initialized"),
        Fidelity.APPROXIMATE,
        "Canonical Python queue plus passive native ACL PID/readiness. Callback failures "
        "retain the full queue for native-style retry; first native work without a GIL "
        "entry is refused until Python initialization completes.")
    register_api_bindings(
        npu, "torch.npu", ("initial_seed", "seed", "seed_all"), Fidelity.EXACT,
        "Actual per-device ACL global generator state; lazy seed callbacks, eager initial_seed.")
    register_api_bindings(
        npu, "torch.npu", npu_types.PUBLIC, Fidelity.APPROXIMATE,
        "Explicit ACL placement and genuine Jittor typed storage; no CPU or CUDA alias. "
        "Constructor initialization follows the existing native typed factory owner.")
    from . import npu_streams
    streams = types.ModuleType("torch.npu.streams")
    for name in npu_streams.PUBLIC:
        value = getattr(npu_streams, name)
        setattr(npu, name, value)
        setattr(streams, name, value)
    registry.publish("torch.npu.streams", streams, replace=True)
    npu.streams = streams
    register_api_bindings(
        npu, "torch.npu", npu_streams.PUBLIC, Fidelity.APPROXIMATE,
        "Actual owned/borrowed ACL resources and native selection/query/wait/timing; "
        "phase one requires async0, one public calling thread and sharing SFRL; "
        "priority0/nonblocking/non-IPC, same-device waits/timing; no graph capture.")
    register_api_bindings(
        npu, "torch.npu", _MEMORY, Fidelity.APPROXIMATE,
        "Actual requested-device Jittor caching-pool counters and peaks, not a "
        "PyTorch allocator measurement; only recorded keys are exported. Device "
        "properties expose the actual CANN name and driver total memory only.")

    register_api_bindings(
        npu, "torch.npu",
        ("is_available", "device_count", "current_device", "set_device",
         "device", "is_bf16_supported"),
        Fidelity.EXACT,
        "Native ACL discovery and selection; the index accepts an int, a "
        "string, a torch.device or None, as torch's does.")
    register_api_bindings(
        npu, "torch.npu", ("synchronize", "empty_cache"), Fidelity.APPROXIMATE,
        "Submits Jittor's pending work and waits for every device it "
        "touched, which is stronger than torch's per-device wait.")
    register_api_bindings(
        npu, "torch.npu", ("manual_seed", "manual_seed_all"), Fidelity.EXACT,
        "Seeds the native generator on the current or all visible ACL devices "
        "without changing the CPU generator.")
    for module in (npu, random):
        register_api_bindings(module, module.__name__, _RNG_STATE, Fidelity.EXACT,
                              "Restores native ACL seed and stream positions from CPU ByteTensors.")
    register_api_bindings(
        npu, "torch.npu", ("mem_get_info",), Fidelity.EXACT,
        "Returns the ACL runtime's free and total memory for the selected logical device.")
    register_api_bindings(
        npu, "torch.npu", ("max_memory_reserved",), Fidelity.APPROXIMATE,
        "Reads the native Jittor caching-pool reservation peak for the requested ACL device. "
        "Allocator policies that do not record a peak raise NotImplementedError.")
    register_api_bindings(
        npu, "torch.npu", ("npu_rms_norm", "npu_rotary_mul", "npu_swiglu"),
        Fidelity.APPROXIMATE,
        "Executed as ACL tensor graphs rather than the fused CANN kernels; "
        "npu_rms_norm does not produce the auxiliary reciprocal-norm output.")
    register_api_bindings(
        npu, "torch.npu", _REFUSED, Fidelity.UNIMPLEMENTED,
        "Refused rather than answered: no synthetic device metadata, memory "
        "peaks or streams.")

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
        "Runs fused ACL BSND and packed TND attention with zero dropout. "
        "The auxiliary softmax placeholder is unavailable.")
    registry.publish("torch_npu", facade, bind_parent=False)
