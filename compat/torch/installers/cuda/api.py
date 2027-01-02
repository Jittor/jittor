"""Stable CUDA facade APIs with installation-owned mutable runtime state.

Installation publishes these objects; it does not manufacture implementations.
Logical streams, pool-recorded memory peaks and unsupported placeholders retain their
existing behavior and have explicit fidelity records.
"""

import sys
import contextlib
import itertools
import operator
import threading
import warnings
import types as _types

import jittor as jt

from ... import _cuda_state
from ..._device_memory import driver_mem_info
from ...context import get_install_context
from ...fidelity import Fidelity, register_fidelity
from ....stub_policy import unimplemented as _unimplemented

from ...types import (
    device, dtype, _cuda_index_of, _device_is_cpu,
)
from ....diagnostics import EXPECTED, swallowed

_cuda_props_cache = {}


def _cuda_driver():
    try:
        import ctypes
        for n in ("libcuda.so.1", "libcuda.so"):
            try:
                lib = ctypes.CDLL(n)
                init_fn = getattr(lib, "cuInit", None)
                if init_fn is not None:
                    if isinstance(init_fn, ctypes._CFuncPtr):
                        init_fn.argtypes = [ctypes.c_uint]
                        init_fn.restype = ctypes.c_int
                    if init_fn(0) != 0:
                        continue
                return lib, ctypes
            except OSError as exc:
                swallowed("torch/installers/cuda/api.py _cuda_driver: lib = ctypes.CDLL(n)", exc)
    except EXPECTED as exc:
        swallowed("torch/installers/cuda/api.py _cuda_driver: import ctypes", exc)
    return None, None


def _cuda_device_index(device=None):
    """The ordinal a ``torch.cuda`` device argument names.

    ``None``/a bare "cuda" means the *current* device, as in torch -- not
    device 0. Returning 0 for them made every per-device query answer for
    device 0 on a rank whose current device was something else.
    """
    if device is None:
        return current_device()
    if isinstance(device, bool):
        raise ValueError("Invalid CUDA device ordinal: %r" % (device,))
    if isinstance(device, int):
        if device < 0:
            raise ValueError("Invalid CUDA device ordinal: %r" % (device,))
        return device
    if isinstance(device, str):
        if device in ("cuda", "npu"):
            return current_device()
        head, sep, tail = device.partition(":")
        if head in ("cuda", "npu") and sep == ":" and tail.isascii() and tail.isdigit():
            return int(tail)
        raise ValueError("Expected a cuda device, but got: %s" % (device,))
    if _device_is_cpu(device):
        raise ValueError("Expected a cuda device, but got: %s" % (device,))
    dev_type = getattr(device, "type", None)
    if dev_type in ("cuda", "npu"):
        idx = getattr(device, "index", None)
        if idx is None:
            return current_device()
        if isinstance(idx, int) and not isinstance(idx, bool) and idx >= 0:
            return idx
        raise ValueError("Invalid CUDA device ordinal: %r" % (idx,))
    index = _cuda_index_of(device)
    if index is not None:
        return index
    raise ValueError("Expected a cuda device, but got: %s" % (device,))


def _hip_driver():
    if not getattr(jt.compiler, "has_rocm", False):
        return None, None
    try:
        import ctypes
        for n in ("libamdhip64.so", "libamdhip64.so.6", "/opt/dtk/lib/libamdhip64.so"):
            try:
                lib = ctypes.CDLL(n)
                return lib, ctypes
            except OSError as exc:
                swallowed("torch/installers/cuda/api.py _hip_driver: lib = ctypes.CDLL(n)", exc)
    except EXPECTED as exc:
        swallowed("torch/installers/cuda/api.py _hip_driver: import ctypes", exc)
    return None, None


def _hip_gcn_arch_name(device=None):
    if not getattr(jt.compiler, "has_rocm", False):
        return None
    index = _cuda_device_index(device)
    key = ("gcn_arch", index)
    cached = _cuda_props_cache.get(key)
    if cached is not None:
        return cached
    import os
    arch = ""
    try:
        hlib, ctypes = _hip_driver()
        if hlib is not None:
            buf = ctypes.create_string_buffer(4096)
            if hlib.hipGetDeviceProperties(buf, index) == 0:
                import re
                m = re.search(rb"gfx[0-9a-fA-F]{3,4}[a-zA-Z0-9:+-]*", buf.raw)
                if m is not None:
                    arch = m.group(0).decode("ascii", "ignore")
    except EXPECTED as exc:
        swallowed("torch/installers/cuda/api.py _hip_gcn_arch_name: hipGetDeviceProperties", exc)
    if not arch:
        env_arch = (os.environ.get("AMDGPU_TARGETS")
                    or os.environ.get("PYTORCH_ROCM_ARCH")
                    or os.environ.get("JT_ROCM_ARCH")
                    or "")
        if env_arch:
            arch = env_arch.replace(";", ",").split(",")[0].strip()
    _cuda_props_cache[key] = arch
    return arch


def _validate_cuda_query_ordinal(device=None):
    """Resolve and range-check a CUDA device ordinal for get_device_* queries.

    Matches PyTorch's ``_get_device_index`` + ``get_device_properties`` contract:
    non-CUDA devices raise ``ValueError``; booleans, negative indices, and
    ordinals >= ``device_count()`` raise ``AssertionError("Invalid device id")``.
    """
    _cuda_state.check()
    if isinstance(device, bool):
        raise AssertionError("Invalid device id")
    if isinstance(device, int):
        if device < 0:
            raise AssertionError("Invalid device id")
        index = int(device)
    elif device is None:
        index = int(current_device())
    elif isinstance(device, str):
        if device in ("cuda", "npu"):
            index = int(current_device())
        else:
            head, sep, tail = device.partition(":")
            if head not in ("cuda", "npu"):
                raise ValueError("Expected a cuda device, but got: %s" % (device,))
            if sep == ":" and tail.isascii() and tail.isdigit():
                index = int(tail)
            else:
                raise ValueError("Expected a cuda device, but got: %s" % (device,))
    elif _device_is_cpu(device):
        raise ValueError("Expected a cuda device, but got: %s" % (device,))
    else:
        dev_type = getattr(device, "type", None)
        if dev_type in ("cuda", "npu"):
            idx = getattr(device, "index", None)
            if idx is None:
                index = int(current_device())
            elif isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
                raise AssertionError("Invalid device id")
            else:
                index = int(idx)
        else:
            parsed = _cuda_index_of(device)
            if parsed is None:
                raise ValueError("Expected a cuda device, but got: %s" % (device,))
            if parsed < 0:
                raise AssertionError("Invalid device id")
            index = int(parsed)
    count = int(device_count())
    if index < 0 or (count > 0 and index >= count) or (count == 0 and index >= 1):
        raise AssertionError("Invalid device id")
    return index


def _cuda_device_name(device=None):
    """The marketing name of one device, queried per ordinal."""
    index = _validate_cuda_query_ordinal(device)
    key = ("name", index)
    name = _cuda_props_cache.get(key)
    if name is not None:
        return name
    name = "CUDA"
    dev_status = 0
    try:
        lib, ctypes = _cuda_driver()
        if lib is not None:
            dev = ctypes.c_int(0)
            dev_status = int(lib.cuDeviceGet(ctypes.byref(dev), index))
            if dev_status == 0:
                buf = ctypes.create_string_buffer(256)
                if lib.cuDeviceGetName(buf, len(buf), dev) == 0:
                    got = buf.value.decode("utf-8", "ignore")
                    if got:
                        name = got
        else:
            hlib, ctypes = _hip_driver()
            if hlib is not None:
                buf = ctypes.create_string_buffer(256)
                if hlib.hipDeviceGetName(buf, len(buf), index) == 0:
                    got = buf.value.decode("utf-8", "ignore")
                    if got:
                        name = got
    except EXPECTED as exc:
        swallowed("torch/installers/cuda/api.py _cuda_device_name: lib, ctypes = _cuda_driver()", exc)
    if dev_status != 0:
        raise AssertionError("Invalid device id")
    _cuda_props_cache[key] = name
    return name


def _cuda_capability(device=None):
    """(major, minor) compute capability of one CUDA device."""
    index = _validate_cuda_query_ordinal(device)
    key = ("cap", index)
    cc = _cuda_props_cache.get(key)
    if cc is not None:
        return cc
    cc = (8, 0)
    dev_status = 0
    try:
        lib, ctypes = _cuda_driver()
        if lib is not None:
            dev = ctypes.c_int(0)
            dev_status = int(lib.cuDeviceGet(ctypes.byref(dev), index))
            if dev_status == 0:
                maj = ctypes.c_int(0); mino = ctypes.c_int(0)
                if lib.cuDeviceComputeCapability(ctypes.byref(maj), ctypes.byref(mino), dev) == 0 and maj.value > 0:
                    cc = (maj.value, mino.value)
        else:
            hlib, ctypes = _hip_driver()
            if hlib is not None:
                maj = ctypes.c_int(0); mino = ctypes.c_int(0)
                if hlib.hipDeviceComputeCapability(ctypes.byref(maj), ctypes.byref(mino), index) == 0 and maj.value > 0:
                    cc = (maj.value, mino.value)
    except EXPECTED as exc:
        swallowed("torch/installers/cuda/api.py _cuda_capability: lib, ctypes = _cuda_driver()", exc)
    if dev_status != 0:
        raise AssertionError("Invalid device id")
    _cuda_props_cache[key] = cc
    return cc


def _rocm_native_props(index):
    key = ("rocm_native_props", index)
    cached = _cuda_props_cache.get(key)
    if cached is not None:
        return cached
    fn = getattr(jt.core, "_rocm_device_properties", None)
    props = fn(int(index)) if fn is not None else None
    if isinstance(props, dict):
        _cuda_props_cache[key] = props
        return props
    return None


def _cuda_device_attribute(device, attr, default):
    """Query a positive integer CUDA driver device attribute.

    Only successful driver responses are cached, so transient unavailability
    never sticks and invalid ordinals on a live driver fail loudly.
    """
    if isinstance(device, bool) or (
        isinstance(device, int) and not (0 <= device < (1 << 31))
    ):
        raise ValueError("Invalid CUDA device ordinal: %r" % (device,))
    index = _cuda_device_index(device)
    if not isinstance(index, int) or isinstance(index, bool) or not (0 <= index < (1 << 31)):
        raise ValueError("Invalid CUDA device ordinal: %r" % (index,))
    key = ("attr", int(attr), index)
    cached = _cuda_props_cache.get(key)
    if cached is not None:
        return cached
    lib, ctypes = _cuda_driver()
    if lib is None:
        return default
    get_dev = getattr(lib, "cuDeviceGet", None)
    get_attr = getattr(lib, "cuDeviceGetAttribute", None)
    if get_dev is None or get_attr is None:
        return default
    try:
        if isinstance(get_dev, ctypes._CFuncPtr):
            get_dev.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            get_dev.restype = ctypes.c_int
        if isinstance(get_attr, ctypes._CFuncPtr):
            get_attr.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
            get_attr.restype = ctypes.c_int
        dev = ctypes.c_int(0)
        dev_status = get_dev(ctypes.byref(dev), index)
    except EXPECTED as exc:
        swallowed("torch/installers/cuda/api.py _cuda_device_attribute: cuDeviceGet", exc)
        return default
    if dev_status != 0:
        raise RuntimeError(
            "cuDeviceGet failed for ordinal %d with CUDA error %s" % (index, dev_status)
        )
    try:
        val = ctypes.c_int(0)
        if get_attr(ctypes.byref(val), int(attr), dev) == 0 and val.value > 0:
            result = int(val.value)
            _cuda_props_cache[key] = result
            return result
    except EXPECTED as exc:
        swallowed("torch/installers/cuda/api.py _cuda_device_attribute: cuDeviceGetAttribute", exc)
    return default


def _cuda_max_shared_memory_per_block_optin(device=None, default=49152):
    """Return ``CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`` (97)."""
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97
    return _cuda_device_attribute(
        device, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, default
    )


def _cuda_sm_count(device=None):
    """SM (multiprocessor) count of CUDA device 0, queried via the driver.

    Triton-based libraries (e.g. flex_gemm's autotuner) size their grids by
    ``get_device_properties(...).multi_processor_count``; a wrong value only
    affects performance/occupancy, not correctness, so we default to 132 (an
    H100-class count) when the driver can't be queried.
    """
    index = _cuda_device_index(device)
    key = ("sm", index)
    n = _cuda_props_cache.get(key)
    if n is not None:
        return n
    n = 132
    try:
        lib, ctypes = _cuda_driver()
        if lib is not None:
            dev = ctypes.c_int(0)
            lib.cuDeviceGet(ctypes.byref(dev), index)
            val = ctypes.c_int(0)
            CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
            lib.cuDeviceGetAttribute(ctypes.byref(val), CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev)
            if val.value > 0:
                n = val.value
        else:
            rprops = _rocm_native_props(index)
            if rprops is not None and int(rprops.get("multi_processor_count", 0)) > 0:
                n = int(rprops["multi_processor_count"])
    except EXPECTED as exc:
        swallowed("torch/installers/cuda/api.py _cuda_sm_count: lib, ctypes = _cuda_driver()", exc)
    _cuda_props_cache[key] = n
    return n


def _cuda_total_memory(index):
    # Capacity is stable per ordinal. Free bytes must always be queried live.
    key = ("total_memory", index)
    if key not in _cuda_props_cache:
        _cuda_props_cache[key] = driver_mem_info(index)[1]
    return _cuda_props_cache[key]


class _CUuuid:
    """CUDA's 16-byte identifier, with the PyTorch bytes/string interface."""

    def __init__(self, raw):
        self._raw = bytes(raw)
        if len(self._raw) != 16:
            raise ValueError("CUDA UUID must contain 16 bytes")

    @property
    def bytes(self):
        return list(self._raw)

    def __str__(self):
        import uuid
        return str(uuid.UUID(bytes=self._raw))


def _cuda_device_uuid(device=None):
    """Read a real visible-device UUID; never invent an identity on failure."""
    index = _cuda_device_index(device)
    lib, ctypes = _cuda_driver()
    if lib is None:
        raise RuntimeError("CUDA driver is required to query a device UUID")
    dev = ctypes.c_int()
    status = lib.cuDeviceGet(ctypes.byref(dev), index)
    if status:
        raise RuntimeError("cuDeviceGet failed with CUDA error %s" % status)
    raw = (ctypes.c_ubyte * 16)()
    query = getattr(lib, "cuDeviceGetUuid_v2", None)
    if query is None:
        query = getattr(lib, "cuDeviceGetUuid", None)
    if query is None:
        raise RuntimeError("CUDA driver does not expose a device UUID query")
    status = query(ctypes.byref(raw), dev)
    if status:
        raise RuntimeError("cuDeviceGetUuid failed with CUDA error %s" % status)
    return _CUuuid(raw)


class _DeviceProps:
    """torch.cuda.get_device_properties(...) result.

    Exposes the attributes real-torch device props carry that libraries read:
    ``name``, ``major``/``minor``, ``total_memory``, ``multi_processor_count``
    (alias ``multiprocessor_count``), ``warp_size``, ``max_threads_per_*``.
    """
    def __init__(self, device=None):
        # The ordinal is resolved and range-checked once before any driver query.
        index = _validate_cuda_query_ordinal(device)
        cap = _cuda_capability(index)
        self.index = index
        self.name = "Ascend910B/NPU" if getattr(jt.compiler, "has_acl", 0) else _cuda_device_name(index)
        self.major, self.minor = cap
        self.total_memory = _cuda_total_memory(index)
        self.multi_processor_count = _cuda_sm_count(index)
        self.multiprocessor_count = self.multi_processor_count
        is_rocm = bool(getattr(jt.compiler, "has_rocm", False))
        rprops = _rocm_native_props(index) if is_rocm else None
        if rprops is not None:
            if rprops.get("name"):
                self.name = str(rprops["name"])
            if int(rprops.get("major", 0)) > 0:
                self.major = int(rprops["major"])
                self.minor = int(rprops.get("minor", 0))
            if int(rprops.get("total_memory", 0)) > 0:
                self.total_memory = int(rprops["total_memory"])
            if int(rprops.get("multi_processor_count", 0)) > 0:
                self.multi_processor_count = int(rprops["multi_processor_count"])
                self.multiprocessor_count = self.multi_processor_count
            ws = int(rprops.get("warp_size", 0))
            self.warp_size = ws if ws in (32, 64) else 64
            self.gcnArchName = str(rprops.get("gcn_arch_name") or _hip_gcn_arch_name(index) or "")
            self.max_threads_per_multi_processor = int(rprops.get("max_threads_per_multi_processor") or 2048)
            self.max_threads_per_block = int(rprops.get("max_threads_per_block") or 1024)
            self.is_integrated = int(rprops.get("is_integrated", 0))
            self.is_multi_gpu_board = int(rprops.get("is_multi_gpu_board", 0))
            self.regs_per_multiprocessor = int(rprops.get("regs_per_multiprocessor") or 65536)
            self.shared_memory_per_block = int(rprops.get("shared_memory_per_block") or 49152)
            self.shared_memory_per_multiprocessor = int(rprops.get("shared_memory_per_multiprocessor") or 102400)
            self.shared_memory_per_block_optin = int(
                rprops.get("shared_memory_per_block_optin") or self.shared_memory_per_block
            )
        else:
            self.warp_size = 64 if is_rocm else 32
            if is_rocm:
                self.gcnArchName = _hip_gcn_arch_name(index) or ""
            self.max_threads_per_multi_processor = 2048
            self.max_threads_per_block = 1024
            self.is_integrated = 0
            self.is_multi_gpu_board = 0
            self.regs_per_multiprocessor = 65536
            if not is_rocm and not getattr(jt.compiler, "has_acl", 0):
                self.max_threads_per_multi_processor = _cuda_device_attribute(index, 39, 2048)
                self.shared_memory_per_block = _cuda_device_attribute(index, 8, 49152)
                self.shared_memory_per_multiprocessor = _cuda_device_attribute(index, 81, 102400)
                self.shared_memory_per_block_optin = _cuda_max_shared_memory_per_block_optin(
                    index, default=self.shared_memory_per_block
                )
            else:
                self.shared_memory_per_block = 49152
                self.shared_memory_per_multiprocessor = 102400
                self.shared_memory_per_block_optin = self.shared_memory_per_block

    @property
    def uuid(self):
        return _cuda_device_uuid(self.index)

    def __repr__(self):
        return (f"_DeviceProps(name='{self.name}', major={self.major}, "
                f"minor={self.minor}, total_memory={self.total_memory}, "
                f"multi_processor_count={self.multi_processor_count})")


#: ``torch.backends``' TF32 switches, and the single precision tier behind each.
#:
#: torch spells "may fp32 math use reduced-precision tensor cores" three ways
#: per domain, and this installation keeps one precision tier per domain
#: (matmul and cuDNN are genuinely independent in torch too):
#:
#: =========================================== ==============================
#: torch spelling                              ``CudaRuntimeState`` field
#: =========================================== ==============================
#: ``backends.cuda.matmul.allow_tf32``         ``matmul_precision``
#: ``backends.cuda.matmul.fp32_precision``     (same)
#: ``get/set_float32_matmul_precision()``      (same)
#: ``backends.cudnn.allow_tf32``               ``cudnn_precision``
#: ``backends.cudnn.conv.fp32_precision``      (same)
#: ``backends.cudnn.rnn.fp32_precision``       (same)
#: =========================================== ==============================
#:
#: Every spelling is a *view* of its domain's tier. It did not use to be: each
#: kept its own state, so one semantic had three answers that disagreed the
#: moment a write went through a spelling other than the one holding the state.
#: ``fp32_precision`` was the literal string ``"ieee"`` on all four objects --
#: it never reflected tf32 being on, and assigning to it did nothing at all --
#: and ``get_float32_matmul_precision()`` read a string that
#: ``matmul.allow_tf32 = True`` never touched.
#:
#: These fields are the *frontend's own* policy, and they are what the ops this
#: frontend builds actually execute with: ``frontend.py`` resolves the pair
#: from this same state into a thread-local native scope, each Op captures it
#: at construction, and execution restores it. They are deliberately not views
#: of ``cuda_allow_tf32`` / ``cuda_allow_cudnn_tf32``: those are deprecated
#: native overrides that can only raise the tier of a native
#: Runtime-following call, and an independent frontend does not reach into the
#: native policy in either direction (before that ownership change these two
#: names were where a torch write landed). Because the tiers are stored rather than
#: pushed to a flag, "the write was accepted and reads back" is not evidence
#: that it took effect -- what pins that is the compute type the library call
#: logs. See docs/notes/numerics/float32-precision-policy.md.
#:
#: compat/tests/torch/test_torch_backends_tf32.py drives this table;
#: compat/tests/torch/test_torch_compat_cuda_tf32.py pins each spelling to the
#: cuBLAS/cuDNN call it selects on a real device.
_PRECISION_FIELDS = {
    "matmul": "matmul_precision",
    "cudnn": "cudnn_precision",
}

#: The two ``fp32_precision`` values this layer can actually deliver. torch
#: also accepts "bf16" and "none"; Jittor has no separate bf16-accumulate mode
#: and no per-op override, so accepting them would be inventing a semantics.
_FP32_PRECISIONS = ("ieee", "tf32")


def _tf32_get(domain):
    """Whether reduced-precision fp32 math is enabled for ``domain``."""
    return getattr(_cuda_runtime(), _PRECISION_FIELDS[domain]) != "highest"


def _require_bool(name, value):
    if not isinstance(value, bool):
        raise RuntimeError("%s expects a bool, but got %s" % (name, type(value).__name__))
    return value


def _tf32_set(domain, value):
    """Point every spelling of ``domain``'s switch at ``value``."""
    if not isinstance(value, bool):
        raise RuntimeError(
            "set_allow_tf32_cublas expects a bool, but got %s"
            % type(value).__name__
        )
    enabled = value
    tier = _cuda_runtime().matmul_refinement if domain == "matmul" else "high"
    _set_precision_tier(domain, tier if enabled else "highest")
    return enabled


def _set_precision_tier(domain, tier):
    from ....transaction import current_transaction
    state = _cuda_runtime()
    field = _PRECISION_FIELDS[domain]
    transaction = current_transaction()
    if transaction is None:
        setattr(state, field, tier)
    else:
        transaction.mutate_attr(state, field, tier)
    if domain == "matmul" and tier != "highest":
        if transaction is None:
            state.matmul_refinement = tier
        else:
            transaction.mutate_attr(state, "matmul_refinement", tier)


def _tf32_to_precision(enabled):
    return "tf32" if enabled else "ieee"


def _precision_to_tf32(value, where):
    if not isinstance(value, str):
        raise TypeError("%s.fp32_precision must be a string, not %s"
                        % (where, type(value).__name__))
    text = value.lower()
    if text not in _FP32_PRECISIONS:
        raise ValueError(
            "%s.fp32_precision does not support %r on Jittor; supported "
            "values are %s. torch also accepts 'bf16' and 'none', which would "
            "need a separate bf16-accumulate mode and a per-op override that "
            "Jittor does not have -- accepting them here would silently mean "
            "something else."
            % (where, value, " and ".join(repr(p) for p in _FP32_PRECISIONS)))
    return text == "tf32"


class _PrecisionBackend(object):
    """``<backend>.fp32_precision`` as a view of the domain's flag.

    ``torch.backends.cudnn.conv`` and ``.rnn`` are two of these. They used to
    be instances of a class whose ``fp32_precision`` was the class attribute
    ``"ieee"``: reading it never reported tf32 being on, and writing it only
    shadowed the attribute on the instance.
    """

    __slots__ = ("_domain", "_label")

    def __init__(self, domain, label):
        object.__setattr__(self, "_domain", domain)
        object.__setattr__(self, "_label", label)

    @property
    def fp32_precision(self):
        return _tf32_to_precision(_tf32_get(self._domain))

    @fp32_precision.setter
    def fp32_precision(self, value):
        _tf32_set(self._domain, _precision_to_tf32(value, self._label))

    def __repr__(self):
        return "<%s fp32_precision=%r>" % (self._label, self.fp32_precision)


def _cuda_target():
    return get_install_context(jt).target_namespace


from ...context import InstallContext as _InstallContext
_CUDA_CONTEXT_ATTR = _InstallContext.CONTEXT_ATTR
_CUDA_RT_CACHE = (None, None, None)


def _clear_cuda_runtime_cache():
    global _CUDA_RT_CACHE
    _CUDA_RT_CACHE = (None, None, None)


def _cuda_runtime():
    global _CUDA_RT_CACHE
    target, ctx, rt = _CUDA_RT_CACHE
    if target is not None and target.__dict__.get(_CUDA_CONTEXT_ATTR) is ctx:
        return rt
    ctx = get_install_context(jt)
    rt = ctx.state["cuda_runtime"]
    target = ctx.target_namespace
    if target.__dict__.get(_CUDA_CONTEXT_ATTR) is ctx:
        _CUDA_RT_CACHE = (target, ctx, rt)
    return rt


class CudaRuntimeState:
    """Mutable CUDA facade state owned by one frontend installation."""

    #: Fields the native frontend scope reads as float32 precision tiers. It
    #: caches them per frontend type (py_tensor_frontend.cc, apply_policy), so
    #: every assignment -- direct, through a transaction, or its rollback --
    #: has to tell it to read them again.
    _NATIVE_POLICY_FIELDS = frozenset(("matmul_precision", "cudnn_precision"))

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
        if name in self._NATIVE_POLICY_FIELDS:
            jt.core._invalidate_frontend_policies()

    def __init__(self):
        import os
        self.stream_state = threading.local()
        #: One logical default stream per device ordinal (see _device_stream).
        self.device_default_streams = {}
        #: Sampled live-byte high-water mark per device ordinal.
        self.device_mem_peak = {}
        self.nvtx_state = threading.local()
        self.nvtx_handles = itertools.count(1)
        self.native_nvtx = [None]
        self.math_sdp_allow_fp16_bf16_reduction = False
        self.matmul_precision = "highest"
        self.cudnn_precision = "high"
        self.matmul_refinement = "high"
        self.empty_cache_mode = str(os.environ.get(
            "JITTOR_TORCH_CUDA_EMPTY_CACHE", "device")).strip().lower()


def _identity(value):
    return value


class CUDAGraph:
    """Annotation placeholder; graph capture and replay are unsupported."""


class _CUDAGraphContext:
    """Annotation boundary for torch.cuda.graph. There is no eager fallback."""

    def __init__(self, cuda_graph, pool=None, stream=None, capture_error_mode="global"):
        raise NotImplementedError(
            "torch.cuda.graph requires explicit CUDA graph capture, which is unsupported"
        )


# torch.OutOfMemoryError is jittor's own error for a refused device
# allocation, so ``except torch.cuda.OutOfMemoryError`` catches what the
# allocator raises and the traceback still names jittor.
OutOfMemoryError = jt.JittorOutOfMemoryError

def _cuda_visible_devices_empty():
    import os as _os_cuda
    _cvd = _os_cuda.environ.get("CUDA_VISIBLE_DEVICES", None)
    return _cvd is not None and _cvd.strip() == ""


def is_available():
    try:
        if _cuda_visible_devices_empty():
            return False
        return bool(getattr(jt, "has_cuda", 0)) or bool(getattr(jt.compiler, "has_cuda", 0)) \
            or bool(getattr(jt.compiler, "has_acl", 0))
    except EXPECTED as exc:
        swallowed("torch/installers/cuda/api.py is_available: if _cuda_visible_devices_empty():", exc)
        return False


def device_count():
    if not is_available():
        return 0
    # Every visible device is usable from this process now, so the
    # runtime's own count is the answer; it already honours
    # CUDA_VISIBLE_DEVICES.
    try:
        n = int(jt.get_device_count())
        if n > 0:
            return n
    except EXPECTED as exc:
        swallowed("torch/installers/cuda/api.py device_count: "
                  "n = int(jt.get_device_count())", exc,
                  "falling back to counting CUDA_VISIBLE_DEVICES")
    try:
        import os as _os_cuda
        _cvd = _os_cuda.environ.get("CUDA_VISIBLE_DEVICES", None)
        if _cvd is not None:
            return len([_d for _d in _cvd.split(",") if _d.strip()])
    except EXPECTED as exc:
        swallowed("torch/installers/cuda/api.py device_count: import os as _os_cuda", exc)
    return 1


def current_device():
    if _cuda_state.error:
        raise RuntimeError(_cuda_state.error)
    try:
        d = int(jt.current_device())
    except EXPECTED as exc:
        swallowed("torch/installers/cuda/api.py current_device: "
                  "d = int(jt.current_device())", exc,
                  "reporting device 0, which is wrong on any other device")
        d = -1
    return d if d >= 0 else 0


def set_device(device):
    """Select a CUDA device. Explicit None and unspecified indices are no-ops."""
    if device is None:
        return None
    if isinstance(device, bool):
        raise RuntimeError("invalid argument to setDevice")
    if isinstance(device, int):
        if device < 0:
            return None
        index = device
    elif isinstance(device, (str, device_type)):
        if isinstance(device, str):
            _, sep, suffix = device.partition(":")
            if sep and (not suffix.isascii() or not suffix.isdigit()
                        or (len(suffix) > 1 and suffix.startswith("0"))):
                raise RuntimeError(f"Invalid device string: {device!r}")
        parsed = device_type(device)
        if parsed.type not in ("cuda", "npu"):
            raise ValueError(f"Expected a cuda device, but got: {device}")
        index = parsed.index
        if index is None:
            return None
    else:
        raise ValueError("Expected a torch.device with a specified index or an integer, "
                         f"but got:{device}")
    _cuda_state.check()
    # An ordinal beyond the visible devices is refused rather than delegated:
    # `jt.set_device` accepts one without a word on a build without an
    # accelerator (the core's own refusal is only asserted where a device
    # exists -- tests/runtime/test_runtime_device_state.py returns early
    # otherwise), so `torch.cuda.set_device(device_count() + 8)` reported
    # success and moved nothing. Device 0 stays accepted because it is the
    # ambient default even with no accelerator visible, which is the other half
    # of the same contract (`test_set_device_zero_is_accepted`).
    visible = device_count()
    if index >= max(1, visible):
        raise RuntimeError(
            "Invalid device ordinal: torch.cuda.set_device(%r) names device %d, "
            "but this build sees %d device(s)" % (device, index, visible))
    try:
        jt.set_device(int(index))
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise RuntimeError(
            "torch.cuda.set_device(%r): %s" % (device, error))
    get_install_context(jt).state["cuda_device_selected"] = True
    return None


class _CudaDeviceContext:
    """``with torch.cuda.device(i):`` -- i is current inside the block."""
    def __init__(self, device=None):
        self.device = device
        self.idx = None if _device_is_cpu(device) else _cuda_index_of(device)
        self.prev_idx = -1
    def __enter__(self):
        if self.idx is not None and self.idx >= 0:
            self.prev_idx = current_device()
            if self.prev_idx != self.idx:
                set_device(self.idx)
        return self
    def __exit__(self, *exc):
        if self.prev_idx >= 0 and self.prev_idx != current_device():
            set_device(self.prev_idx)
        self.prev_idx = -1
        return False


class _CudaDeviceOf(_CudaDeviceContext):
    """``with torch.cuda.device_of(tensor):`` -- the tensor's own device."""
    def __init__(self, tensor):
        idx = None
        if isinstance(tensor, jt.Var):
            try:
                got = int(tensor.device_id)
            except EXPECTED as exc:
                swallowed("torch/installers/cuda/api.py device_of: "
                          "got = int(tensor.device_id)", exc,
                          "the context will not switch device")
                got = -1
            if got >= 0:
                idx = got
        super().__init__(idx)


def _empty_cache():
    mode = _cuda_runtime().empty_cache_mode
    if mode in ("device", "", "1", "true", "yes", "on", "gc", "sync", "full"):
        if jt.has_cuda and not jt.compiler.has_acl:
            from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import clear_gated_weight_cache
            clear_gated_weight_cache()
    if mode == "device":
        # Large CPU staging pools can retain an entire checkpoint in pinned
        # memory. Reclaim those too at explicit release boundaries, without
        # destroying small reusable host caches in the inference hot path.
        if jt.core.device_memory_reserved(-1) - jt.core.device_memory_used(-1) >= 1 << 30:
            jt.gc()
        else:
            jt.core._empty_device_cache()
    elif mode in ("", "1", "true", "yes", "on", "gc"):
        jt.gc()
    elif mode in ("sync", "full"):
        jt.sync_all(True)
        jt.gc()


def _device_name(device=None, *a, **k):
    index = _validate_cuda_query_ordinal(device)
    if getattr(jt.compiler, "has_acl", 0):
        return "Ascend910B/NPU"
    return _cuda_device_name(index)


class _CudaTypedTensorMeta(type):
    def __instancecheck__(cls, obj):
        base_type = getattr(_cuda_target(), cls._tensor_name)
        return isinstance(obj, base_type) and bool(getattr(obj, "is_cuda", False))

    def __call__(cls, *args, **kwargs):
        if not _cuda_target().cuda.is_available():
            raise RuntimeError("CUDA is not available")
        return getattr(_cuda_target(), cls._tensor_name)(*args, **kwargs).cuda()


_CUDA_TENSOR_TYPES = {
    # ``__module__`` is "torch.cuda", where these are published and where
    # torch reports them from -- not this file, which is an implementation
    # detail nothing outside should have to know the name of.
    name: _CudaTypedTensorMeta(name, (), {
        "_tensor_name": name, "__module__": "torch.cuda",
    })
    for name in (
        "FloatTensor", "DoubleTensor", "HalfTensor", "BFloat16Tensor",
        "LongTensor", "IntTensor", "ShortTensor", "CharTensor",
        "ByteTensor", "BoolTensor",
        "ComplexFloatTensor", "ComplexDoubleTensor",
    )
}
globals().update(_CUDA_TENSOR_TYPES)


device_type = device


def _has_native_cuda_device(index):
    _cuda_state.check()
    if index is None or index < 0:
        return False
    try:
        return bool(is_available()) and int(index) < int(device_count())
    except EXPECTED as exc:
        swallowed("torch/installers/cuda/api.py _has_native_cuda_device", exc)
        return False


_HAS_PENDING_GRAPH = getattr(jt.core, "_has_pending_graph", None)
_CUDA_USER_STREAM_WAIT_STREAM = getattr(jt.core, "_cuda_user_stream_wait_stream", None)
_CUDA_USER_STREAM_SET_CURRENT = getattr(jt.core, "_cuda_user_stream_set_current", None)


def _flush_lazy_ops_async():
    if _HAS_PENDING_GRAPH is not None and not _HAS_PENDING_GRAPH():
        return
    jt.sync_all(False)


def _sync_native_active_stream(index, stream):
    if _CUDA_USER_STREAM_SET_CURRENT is None or not _has_native_cuda_device(index):
        return
    handle = int(getattr(stream, "cuda_stream", 0) or 0) if stream is not None else 0
    _CUDA_USER_STREAM_SET_CURRENT(int(index), handle)


def _stream_priority_range(index):
    key = ("stream_priority", index)
    if key not in _cuda_props_cache:
        driver, ctypes = _cuda_driver()
        if driver is None:
            raise RuntimeError("Cannot query CUDA stream priority range")
        least, greatest = ctypes.c_int(), ctypes.c_int()
        with _CudaDeviceContext(index):
            status = driver.cuCtxGetStreamPriorityRange(
                ctypes.byref(least), ctypes.byref(greatest))
        if status:
            raise RuntimeError(f"cuCtxGetStreamPriorityRange failed with status {status}")
        # PyTorch 2.11's c10::cuda::CUDAStream pool exposes at most four
        # priority levels, even on drivers advertising a wider range.
        _cuda_props_cache[key] = (least.value, max(-3, greatest.value))
    return _cuda_props_cache[key]


class _Stream:
    def __init__(self, device=None, priority=0, _is_default=False, *a, **k):
        self.cuda_stream = 0
        self._owned = False
        self.priority = operator.index(priority)
        _cuda_state.check()
        if device is None:
            dev_idx = int(current_device())
        elif isinstance(device, bool):
            raise RuntimeError("invalid argument to exchangeDevice")
        elif isinstance(device, int):
            dev_idx = int(current_device()) if device < 0 else int(device)
        else:
            parsed = device_type(device)
            if getattr(parsed, "type", "cuda") not in ("cuda", "npu"):
                raise ValueError(f"Expected a cuda device, but got: {parsed}")
            raw_idx = getattr(parsed, "index", None)
            dev_idx = int(raw_idx) if (raw_idx is not None and raw_idx >= 0) else int(current_device())
        if not _is_default and dev_idx >= max(1, int(device_count())):
            raise RuntimeError("CUDA error: invalid device ordinal")
        self._device_idx = dev_idx
        self.device = device_type("cuda", dev_idx)
        if not _is_default and _has_native_cuda_device(dev_idx):
            create_fn = getattr(jt.core, "_cuda_user_stream_create", None)
            if callable(create_fn):
                self.cuda_stream = int(create_fn(dev_idx))
                self._owned = self.cuda_stream != 0
                if self.priority and self._owned and "cuda" in jt.core.registered_backends():
                    least, greatest = _stream_priority_range(dev_idx)
                    self.priority = max(greatest, min(least, self.priority))

    def _device_index(self):
        idx = getattr(self, "_device_idx", None)
        if idx is not None and idx >= 0:
            return int(idx)
        dev_idx = getattr(self.device, "index", None)
        return int(dev_idx) if (dev_idx is not None and dev_idx >= 0) else int(current_device())

    def __del__(self):
        if not _cuda_state.error and getattr(self, "_owned", False) and getattr(self, "cuda_stream", 0):
            handle = self.cuda_stream
            self.cuda_stream = 0
            self._owned = False
            try:
                destroy_fn = getattr(jt.core, "_cuda_user_stream_destroy", None)
                if callable(destroy_fn):
                    destroy_fn(self._device_index(), handle)
            except EXPECTED as exc:
                swallowed("torch/installers/cuda/api.py _Stream.__del__", exc)

    def __enter__(self):
        # A stream can be re-entered and shared by multiple threads.
        state = _cuda_runtime().stream_state
        if not hasattr(state, "contexts"):
            state.contexts = []
        ctx = _StreamContext(self)
        ctx.__enter__()
        state.contexts.append(ctx)
        return self

    def __exit__(self, *exc):
        return _cuda_runtime().stream_state.contexts.pop().__exit__(*exc)

    def synchronize(self):
        dev_idx = self._device_index()
        if _has_native_cuda_device(dev_idx):
            _flush_lazy_ops_async()
            sync_fn = getattr(jt.core, "_cuda_user_stream_synchronize", None)
            if callable(sync_fn):
                sync_fn(dev_idx, int(self.cuda_stream))
                return None
        jt.sync_all(True)
        return None

    def wait_stream(self, stream):
        if not isinstance(stream, _Stream):
            return self.wait_event(stream.record_event())
        dst_dev = self._device_index()
        src_dev = stream._device_index()
        dst_handle = int(self.cuda_stream)
        src_handle = int(stream.cuda_stream)
        if stream is self or (src_dev == dst_dev and src_handle == dst_handle):
            return None
        if _CUDA_USER_STREAM_WAIT_STREAM is not None and _has_native_cuda_device(src_dev) and _has_native_cuda_device(dst_dev):
            _flush_lazy_ops_async()
            if _CUDA_USER_STREAM_WAIT_STREAM(dst_dev, dst_handle, src_dev, src_handle):
                return None
        self.wait_event(stream.record_event(), _flush=False)
        return None

    def wait_event(self, event, _flush=True):
        if not isinstance(event, _Event):
            return event.wait(self)
        handle = int(getattr(event, "_handle", 0) or 0)
        ev_dev = getattr(event, "_device_index", None)
        dev_idx = self._device_index()
        if handle and ev_dev is not None and _has_native_cuda_device(dev_idx):
            wait_fn = getattr(jt.core, "_cuda_user_stream_wait_event", None)
            if callable(wait_fn):
                if _flush:
                    _flush_lazy_ops_async()
                wait_fn(dev_idx, int(self.cuda_stream), int(ev_dev), handle)
        return None

    def record_event(self, event=None):
        if event is None:
            event = _Event()
        elif not isinstance(event, _Event):
            if not hasattr(event, "record"):
                raise AttributeError(f"'{type(event).__name__}' object has no attribute 'record'")
            raise TypeError("record_event expects a torch.cuda.Event or None")
        event.record(self)
        return event

    def query(self):
        dev_idx = self._device_index()
        if _has_native_cuda_device(dev_idx):
            _flush_lazy_ops_async()
            query_fn = getattr(jt.core, "_cuda_user_stream_query", None)
            if callable(query_fn):
                return bool(query_fn(dev_idx, int(self.cuda_stream)))
        return True


class _ExternalStream(_Stream):
    """Borrow a live cudaStream_t. Its owner must keep it alive on this device."""

    def __init__(self, stream_ptr, device=None, **kwargs):
        # Bypass _Stream.__init__: constructing a view must never allocate a stream.
        self._owned = False
        if isinstance(stream_ptr, bool) or not isinstance(stream_ptr, int):
            raise TypeError("stream_ptr must be an integer CUDA stream handle")
        # Core uses zero to clear the user stream and resume compute on PTDS.
        if not 0 < stream_ptr < 1 << 64:
            raise ValueError("stream_ptr must be a nonzero unsigned 64-bit handle")
        if operator.index(kwargs.pop("priority", 0)) != 0:
            raise ValueError("Cannot set priority on an external CUDA stream")
        if kwargs:
            raise TypeError(f"Unexpected ExternalStream argument: {next(iter(kwargs))}")
        if device is not None and (isinstance(device, bool) or not isinstance(device, int)):
            device = device_type(device)
            if device.type != "cuda":
                raise ValueError(f"Expected a cuda device, got {device}")
        _cuda_state.check()
        if "cuda" not in jt.core.registered_backends() or not is_available():
            raise RuntimeError("ExternalStream requires a CUDA backend")
        index = _cuda_device_index(device)
        # backend_streams.cc stores active ordinals in a 64-bit thread-local mask.
        if not 0 <= index < min(64, jt.core.backend_device_count("cuda")):
            raise ValueError(f"CUDA device index {index} is out of range")
        for hook in ("stream_set_current", "stream_get_current", "stream_query",
                     "stream_synchronize", "stream_wait_event", "event_create",
                     "event_record", "event_destroy"):
            if not callable(getattr(jt.core, "_cuda_user_" + hook, None)):
                raise RuntimeError(f"ExternalStream requires CUDA {hook} support")
        assert_primary_stream = getattr(jt.core, "_cuda_assert_primary_stream", None)
        if not callable(assert_primary_stream):
            raise RuntimeError(
                "ExternalStream requires CUDA primary-context stream validation support"
            )
        assert_primary_stream(index, int(stream_ptr))
        # Merely storing the ordinal needs no device switch.
        self._device_idx = index
        self.device = device_type("cuda", index)
        self.cuda_stream = int(stream_ptr)
        self.priority = 0

    @property
    def _as_parameter_(self):
        import ctypes
        return ctypes.c_void_p(self.cuda_stream)

    def __cuda_stream__(self):
        return (0, self.cuda_stream)


def _event_flag(value):
    value = operator.index(value)
    if not 0 <= value <= 255:
        raise OverflowError("unsigned byte integer out of range")
    return bool(value)


class _Event:
    """torch.cuda.Event backed by native CUDA events when CUDA is available."""

    def __init__(self, enable_timing=False, blocking=False,
                 interprocess=False, external=False):
        self.enable_timing = _event_flag(enable_timing)
        self.blocking = _event_flag(blocking)
        self.interprocess = _event_flag(interprocess)
        self.external = _event_flag(external)
        self._handle = 0
        self._device_index = None
        self._recorded = False
        self._time = None

    @property
    def cuda_event(self):
        return int(self._handle)

    def __del__(self):
        handle = getattr(self, "_handle", 0)
        dev_idx = getattr(self, "_device_index", None)
        if not _cuda_state.error and handle and dev_idx is not None:
            self._handle = 0
            try:
                destroy_fn = getattr(jt.core, "_cuda_user_event_destroy", None)
                if callable(destroy_fn):
                    destroy_fn(int(dev_idx), int(handle))
            except EXPECTED as exc:
                swallowed("torch/installers/cuda/api.py _Event.__del__", exc)

    def record(self, stream=None):
        if stream is None:
            stream = _current_stream()
        elif not isinstance(stream, _Stream):
            raise RuntimeError("expected stream to be a torch.Stream or torch.cuda.Stream object")
        dev_idx = stream._device_index()
        if _has_native_cuda_device(dev_idx) and not (jt.compiler.has_acl and int(stream.cuda_stream) == 0):
            create_fn = getattr(jt.core, "_cuda_user_event_create", None)
            record_fn = getattr(jt.core, "_cuda_user_event_record", None)
            if callable(create_fn) and callable(record_fn):
                _flush_lazy_ops_async()
                if self._handle == 0:
                    self._handle = int(create_fn(dev_idx, self.enable_timing))
                    self._device_index = dev_idx
                elif self._device_index != dev_idx:
                    raise RuntimeError(
                        f"Event on device {self._device_index} cannot be recorded on "
                        f"stream on device {dev_idx}"
                    )
                record_fn(int(self._device_index), int(self._handle), dev_idx, int(stream.cuda_stream))
                self._recorded = True
                return None
        import time as _time_event
        jt.sync_all(True)
        self._time = _time_event.perf_counter()
        self._device_index = dev_idx
        self._recorded = True
        return None

    def synchronize(self):
        if not self._recorded:
            return None
        _cuda_state.check()
        if self._handle and self._device_index is not None:
            sync_fn = getattr(jt.core, "_cuda_user_event_synchronize", None)
            if callable(sync_fn):
                sync_fn(int(self._device_index), int(self._handle))
                return None
        jt.sync_all(True)
        return None

    def query(self):
        if not self._recorded:
            return True
        _cuda_state.check()
        if self._handle and self._device_index is not None:
            query_fn = getattr(jt.core, "_cuda_user_event_query", None)
            if callable(query_fn):
                return bool(query_fn(int(self._device_index), int(self._handle)))
        return self._time is not None

    def wait(self, stream=None):
        if stream is None:
            stream = _current_stream()
        elif not isinstance(stream, _Stream):
            raise RuntimeError("expected stream to be a torch.Stream or torch.cuda.Stream object")
        stream.wait_event(self)
        return None

    def elapsed_time(self, end_event):
        if not self.enable_timing or not getattr(end_event, "enable_timing", False):
            raise RuntimeError(
                "Both events must be created with enable_timing=True to "
                "call elapsed_time()")
        if not self._recorded or not getattr(end_event, "_recorded", False):
            raise RuntimeError(
                "elapsed_time() needs both events to have been recorded")
        _cuda_state.check()
        end_handle = int(getattr(end_event, "_handle", 0) or 0)
        end_dev = getattr(end_event, "_device_index", None)
        if self._handle and end_handle and self._device_index is not None and end_dev is not None:
            elapsed_fn = getattr(jt.core, "_cuda_user_event_elapsed_time", None)
            if callable(elapsed_fn):
                return float(elapsed_fn(int(self._device_index), int(self._handle), int(end_dev), end_handle))
        if self._time is None or getattr(end_event, "_time", None) is None:
            raise RuntimeError(
                "elapsed_time() needs both events to have been recorded")
        return (end_event._time - self._time) * 1000.0


def _device_stream(device, attribute):
    """One logical default stream per device, created on first use."""
    index = _cuda_device_index(device)
    table = getattr(_cuda_runtime(), attribute)
    stream = table.get(index)
    if stream is None:
        stream = _Stream(device=index, _is_default=True)
        table[index] = stream
    return stream


def _thread_stream_map():
    state = _cuda_runtime().stream_state
    by_device = getattr(state, "by_device", None)
    if by_device is None:
        by_device = {}
        state.by_device = by_device
    return by_device


def _current_stream(device=None):
    if device is None:
        index = current_device()
    else:
        _cuda_state.check()
        index = _cuda_device_index(device)
    rt = _cuda_runtime()
    by_device = getattr(rt.stream_state, "by_device", None)
    if by_device is not None:
        current = by_device.get(index)
        if current is not None:
            return current
    table = rt.device_default_streams
    stream = table.get(index)
    if stream is None:
        stream = _Stream(device=index, _is_default=True)
        table[index] = stream
    return stream


def _set_stream(stream):
    if stream is None:
        return None
    if not isinstance(stream, _Stream):
        raise TypeError("set_stream expects a torch.cuda.Stream or None")
    index = stream._device_index()
    cur_dev = current_device()
    by_dev = _thread_stream_map()
    prev = by_dev.get(index)
    if prev is None:
        prev = _device_stream(index, "device_default_streams")
    if index == cur_dev and (prev is stream or int(prev.cuda_stream) == int(stream.cuda_stream)):
        by_dev[index] = stream
        return None
    if _has_native_cuda_device(index):
        _flush_lazy_ops_async()
    if index != cur_dev:
        set_device(index)
    by_dev[index] = stream
    _sync_native_active_stream(index, stream)
    return None


class _StreamContext:
    """``with torch.cuda.stream(s):`` -- restores both source and target device streams."""
    __slots__ = (
        "stream", "src_prev_stream", "dst_prev_stream",
        "previous_index", "target_index", "_noop", "_native_target",
    )

    def __init__(self, stream):
        if stream is not None and not isinstance(stream, _Stream):
            raise TypeError("stream expects a torch.cuda.Stream or None")
        self.stream = stream
        self.src_prev_stream = None
        self.dst_prev_stream = None
        self.previous_index = -1
        self.target_index = -1
        self._noop = False
        self._native_target = False

    def __enter__(self):
        stream = self.stream
        if stream is not None:
            prev_idx = current_device()
            self.previous_index = prev_idx
            rt = _cuda_runtime()
            state = rt.stream_state
            by_dev = getattr(state, "by_device", None)
            if by_dev is None:
                by_dev = {}
                state.by_device = by_dev
            src_prev = by_dev.get(prev_idx)
            if src_prev is None:
                table = rt.device_default_streams
                src_prev = table.get(prev_idx)
                if src_prev is None:
                    src_prev = _Stream(device=prev_idx, _is_default=True)
                    table[prev_idx] = src_prev
            self.src_prev_stream = src_prev
            tgt_idx = stream._device_index()
            self.target_index = tgt_idx
            if tgt_idx == prev_idx:
                self.dst_prev_stream = None
                native_ok = _has_native_cuda_device(tgt_idx)
                self._native_target = native_ok
                if stream is src_prev:
                    self._noop = True
                    return self
                self._noop = False
                new_h = int(stream.cuda_stream)
                if new_h == int(src_prev.cuda_stream):
                    by_dev[tgt_idx] = stream
                    return self
                if native_ok:
                    if _HAS_PENDING_GRAPH is None or _HAS_PENDING_GRAPH():
                        _flush_lazy_ops_async()
                    if _CUDA_USER_STREAM_SET_CURRENT is not None:
                        _CUDA_USER_STREAM_SET_CURRENT(tgt_idx, new_h)
                by_dev[tgt_idx] = stream
                return self
            self._noop = False
            if _has_native_cuda_device(prev_idx):
                _flush_lazy_ops_async()
            set_device(tgt_idx)
            self.dst_prev_stream = _current_stream(tgt_idx)
            _set_stream(stream)
            self._native_target = _has_native_cuda_device(tgt_idx)
        return self

    def __exit__(self, *exc):
        if self.stream is not None:
            prev_idx = self.previous_index
            tgt_idx = self.target_index
            src_prev = self.src_prev_stream
            if self._noop:
                self._noop = False
                if (prev_idx >= 0
                        and current_device() == prev_idx
                        and _current_stream(prev_idx) is src_prev):
                    self.src_prev_stream = None
                    self.previous_index = -1
                    self.target_index = -1
                    return False
            dst_prev = self.dst_prev_stream
            if tgt_idx == prev_idx and dst_prev is None and prev_idx >= 0 and src_prev is not None:
                cur_dev = current_device()
                if cur_dev == prev_idx:
                    by_dev = _thread_stream_map()
                    cur_on_prev = by_dev.get(prev_idx)
                    prev_h = int(src_prev.cuda_stream)
                    cur_h = int(cur_on_prev.cuda_stream) if cur_on_prev is not None else 0
                    restore_native = cur_h != prev_h and self._native_target
                    try:
                        if restore_native:
                            _flush_lazy_ops_async()
                    finally:
                        # A failed graph must not leave the context's stream active.
                        if restore_native and _CUDA_USER_STREAM_SET_CURRENT is not None:
                            _CUDA_USER_STREAM_SET_CURRENT(prev_idx, prev_h)
                        by_dev[prev_idx] = src_prev
                        self.src_prev_stream = None
                        self.previous_index = -1
                        self.target_index = -1
                    return False
            cur_on_prev = _current_stream(prev_idx) if prev_idx >= 0 else None
            same_native = (
                tgt_idx == prev_idx
                and src_prev is not None
                and cur_on_prev is not None
                and current_device() == prev_idx
                and int(cur_on_prev.cuda_stream) == int(src_prev.cuda_stream)
            )
            try:
                if not same_native and _has_native_cuda_device(tgt_idx):
                    _flush_lazy_ops_async()
            finally:
                if src_prev is not None and prev_idx >= 0:
                    _thread_stream_map()[prev_idx] = src_prev
                    if not same_native:
                        _sync_native_active_stream(prev_idx, src_prev)
                if dst_prev is not None and tgt_idx >= 0:
                    _thread_stream_map()[tgt_idx] = dst_prev
                    _sync_native_active_stream(tgt_idx, dst_prev)
                if prev_idx >= 0 and prev_idx != current_device():
                    set_device(prev_idx)
                self.src_prev_stream = None
                self.dst_prev_stream = None
                self.previous_index = -1
                self.target_index = -1
        return False


def _load_native_nvtx(rt=None):
    if rt is None:
        rt = _cuda_runtime()
    nv = rt.native_nvtx[0]
    if nv is False:
        return None
    if nv is None:
        try:
            from jittor.tools import nvtx as native_nvtx
            rt.native_nvtx[0] = native_nvtx
            nv = native_nvtx
        except (ImportError, OSError, RuntimeError):
            rt.native_nvtx[0] = False
            return None
    return nv or None


def _nvtx_stack(rt=None):
    if rt is None:
        rt = _cuda_runtime()
    state = rt.nvtx_state
    stack = getattr(state, "stack", None)
    if stack is None:
        stack = []
        state.stack = stack
    return stack


_NVTX_RANGE_PUSH_FAST = getattr(jt.core, "_nvtx_range_push_fast", None)
_NVTX_RANGE_POP_FAST = getattr(jt.core, "_nvtx_range_pop_fast", None)


def _nvtx_message(msg):
    # The NVTX char* binding accepts strings, byte strings and a null pointer.
    if isinstance(msg, str):
        return msg
    if msg is None:
        return ""
    if isinstance(msg, bytes):
        return msg.decode("utf-8", "replace")
    raise TypeError("NVTX message must be a string")


def _nvtx_range_push(msg):
    msg = _nvtx_message(msg)
    if _NVTX_RANGE_PUSH_FAST is not None:
        return int(_NVTX_RANGE_PUSH_FAST(msg))
    rt = _cuda_runtime()
    stack = _nvtx_stack(rt)
    stack.append(msg)
    native_nvtx = _load_native_nvtx(rt)
    if native_nvtx is not None:
        native_nvtx.nvtxRangePushA(msg.encode("utf-8"))
    return len(stack) - 1


def _nvtx_range_pop():
    if _NVTX_RANGE_POP_FAST is not None:
        return int(_NVTX_RANGE_POP_FAST())
    rt = _cuda_runtime()
    stack = _nvtx_stack(rt)
    depth = len(stack) - 1
    if stack:
        stack.pop()
    native_nvtx = _load_native_nvtx(rt)
    if native_nvtx is not None:
        native_nvtx.nvtxRangePop()
    return depth


def _nvtx_mark(msg):
    _nvtx_message(msg)
    return None


def _nvtx_range_start(msg):
    _nvtx_message(msg)
    return next(_cuda_runtime().nvtx_handles)


def _nvtx_range_end(range_id):
    if not 0 <= operator.index(range_id) < 1 << 64:
        raise TypeError("NVTX range_id must be an unsigned 64-bit integer")
    return None


@contextlib.contextmanager
def _nvtx_range(msg, *args, **kwargs):
    _nvtx_range_push(msg.format(*args, **kwargs))
    try:
        yield
    finally:
        _nvtx_range_pop()


def _mem_device_key(device=None):
    """The ordinal a memory query is about, or -1 for the host pools."""
    if not jt.flags.use_cuda:
        return -1
    if device is not None and _device_is_cpu(device):
        return -1
    try:
        return _validate_cuda_query_ordinal(device)
    except AssertionError as exc:
        raise RuntimeError(str(exc)) from None


def _mem_bytes(index, reserved=False):
    """Live (or pool-held) bytes on one device, from jittor's own accounting.

    ``MemInfo.total_cuda_used`` sums *every* device's pool, so the whole family
    answered the same process-wide number whatever ordinal it was handed:
    with 256 MiB allocated on cuda:1, ``memory_allocated(0)`` also said
    256 MiB. ``jt.core.device_memory_used``/``_reserved`` are per ordinal.
    """
    if not jt.flags.use_cuda and index < 0:
        return 0
    try:
        reader = jt.core.device_memory_reserved if reserved else jt.core.device_memory_used
        return int(reader(int(index)))
    except EXPECTED as exc:
        swallowed("torch/installers/cuda/api.py _mem_bytes: jt.core.device_memory_*", exc,
                  "falling back to the process-wide total, which is not per device")
        try:
            mi = jt.get_mem_info()
            return int(mi.total_cuda_used if index >= 0 else mi.total_cpu_used)
        except EXPECTED as inner:
            swallowed("torch/installers/cuda/api.py _mem_bytes: mi = jt.get_mem_info()", inner)
            return 0


def _mem_sample(index, value):
    """Record ``value`` against ``index``'s high-water mark and return it."""
    peaks = _cuda_runtime().device_mem_peak
    if value > peaks.get(index, 0):
        peaks[index] = value
    return value


def _mem_used(device=None, *a, **k):
    index = _mem_device_key(device)
    return _mem_sample(index, _mem_bytes(index))


def _mem_reserved(device=None, *a, **k):
    index = _mem_device_key(device)
    _mem_sample(index, _mem_bytes(index))
    return _mem_bytes(index, reserved=True)


def _native_peak(index):
    """The pools' own high-water mark for one device (or host for -1)."""
    return int(jt.core.device_memory_peak(int(index)))


def _mem_max(device=None, *a, **k):
    index = _mem_device_key(device)
    sampled = _mem_sample(index, _mem_bytes(index))
    return max(_native_peak(index), _cuda_runtime().device_mem_peak.get(index, sampled))


def _mem_max_reserved(device=None, *a, **k):
    """torch.cuda.max_memory_reserved: the pools' own reserved high-water.

    It used to be the *allocated* high-water under this name, which is
    never more than what the pools reserve -- a reading below
    ``memory_reserved()`` taken a moment earlier.
    """
    index = _mem_device_key(device)
    reserved = _mem_bytes(index, reserved=True)
    if index < 0:
        return reserved
    return max(int(jt.core.device_memory_reserved_peak(int(index))), reserved)


def _mem_summary(device=None, abbreviated=False):
    """torch.cuda.memory_summary: torch's table over jittor's pool statistics,
    titled as jittor's."""
    from jittor.profiling import memory_summary
    index = _mem_device_key(device)
    return memory_summary(index, abbreviated, stats=_api_cuda_memory_stats(device))


def _reset_peak(device=None, *a, **k):
    index = _mem_device_key(device)
    if index >= 0:
        jt.core.reset_device_memory_peak(int(index))
    _cuda_runtime().device_mem_peak[index] = _mem_bytes(index)


def _mem_get_info(device=None):
    return driver_mem_info(_cuda_device_index(device))


class CUDAPluggableAllocator:
    def __init__(self, path_to_so_file, alloc_fn_name, free_fn_name):
        raise NotImplementedError(
            "Jittor does not support PyTorch CUDA pluggable allocators"
        )


class TorchFunctionMode:
    """torch.overrides.TorchFunctionMode -- refused, not faked.

    A mode is supposed to intercept EVERY torch function called inside
    it. Jittor's ops go straight to the C++ core and consult no such
    hook, so entering this used to change nothing at all: a device mode
    or a tracing mode silently observed and rewrote nothing.
    """

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        _unimplemented(
            "torch.overrides.TorchFunctionMode",
            "intercept no torch call at all, so a device/tracing/"
            "logging mode silently observes and rewrites nothing",
            "Jittor ops dispatch in C++ and consult no "
            "__torch_function__ hook.",
            stub_result=self)
        return self

    def __exit__(self, *a):
        return False

    def __torch_function__(self, func, types, args=(), kwargs=None):
        return func(*args, **(kwargs or {}))


#: Per-thread nesting of disabled subclass overrides.
_TORCH_FUNCTION_STATE = threading.local()
_TORCH_DISPATCH_DISABLED_STATE = threading.local()


def _is_torch_dispatch_disabled():
    return getattr(_TORCH_DISPATCH_DISABLED_STATE, "depth", 0) > 0


_SET_TF_DISABLED_DEPTH = getattr(
    getattr(jt, "core", None), "_set_torch_function_disabled_depth", None
)


def _sync_tf_disabled_depth(depth):
    if _SET_TF_DISABLED_DEPTH is not None:
        _SET_TF_DISABLED_DEPTH(depth)


class DisableTorchFunctionSubclass:
    """Temporarily suppress subclass __torch_function__ overrides."""

    def __enter__(self):
        state = _TORCH_FUNCTION_STATE
        depth = getattr(state, "depth", 0) + 1
        state.depth = depth
        _sync_tf_disabled_depth(depth)

    def __exit__(self, exc_type, exc_value, traceback):
        depth = max(0, getattr(_TORCH_FUNCTION_STATE, "depth", 0) - 1)
        _TORCH_FUNCTION_STATE.depth = depth
        _sync_tf_disabled_depth(depth)


class _EnableTorchFunction:
    """Temporarily re-enable __torch_function__ dispatch."""

    def __init__(self):
        self._local = threading.local()

    def __enter__(self):
        local = getattr(self, "_local", None)
        if local is None:
            local = self.__dict__.setdefault("_local", threading.local())
        state = _TORCH_FUNCTION_STATE
        prev = getattr(state, "depth", 0)
        stack = getattr(local, "prev_stack", None)
        if stack is None:
            local.prev_stack = [prev]
        else:
            stack.append(prev)
        state.depth = 0
        _sync_tf_disabled_depth(0)

    def __exit__(self, exc_type, exc_value, traceback):
        local = getattr(self, "_local", None)
        stack = getattr(local, "prev_stack", None) if local is not None else None
        prev = stack.pop() if stack else 0
        _TORCH_FUNCTION_STATE.depth = prev
        _sync_tf_disabled_depth(prev)


class _DisableTorchDispatch:
    """Context manager temporarily disabling ``__torch_dispatch__``."""

    def __enter__(self):
        state = _TORCH_DISPATCH_DISABLED_STATE
        state.depth = getattr(state, "depth", 0) + 1
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        depth = getattr(_TORCH_DISPATCH_DISABLED_STATE, "depth", 0)
        _TORCH_DISPATCH_DISABLED_STATE.depth = max(0, depth - 1)
        return False


class _DisableAutocast:
    """Context manager temporarily disabling CPU and CUDA autocast."""

    def __init__(self):
        self._stack = None

    def __enter__(self):
        import contextlib
        from ...amp import autocast
        stack = contextlib.ExitStack()
        stack.enter_context(autocast("cuda", enabled=False))
        stack.enter_context(autocast("cpu", enabled=False))
        self._stack = stack
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        stack, self._stack = self._stack, None
        if stack is not None:
            return stack.__exit__(exc_type, exc_value, traceback)
        return False


_SUBCLASS_SUPPORT_MOD = None


def _load_subclass_support_mod():
    global _SUBCLASS_SUPPORT_MOD
    from ..tensor import subclass_support as sub_mod
    _SUBCLASS_SUPPORT_MOD = sub_mod
    return sub_mod


def _torch_function_override(tp):
    """The `__torch_function__` that dispatch should call for `tp`, or None.

    None for plain Vars, exact base ``nn.Parameter`` (matching PyTorch 2.11,
    which excludes exact ``Parameter`` from ``__torch_function__`` even if
    ``nn.Parameter.__torch_function__`` is mutated while letting subclasses
    inherit it), while dispatch is disabled on this thread, and for a type
    whose hook is ``torch._C._disabled_torch_function_impl``.
    """
    if tp is jt.Var:
        return None
    tp_dict = tp.__dict__
    if (tp_dict.get("_torch_is_base_parameter", False)
            or getattr(_TORCH_FUNCTION_STATE, "depth", 0)):
        return None
    override = getattr(tp, "__torch_function__", None)
    if override is None or override is _api_c_mod__disabled_torch_function_impl:
        return None
    if tp_dict.get("_frontend_backend") is not None:
        sub_mod = _SUBCLASS_SUPPORT_MOD
        if sub_mod is None:
            sub_mod = _load_subclass_support_mod()
        base_tf = getattr(sub_mod, "_tensor_torch_function", None)
        if base_tf is not None and getattr(override, "__func__", override) is base_tf:
            return None
    return override


def _has_torch_function(relevant_args):
    """Truthfully report whether any element of ``relevant_args`` overrides ``__torch_function__``."""
    try:
        items = tuple(relevant_args)
    except TypeError:
        raise TypeError("expected a sequence") from None
    if getattr(_TORCH_FUNCTION_STATE, "depth", 0):
        return False
    for item in items:
        if _torch_function_override(type(item)) is not None:
            return True
    return False


def _has_torch_function_unary(arg):
    return _torch_function_override(type(arg)) is not None


def _has_torch_function_variadic(*args):
    if getattr(_TORCH_FUNCTION_STATE, "depth", 0):
        return False
    for item in args:
        if _torch_function_override(type(item)) is not None:
            return True
    return False


def _get_overloaded_args(relevant_args):
    if getattr(_TORCH_FUNCTION_STATE, "depth", 0):
        return []
    overloaded_types = set()
    overloaded_args = []
    for arg in relevant_args:
        arg_type = type(arg)
        if (
            arg_type in overloaded_types
            or arg_type.__dict__.get("_torch_is_base_parameter", False)
        ):
            continue
        override = getattr(arg_type, "__torch_function__", None)
        if override is None or override is _api_c_mod__disabled_torch_function_impl:
            continue
        if overloaded_types:
            overloaded_types.add(arg_type)
            index = len(overloaded_args)
            for i, old_arg in enumerate(overloaded_args):
                if issubclass(arg_type, type(old_arg)):
                    index = i
                    break
            overloaded_args.insert(index, arg)
        else:
            overloaded_types = {arg_type}
            overloaded_args = [arg]
    return overloaded_args


def _handle_torch_function(public_api, relevant_args, *args, **kwargs):
    overloaded_args = _get_overloaded_args(relevant_args)
    types = tuple(type(a) for a in overloaded_args)
    for overloaded_arg in overloaded_args:
        torch_func_method = overloaded_arg.__torch_function__
        if (
            hasattr(torch_func_method, "__self__")
            and torch_func_method.__self__ is overloaded_arg
            and torch_func_method is not _api_c_mod__disabled_torch_function_impl
        ):
            warnings.warn(
                "Defining your `__torch_function__ as a plain method is deprecated and "
                "will be an error in future, please define it as a classmethod.",
                DeprecationWarning,
                stacklevel=2,
            )
        result = torch_func_method(public_api, types, args, kwargs)
        if result is not NotImplemented:
            return result
    mod_name = getattr(public_api, "__module__", None)
    fn_name = getattr(public_api, "__name__", repr(public_api))
    func_name = "%s.%s" % (mod_name, fn_name) if mod_name else fn_name
    raise TypeError(
        "no implementation found for '%s' on types that implement "
        "__torch_function__: %s" % (func_name, [type(arg) for arg in overloaded_args])
    )


def _parse_to(*args, **kwargs):
    dev = kwargs.get("device", None)
    dtype_arg = kwargs.get("dtype", None)
    non_blocking = kwargs.get("non_blocking", False)
    for arg in args:
        if isinstance(arg, jt.Var):
            dev = getattr(arg, "device", dev)
            dtype_arg = getattr(arg, "dtype", dtype_arg)
            continue
        if isinstance(arg, dtype) or str(arg).replace("torch.", "") in dtype._registry:
            if dtype_arg is None:
                dtype_arg = arg
            continue
        if isinstance(arg, str) or hasattr(arg, "type"):
            if dev is None:
                dev = arg
            continue
        if arg in getattr(dtype, "_registry", {}).values():
            if dtype_arg is None:
                dtype_arg = arg
    if isinstance(dev, str):
        dev = device(dev)
    elif dev is not None and not isinstance(dev, device):
        dev = device(getattr(dev, "type", dev), getattr(dev, "index", None))
    return dev, dtype_arg, non_blocking, kwargs.get("memory_format", None)


def _native_cudnn():
    return getattr(jt, "cudnn", None)


class _QuantizedBackendModule(_types.ModuleType):
    """Report the absence of native quantized execution engines."""

    @property
    def supported_engines(self):
        # Observers and decomposed operations do not provide a packed backend.
        return []

    @supported_engines.setter
    def supported_engines(self, value):
        raise RuntimeError("Assignment not supported")

    @property
    def engine(self):
        return "none"

    @engine.setter
    def engine(self, value):
        raise RuntimeError(f"Quantized engine {value!r} is not supported by this backend")


class _CudnnBackendModule(_types.ModuleType):
    # `allow_tf32` and `benchmark` are *views* of live runtime state, not static
    # stored attributes, so reading them cannot disagree with native jittor
    # switches (`cudnn.conv.fp32_precision`, `jt.cudnn.get_benchmark()`).
    # Reading goes through __getattribute__ because a module cannot carry a
    # property.
    def __getattribute__(self, name):
        if name == "allow_tf32":
            return _tf32_get("cudnn")
        if name == "benchmark":
            cudnn_mod = _native_cudnn()
            if cudnn_mod is not None and hasattr(cudnn_mod, "get_benchmark"):
                try:
                    return bool(cudnn_mod.get_benchmark() != 0)
                except EXPECTED as exc:
                    swallowed("torch/installers/cuda/api.py cudnn.__getattribute__: "
                              "jt.cudnn.get_benchmark()", exc,
                              "falling back to stored benchmark flag")
            try:
                return bool(super().__getattribute__("_jittor_benchmark"))
            except AttributeError:
                return False
        return super().__getattribute__(name)

    def __setattr__(self, name, value):
        # `benchmark` writes have a side effect on the cuDNN runtime, so the
        # install-time fallback initialization must not call set_benchmark(0)
        # and clobber whatever the process had already chosen. Outside init,
        # update both the fallback attribute (for CPU-only builds without
        # jt.cudnn) and jt.cudnn.set_benchmark.
        if name == "benchmark":
            _require_bool("set_benchmark_cudnn", value)
            flag = value
            super().__setattr__("_jittor_benchmark", flag)
            if not getattr(self, "_jittor_cudnn_init", False):
                try:
                    cudnn_mod = _native_cudnn()
                    if cudnn_mod is not None and hasattr(cudnn_mod, "set_benchmark"):
                        cudnn_mod.set_benchmark(int(flag))
                except EXPECTED as exc:
                    swallowed("torch/installers/cuda/api.py cudnn.__setattr__: "
                              "jt.cudnn.set_benchmark(%r)" % (value,), exc,
                              "cuDNN autotuning stays as it was")
            return None
        if name == "allow_tf32":
            _tf32_set("cudnn", value)
            return None
        if name == "enabled":
            _require_bool("set_enabled_cudnn", value)
        if name == "deterministic":
            _require_bool("set_deterministic_cudnn", value)
        if name == "fp32_precision":
            if not isinstance(value, str):
                raise TypeError("fp32_precision must be a string")
            if value not in ("ieee", "tf32", "none"):
                raise RuntimeError("Unknown precision: %s" % value)
        return super().__setattr__(name, value)


class _MatmulBackend:
    def __init__(self):
        self._allow_fp16_reduced_precision_reduction = True
        self._allow_bf16_reduced_precision_reduction = True

    @staticmethod
    def _reduced_precision_value(name, value):
        if isinstance(value, bool):
            return value
        if not isinstance(value, (tuple, list)):
            raise TypeError(
                "%s expects a bool or a tuple/list of bools, but got %s"
                % (name, type(value)))
        if not value:
            raise TypeError("%s expects at least one boolean argument" % name)
        if len(value) > 2:
            raise TypeError("%s expects at most two boolean arguments" % name)
        if not isinstance(value[0], bool):
            raise TypeError(
                "%s expects a bool for allow_reduced_precision, but got %s"
                % (name, type(value[0])))
        if len(value) > 1 and not isinstance(value[1], bool):
            raise TypeError(
                "%s expects a bool for allow_splitk, but got %s"
                % (name, type(value[1])))
        if len(value) > 1 and value[0] and not value[1]:
            raise RuntimeError(
                "allow_splitk=False is not supported when reduced precision reductions are enabled")
        return value[0]

    @property
    def allow_fp16_reduced_precision_reduction(self):
        return self._allow_fp16_reduced_precision_reduction

    @allow_fp16_reduced_precision_reduction.setter
    def allow_fp16_reduced_precision_reduction(self, value):
        self._allow_fp16_reduced_precision_reduction = self._reduced_precision_value(
            "allow_fp16_reduced_precision_reduction", value)

    @property
    def allow_bf16_reduced_precision_reduction(self):
        return self._allow_bf16_reduced_precision_reduction

    @allow_bf16_reduced_precision_reduction.setter
    def allow_bf16_reduced_precision_reduction(self, value):
        self._allow_bf16_reduced_precision_reduction = self._reduced_precision_value(
            "allow_bf16_reduced_precision_reduction", value)

    @property
    def allow_tf32(self):
        return _tf32_get("matmul")

    @allow_tf32.setter
    def allow_tf32(self, value):
        _tf32_set("matmul", value)

    @property
    def fp32_precision(self):
        return _tf32_to_precision(_tf32_get("matmul"))

    @fp32_precision.setter
    def fp32_precision(self, value):
        _tf32_set("matmul", _precision_to_tf32(
            value, "torch.backends.cuda.matmul"))


class _BlasBackend:
    __slots__ = ("_name", "_value")

    def __init__(self, name, value):
        self._name = name
        self._value = value

    def __repr__(self):
        return "<_BlasBackend.%s: %d>" % (self._name, self._value)


_BlasBackend.Default = _BlasBackend("Default", 0)
_BlasBackend.Cublas = _BlasBackend("Cublas", 1)
_BlasBackend.Cublaslt = _BlasBackend("Cublaslt", 2)
_BlasBackend.Hipblas = _BlasBackend("Hipblas", 3)
_BlasBackend.Hipblaslt = _BlasBackend("Hipblaslt", 4)
_BlasBackend.Ck = _BlasBackend("Ck", 5)


def _preferred_blas_library(backend=None):
    module = _cuda_target().backends.cuda
    previous = module._preferred_blas_library
    if backend is not None:
        if not isinstance(backend, str):
            raise RuntimeError("Unknown input value type.")
        choices = {
            "default": _BlasBackend.Cublas,
            "cublas": _BlasBackend.Cublas,
            "hipblas": _BlasBackend.Hipblas,
            "cublaslt": _BlasBackend.Cublaslt,
            "hipblaslt": _BlasBackend.Hipblaslt,
            "ck": _BlasBackend.Ck,
        }
        try:
            module._preferred_blas_library = choices[backend]
        except KeyError:
            raise RuntimeError(
                "Unknown input value. Choose from: default, cublas, hipblas, "
                "cublaslt, hipblaslt, ck.") from None
    return previous


def _get_float32_matmul_precision():
    return _cuda_runtime().matmul_precision


def _set_float32_matmul_precision(precision):
    if not isinstance(precision, str):
        raise RuntimeError(
            "set_float32_matmul_precision expects a str, but got %s"
            % type(precision).__name__
        )
    if precision not in ("highest", "high", "medium"):
        warnings.warn(
            "%s is not one of 'highest', 'high', or 'medium'; the "
            "currentsetFloat32MatmulPrecision call has no effect." % precision,
            UserWarning,
            stacklevel=2,
        )
        return None
    _set_precision_tier("matmul", precision)


def _api_cuda_can_device_access_peer(device, peer_device):
    """torch.cuda.can_device_access_peer: whether device can read peer's memory.

    Asked of the CUDA driver (``cuDeviceCanAccessPeer``), so it answers for the
    pair actually named. It was simply absent, and an ``AttributeError`` at the
    point where a serving stack decides between a peer copy and a host bounce
    is not a graceful degradation -- it aborts the run.
    """
    first, second = _cuda_device_index(device), _cuda_device_index(peer_device)
    if first == second:
        return False
    lib, ctypes = _cuda_driver()
    if lib is None:
        raise RuntimeError(
            "torch.cuda.can_device_access_peer(%r, %r): the CUDA driver is not "
            "loadable here, so peer access cannot be determined"
            % (device, peer_device))
    src, dst, out = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
    lib.cuDeviceGet(ctypes.byref(src), first)
    lib.cuDeviceGet(ctypes.byref(dst), second)
    if lib.cuDeviceCanAccessPeer(ctypes.byref(out), src, dst) != 0:
        raise RuntimeError(
            "torch.cuda.can_device_access_peer(%r, %r): the driver refused the "
            "query" % (device, peer_device))
    return bool(out.value)


def _api_cuda_is_initialized():
    return bool(not _cuda_state.error and is_available() and jt.flags.use_cuda)


def _api_cuda__is_in_bad_fork():
    return jt.core._cuda_is_in_bad_fork()


def _api_cuda_synchronize(device=None, *a, **k):
    """torch.cuda.synchronize(device).

    ``jt.sync_all(True)`` waits for every device this run touched, which is a
    superset of what torch's per-device synchronize promises, so the argument
    is validated (a non-CUDA device is refused, as in torch) and then the
    stronger wait is performed. Reported as APPROXIMATE for that reason.
    """
    _cuda_state.check()
    if device is not None:
        if isinstance(device, bool):
            raise RuntimeError("invalid argument to exchangeDevice")
        if isinstance(device, int):
            idx = int(current_device()) if device < 0 else int(device)
        else:
            idx = int(_cuda_device_index(device))
        if idx >= max(1, int(device_count())):
            raise RuntimeError("CUDA error: invalid device ordinal")
    return jt.sync_all(True)


def _api_cuda_manual_seed(s):
    # Torch converts the argument before scheduling its lazy CUDA callback.
    # With no visible device, that callback never touches a CUDA generator.
    seed = int(s)
    if not device_count():
        return
    from ..core import _normalize_seed
    seed = _normalize_seed(seed)
    jt.sync_all(True)
    if _uses_acl_rng():
        jt.core.rng_manual_seed("acl", seed, _rng_device_index(None))
        return
    _curand().curand_restore_state(_rng_device_index(None), seed, 0)


def _api_cuda_manual_seed_all(s):
    seed = int(s)
    count = device_count()
    if not count:
        return
    from ..core import _normalize_seed
    seed = _normalize_seed(seed)
    jt.sync_all(True)
    if _uses_acl_rng():
        jt.core.rng_manual_seed_all("acl", seed)
        return
    backend = _curand()
    for index in range(count):
        backend.curand_restore_state(index, seed, 0)


def _api_cuda_is_bf16_supported(including_emulation=True):
    return True


def _api_cuda_get_device_capability(device=None, *a, **k):
    return _cuda_capability(device)


def _api_cuda_get_device_properties(device=None, *a, **k):
    return _DeviceProps(device)


def _api_cuda_default_stream(device=None):
    _cuda_state.check()
    return _device_stream(device, "device_default_streams")


def _api_cuda_memory_stats(device=None, *a, **k):
    """torch.cuda.memory_stats: every key torch's caching allocator reports,
    from the counters jittor's pools keep (jittor.profiling.memory_stats).

    The four totals memory_allocated/max_memory_allocated/memory_reserved/
    max_memory_reserved answer are those functions' readings, so the two
    never disagree -- also when the caching pools are off and the peak is
    sampled here instead."""
    from jittor.profiling import memory_stats
    index = _mem_device_key(device)
    stats = memory_stats(index)
    stats['allocated_bytes.all.current'] = _mem_used(device)
    stats['allocated_bytes.all.peak'] = _mem_max(device)
    stats['reserved_bytes.all.current'] = _mem_bytes(index, reserved=True)
    stats['reserved_bytes.all.peak'] = _mem_max_reserved(device)
    return stats


def _api_cuda_reset_accumulated_memory_stats(device=None):
    """torch.cuda.reset_accumulated_memory_stats."""
    from jittor.profiling import reset_accumulated_memory_stats
    reset_accumulated_memory_stats(_mem_device_key(device))


def _api_cuda_memory__record_memory_history(enabled="all", *args, **kwargs):
    """torch.cuda.memory._record_memory_history, both the string and the older boolean form."""
    from jittor.profiling import _memory_history
    if isinstance(enabled, bool):
        return _memory_history.record_memory_history_legacy(enabled, *args, **kwargs)
    return _memory_history.record_memory_history(enabled, *args, **kwargs)


def _api_cuda_memory__snapshot(device=None, augment_with_fx_traces=False):
    """torch.cuda.memory._snapshot: segments, per-device traces, allocator settings."""
    from jittor.profiling import memory_snapshot
    return memory_snapshot()


def _api_cuda_memory__dump_snapshot(filename="dump_snapshot.pickle", augment_with_fx_traces=False):
    """torch.cuda.memory._dump_snapshot: the pickle https://pytorch.org/memory_viz opens."""
    from jittor.profiling import dump_memory_snapshot
    return dump_memory_snapshot(filename)


def _api_cuda_memory_snapshot(mempool_id=None, include_traces=True):
    """torch.cuda.memory_snapshot: the segments of ``_snapshot()``."""
    from jittor.profiling import memory_snapshot
    return memory_snapshot(include_traces=include_traces)["segments"]


def _api_cuda_ipc_collect(*a, **k):
    return None


def _api_cuda_memory__set_allocator_settings(*a, **k):
    return None


#: The CUDA RNG state, as a seed and a position.
#:
#: `get_rng_state` used to return the constant `[0]` and `set_rng_state` used
#: to do nothing, so `accelerator.save_state()` wrote a byte that meant
#: nothing, `load_state()` restored nothing, and the resumed run drew a
#: different sequence than the one it was continuing -- with no error anywhere.
#:
#: What makes a real state possible is that cuRAND's offset turns out to
#: describe the position completely. Measured against
#: CURAND_RNG_PSEUDO_DEFAULT on this box, by drawing a history, drawing a
#: continuation, then reseeding, setting the summed offset and drawing again:
#:
#:   uniform float32/float64   n elements advance the generator by n
#:   normal  float32/float64   n elements advance it by n/2
#:
#: a mixed history advances by the sum of its parts, and after a restore every
#: one of the four kinds continues exactly. So a seed plus one integer is the
#: whole state -- `backends/cuda/libraries/curand/` counts it, this packs it.
#:
#: The bytes are jittor's own format, not torch's CUDA state bytes: save them,
#: hand them back, do not parse them, and do not feed torch's to this.
_RNG_STATE_MAGIC = b"JTCURAND"
_RNG_STATE_VERSION = 2


def _rng_state_pack(seed, offset):
    import struct
    import numpy as _np
    blob = _RNG_STATE_MAGIC + struct.pack("<IQq", _RNG_STATE_VERSION,
                                          int(seed), int(offset))
    owner = get_install_context(jt).target_namespace
    return owner.tensor(_np.frombuffer(blob, dtype=_np.uint8).copy(),
                        dtype=owner.uint8, device="cpu")


def _rng_state_unpack(state):
    import struct
    from jittor._core.dtypes import dtype_name
    if not isinstance(state, jt.Var) or dtype_name(state.dtype) != "uint8":
        raise TypeError("CUDA RNG state must be a CPU ByteTensor")
    if len(state.shape) != 1 or state.device.type != "cpu":
        raise TypeError("CUDA RNG state must be a one-dimensional CPU ByteTensor")
    raw = state.numpy().tobytes()
    if len(raw) != len(_RNG_STATE_MAGIC) + struct.calcsize("<IQq"):
        raise ValueError("invalid jittor CUDA RNG state byte length")
    if not raw.startswith(_RNG_STATE_MAGIC):
        raise ValueError(
            "not a jittor CUDA RNG state. torch's own state bytes are a "
            "different format and a different algorithm; they cannot be "
            "restored into jittor's cuRAND generator.")
    payload = raw[len(_RNG_STATE_MAGIC):]
    version = struct.unpack_from("<I", payload)[0]
    if version == 1:
        _, seed, offset = struct.unpack("<Iqq", payload)
        seed &= (1 << 64) - 1
    elif version == _RNG_STATE_VERSION:
        _, seed, offset = struct.unpack("<IQq", payload)
    else:
        raise ValueError("unsupported jittor CUDA RNG state version %d" % version)
    if offset < 0:
        raise ValueError("CUDA RNG offset must be nonnegative")
    return int(seed), int(offset)


#: What to say when the native half is not there.
#:
#: The seed/offset counting lives in `backends/cuda/libraries/curand/`. When
#: that is absent -- an older build, a backend compiled without it, or the
#: native change not present -- there is no position to save, and the honest
#: answer is to say so rather than to call a function that is not there or,
#: worse, to go back to answering with a constant.
_NO_NATIVE_RNG_STATE = (
    "this jittor build cannot express the CUDA RNG state: its cuRAND wrapper "
    "does not count how far the generator has advanced, so there is no "
    "position to save and a restore could only reseed. "
    "torch.cuda.manual_seed(seed) starts a reproducible sequence; resuming one "
    "from a checkpoint needs curand_generator_offset/curand_restore_state in "
    "the native cuRAND backend."
)


def _curand(required=True):
    get_library = getattr(jt.compile_extern, "get_library", None)
    backend = None
    if callable(get_library):
        backend = (get_library("curand", load=True)
                   or get_library("hiprand", load=True))
    if backend is None:
        backend = getattr(jt.compile_extern, "curand", None)
    if backend is None or not hasattr(backend, "curand_generator_offset") \
            or not hasattr(backend, "curand_restore_state"):
        if required:
            raise NotImplementedError(_NO_NATIVE_RNG_STATE)
        return None
    return backend


def _uses_acl_rng():
    return bool(getattr(jt.compiler, "has_acl", False))


def _acl_rng_state_pack(payload):
    import numpy as np
    owner = get_install_context(jt).target_namespace
    return owner.tensor(np.frombuffer(payload.encode("ascii"), dtype=np.uint8).copy(),
                        dtype=owner.uint8, device="cpu")


def _acl_rng_state_unpack(state):
    from jittor._core.dtypes import dtype_name
    if (not isinstance(state, jt.Var) or dtype_name(state.dtype) != "uint8"
            or len(state.shape) != 1 or state.device.type != "cpu"):
        raise TypeError("ACL RNG state must be a one-dimensional CPU ByteTensor")
    try:
        return state.numpy().tobytes().decode("ascii")
    except UnicodeDecodeError as error:
        raise ValueError("not a native ACL generator snapshot") from error


def cuda_rng_state_is_supported():
    """Whether this build can save and restore the CUDA RNG position."""
    return _uses_acl_rng() or _curand(required=False) is not None


def _rng_device_index(device):
    """Which device's generator, as a real index.

    `jt.flags.device_id` is -1 until something sets it, meaning "whichever is
    current" rather than device -1, and passing that through reached the
    native restore as `device >= 0` failing. `jt.current_device()` is the one
    the cuRAND wrapper itself indexes by.
    """
    if isinstance(device, bool):
        raise TypeError("device index must not be a bool")
    if isinstance(device, int):
        index = device
    elif isinstance(device, str):
        index = int(device.split(":", 1)[1]) if ":" in device else None
    else:
        index = getattr(device, "index", None)
    if index is None:
        index = max(int(jt.current_device()), 0)
    if index < 0:
        raise RuntimeError("Device index must not be negative")
    if index >= device_count():
        raise IndexError("tuple index out of range")
    return index


def _api_cuda_get_rng_state(device=None, *a, **k):
    # Everything queued has to have happened, or the offset describes a
    # position the device has not reached: the saved state would then be ahead
    # of the data the checkpoint was taken with.
    index = _rng_device_index(device)
    if _uses_acl_rng():
        return _acl_rng_state_pack(jt.core.rng_state("acl", index))
    jt.sync_all(True)
    backend = _curand()
    return _rng_state_pack(backend.curand_generator_seed(index),
                           backend.curand_generator_offset(index))


def _api_cuda_get_rng_state_all(*a, **k):
    count = device_count()
    if not count:
        return []
    if _uses_acl_rng():
        return [_acl_rng_state_pack(payload) for payload in jt.core.rng_states("acl")]
    jt.sync_all(True)
    backend = _curand()
    return [_rng_state_pack(backend.curand_generator_seed(i), backend.curand_generator_offset(i))
            for i in range(count)]


def _api_cuda_set_rng_state(state, device=None, *a, **k):
    index = _rng_device_index(device)
    if _uses_acl_rng():
        jt.core.set_rng_state("acl", _acl_rng_state_unpack(state), index)
        return
    seed, offset = _rng_state_unpack(state)
    # Parsed before anything is touched, so a malformed state leaves the
    # generator where it was rather than half-restored.
    jt.sync_all(True)
    _curand().curand_restore_state(index, seed, offset)


def _api_cuda_set_rng_state_all(states, *a, **k):
    if _uses_acl_rng():
        payloads = [_acl_rng_state_unpack(state) for state in states]
        if payloads:
            jt.core.set_rng_states("acl", payloads)
        return
    parsed = [_rng_state_unpack(state) for state in states]
    if not parsed:
        return
    jt.sync_all(True)
    backend = _curand()
    for index, (seed, offset) in enumerate(parsed):
        backend.curand_restore_state(index, seed, offset)


def _api_cuda_initial_seed(*a, **k):
    if _uses_acl_rng():
        return int(jt.core.rng_initial_seed("acl", _rng_device_index(None)))
    return int(_curand().curand_generator_seed(_rng_device_index(None)))


def _api_cuda_seed(*a, **k):
    import secrets
    _api_cuda_manual_seed(secrets.randbits(64))


def _api_cuda_seed_all(*a, **k):
    import secrets
    _api_cuda_manual_seed_all(secrets.randbits(64))


_MP_SHARING_STRATEGIES = frozenset(("file_descriptor", "file_system"))
_mp_sharing_strategy = "file_descriptor"


def _api_mp_get_all_sharing_strategies():
    return set(_MP_SHARING_STRATEGIES)


def _api_mp_get_sharing_strategy():
    return _mp_sharing_strategy


def _api_mp_set_sharing_strategy(new_strategy):
    global _mp_sharing_strategy
    if new_strategy not in _MP_SHARING_STRATEGIES:
        raise ValueError(
            "Unsupported sharing strategy %r; expected one of %s"
            % (new_strategy, sorted(_MP_SHARING_STRATEGIES))
        )
    _mp_sharing_strategy = new_strategy


class ProcessException(Exception):
    """Base exception for errors raised in ``torch.multiprocessing.start_processes``."""

    def __init__(self, msg, error_index, pid):
        super().__init__(msg)
        self.msg = msg
        self.error_index = error_index
        self.pid = pid

    def __reduce__(self):
        return type(self), (self.msg, self.error_index, self.pid), self.__dict__


class ProcessRaisedException(ProcessException, RuntimeError):
    """Raised when a spawned worker process terminates with a Python exception."""

    def __init__(self, msg, error_index, error_pid):
        super().__init__(msg, error_index, error_pid)


class ProcessExitedException(ProcessException, RuntimeError):
    """Raised when a spawned worker process exits abnormally."""

    def __init__(self, msg, error_index, error_pid, exit_code, signal_name=None):
        super().__init__(msg, error_index, error_pid)
        self.exit_code = exit_code
        self.signal_name = signal_name

    def __reduce__(self):
        return (type(self), (self.msg, self.error_index, self.pid, self.exit_code, self.signal_name),
                self.__dict__)


def _mp_worker_entry(fn, rank, args, error_queue):
    try:
        fn(rank, *args)
    except KeyboardInterrupt:
        return
    except Exception:
        import traceback
        error_queue.put(traceback.format_exc())
        raise


class ProcessContext:
    """Handle returned by ``torch.multiprocessing.start_processes(..., join=False)``."""

    def __init__(self, processes, error_queues):
        self.processes = processes
        self.error_queues = error_queues

    def pids(self):
        return [int(proc.pid) for proc in self.processes if proc.pid is not None]

    def _terminate_remaining(self):
        for proc in self.processes:
            if proc.is_alive():
                proc.terminate()
        for proc in self.processes:
            proc.join(timeout=5.0)

    def join(self, timeout=None, grace_period=None):
        import time as _time

        deadline = None if timeout is None else (_time.monotonic() + float(timeout))
        for proc in self.processes:
            if not proc.is_alive():
                continue
            if deadline is None:
                proc.join()
            else:
                remaining = max(0.0, deadline - _time.monotonic())
                proc.join(timeout=remaining)

        for idx, (proc, eq) in enumerate(zip(self.processes, self.error_queues)):
            err_msg = None if eq.empty() else eq.get()
            if err_msg is not None:
                self._terminate_remaining()
                raise ProcessRaisedException(
                    f"\n\n-- Process {idx} terminated with the following error:\n{err_msg}",
                    idx,
                    proc.pid,
                )
            if proc.exitcode is not None and proc.exitcode != 0:
                self._terminate_remaining()
                raise ProcessExitedException(
                    f"process {idx} terminated with exit code {proc.exitcode}",
                    idx,
                    proc.pid,
                    proc.exitcode,
                )
        return all(not proc.is_alive() for proc in self.processes)


def _api_mp_start_processes(
    fn, args=(), nprocs=1, join=True, daemon=False, start_method="spawn"
):
    import multiprocessing as _stdlib_mp

    mp_ctx = _stdlib_mp.get_context(start_method)
    error_queues = []
    processes = []
    for rank in range(int(nprocs)):
        error_queue = mp_ctx.SimpleQueue()
        proc = mp_ctx.Process(
            target=_mp_worker_entry,
            args=(fn, rank, tuple(args), error_queue),
            daemon=daemon,
        )
        proc.start()
        error_queues.append(error_queue)
        processes.append(proc)
    context = ProcessContext(processes, error_queues)
    if not join:
        return context
    while not context.join():
        continue
    return None


def _api_mp_spawn(fn, args=(), nprocs=1, join=True, daemon=False, start_method="spawn"):
    return _api_mp_start_processes(
        fn, args=args, nprocs=nprocs, join=join, daemon=daemon, start_method=start_method
    )


def _api_c_nn_linear(input, weight, bias=None):
    return get_install_context(jt).target_namespace.nn.functional.linear(input, weight, bias)


def _api_c_nn_avg_pool2d(input, kernel_size, stride=(), padding=0, ceil_mode=False,
                         count_include_pad=True, divisor_override=None):
    F = get_install_context(jt).target_namespace.nn.functional
    st = None if stride == () else stride
    return F.avg_pool2d(input, kernel_size, stride=st, padding=padding,
                        ceil_mode=ceil_mode, count_include_pad=count_include_pad,
                        divisor_override=divisor_override)


def _api_c_nn_avg_pool3d(input, kernel_size, stride=(), padding=0, ceil_mode=False,
                         count_include_pad=True, divisor_override=None):
    F = get_install_context(jt).target_namespace.nn.functional
    st = None if stride == () else stride
    return F.avg_pool3d(input, kernel_size, stride=st, padding=padding,
                        ceil_mode=ceil_mode, count_include_pad=count_include_pad,
                        divisor_override=divisor_override)


class StorageWeakRef:
    """Weak reference wrapper matching ``torch.multiprocessing.reductions.StorageWeakRef``."""

    def __init__(self, storage):
        self.cdata = storage._cdata if hasattr(storage, "_cdata") else id(storage)
        self._storage_ref = None
        if not isinstance(storage, int):
            try:
                import weakref
                self._storage_ref = weakref.ref(storage)
            except TypeError:
                self._storage_ref = None

    def expired(self):
        return self._storage_ref is not None and self._storage_ref() is None

    def __hash__(self):
        return hash(self.cdata)

    def __eq__(self, other):
        if isinstance(other, StorageWeakRef):
            return self.cdata == other.cdata
        return False


class TensorType:
    """Type-annotation handle matching ``torch.TensorType`` / ``torch._C.TensorType``."""

    _instance = None

    @classmethod
    def get(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __repr__(self):
        return "Tensor"


def _api_mp_reductions_reduce_tensor(tensor):
    return (_identity, (tensor,))


def _api_mp_reductions_rebuild_cuda_tensor(*a, **k):
    return None


def _api_mp_reductions_rebuild_tensor(*a, **k):
    return a[0] if a else None


def _api_g__C__autograd__push_saved_tensors_default_hooks(*a, **k):
    return None


def _api_g__C__autograd__pop_saved_tensors_default_hooks(*a, **k):
    return None


class _CudnnFlags(contextlib.ContextDecorator):
    """`torch.backends.cudnn.flags(...)`: set the switches, then put them back.

    Works both as a context manager and as a function decorator::

        with torch.backends.cudnn.flags(enabled=False, benchmark=True):
            ...

        @torch.backends.cudnn.flags(allow_tf32=False)
        def fn():
            ...

    **It restores the attributes; it does not change which kernels run.** The
    module's four switches are already settings nothing acts on -- convolution
    here picks its own path -- and this does not make them act. What it buys is
    that the attribute a caller reads back inside the block is the one it set,
    and that the block is not an AttributeError. MiniMax-H3's reference path
    wraps work in it, and a missing `flags` killed the request outright.

    A class rather than `@contextlib.contextmanager` so the old values are read
    on `__enter__`, not when the object is built.
    """

    _NAMES = ("enabled", "benchmark", "benchmark_limit", "deterministic",
              "allow_tf32", "fp32_precision")

    def __init__(self, module, values):
        self._module = module
        self._values = values
        self._saved_stack = []

    def _recreate_cm(self):
        return _CudnnFlags(self._module, self._values)

    def __enter__(self):
        saved = {}
        for name in self._NAMES:
            if name in self._values:
                saved[name] = getattr(self._module, name, None)
                setattr(self._module, name, self._values[name])
        self._saved_stack.append(saved)
        return None

    def __exit__(self, exc_type, exc, traceback):
        saved = self._saved_stack.pop()
        for name, previous in saved.items():
            setattr(self._module, name, previous)
        return False


def _api_cudnn_flags(module, enabled=False, benchmark=False, benchmark_limit=10,
                     deterministic=False, allow_tf32=True, fp32_precision="none"):
    """The module comes in bound, it is not looked up.

    `bindings.py` binds this to the cudnn module it just built. An installer
    reaching into the interpreter's module registry is what
    `test_torch_compat_structure::test_canonical_module_line_budgets` forbids
    -- "it fails on growth, not on a boundary violation" -- and the first
    version of this did exactly that.
    """
    return _CudnnFlags(module, {"enabled": enabled, "benchmark": benchmark,
                                "benchmark_limit": benchmark_limit,
                                "deterministic": deterministic,
                                "allow_tf32": allow_tf32,
                                "fp32_precision": fp32_precision})


def _api_cudnn_is_available():
    capability = jt.capability.library("cudnn", load=True)
    if capability.failed:
        raise RuntimeError(capability.reason)
    return capability.enabled


def _api_cudnn_version():
    return None


def _api_cuda_backend_sdp_kernel(enable_flash=True, enable_math=True,
                                  enable_mem_efficient=True, enable_cudnn=True):
    warnings.warn(
        "`torch.backends.cuda.sdp_kernel()` is deprecated. In the future, this context "
        "manager will be removed. Please see `torch.nn.attention.sdpa_kernel()` for the "
        "new context manager, with updated signature.",
        FutureWarning, stacklevel=2,
    )
    options = (
        (enable_flash, SDPBackend.FLASH_ATTENTION),
        (enable_mem_efficient, SDPBackend.EFFICIENT_ATTENTION),
        (enable_math, SDPBackend.MATH),
        (enable_cudnn, SDPBackend.CUDNN_ATTENTION),
    )
    return _cuda_target().nn.attention.sdpa_kernel([b for enabled, b in options if enabled])


def allow_fp16_bf16_reduction_math_sdp(enabled):
    if not isinstance(enabled, bool):
        raise RuntimeError(f"set_sdp_use_math expects a bool, but got {type(enabled).__name__}")
    _cuda_runtime().math_sdp_allow_fp16_bf16_reduction = enabled


def fp16_bf16_reduction_math_sdp_allowed():
    return _cuda_runtime().math_sdp_allow_fp16_bf16_reduction


#: The attention frontend honors explicit policies before its automatic route
#: cache. Enabling an engine does not establish that its source, dtype and
#: device requirements are available. Defaults allow all engines, as in Torch.
_SDP_BACKEND_FLAGS = {
    "flash": True,
    "mem_efficient": True,
    "math": True,
    "cudnn": True,
    "overrideable": True,
}

_DEFAULT_SDP_PRIORITY_ORDER = [1, 2, 0, 3, 4]
_SDP_PRIORITY_ORDER = [1, 2, 0, 3, 4]


def _enable_sdp_backend(name, enabled):
    if not isinstance(enabled, bool):
        setter = {
            "flash": "set_sdp_use_math",
            "mem_efficient": "set_sdp_use_mem_efficient",
            "math": "set_sdp_use_math",
            "cudnn": "set_sdp_use_cudnn",
            "overrideable": "set_sdp_use_overrideable",
        }[name]
        raise RuntimeError(
            "%s expects a bool, but got %s" % (setter, type(enabled).__name__))
    _SDP_BACKEND_FLAGS[name] = enabled
    return None


def _api_cuda_backend_enable_flash_sdp(enabled):
    return _enable_sdp_backend("flash", enabled)


def _api_cuda_backend_flash_sdp_enabled():
    return _SDP_BACKEND_FLAGS["flash"]


def _api_cuda_backend_enable_mem_efficient_sdp(enabled):
    return _enable_sdp_backend("mem_efficient", enabled)


def _api_cuda_backend_mem_efficient_sdp_enabled():
    return _SDP_BACKEND_FLAGS["mem_efficient"]


def _api_cuda_backend_enable_math_sdp(enabled):
    return _enable_sdp_backend("math", enabled)


def _api_cuda_backend_math_sdp_enabled():
    return _SDP_BACKEND_FLAGS["math"]


def _api_cuda_backend_enable_cudnn_sdp(enabled):
    return _enable_sdp_backend("cudnn", enabled)


def _api_cuda_backend_cudnn_sdp_enabled():
    return _SDP_BACKEND_FLAGS["cudnn"]


def _api_cuda_backend_enable_overrideable_sdp(enabled):
    return _enable_sdp_backend("overrideable", enabled)


def _api_cuda_backend_overrideable_sdp_enabled():
    return _SDP_BACKEND_FLAGS["overrideable"]


for _sdp_setter, _sdp_name in (
        (_api_cuda_backend_enable_flash_sdp, "enable_flash_sdp"),
        (_api_cuda_backend_enable_mem_efficient_sdp, "enable_mem_efficient_sdp"),
        (_api_cuda_backend_enable_math_sdp, "enable_math_sdp"),
        (_api_cuda_backend_enable_cudnn_sdp, "enable_cudnn_sdp"),
        (_api_cuda_backend_enable_overrideable_sdp, "enable_overrideable_sdp")):
    _sdp_setter.__name__ = _sdp_name
    _sdp_setter.__qualname__ = _sdp_name
del _sdp_setter, _sdp_name


def _api_c_get_sdp_priority_order():
    return list(_SDP_PRIORITY_ORDER)


def _api_c_set_sdp_priority_order(priority_order):
    _SDP_PRIORITY_ORDER[:] = [int(x) for x in priority_order]
    return None


class _SDPBackendMeta(type):
    pass


_SDPBackendMeta.__name__ = "pybind11_type"
_SDPBackendMeta.__qualname__ = "pybind11_type"


class SDPBackend(metaclass=_SDPBackendMeta):
    """pybind11-compatible SDPBackend enum matching ``torch.nn.attention.SDPBackend``."""

    __slots__ = ("_name", "_value")
    _by_value = {}
    __members__ = {}

    def __new__(cls, value):
        if isinstance(value, cls):
            return value
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"__init__(): incompatible constructor arguments. Got {type(value).__name__}"
            )
        member = cls._by_value.get(value)
        if member is None:
            raise ValueError(f"{value} is not a valid SDPBackend")
        return member

    @classmethod
    def _define(cls, name, value):
        inst = object.__new__(cls)
        inst._name = name
        inst._value = value
        cls._by_value[value] = inst
        cls.__members__[name] = inst
        setattr(cls, name, inst)
        return inst

    @property
    def name(self) -> str:
        return self._name

    @property
    def value(self) -> int:
        return self._value

    def __int__(self) -> int:
        return self._value

    def __index__(self) -> int:
        return self._value

    def __repr__(self) -> str:
        return f"<SDPBackend.{self._name}: {self._value}>"

    def __str__(self) -> str:
        return f"SDPBackend.{self._name}"

    def __hash__(self) -> int:
        return hash((SDPBackend, self._value))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, SDPBackend):
            return self._value == other._value
        return False

    def __ne__(self, other: object) -> bool:
        if isinstance(other, SDPBackend):
            return self._value != other._value
        return True

    def __reduce__(self):
        return (SDPBackend, (self._value,))


for _b_name, _b_val in (
    ("ERROR", -1),
    ("MATH", 0),
    ("FLASH_ATTENTION", 1),
    ("EFFICIENT_ATTENTION", 2),
    ("CUDNN_ATTENTION", 3),
    ("OVERRIDEABLE", 4),
):
    SDPBackend._define(_b_name, _b_val)

SDPBackend.__module__ = "torch.nn.attention"
SDPBackend.__name__ = "SDPBackend"
SDPBackend.__qualname__ = "SDPBackend"


class _Pybind11ClassMeta(type):
    pass


_Pybind11ClassMeta.__name__ = "pybind11_type"
_Pybind11ClassMeta.__qualname__ = "pybind11_type"


class SDPAParams(metaclass=_Pybind11ClassMeta):
    """Parameter bundle matching ``torch.backends.cuda.SDPAParams``."""

    __module__ = "torch.backends.cuda"
    __slots__ = ("query", "key", "value", "attn_mask", "dropout", "is_causal", "enable_gqa")

    def __init__(self, *args, **kwargs):
        error = (
            "__init__(): incompatible constructor arguments. The following argument types are supported:\n"
            "    1. torch._C._SDPAParams(arg0: torch.Tensor, arg1: torch.Tensor, arg2: torch.Tensor, "
            "arg3: torch.Tensor | None, arg4: typing.SupportsFloat, arg5: bool, arg6: bool)"
        )
        if kwargs or len(args) != 7:
            raise TypeError(error)
        query, key, value, mask, dropout, causal, gqa = args
        tensor = _cuda_target().Tensor
        if (not all(isinstance(t, tensor) for t in (query, key, value))
                or (mask is not None and not isinstance(mask, tensor))
                or not hasattr(type(dropout), "__float__")
                or any(x is not None and not hasattr(type(x), "__bool__") for x in (causal, gqa))):
            raise TypeError(error)
        try:
            values = (query, key, value, mask, float(dropout), bool(causal), bool(gqa))
        except (TypeError, ValueError, RuntimeError) as exc:
            raise TypeError(error) from exc
        for name, val in zip(self.__slots__, values):
            object.__setattr__(self, name, val)

    def __setattr__(self, name, value):
        if name in self.__slots__:
            raise AttributeError("property of '_SDPAParams' object has no setter")
        raise AttributeError(f"'SDPAParams' object has no attribute '{name}'")

    def __delattr__(self, name):
        raise AttributeError(f"'SDPAParams' object attribute '{name}' is read-only")


def is_flash_attention_available():
    import importlib.util as _ilu
    if getattr(jt.compiler, "has_cuda", False) or getattr(jt, "has_cuda", False):
        return True
    return _ilu.find_spec("jittor.backends.cuda") is not None


def _sdp_device_type(tensor):
    dev = getattr(tensor, "device", None)
    return getattr(dev, "type", str(dev)) if dev is not None else "cpu"


def _sdp_dtype_str(tensor):
    dt = getattr(tensor, "dtype", None)
    s = str(dt)
    return s[6:] if s.startswith("torch.") else s


def _sdp_check_common(params, debug):
    q, k, v = params.query, params.key, params.value
    if q is None or k is None or v is None:
        if debug:
            warnings.warn("All of query, key, and value tensors must be non-null.", UserWarning, stacklevel=3)
        return False
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        if debug:
            warnings.warn("Both fused kernels require query, key and value to be 4 dimensional.", UserWarning, stacklevel=3)
        return False
    q_dev = _sdp_device_type(q)
    if q_dev != "cuda" or _sdp_device_type(k) != "cuda" or _sdp_device_type(v) != "cuda":
        if debug:
            warnings.warn("All inputs must be on CUDA device.", UserWarning, stacklevel=3)
        return False
    q_dt = _sdp_dtype_str(q)
    if q_dt != _sdp_dtype_str(k) or q_dt != _sdp_dtype_str(v):
        if debug:
            warnings.warn("All inputs must have the same dtype.", UserWarning, stacklevel=3)
        return False
    if any(int(s) == 0 for t in (q, k, v) for s in t.shape):
        if debug:
            warnings.warn("Inputs with zero-sized dimensions are not supported by fused kernels.", UserWarning, stacklevel=3)
        return False
    hq, hk, hv = int(q.shape[1]), int(k.shape[1]), int(v.shape[1])
    if params.enable_gqa:
        if hk != hv or hk <= 0 or (hq % hk) != 0:
            if debug:
                warnings.warn("Grouped query attention requires query heads to be a multiple of key/value heads.", UserWarning, stacklevel=3)
            return False
    elif not (hq == hk == hv):
        if debug:
            warnings.warn("Non-GQA fused attention requires matching head counts across query, key, and value.", UserWarning, stacklevel=3)
        return False
    if int(q.shape[0]) != int(k.shape[0]) or int(q.shape[0]) != int(v.shape[0]):
        if debug:
            warnings.warn("Batch sizes of query, key, and value must match.", UserWarning, stacklevel=3)
        return False
    if int(k.shape[2]) != int(v.shape[2]) or int(q.shape[3]) != int(k.shape[3]):
        if debug:
            warnings.warn("Sequence length of key/value and head dimension of query/key must match.", UserWarning, stacklevel=3)
        return False
    return True


def can_use_flash_attention(params, debug=False):
    if not is_flash_attention_available():
        if debug:
            warnings.warn("Flash attention was not compiled for this build.", UserWarning, stacklevel=2)
        return False
    if not _SDP_BACKEND_FLAGS["flash"]:
        if debug:
            warnings.warn("Flash attention has been runtime disabled.", UserWarning, stacklevel=2)
        return False
    if not _sdp_check_common(params, debug):
        return False
    if params.attn_mask is not None:
        if debug:
            warnings.warn("Flash attention does not support non-null attn_mask.", UserWarning, stacklevel=2)
        return False
    q_dt = _sdp_dtype_str(params.query)
    if q_dt not in ("float16", "bfloat16"):
        if debug:
            warnings.warn(
                f"Expected query, key and value to all be of dtype: {{Half, BFloat16}}. Got Query dtype: {params.query.dtype}.",
                UserWarning,
                stacklevel=2,
            )
        return False
    d_q = int(params.query.shape[3])
    d_v = int(params.value.shape[3])
    if d_q != d_v or d_q > 256:
        if debug:
            warnings.warn("Flash attention requires head_dim <= 256 and matching value head_dim.", UserWarning, stacklevel=2)
        return False
    return True


def can_use_cudnn_attention(params, debug=False):
    if not isinstance(params, SDPAParams):
        raise TypeError("_can_use_cudnn_attention(): incompatible function arguments. "
                        "The following argument types are supported:")
    if not _SDP_BACKEND_FLAGS["cudnn"] or not _sdp_check_common(params, debug):
        return False
    q, k, v = params.query, params.key, params.value
    mask = params.attn_mask
    if params.dropout or k.shape != v.shape or _sdp_dtype_str(q) not in ("float16", "bfloat16"):
        return False
    if mask is not None and (mask.device != q.device or mask.requires_grad):
        return False
    if not _api_cudnn_is_available():
        return False
    from jittor._runtime.dispatch import select_kernel
    return select_kernel(
        "nn.cudnn_attention", q, k, v, attn_mask=mask, dropout_p=params.dropout,
        is_causal=params.is_causal, enable_gqa=params.enable_gqa,
        allow_reduced_precision=_sdp_dtype_str(q) == "bfloat16",
    ) is not None


def can_use_efficient_attention(params, debug=False):
    if not _SDP_BACKEND_FLAGS["mem_efficient"]:
        if debug:
            warnings.warn("Efficient attention has been runtime disabled.", UserWarning, stacklevel=2)
        return False
    if not _sdp_check_common(params, debug):
        return False
    q_dt = _sdp_dtype_str(params.query)
    if q_dt not in ("float16", "bfloat16", "float32"):
        if debug:
            warnings.warn(
                f"Expected query, key and value to all be of dtype: {{Half, BFloat16, Float}}. Got Query dtype: {params.query.dtype}.",
                UserWarning,
                stacklevel=2,
            )
        return False
    mask = params.attn_mask
    if mask is not None:
        m_dt = _sdp_dtype_str(mask)
        if _sdp_device_type(mask) != "cuda" or m_dt not in (q_dt, "bool"):
            if debug:
                warnings.warn("Efficient attention attn_mask must be on CUDA with matching dtype or bool.", UserWarning, stacklevel=2)
            return False
    return True


def _api_mps_is_available():
    return False


def _api_mps_is_built():
    return False


def _api_mps_current_allocated_memory(*a, **k):
    # Native torch raises this on builds without the MPS backend. Returning 0
    # instead would make DeepSpeed's MPS probe select accelerator_name="mps".
    raise RuntimeError(
        "Cannot execute getCurrentAllocatedMemory() without MPS backend."
    )


def _api_mps_driver_allocated_memory(*a, **k):
    raise RuntimeError(
        "Cannot execute getDriverAllocatedMemory() without MPS backend."
    )


def _api_cpu_get_cpu_capability():
    return 'DEFAULT'


def _api_mkldnn_is_available():
    return False


def _api_mod_is_available(*a, **k):
    return False


def _api_mod_is_initialized(*a, **k):
    return False


def _api_mod_device_count(*a, **k):
    return 0


def _api_mod_current_device(*a, **k):
    return 0


def _api_mod_set_device(*a, **k):
    return None


def _api_mod_empty_cache(*a, **k):
    return None


def _api_mod_synchronize(*a, **k):
    return None


def _api_mod_ipc_collect(*a, **k):
    return None


def _api_mod_manual_seed(*a, **k):
    return None


def _api_mod_manual_seed_all(*a, **k):
    return None


def _api_mod_seed(*a, **k):
    return None


def _api_mod_reset_peak_memory_stats(*a, **k):
    return None


def _api_mod_reset_max_memory_allocated(*a, **k):
    return None


def _api_mod_memory_allocated(*a, **k):
    return 0


def _api_mod_max_memory_allocated(*a, **k):
    return 0


def _api_overrides_get_default_nowrap_functions():
    from ..tensor.subclass_support import _get_default_nowrap_functions
    return _get_default_nowrap_functions(_cuda_target())


def _api_c_mod__get_tracing_state():
    return None


def _api_c_mod__is_tracing():
    from ..compiler import _api_jit_is_tracing
    return _api_jit_is_tracing()


def _api_c_mod__cpu_is_amx_tile_supported():
    return False


def _api_c_mod__cpu_is_vnni_supported():
    return False


def _api_c_mod__log_api_usage_once(*a, **k):
    return None


def _api_c_mod__cuda_clearCublasWorkspaces(*a, **k):
    return None


def _api_c_mod__cuda_getCurrentRawStream(device_index):
    """Return the selected user stream, or Jittor's per-thread compute stream."""
    if not isinstance(device_index, int) or isinstance(device_index, bool):
        raise TypeError("getCurrentRawStream expects a CUDA device index")
    if "cuda" not in jt.core.registered_backends():
        raise RuntimeError("No CUDA backend is registered")
    index = current_device() if device_index == -1 else device_index
    count = jt.core.backend_device_count("cuda")
    if not 0 <= index < count:
        raise ValueError("CUDA device index %s is out of range" % device_index)
    # backends/cuda/runtime/driver.cc::compute_stream returns
    # cudaStreamPerThread (0x2). The Triton bridge and shim extension headers
    # use that same handle; 0 would launch on an unordered legacy stream.
    return int(jt.core._cuda_user_stream_get_current(index)) or 0x2


def _api_c_mod__disabled_torch_function_impl(func, types, args=(), kwargs=None):
    """Call `func(*args, **kwargs)` with `__torch_function__` dispatch off.

    torch disables dispatch on this thread for the duration of the call, so
    `func` runs as the plain function even when its arguments carry
    overrides. Without that, a hook that ends by calling this function with
    its arguments unchanged is dispatched to again, forever.
    """
    if isinstance(args, list):
        args = tuple(args)
    elif not isinstance(args, tuple):
        raise TypeError("expected List or Tuple (got %s)" % type(args).__name__)
    with DisableTorchFunctionSubclass():
        return func(*args, **({} if kwargs is None else kwargs))


def _api_functorch_c_get_unwrapped(x):
    return x


def _api_functorch_c_is_batchedtensor(*a, **k):
    return False


def _api_functorch_c_is_functionaltensor(*a, **k):
    return False


def _api_functorch_c__add_batch_dim(x, *a, **k):
    return x


def _api_functorch_c__remove_batch_dim(x, *a, **k):
    return x


def _api_c_mod__accelerator_setAllocatorSettings(*args, **kwargs):
    return None


def _api_c_mod__cuda_setAllocatorSettings(*args, **kwargs):
    return None


def _available_accelerator_type(target):
    # On ACL, torch.cuda remains a compatibility alias for callers that
    # only know CUDA. The generic API must identify the physical runtime.
    npu = getattr(target, "npu", None)
    if npu is not None and npu.is_available():
        return "npu"
    cuda = getattr(target, "cuda", None)
    if not jt.compiler.has_acl and cuda is not None and cuda.is_available():
        return "cuda"
    return None


def _api_accelerator_is_available():
    return _available_accelerator_type(_cuda_target()) is not None


def _api_accelerator_current_device_index(*a, **k):
    return _cuda_target().cuda.current_device()


def _api_accelerator_set_device_index(d, *a, **k):
    return _cuda_target().cuda.set_device(d)


def _api_accelerator_set_stream(*a, **k):
    return None


def _api_accelerator_current_accelerator(check_available: bool = False):
    target = _cuda_target()
    name = _available_accelerator_type(target)
    if name is None and not check_available:
        if (jt.compiler.has_acl or getattr(jt, "has_npu", False)
                or getattr(jt, "has_acl", False)):
            name = "npu"
        elif getattr(jt, "has_cuda", False):
            name = "cuda"
    return target.device(name) if name is not None else None


_CUDA_FIDELITY_DETAILS = {
    _ExternalStream: "Non-owning CUDA stream view. Requires a live nonzero handle on the supplied device. "
                     "Priority is reported as zero. Jittor compute uses event relays, without capture support.",
    _Stream: "Switches the active native stream on context entry. Priority is clamped but does not affect native scheduling.",
    _StreamContext: "Thread-local stream selection with native CUDA handoff and restoration.",
    _current_stream: "Thread-local current stream identity, one stream per device.",
    _set_stream: "Selects a stream and updates the native CUDA stream where available.",
    _api_cuda_default_stream: "One logical default stream per device ordinal.",
    _Event: "Native CUDA event timing where available. Blocking, IPC and graph flags are validated only.",
    _mem_used: "Per-device live bytes from jittor's own pools; excludes the CUDA context and other processes.",
    _mem_reserved: "Per-device bytes held by jittor's pools (live plus cached); not the driver's view of the card.",
    _mem_max: "Per-device high-water mark the pools record at every allocation; sampled at memory queries only when the caching pools are disabled.",
    _reset_peak: "Restarts one device's live-byte high-water mark at the current live bytes.",
    _api_cuda_memory__record_memory_history: "Records jittor's device pools; Python stacks only, and a tensor's stack is the one that built its operator.",
    _api_cuda_memory__snapshot: "PyTorch's snapshot format over jittor's SFRL segments (1 MiB small segments); frees complete immediately.",
    _api_cuda_memory__dump_snapshot: "Pickles the jittor snapshot in PyTorch's format; opens in memory_viz.",
    _api_cuda_memory_snapshot: "Segments of jittor's device pools in PyTorch's format.",
    _api_cuda_memory_stats: "Every PyTorch key, from jittor's pool counters; small segments are 1 MiB and nothing is oversize (no max_split_size).",
    _api_cuda_reset_accumulated_memory_stats: "Restarts the allocated/freed totals and counters of jittor's pool statistics.",
    _mem_summary: "PyTorch's table layout over jittor's pool statistics, titled Jittor.",
    _mem_max_reserved: "Per-device high-water of what jittor's pools hold from the driver; excludes the CUDA context and library workspaces.",
    _mem_get_info: "Backend driver free and total bytes for the requested device. A failed query raises RuntimeError.",
    _api_cuda_synchronize: "Waits for every device this run touched, which is stronger than torch's per-device synchronize.",
    _api_cuda_can_device_access_peer: "Answered by the CUDA driver for the named pair; raises where the driver cannot be loaded rather than guessing.",
    _device_name: "Queried per device ordinal from the CUDA driver, cached per ordinal.",
    _api_cudnn_is_available: "Reports whether the native Jittor cuDNN library is usable.",
    _api_cuda_get_device_capability: "Queried per device ordinal from the CUDA driver; falls back to (8, 0) where the driver query is unavailable.",
    _api_cuda_get_device_properties: "Name, compute capability, total memory, SM count and UUID are real and per ordinal; the remaining fields are class defaults.",
    _empty_cache: "Releases idle device blocks and cached projections by default. Large host staging pools are also trimmed.",
    _get_float32_matmul_precision: "Frontend-owned CUDA matmul policy; native Jittor and cuDNN policies are independent.",
    _set_float32_matmul_precision: "Frontend-owned highest/high/medium CUDA matmul accumulation; does not change cuDNN or native Jittor.",
}

_CUDA_PLACEHOLDERS = frozenset((
    CUDAGraph, _CUDAGraphContext, CUDAPluggableAllocator, TorchFunctionMode,
    _api_cuda_ipc_collect, _api_cuda_memory__set_allocator_settings,
    _api_g__C__autograd__push_saved_tensors_default_hooks,
    _api_g__C__autograd__pop_saved_tensors_default_hooks,
    _api_cudnn_version, _api_cuda_backend_sdp_kernel,
    _api_cuda_backend_enable_flash_sdp, _api_cuda_backend_enable_mem_efficient_sdp,
    _api_cuda_backend_enable_math_sdp, _api_cuda_backend_enable_cudnn_sdp,
    _api_c_mod__get_tracing_state, _api_c_mod__cuda_clearCublasWorkspaces,
    _api_functorch_c_get_unwrapped, _api_functorch_c_is_batchedtensor,
    _api_functorch_c__add_batch_dim, _api_functorch_c__remove_batch_dim,
    _api_c_mod__accelerator_setAllocatorSettings, _api_c_mod__cuda_setAllocatorSettings,
    _api_accelerator_is_available, _api_accelerator_set_stream,
    _nvtx_mark, _nvtx_range_start, _nvtx_range_end,
))


def _register_cuda_fidelity(ctx):
    """Describe the APIs this owner actually published, including old stubs."""
    modules = ctx.registry.module_map
    namespaces = [("torch", ctx.target_namespace)]
    prefixes = ("torch.cuda", "torch.backends", "torch.accelerator", "torch._C")
    ancillary = {"torch.overrides",
                 "torch.mps", "torch.cpu", "torch.npu", "torch.xpu", "torch.mtia"}
    namespaces.extend((name, module) for name, module in modules.items()
                      if name in ancillary or any(name == prefix or name.startswith(prefix + ".")
                                                  for prefix in prefixes))
    # ``__module__`` is how this sweep recognises what it published -- except
    # for the legacy CUDA tensor classes, which report ``torch.cuda`` because
    # that is where torch reports them from and what mmcv reads. Name them.
    published_types = set(_CUDA_TENSOR_TYPES.values())
    for namespace, module in namespaces:
        for name, implementation in tuple(vars(module).items()):
            if not callable(implementation):
                continue
            if (getattr(implementation, "__module__", None) != __name__
                    and implementation not in published_types):
                continue
            placeholder = implementation in _CUDA_PLACEHOLDERS
            if implementation.__name__.startswith("_api_mod_"):
                placeholder = True
            detail = _CUDA_FIDELITY_DETAILS.get(implementation,
                "Compatibility facade with existing signature/device limitations; full PyTorch equivalence is not claimed.")
            if placeholder:
                detail = "Unsupported compatibility placeholder; existing stub or refusal retained, not a working implementation."
            register_fidelity(namespace + "." + name, implementation,
                              Fidelity.UNIMPLEMENTED if placeholder else Fidelity.APPROXIMATE, detail)
