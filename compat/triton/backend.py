"""Real Triton backend for jittor — *bridge mode*.

When the upstream ``triton`` package **and** a CUDA GPU are available, jittor's
:mod:`jittor.compat.triton` activates *bridge mode*: real ``@triton.jit`` kernels
are compiled by upstream triton (Python → PTX/cubin) and **launched by jittor**
on its own ``Var`` device pointers through the CUDA driver API. This runs the
kernels the naive tracer (:mod:`jittor.compat.triton.launch`) cannot — ``tl.dot`` /
matmul, 2-D tiles, fused softmax / layernorm, atomics, block pointers, …

Strategy — "compile-only"
-------------------------
We deliberately **do not** use triton's own runtime *driver*. That driver builds
a C launcher that links ``-lcuda`` and probes the device via torch; it is
fragile (and outright fails on some boxes — missing ``libcuda.so`` dev symlink).
Instead we:

1. build the kernel ``signature`` / ``constants`` from the call args ourselves,
2. call :func:`triton.compile` with an **explicit** ``GPUTarget`` (so triton
   never touches its driver / torch), obtaining the **cubin**,
3. load + launch that cubin ourselves with :mod:`ctypes` over ``libcuda.so.1``,
   passing each tensor arg's Jittor device pointer as a ``CUdeviceptr``.

Triton kernels write their result **in place** through the output pointer the
caller passed, so after a launch the caller's pre-allocated output ``Var`` simply
*contains* the result — matching real triton's semantics exactly, with no
aliasing tricks.

Correctness model (phase 1)
---------------------------
The launch is bracketed by a jittor barrier before it (so every input/output
``Var`` has been materialised and its device pointer is valid) and a device wait
after it. In bridge mode the barrier only *submits* the operand graph: jittor
schedules its own ops on ``cudaStreamPerThread`` and the bridge launches on that
same stream (see ``_launch_stream``), so producers, bounce copies and kernel are
already ordered against each other without waiting. The trailing device wait is
what remains of the old serialisation, and removing it is the "launch as a graph
node" work the plan describes.

This module is imported lazily (only when bridge mode is actually used), so
importing :mod:`jittor.compat.triton` never imports jittor or triton eagerly.
"""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
import ctypes
import hashlib
import inspect as _inspect
import math
import operator as _operator
import os
import struct as _struct
import sys
import threading
import weakref
import time
from ..diagnostics import EXPECTED, swallowed
from .argument_binding import bind_arguments
from .batch import _force_eager_dispatch, _scope as _batch_scope, _without_active_batch, current_batch

__all__ = ["is_available", "run", "make_do_bench", "JittorTritonError"]


class JittorTritonError(RuntimeError):
    """A real-triton-on-jittor launch failed in a way the user should see."""



class _TritonStreamOrderError(JittorTritonError):
    """Non-recoverable stream-ordering failure; never swallowed into unguarded fallback."""

# --------------------------------------------------------------------------- #
#  real triton resolution (never the shim)
# --------------------------------------------------------------------------- #
def real_triton():
    """Return the upstream ``triton`` module, or ``None`` if only the shim/none.

    Guards against our own shim or deploy-redirect shadowing ``triton`` in
    ``sys.modules``: such a module carries ``__triton_shim__`` /
    ``__jittor_triton_shim__`` and is rejected.
    """
    import sys
    mod = sys.modules.get("triton")
    if mod is not None:
        if getattr(mod, "__triton_shim__", False) or \
           getattr(mod, "__jittor_triton_shim__", False):
            mod = None
    if mod is None:
        # try a real import only if the name isn't currently shadowed by us
        shadow = sys.modules.get("triton")
        if shadow is not None and (getattr(shadow, "__triton_shim__", False) or
                                   getattr(shadow, "__jittor_triton_shim__", False)):
            return None  # don't fight an installed shadow here; caller handles it
        try:
            import triton as mod  # noqa: F401
        except EXPECTED as exc:
            swallowed("triton/backend.py real_triton: import triton as mod # noqa: F401", exc)
            return None
    # sanity: a real triton has a compiler with ASTSource
    try:
        from triton.compiler import ASTSource  # noqa: F401
        from triton.backends.compiler import GPUTarget  # noqa: F401
    except EXPECTED as exc:
        swallowed("triton/backend.py real_triton: from triton.compiler import ASTSource # noqa: F401", exc)
        return None
    return mod


_available = None


def is_available():
    """True iff real triton + a CUDA GPU + jittor-with-cuda are all present."""
    global _available
    if _available is not None:
        return _available
    ok = False
    try:
        if real_triton() is not None:
            import jittor as jt
            ok = bool(getattr(jt, "has_cuda", 0))
    except EXPECTED as exc:
        swallowed("triton/backend.py is_available: if real_triton() is not None:", exc)
        ok = False
    _available = ok
    return ok


# --------------------------------------------------------------------------- #
#  ctypes CUDA driver wrapper (libcuda.so.1)
# --------------------------------------------------------------------------- #
# The stream bridge kernels are launched on.
#
# jittor puts every one of its own launches, copies and library calls on
# `cudaStreamPerThread` -- `compute_stream` in
# `backends/cuda/runtime/driver.cc`, which also says why: `cudaStreamPerThread`
# and the legacy default stream do NOT synchronise with each other, so work left
# on the legacy stream is "an unordered race that raises no error and produces
# no message".
#
# This bridge used to launch with a NULL stream, i.e. the legacy default stream,
# which made every triton kernel exactly that straggler: jittor scheduled its
# own ops -- and its allocator's frees -- with no ordering against the kernel.
# The observable result was a racy `cudaErrorIllegalAddress` when bridge
# launches were packed, which is the hazard the trailing `jt.sync_all(True)` in
# `run` exists to paper over and which the fast-sync path deliberately skips.
# Handing `cuLaunchKernel` the per-thread default stream instead puts the kernel
# inside jittor's own order.
#
# `cudaStreamPerThread` is the constant 0x2 -- `CU_STREAM_PER_THREAD` in the
# driver API, which is what `cuLaunchKernel` accepts here; neither API has a
# call that returns it. Set `JITTOR_TRITON_LEGACY_STREAM=1` to launch on the old
# NULL stream.
#
# Note this does not by itself make the bridge usable during CUDA graph
# capture: `run` still calls `drv.synchronize()` (a full-device sync, illegal
# inside a capture) after the launch when `need_sync_after_launch` holds. That
# predates this change and is what the "moves the launch onto jittor's own
# stream as a graph node" plan in the module docstring has to fix as well.
_CUDA_STREAM_PER_THREAD = 0x2


_HIP_ERROR_NOT_READY = 600
_UNBOUND_GUARD_STREAM = object()


def _launch_stream():
    """The default stream to hand `cuLaunchKernel`, or None for the legacy default."""
    if _truthy_env("JITTOR_TRITON_LEGACY_STREAM"):
        return None
    return _CUDA_STREAM_PER_THREAD


def _active_compute_stream(jt, device_index, is_rocm=False):
    """Resolve Jittor's active compute stream for ``device_index``.

    Mirrors ``backends/cuda/runtime/driver.cc::compute_stream``: returns the
    active CUDA user stream handle when set on the current thread (outside
    CUDA graph capture), otherwise falls back to ``_launch_stream()``.
    """
    default_s = _launch_stream()
    if is_rocm:
        return default_s
    core = getattr(jt, "core", None)
    if core is None:
        return default_s
    get_user = getattr(core, "_cuda_user_stream_get_current", None)
    if get_user is not None:
        user_h = int(get_user(int(device_index)) or 0)
        if user_h:
            cap_fn = getattr(core, "graph_capture_active", None)
            if cap_fn is None or not cap_fn():
                return user_h
    return default_s


class _HipRuntimeProxy:
    """Expose libamdhip64.so runtime functions under the CUDA runtime names used by _Driver."""

    def __init__(self, lib):
        c_vp, c_vpp = ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
        c_i = ctypes.c_int
        lib.hipMalloc.argtypes = [c_vpp, ctypes.c_size_t]
        lib.hipMalloc.restype = c_i
        lib.hipFree.argtypes = [c_vp]
        lib.hipFree.restype = c_i
        lib.hipMemset.argtypes = [c_vp, c_i, ctypes.c_size_t]
        lib.hipMemset.restype = c_i
        lib.hipMemcpyAsync.argtypes = [c_vp, c_vp, ctypes.c_size_t, c_i, c_vp]
        lib.hipMemcpyAsync.restype = c_i
        lib.hipSetDevice.argtypes = [c_i]
        lib.hipSetDevice.restype = c_i
        lib.hipGetDevice.argtypes = [ctypes.POINTER(c_i)]
        lib.hipGetDevice.restype = c_i
        lib.hipDeviceSynchronize.argtypes = []
        lib.hipDeviceSynchronize.restype = c_i
        self.cudaMalloc = lib.hipMalloc
        self.cudaFree = lib.hipFree
        self.cudaMemset = lib.hipMemset
        self.cudaMemcpyAsync = lib.hipMemcpyAsync
        self.cudaSetDevice = lib.hipSetDevice
        self.cudaGetDevice = lib.hipGetDevice
        self.cudaDeviceSynchronize = lib.hipDeviceSynchronize
        try:
            lib.hipMemsetAsync.argtypes = [c_vp, c_i, ctypes.c_size_t, c_vp]
            lib.hipMemsetAsync.restype = c_i
            self.cudaMemsetAsync = lib.hipMemsetAsync
        except AttributeError as exc:
            swallowed("triton/backend.py hipMemsetAsync lookup", exc)
        try:
            lib.hipEventCreate.argtypes = [c_vpp]
            lib.hipEventCreate.restype = c_i
            lib.hipEventDestroy.argtypes = [c_vp]
            lib.hipEventDestroy.restype = c_i
            lib.hipEventRecord.argtypes = [c_vp, c_vp]
            lib.hipEventRecord.restype = c_i
            lib.hipEventSynchronize.argtypes = [c_vp]
            lib.hipEventSynchronize.restype = c_i
            lib.hipEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), c_vp, c_vp]
            lib.hipEventElapsedTime.restype = c_i
            lib.hipEventQuery.argtypes = [c_vp]
            lib.hipEventQuery.restype = c_i
            self.cudaEventCreate = lib.hipEventCreate
            self.cudaEventDestroy = lib.hipEventDestroy
            self.cudaEventQuery = lib.hipEventQuery
            self.cudaEventRecord = lib.hipEventRecord
            self.cudaEventSynchronize = lib.hipEventSynchronize
            self.cudaEventElapsedTime = lib.hipEventElapsedTime
            self._has_cuda_events = True
        except AttributeError:
            self._has_cuda_events = False
        try:
            lib.hipEventCreateWithFlags.argtypes = [c_vpp, ctypes.c_uint]
            lib.hipEventCreateWithFlags.restype = c_i
            self.cudaEventCreateWithFlags = lib.hipEventCreateWithFlags
        except AttributeError:
            self.cudaEventCreateWithFlags = None
        try:
            lib.hipStreamWaitEvent.argtypes = [c_vp, c_vp, ctypes.c_uint]
            lib.hipStreamWaitEvent.restype = c_i
            self.cudaStreamWaitEvent = lib.hipStreamWaitEvent
            self._has_stream_wait_event = self._has_cuda_events
        except AttributeError:
            self.cudaStreamWaitEvent = None
            self._has_stream_wait_event = False


class _Driver:
    """Minimal, error-checked CUDA *driver* API surface over ``libcuda.so.1``.

    We use the driver API (not the runtime) because triton emits cubin and we
    load/launch it with ``cuModuleLoadData`` / ``cuLaunchKernel`` — and because
    the driver's *primary context* is shared with jittor's runtime-API context,
    so launching here touches the very same device memory jittor allocated.
    """

    _insts = {}
    _lock = threading.Lock()

    @staticmethod
    def _load_cudart():
        """Load the CUDA *runtime* (``libcudart``) for memory ops, or ``None``.

        Why the runtime and not the driver here: jittor initialises the device and
        its memory pool through the CUDA *runtime* API. On CUDA 12 that leaves the
        device's primary context in a state where driver-API memory calls
        (``cuMemAlloc`` / ``cuMemcpyDtoD`` / ``cuMemsetD8``) return
        ``CUDA_ERROR_INVALID_CONTEXT`` (201) even though the context is current and
        matches jittor's — yet the *runtime* equivalents (``cudaMalloc`` /
        ``cudaMemcpy`` / ``cudaMemset``) all succeed (they share jittor's runtime
        context cleanly). Kernel *launch* via the driver (``cuLaunchKernel``) is
        unaffected, so we keep the split: driver for module-load+launch, runtime
        for the bounce-buffer memory ops.
        """
        names = ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0",
                 "libcudart.so.11")
        rt = None
        for n in names:
            try:
                rt = ctypes.CDLL(n)
                break
            except OSError:
                rt = None
        if rt is None:
            # fall back to the cudart shipped beside jittor's bundled nvcc
            try:
                import glob
                import jittor.compiler as _c
                nv = getattr(_c, "nvcc_path", "") or ""
                if nv:
                    home = os.path.dirname(os.path.dirname(nv))
                    for so in sorted(glob.glob(os.path.join(home, "lib*",
                                                            "libcudart.so*"))):
                        try:
                            rt = ctypes.CDLL(so)
                            break
                        except OSError:
                            rt = None
            except EXPECTED as exc:
                swallowed("triton/backend.py _load_cudart: import glob", exc)
                rt = None
        if rt is None:
            return None
        try:
            c_vp, c_vpp = ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
            rt.cudaMalloc.argtypes = [c_vpp, ctypes.c_size_t]
            rt.cudaMalloc.restype = ctypes.c_int
            rt.cudaFree.argtypes = [c_vp]
            rt.cudaFree.restype = ctypes.c_int
            rt.cudaMemset.argtypes = [c_vp, ctypes.c_int, ctypes.c_size_t]
            rt.cudaMemset.restype = ctypes.c_int
            rt.cudaMemcpyAsync.argtypes = [c_vp, c_vp, ctypes.c_size_t,
                                           ctypes.c_int, c_vp]
            rt.cudaMemcpyAsync.restype = ctypes.c_int
            rt.cudaSetDevice.argtypes = [ctypes.c_int]
            rt.cudaSetDevice.restype = ctypes.c_int
            rt.cudaGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
            rt.cudaGetDevice.restype = ctypes.c_int
            rt.cudaDeviceSynchronize.argtypes = []
            rt.cudaDeviceSynchronize.restype = ctypes.c_int
        except EXPECTED as exc:
            swallowed("triton/backend.py _load_cudart: c_vp, c_vpp = ctypes.c_void_p, ctypes.POINTER(ctypes.c_...", exc)
            return None
        try:
            rt.cudaMemsetAsync.argtypes = [c_vp, ctypes.c_int, ctypes.c_size_t, c_vp]
            rt.cudaMemsetAsync.restype = ctypes.c_int
        except EXPECTED as exc:
            swallowed("triton/backend.py _load_cudart: cudaMemsetAsync", exc)
        try:
            rt.cudaEventCreate.argtypes = [c_vpp]
            rt.cudaEventCreate.restype = ctypes.c_int
            rt.cudaEventDestroy.argtypes = [c_vp]
            rt.cudaEventDestroy.restype = ctypes.c_int
            rt.cudaEventRecord.argtypes = [c_vp, c_vp]
            rt.cudaEventRecord.restype = ctypes.c_int
            rt.cudaEventSynchronize.argtypes = [c_vp]
            rt.cudaEventSynchronize.restype = ctypes.c_int
            rt.cudaEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), c_vp, c_vp]
            rt.cudaEventElapsedTime.restype = ctypes.c_int
            rt._has_cuda_events = True
        except EXPECTED as exc:
            swallowed("triton/backend.py _load_cudart: cudaEvent*", exc)
            rt._has_cuda_events = False
        try:
            rt.cudaEventCreateWithFlags.argtypes = [c_vpp, ctypes.c_uint]
            rt.cudaEventCreateWithFlags.restype = ctypes.c_int
        except EXPECTED as exc:
            swallowed("triton/backend.py _load_cudart: cudaEventCreateWithFlags", exc)
        try:
            rt.cudaStreamWaitEvent.argtypes = [c_vp, c_vp, ctypes.c_uint]
            rt.cudaStreamWaitEvent.restype = ctypes.c_int
            rt._has_stream_wait_event = bool(rt._has_cuda_events)
        except EXPECTED as exc:
            swallowed("triton/backend.py _load_cudart: cudaStreamWaitEvent", exc)
            rt._has_stream_wait_event = False
        return rt

    def __init__(self, ordinal=0):
        self.ordinal = int(ordinal)
        self.is_rocm = False
        self.warp_size = 32
        self.target_backend = "cuda"
        lib = None
        last = None
        import jittor as _jt
        prefer_rocm = bool(getattr(_jt.compiler, "has_rocm", False))
        if not prefer_rocm:
            for name in ("libcuda.so.1", "libcuda.so"):
                try:
                    lib = ctypes.CDLL(name)
                    break
                except OSError as e:
                    last = e
        if lib is None:
            for name in ("libamdhip64.so", "libamdhip64.so.6", "/opt/dtk/lib/libamdhip64.so"):
                try:
                    lib = ctypes.CDLL(name)
                    self.is_rocm = True
                    break
                except OSError as e:
                    last = e
        if lib is None:
            raise JittorTritonError("could not load libcuda.so.1 or libamdhip64.so (%s)" % last)
        self.lib = lib
        if self.is_rocm:
            self._init_rocm(lib)
            return
        self.rt = self._load_cudart()      # runtime API for memory ops (see below)
        c_vp, c_vpp = ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
        c_i, c_u = ctypes.c_int, ctypes.c_uint
        self._sig(lib.cuInit, [c_u])
        self._sig(lib.cuDeviceGet, [ctypes.POINTER(c_i), c_i])
        self._sig(lib.cuDeviceGetAttribute, [ctypes.POINTER(c_i), c_i, c_i])
        self._sig(lib.cuDeviceComputeCapability,
                  [ctypes.POINTER(c_i), ctypes.POINTER(c_i), c_i])
        self._sig(lib.cuDevicePrimaryCtxRetain, [c_vpp, c_i])
        self._sig(lib.cuCtxSetCurrent, [c_vp])
        self._sig(lib.cuCtxSynchronize, [])
        try:
            self._sig(lib.cuStreamSynchronize, [c_vp])
        except AttributeError as exc:
            swallowed("triton/backend.py __init__: cuStreamSynchronize", exc)
        self._sig(lib.cuModuleLoadData, [c_vpp, c_vp])
        self._sig(lib.cuModuleGetFunction, [c_vpp, c_vp, ctypes.c_char_p])
        self._sig(lib.cuLaunchKernel,
                  [c_vp, c_u, c_u, c_u, c_u, c_u, c_u, c_u, c_vp, c_vpp, c_vpp])
        try:
            self._sig(lib.cuLaunchCooperativeKernel,
                      [c_vp, c_u, c_u, c_u, c_u, c_u, c_u, c_u, c_vp, c_vpp])
            self._has_cooperative_launch = True
        except AttributeError:
            self._has_cooperative_launch = False
        try:
            self._sig(lib.cuDeviceGetName, [ctypes.c_char_p, c_i, c_i])
        except AttributeError as exc:
            swallowed("triton/backend.py __init__: cuDeviceGetName", exc)
        self._sig(lib.cuFuncSetAttribute, [c_vp, c_i, c_i])
        self._sig(lib.cuMemAlloc, [c_vpp, ctypes.c_size_t])
        self._sig(lib.cuMemFree, [c_vp])
        self._sig(lib.cuMemsetD8, [c_vp, ctypes.c_ubyte, ctypes.c_size_t])
        # device<->device copy (both ptrs are CUdeviceptr-sized integers)
        self._sig(lib.cuMemcpyDtoD,
                  [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t])
        lib.cuGetErrorString.argtypes = [c_i, ctypes.POINTER(ctypes.c_char_p)]

        self.check(lib.cuInit(0), "cuInit")
        dev = c_i(0)
        # This driver owns ONE CUDA device: a CUmodule/CUfunction belongs to
        # the context it was loaded into, so a rank whose operands live on
        # device 1 cannot be served by device 0's handles. Pinning 0 here made
        # a rank-1 triton launch run against another device's memory, which
        # surfaced as a sticky cudaErrorIllegalAddress.
        self.check(lib.cuDeviceGet(ctypes.byref(dev), self.ordinal), "cuDeviceGet")
        self.device = dev
        max_shared = c_i()
        # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
        self.check(lib.cuDeviceGetAttribute(ctypes.byref(max_shared), 97, dev),
                   "cuDeviceGetAttribute(MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)")
        self.max_shared_memory = max_shared.value
        ctx = ctypes.c_void_p()
        self.check(lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev),
                   "cuDevicePrimaryCtxRetain")
        # Deliberately NOT cuCtxSetCurrent here: merely *getting* a driver (e.g.
        # for its compute capability during compilation) must not move the
        # thread onto that device's context. Only ensure_ctx() switches, right
        # where a launch or an allocation needs it -- otherwise compile-time
        # driver creation for device 0 leaves device 0 current while the
        # operands' device-1 streams are being synced.
        self.ctx = ctx
        # compute capability -> triton arch (e.g. 8.9 -> 89)
        maj, mino = c_i(0), c_i(0)
        self.check(lib.cuDeviceComputeCapability(
            ctypes.byref(maj), ctypes.byref(mino), dev), "cuDeviceComputeCapability")
        self.arch = maj.value * 10 + mino.value
        name_buf = ctypes.create_string_buffer(256)
        try:
            if lib.cuDeviceGetName(name_buf, 256, dev) == 0:
                self.device_name = name_buf.value.decode("utf-8", "replace").strip() or ("cuda_sm%d" % self.arch)
            else:
                self.device_name = "cuda_sm%d" % self.arch
        except EXPECTED as exc:
            swallowed("triton/backend.py __init__: cuDeviceGetName query", exc)
            self.device_name = "cuda_sm%d" % self.arch
        l2_size = c_i(0)
        try:
            # CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38
            if lib.cuDeviceGetAttribute(ctypes.byref(l2_size), 38, dev) == 0 and l2_size.value > 0:
                self.l2_cache_bytes = int(l2_size.value)
            else:
                self.l2_cache_bytes = 32 * 1024 * 1024
        except EXPECTED as exc:
            swallowed("triton/backend.py __init__: cuDeviceGetAttribute(L2_CACHE_SIZE)", exc)
            self.l2_cache_bytes = 32 * 1024 * 1024
        self._l2_buf = 0
        self._l2_buf_bytes = 0
        # id(cubin_bytes) -> (CUmodule handle, the cubin itself: see get_function)
        self._modules = {}
        self._modules_by_hash = {}
        self._funcs = {}     # (id(cubin_bytes), name) -> CUfunction handle

    def _init_rocm(self, lib):
        import importlib.util as _ilu
        c_vp, c_vpp = ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
        c_i, c_u = ctypes.c_int, ctypes.c_uint
        self._sig(lib.hipSetDevice, [c_i])
        self._sig(lib.hipDeviceSynchronize, [])
        self._sig(lib.hipStreamSynchronize, [c_vp])
        self._sig(lib.hipModuleLoadData, [c_vpp, c_vp])
        self._sig(lib.hipModuleGetFunction, [c_vpp, c_vp, ctypes.c_char_p])
        self._sig(lib.hipModuleLaunchKernel,
                  [c_vp, c_u, c_u, c_u, c_u, c_u, c_u, c_u, c_vp, c_vpp, c_vpp])
        try:
            self._sig(lib.hipModuleLaunchCooperativeKernel,
                      [c_vp, c_u, c_u, c_u, c_u, c_u, c_u, c_u, c_vp, c_vpp])
            self._has_cooperative_launch = True
        except AttributeError:
            self._has_cooperative_launch = False
        lib.hipGetErrorString.argtypes = [c_i]
        lib.hipGetErrorString.restype = ctypes.c_char_p
        self.rt = _HipRuntimeProxy(lib)
        self.device = c_i(self.ordinal)
        self.ctx = ctypes.c_void_p(0)
        self.warp_size = 64
        self.max_shared_memory = 65536
        self.l2_cache_bytes = 8 * 1024 * 1024
        queried_arch = ""
        queried_name = ""
        try:
            native_props_fn = getattr(_get_jt().core, "_rocm_device_properties", None)
            rprops = native_props_fn(self.ordinal) if native_props_fn is not None else None
            if isinstance(rprops, dict):
                ws = int(rprops.get("warp_size", 0))
                if ws in (32, 64):
                    self.warp_size = ws
                smem = int(rprops.get("shared_memory_per_block", 0))
                if smem > 0:
                    self.max_shared_memory = smem
                l2 = int(rprops.get("l2_cache_size", 0))
                if l2 > 0:
                    self.l2_cache_bytes = l2
                queried_arch = str(rprops.get("gcn_arch_name") or "").strip()
                queried_name = str(rprops.get("name") or "").strip()
        except EXPECTED as exc:
            swallowed("triton/backend.py _init_rocm _rocm_device_properties", exc)
        if not queried_arch:
            try:
                prop_buf = ctypes.create_string_buffer(4096)
                if lib.hipGetDeviceProperties(prop_buf, self.ordinal) == 0:
                    import re as _re
                    m = _re.search(rb"gfx[0-9a-fA-F]{3,4}[a-zA-Z0-9:+-]*", prop_buf.raw)
                    if m is not None:
                        queried_arch = m.group(0).decode("ascii", "ignore")
            except (AttributeError, OSError) as exc:
                swallowed("triton/backend.py _init_rocm hipGetDeviceProperties", exc)
        env_arch = (os.environ.get("AMDGPU_TARGETS")
                    or os.environ.get("PYTORCH_ROCM_ARCH")
                    or os.environ.get("JT_ROCM_ARCH")
                    or "")
        self.arch = (queried_arch
                     or env_arch.replace(";", ",").split(",")[0].strip()
                     or "gfx928")
        self.target_backend = "hcu" if _ilu.find_spec("triton.backends.hcu") is not None else "hip"
        if queried_name:
            self.device_name = queried_name
        else:
            name_buf = ctypes.create_string_buffer(256)
            try:
                if lib.hipDeviceGetName(name_buf, 256, self.ordinal) == 0:
                    self.device_name = name_buf.value.decode("utf-8", "replace").strip() or self.arch
                else:
                    self.device_name = self.arch
            except EXPECTED as exc:
                swallowed("triton/backend.py hipDeviceGetName", exc)
                self.device_name = self.arch
        self._l2_buf = 0
        self._l2_buf_bytes = 0
        self._modules = {}
        self._modules_by_hash = {}
        self._funcs = {}
        self._tls = threading.local()
        self._null_vpp = ctypes.POINTER(ctypes.c_void_p)()
        self._hip_launch_fn = lib.hipModuleLaunchKernel

    def launch_rocm_fast(self, func, gx, gy, gz, bx, by, bz, shared, raw_stream, vals):
        tls = self._tls
        buf = getattr(tls, "buf", None)
        n = len(vals)
        if buf is None or len(buf[0]) < n:
            cap = max(256, n)
            slots = (ctypes.c_uint64 * cap)()
            base = ctypes.addressof(slots)
            ptrs = (ctypes.c_void_p * cap)(*[base + i * 8 for i in range(cap)])
            ptrs_p = ctypes.cast(ptrs, ctypes.POINTER(ctypes.c_void_p))
            buf = (slots, ptrs, ptrs_p)
            tls.buf = buf
        slots, _ptrs, ptrs_p = buf
        for i, v in enumerate(vals):
            slots[i] = v
        rc = self._hip_launch_fn(
            func, gx, gy, gz, bx, by, bz, shared,
            0 if raw_stream is None else raw_stream,
            ptrs_p, self._null_vpp,
        )
        if rc != 0:
            self.check(rc, "hipModuleLaunchKernel")

    @staticmethod
    def _sig(fn, argtypes):
        fn.argtypes = argtypes
        fn.restype = ctypes.c_int

    def check(self, res, what):
        if res != 0:
            if self.is_rocm:
                try:
                    msg = self.lib.hipGetErrorString(res)
                except EXPECTED as exc:
                    swallowed("triton/backend.py check: hipGetErrorString", exc)
                    msg = None
                raise JittorTritonError("%s -> hipError %d (%s)" % (
                    what, res, msg.decode() if msg else "?"))
            s = ctypes.c_char_p()
            try:
                self.lib.cuGetErrorString(res, ctypes.byref(s))
            except EXPECTED as exc:
                swallowed("triton/backend.py check: self.lib.cuGetErrorString(res, ctypes.byref(s))", exc)
            raise JittorTritonError("%s -> CUresult %d (%s)" % (
                what, res, s.value.decode() if s.value else "?"))

    @classmethod
    def get(cls, ordinal=0):
        """The driver bound to CUDA device ``ordinal``.

        One instance per device: the primary context, the loaded cubin modules
        and the CUfunction handles are all context-specific, so device 1 needs
        its own driver rather than device 0's.
        """
        ordinal = int(ordinal)
        inst = cls._insts.get(ordinal)
        if inst is None:
            with cls._lock:
                inst = cls._insts.get(ordinal)
                if inst is None:
                    inst = cls(ordinal)
                    cls._insts[ordinal] = inst
        return inst

    def get_function(self, cubin, name):
        """Load (and cache) the cubin module + return the named CUfunction.

        The cache is keyed by ``id(cubin)``, which is only meaningful while that
        object is alive: once the caller drops its cubin, CPython is free to put
        a different bytes object at the same address, and the next lookup would
        hand back the CUfunction of an unrelated kernel -- it launches cleanly
        and writes nothing where this kernel's output was expected. So the cache
        keeps the cubin alive alongside the module, which pins the address for
        as long as the entry can be found.
        """
        mkey = id(cubin)
        entry = self._modules.get(mkey)
        if entry is not None:
            mod = entry[0]
            canon_mkey = mkey
        else:
            raw_bytes = cubin if type(cubin) is bytes else bytes(cubin)
            ckey = (len(raw_bytes), hashlib.sha256(raw_bytes).digest())
            by_hash = getattr(self, "_modules_by_hash", None)
            if by_hash is None:
                by_hash = self._modules_by_hash = {}
            hent = by_hash.get(ckey)
            if hent is not None and hent[2] == raw_bytes:
                canon_mkey, mod, _ = hent
            else:
                image = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
                mod = ctypes.c_void_p()
                if self.is_rocm:
                    self.check(self.lib.hipModuleLoadData(
                        ctypes.byref(mod), ctypes.cast(image, ctypes.c_void_p)),
                        "hipModuleLoadData")
                else:
                    self.check(self.lib.cuModuleLoadData(
                        ctypes.byref(mod), ctypes.cast(image, ctypes.c_void_p)),
                        "cuModuleLoadData")
                self._modules[mkey] = (mod, cubin)
                canon_mkey = mkey
                if hent is None:
                    by_hash[ckey] = (mkey, mod, raw_bytes)
        fkey = (canon_mkey, name)
        fn = self._funcs.get(fkey)
        if fn is None:
            fn = ctypes.c_void_p()
            if self.is_rocm:
                self.check(self.lib.hipModuleGetFunction(
                    ctypes.byref(fn), mod, name.encode()), "hipModuleGetFunction")
            else:
                self.check(self.lib.cuModuleGetFunction(
                    ctypes.byref(fn), mod, name.encode()), "cuModuleGetFunction")
            self._funcs[fkey] = fn
        return fn

    def ensure_ctx(self):
        if self.is_rocm:
            cur = ctypes.c_int(-1)
            self.check(self.lib.hipGetDevice(ctypes.byref(cur)), "hipGetDevice")
            if cur.value != self.ordinal:
                self.check(self.lib.hipSetDevice(ctypes.c_int(self.ordinal)), "hipSetDevice")
            return
        self.check(self.lib.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")
        # The bounce buffers go through cudaMalloc (runtime API, current device)
        # and are read by a kernel launched in the driver context above, so the
        # runtime device has to be this one too.
        if self.rt is not None:
            r = self.rt.cudaSetDevice(ctypes.c_int(self.ordinal))
            if r != 0:
                raise JittorTritonError("cudaSetDevice -> cudaError %d" % r)

    def alloc(self, nbytes):
        """Allocate device memory via the runtime API (works on jittor's context;
        the driver ``cuMemAlloc`` does not — see :meth:`_load_cudart`)."""
        if self.rt is None:
            # last-resort driver path (kept for completeness; usually fails here)
            self.ensure_ctx()
            ptr = ctypes.c_void_p()
            self.check(self.lib.cuMemAlloc(ctypes.byref(ptr),
                                           ctypes.c_size_t(nbytes)), "cuMemAlloc")
            return int(ptr.value or 0)
        ptr = ctypes.c_void_p()
        r = self.rt.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes))
        if r != 0:
            raise JittorTritonError("cudaMalloc -> cudaError %d" % r)
        return int(ptr.value or 0)

    def _free_checked(self, ptr_int):
        rt = getattr(self, "rt", None)
        if rt is not None:
            r = rt.cudaFree(ctypes.c_void_p(int(ptr_int)))
            if r not in (0, None):
                raise JittorTritonError("cudaFree -> cudaError %d" % int(r))
            return
        lib = getattr(self, "lib", None)
        if lib is not None:
            r = lib.cuMemFree(ctypes.c_void_p(int(ptr_int)))
            if r not in (0, None):
                raise JittorTritonError("cuMemFree -> cudaError %d" % int(r))
            return
        self.free(ptr_int)

    def free(self, ptr_int):
        try:
            if self.rt is not None:
                self.rt.cudaFree(ctypes.c_void_p(int(ptr_int)))
            else:
                self.lib.cuMemFree(ctypes.c_void_p(int(ptr_int)))
        except EXPECTED as exc:
            swallowed("triton/backend.py free: if self.rt is not None:", exc)

    def memset0(self, ptr_int, nbytes):
        if nbytes <= 0:
            return
        r = self.rt.cudaMemset(ctypes.c_void_p(int(ptr_int)), 0,
                               ctypes.c_size_t(int(nbytes)))
        if r != 0:
            raise JittorTritonError("cudaMemset -> cudaError %d" % r)

    def memset0_async(self, ptr_int, nbytes, stream=None):
        if nbytes <= 0:
            return
        if self.rt is not None and hasattr(self.rt, "cudaMemsetAsync"):
            raw_stream = _launch_stream() if stream is None else stream
            handle = ctypes.c_void_p(0 if raw_stream is None else int(raw_stream))
            r = self.rt.cudaMemsetAsync(
                ctypes.c_void_p(int(ptr_int)), 0, ctypes.c_size_t(int(nbytes)), handle)
            if r != 0:
                raise JittorTritonError("cudaMemsetAsync -> cudaError %d" % r)
            return
        self.memset0(ptr_int, nbytes)

    def flush_l2(self, stream=None):
        """Zero a device buffer >= L2 cache size on the launch stream to evict L2."""
        if self.rt is None:
            return
        nbytes = self._l2_buf_bytes
        if not self._l2_buf:
            nbytes = min(max(int(self.l2_cache_bytes), 16 * 1024 * 1024), 128 * 1024 * 1024)
            try:
                self._l2_buf = self.alloc(nbytes)
                self._l2_buf_bytes = nbytes
            except EXPECTED as exc:
                swallowed("triton/backend.py flush_l2: alloc", exc)
                self._l2_buf = 0
                self._l2_buf_bytes = 0
                return
        self.memset0_async(self._l2_buf, nbytes, stream=stream)

    def time_fn(self, fn, warmup=5, rep=20, flush_l2=True, stream=None,
                pre_fn=None, return_mode="median", quantiles=None):
        """Benchmark a CUDA callable using CUDA Events with L2 cache flush."""
        self.ensure_ctx()
        warmup = max(1, int(warmup))
        rep = max(1, int(rep))
        for _ in range(warmup):
            if pre_fn is not None:
                pre_fn()
            fn()
        self.synchronize()

        raw_stream = _launch_stream() if stream is None else stream
        stream_handle = ctypes.c_void_p(0 if raw_stream is None else int(raw_stream))
        use_events = (self.rt is not None and bool(getattr(self.rt, "_has_cuda_events", False)))
        times = []
        if use_events:
            starts = []
            ends = []
            try:
                for _ in range(rep):
                    se = ctypes.c_void_p()
                    ee = ctypes.c_void_p()
                    if self.rt.cudaEventCreate(ctypes.byref(se)) != 0:
                        raise JittorTritonError("cudaEventCreate failed")
                    starts.append(se)
                    if self.rt.cudaEventCreate(ctypes.byref(ee)) != 0:
                        raise JittorTritonError("cudaEventCreate failed")
                    ends.append(ee)
                for i in range(rep):
                    if pre_fn is not None:
                        pre_fn()
                    if flush_l2:
                        self.flush_l2(stream=raw_stream)
                    r = self.rt.cudaEventRecord(starts[i], stream_handle)
                    if r != 0:
                        raise JittorTritonError("cudaEventRecord(start) -> cudaError %d" % r)
                    fn()
                    r = self.rt.cudaEventRecord(ends[i], stream_handle)
                    if r != 0:
                        raise JittorTritonError("cudaEventRecord(end) -> cudaError %d" % r)
                r = self.rt.cudaEventSynchronize(ends[-1])
                if r != 0:
                    raise JittorTritonError("cudaEventSynchronize -> cudaError %d" % r)
                ms = ctypes.c_float(0.0)
                for i in range(rep):
                    r = self.rt.cudaEventElapsedTime(ctypes.byref(ms), starts[i], ends[i])
                    if r != 0:
                        raise JittorTritonError("cudaEventElapsedTime -> cudaError %d" % r)
                    times.append(float(ms.value))
            finally:
                for ev in starts:
                    self.rt.cudaEventDestroy(ev)
                for ev in ends:
                    self.rt.cudaEventDestroy(ev)
        else:
            for _ in range(rep):
                if pre_fn is not None:
                    pre_fn()
                if flush_l2:
                    self.flush_l2(stream=raw_stream)
                self.synchronize()
                t0 = time.perf_counter()
                fn()
                self.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)

        times.sort()
        n = len(times)
        if quantiles is not None:
            out = []
            for q in quantiles:
                qf = max(0.0, min(1.0, float(q)))
                pos = qf * (n - 1)
                lo = int(pos)
                hi = min(lo + 1, n - 1)
                frac = pos - lo
                out.append(times[lo] * (1.0 - frac) + times[hi] * frac)
            return out
        if return_mode == "mean":
            return sum(times) / float(n)
        if return_mode == "min":
            return times[0]
        if return_mode == "max":
            return times[-1]
        mid = n // 2
        if n % 2 == 1:
            return times[mid]
        return 0.5 * (times[mid - 1] + times[mid])

    #: cudaMemcpyKind.cudaMemcpyDeviceToDevice
    _MEMCPY_D2D = 3

    def copy_dtod_async(self, dst_ptr_int, src_ptr_int, nbytes, stream=None):
        """DtoD copy issued on ``stream`` -- by default the triton launch stream.

        The guard's bounce copies are strictly ordered around the kernel: the
        host writes the payload into the guarded buffer, the kernel reads (and
        for an output writes) it, then the payload is copied back. Issuing all
        three on one stream is enough for that ordering, so nothing needs to
        wait in between -- which is what the blocking ``cudaMemcpy`` did. Each
        blocking copy drains the device, and on MiniMax-H3's video VAE (4
        bounced operands, 9,072 launches) the copy-back alone was 2.4 ms of a
        5.0 ms launch.
        """
        if nbytes <= 0:
            return
        raw_stream = _launch_stream() if stream is None else stream
        handle = ctypes.c_void_p(0 if raw_stream is None else int(raw_stream))
        r = self.rt.cudaMemcpyAsync(ctypes.c_void_p(int(dst_ptr_int)),
                                    ctypes.c_void_p(int(src_ptr_int)),
                                    ctypes.c_size_t(int(nbytes)),
                                    self._MEMCPY_D2D, handle)
        if r != 0:
            raise JittorTritonError("cudaMemcpyAsync(D2D) -> cudaError %d" % r)

    # ------------------------------------------------------------------ #
    #  guarded bounce-buffer pool (over-read tolerance — see run())
    # ------------------------------------------------------------------ #
    #: reusable device buffers keyed by capacity bucket -> list of free device ptrs
    class _OwnedGuardPool:
        __slots__ = ("drv", "pool", "quarantine", "scratch_quarantine")

        def __init__(self, drv):
            self.drv = drv
            self.pool = {}
            self.quarantine = []
            self.scratch_quarantine = []

        def __del__(self):
            pool = self.pool
            quar = self.quarantine
            squar = self.scratch_quarantine
            if not pool and not quar and not squar:
                return
            self.pool = {}
            self.quarantine = []
            self.scratch_quarantine = []
            drv = self.drv
            free_fn = getattr(drv, "free", None)
            if free_fn is None:
                return
            for entries in pool.values():
                for entry in entries:
                    ptr = entry[0] if isinstance(entry, tuple) else entry
                    try:
                        free_fn(ptr)
                    except EXPECTED as exc:
                        swallowed("triton/backend.py _OwnedGuardPool.__del__: free", exc)
            for base, _cap in quar:
                try:
                    free_fn(base)
                except EXPECTED as exc:
                    swallowed("triton/backend.py _OwnedGuardPool.__del__: free_quarantine", exc)
            for ptr in squar:
                try:
                    free_fn(ptr)
                except EXPECTED as exc:
                    swallowed("triton/backend.py _OwnedGuardPool.__del__: free_scratch_quarantine", exc)

    class _OwnedOrderEvent:
        __slots__ = ("rt", "ev")

        def __init__(self, rt, ev):
            self.rt = rt
            self.ev = ev

        def __del__(self):
            ev = self.ev
            self.ev = None
            if ev is not None:
                destroy = getattr(self.rt, "cudaEventDestroy", None)
                if destroy is not None:
                    try:
                        rc = destroy(ev)
                        if rc not in (0, None):
                            swallowed(
                                "triton/backend.py _OwnedOrderEvent.__del__: destroy",
                                JittorTritonError("cudaEventDestroy -> error %d" % int(rc)),
                            )
                    except EXPECTED as exc:
                        swallowed("triton/backend.py _OwnedOrderEvent.__del__: destroy", exc)

    class _OwnedEventPool:
        __slots__ = ("rt", "events")

        def __init__(self, rt):
            self.rt = rt
            self.events = []

    def _guard_pool_holder(self):
        # Thread-local guard pool: the default launch stream is per-thread
        # (PTDS 0x2), so thread A's released bounce buffer must never be
        # reacquired immediately by thread B's stream without synchronization.
        tls = getattr(self, "_gpool_tls", None)
        if tls is None:
            tls = self._gpool_tls = threading.local()
        holder = getattr(tls, "holder", None)
        if holder is None:
            holder = tls.holder = _Driver._OwnedGuardPool(self)
        return holder

    def _guard_pool(self):
        return self._guard_pool_holder().pool

    def _quarantine_guard(self, base, cap):
        self._guard_pool_holder().quarantine.append((base, cap))

    def _quarantine_scratch(self, ptr):
        self._guard_pool_holder().scratch_quarantine.append(ptr)

    def _reclaim_quarantined_guards(self):
        holder = self._guard_pool_holder()
        q = holder.quarantine
        if not q:
            return
        pending = list(q)
        q.clear()
        pool = holder.pool
        for base, cap in pending:
            pool.setdefault(cap, []).append((base, _UNBOUND_GUARD_STREAM, None))

    def _reclaim_quarantined_scratch(self):
        sq = self._guard_pool_holder().scratch_quarantine
        if not sq:
            return
        free_fn = getattr(self, "_free_checked", self.free)
        pending = list(sq)
        sq.clear()
        for idx, ptr in enumerate(pending):
            try:
                free_fn(ptr)
            except EXPECTED as exc:
                # Re-retain any remaining pointers if checked free fails.
                sq.extend(pending[idx:])
                swallowed("triton/backend.py _reclaim_quarantined_scratch: free", exc)
                return

    def guard_acquire(self, payload_bytes, guard_bytes, stream=None):
        """A device buffer holding ``payload_bytes`` data + ``guard_bytes`` slack.

        Backed by a runtime ``cudaMalloc`` (the driver ``cuMemAlloc`` fails on
        jittor's context — see :meth:`_load_cudart`). Buffers are pooled per host
        thread by power-of-two capacity bucket so an autotuner sweep / model
        reuses allocations safely without cross-thread stream hazards. The guard
        tail is zeroed asynchronously on the launch stream so a masked over-read
        past the payload sees deterministic 0.0 without stalling unrelated streams.
        """
        need = int(payload_bytes) + int(guard_bytes)
        # round capacity up to a power of two (>= 4 KiB) to bound pool fragmentation
        cap = 4096
        while cap < need:
            cap <<= 1
        pool = self._guard_pool()
        free = pool.get(cap)
        stats_on = _stats_on()
        prev_stream = _UNBOUND_GUARD_STREAM
        prev_ev = None
        if free:
            match_idx = -1
            for i in range(len(free) - 1, -1, -1):
                entry = free[i]
                if isinstance(entry, tuple):
                    es = entry[1]
                    eev = entry[2] if len(entry) >= 3 else None
                else:
                    es = _UNBOUND_GUARD_STREAM
                    eev = None
                if es is _UNBOUND_GUARD_STREAM or (es == stream and eev is None):
                    match_idx = i
                    break
            entry = free.pop(match_idx)
            if isinstance(entry, tuple):
                if len(entry) >= 3:
                    base, prev_stream, prev_ev = entry[0], entry[1], entry[2]
                else:
                    base, prev_stream, prev_ev = entry[0], entry[1], None
            else:
                base, prev_stream, prev_ev = entry, _UNBOUND_GUARD_STREAM, None
        else:
            _t_alloc = time.perf_counter() if stats_on else 0.0
            base = self.alloc(cap)
            if stats_on:
                _STATS["alloc_t"] += time.perf_counter() - _t_alloc
                _STATS["alloc_n"] += 1
        # Order reuse: if a completion event was recorded (non-permanent user stream),
        # ALWAYS wait on it regardless of raw handle equality (guards against recycled handles).
        # Permanent PTDS/legacy streams have prev_ev=None and use the fast same-stream skip.
        _t_zero = time.perf_counter() if stats_on else 0.0
        try:
            if prev_ev is not None and prev_ev.ev is not None:
                self._wait_stream_event(stream, prev_ev)
            elif prev_stream is not _UNBOUND_GUARD_STREAM and prev_stream != stream:
                self.order_stream_after(stream, prev_stream)
        except BaseException:
            self._guard_pool().setdefault(cap, []).append((base, prev_stream, prev_ev))
            raise
        # Once ordering succeeded, memset0_async may submit GPU work on `stream` before
        # an exception/KeyboardInterrupt arrives. Never restore stale (prev_stream, prev_ev);
        # bind ownership to `stream` via guard_release, or quarantine if release fails.
        try:
            self.memset0_async(base + int(payload_bytes), cap - int(payload_bytes), stream=stream)
        except BaseException as memset_exc:
            released = False
            try:
                self.guard_release(base, cap, stream=stream)
                released = True
            except _TritonStreamOrderError as order_exc:
                raise order_exc from memset_exc
            except EXPECTED as rel_exc:
                swallowed("triton/backend.py guard_acquire: release after failed memset", rel_exc)
            finally:
                if not released:
                    self._quarantine_guard(base, cap)
            raise
        if stats_on:
            _STATS["memset_t"] += time.perf_counter() - _t_zero
        return base, cap

    def order_stream_after(self, dst_stream, src_stream):
        """Order ``dst_stream`` after ``src_stream`` via a non-blocking GPU event."""
        dst_int = 0 if dst_stream is None else int(dst_stream)
        src_int = 0 if src_stream is None else int(src_stream)
        if dst_int == src_int:
            return
        rt = getattr(self, "rt", None)
        if (rt is not None and getattr(rt, "_has_stream_wait_event", False)
                and getattr(rt, "_has_cuda_events", False)):
            tls = getattr(self, "_order_event_tls", None)
            if tls is None:
                tls = self._order_event_tls = threading.local()
            if self.is_rocm:
                # HIP forbids re-recording an event whose prior recording is
                # still pending; pick an idle pooled event via hipEventQuery
                # (cudaEventQuery on _HipRuntimeProxy) or create a fresh one.
                epool = getattr(tls, "rocm_pool", None)
                if epool is None or epool.rt is not rt:
                    epool = tls.rocm_pool = _Driver._OwnedEventPool(rt)
                query_fn = getattr(rt, "cudaEventQuery", None)
                ev = None
                if query_fn is not None:
                    for h in epool.events:
                        if h.ev is not None:
                            rc = query_fn(h.ev)
                            if rc == 0:
                                ev = h.ev
                                break
                            if rc != _HIP_ERROR_NOT_READY:
                                raise _TritonStreamOrderError(
                                    "hipEventQuery(order) -> hipError %d" % int(rc)
                                )
                if ev is None:
                    new_ev = ctypes.c_void_p()
                    create_flags = getattr(rt, "cudaEventCreateWithFlags", None)
                    if create_flags is not None:
                        r = create_flags(ctypes.byref(new_ev), ctypes.c_uint(0x2))
                    else:
                        r = rt.cudaEventCreate(ctypes.byref(new_ev))
                    if r != 0:
                        raise _TritonStreamOrderError("cudaEventCreate(order) -> cudaError %d" % r)
                    holder = _Driver._OwnedOrderEvent(rt, new_ev)
                    if query_fn is not None and len(epool.events) < 32:
                        epool.events.append(holder)
                    ev = new_ev
            else:
                holder = getattr(tls, "holder", None)
                if holder is None or holder.rt is not rt or holder.ev is None:
                    ev = ctypes.c_void_p()
                    create_flags = getattr(rt, "cudaEventCreateWithFlags", None)
                    if create_flags is not None:
                        r = create_flags(ctypes.byref(ev), ctypes.c_uint(0x2))
                    else:
                        r = rt.cudaEventCreate(ctypes.byref(ev))
                    if r != 0:
                        raise _TritonStreamOrderError("cudaEventCreate(order) -> cudaError %d" % r)
                    holder = tls.holder = _Driver._OwnedOrderEvent(rt, ev)
                ev = holder.ev
            r = rt.cudaEventRecord(ev, ctypes.c_void_p(src_int))
            if r != 0:
                raise _TritonStreamOrderError("cudaEventRecord(order) -> cudaError %d" % r)
            r = rt.cudaStreamWaitEvent(ctypes.c_void_p(dst_int), ev, ctypes.c_uint(0))
            if r != 0:
                raise _TritonStreamOrderError("cudaStreamWaitEvent -> cudaError %d" % r)
            return
        if self.is_rocm:
            r = self.lib.hipStreamSynchronize(ctypes.c_void_p(src_int))
            if r != 0:
                raise _TritonStreamOrderError("hipStreamSynchronize -> hipError %d" % int(r))
        else:
            r = self.lib.cuStreamSynchronize(ctypes.c_void_p(src_int))
            if r != 0:
                raise _TritonStreamOrderError("cuStreamSynchronize -> cudaError %d" % int(r))

    def _record_completion_event(self, stream_int):
        rt = getattr(self, "rt", None)
        if not (rt is not None and getattr(rt, "_has_stream_wait_event", False)
                and getattr(rt, "_has_cuda_events", False)):
            return None
        ev = ctypes.c_void_p()
        create_flags = getattr(rt, "cudaEventCreateWithFlags", None)
        if create_flags is not None:
            r = create_flags(ctypes.byref(ev), ctypes.c_uint(0x2))
        else:
            r = rt.cudaEventCreate(ctypes.byref(ev))
        if r != 0:
            raise _TritonStreamOrderError("cudaEventCreate(guard) -> cudaError %d" % r)
        holder = _Driver._OwnedOrderEvent(rt, ev)
        r = rt.cudaEventRecord(ev, ctypes.c_void_p(stream_int))
        if r != 0:
            raise _TritonStreamOrderError("cudaEventRecord(guard) -> cudaError %d" % r)
        return holder

    def _wait_stream_event(self, dst_stream, ev_holder):
        rt = getattr(self, "rt", None)
        if rt is None or ev_holder is None or ev_holder.ev is None:
            return
        dst_int = 0 if dst_stream is None else int(dst_stream)
        r = rt.cudaStreamWaitEvent(ctypes.c_void_p(dst_int), ev_holder.ev, ctypes.c_uint(0))
        if r != 0:
            raise _TritonStreamOrderError("cudaStreamWaitEvent(guard) -> cudaError %d" % r)

    def guard_release(self, base, cap, stream=_UNBOUND_GUARD_STREAM):
        done_ev = None
        tag_stream = stream
        if stream is not _UNBOUND_GUARD_STREAM:
            stream_int = 0 if stream is None else int(stream)
            # Non-permanent user streams may be destroyed before this buffer is
            # next acquired; record a completion event now while `stream` is valid.
            if stream_int not in (0, _CUDA_STREAM_PER_THREAD):
                rt = getattr(self, "rt", None)
                if (rt is not None and getattr(rt, "_has_stream_wait_event", False)
                        and getattr(rt, "_has_cuda_events", False)):
                    done_ev = self._record_completion_event(stream_int)
                elif getattr(self, "lib", None) is not None:
                    if self.is_rocm:
                        r = self.lib.hipStreamSynchronize(ctypes.c_void_p(stream_int))
                        if r != 0:
                            raise _TritonStreamOrderError("hipStreamSynchronize -> hipError %d" % int(r))
                    else:
                        r = self.lib.cuStreamSynchronize(ctypes.c_void_p(stream_int))
                        if r != 0:
                            raise _TritonStreamOrderError("cuStreamSynchronize -> cudaError %d" % int(r))
                    tag_stream = _UNBOUND_GUARD_STREAM
        self._guard_pool().setdefault(cap, []).append((base, tag_stream, done_ev))

    # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
    _ATTR_MAX_DYN_SHARED = 8
    #: kernels (by func handle value) already opted in to large dynamic smem
    _optedin = set()

    def check_shared_memory(self, nbytes):
        if nbytes > self.max_shared_memory:
            from triton.runtime.autotuner import OutOfResources
            raise OutOfResources(nbytes, self.max_shared_memory, "shared memory")

    def ensure_dynamic_shared(self, func, nbytes):
        """Opt a kernel in to >48 KB dynamic shared memory (required on sm_70+).

        Triton's fused kernels (flash-attention, big tiles) routinely exceed the
        48 KB static cap; without this opt-in ``cuLaunchKernel`` returns
        ``CUDA_ERROR_INVALID_VALUE``. Idempotent per function handle.
        """
        if self.is_rocm or nbytes <= 49152:
            return
        key = (func.value, nbytes)
        if key in self._optedin:
            return
        self.check(self.lib.cuFuncSetAttribute(
            func, ctypes.c_int(self._ATTR_MAX_DYN_SHARED), ctypes.c_int(nbytes)),
            "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)")
        self._optedin.add(key)

    def launch(self, func, grid, block, shared, params, stream=None):
        gx, gy, gz = grid
        bx, by, bz = block
        raw_stream = _launch_stream() if stream is None else stream
        stream_handle = ctypes.c_void_p(0 if raw_stream is None else int(raw_stream))
        if self.is_rocm:
            self.check(self.lib.hipModuleLaunchKernel(
                func,
                ctypes.c_uint(gx), ctypes.c_uint(gy), ctypes.c_uint(gz),
                ctypes.c_uint(bx), ctypes.c_uint(by), ctypes.c_uint(bz),
                ctypes.c_uint(shared), stream_handle,
                ctypes.cast(params, ctypes.POINTER(ctypes.c_void_p)),
                ctypes.cast(None, ctypes.POINTER(ctypes.c_void_p))),
                "hipModuleLaunchKernel")
            return
        self.check(self.lib.cuLaunchKernel(
            func,
            ctypes.c_uint(gx), ctypes.c_uint(gy), ctypes.c_uint(gz),
            ctypes.c_uint(bx), ctypes.c_uint(by), ctypes.c_uint(bz),
            ctypes.c_uint(shared), stream_handle,
            ctypes.cast(params, ctypes.POINTER(ctypes.c_void_p)),
            ctypes.cast(None, ctypes.POINTER(ctypes.c_void_p))),
            "cuLaunchKernel")

    def launch_cooperative(self, func, grid, block, shared, params, stream=None):
        if not self._has_cooperative_launch:
            raise JittorTritonError("cooperative kernel launch is unavailable")
        gx, gy, gz = grid
        bx, by, bz = block
        raw_stream = _launch_stream() if stream is None else stream
        stream_handle = ctypes.c_void_p(0 if raw_stream is None else int(raw_stream))
        if self.is_rocm:
            self.check(self.lib.hipModuleLaunchCooperativeKernel(
                func,
                ctypes.c_uint(gx), ctypes.c_uint(gy), ctypes.c_uint(gz),
                ctypes.c_uint(bx), ctypes.c_uint(by), ctypes.c_uint(bz),
                ctypes.c_uint(shared), stream_handle,
                ctypes.cast(params, ctypes.POINTER(ctypes.c_void_p))),
                "hipModuleLaunchCooperativeKernel")
            return
        self.check(self.lib.cuLaunchCooperativeKernel(
            func,
            ctypes.c_uint(gx), ctypes.c_uint(gy), ctypes.c_uint(gz),
            ctypes.c_uint(bx), ctypes.c_uint(by), ctypes.c_uint(bz),
            ctypes.c_uint(shared), stream_handle,
            ctypes.cast(params, ctypes.POINTER(ctypes.c_void_p))),
            "cuLaunchCooperativeKernel")

    def synchronize(self):
        # Prefer the runtime ``cudaDeviceSynchronize``: it shares jittor's runtime
        # context cleanly and reliably surfaces a launch's async errors, whereas the
        # driver ``cuCtxSynchronize`` can disagree with the runtime's view on
        # jittor's context. Fall back to the driver call if the runtime is absent.
        if self.rt is not None:
            r = self.rt.cudaDeviceSynchronize()
            if r != 0:
                raise JittorTritonError("cudaDeviceSynchronize -> cudaError %d" % r)
            return
        self.check(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")


# --------------------------------------------------------------------------- #
#  dtype mapping (jittor/torch-style dtype string -> triton type code)
# --------------------------------------------------------------------------- #
_DT = {
    "float64": "fp64", "float32": "fp32", "float16": "fp16", "bfloat16": "bf16",
    "int64": "i64", "int32": "i32", "int16": "i16", "int8": "i8",
    "uint64": "u64", "uint32": "u32", "uint16": "u16", "uint8": "u8",
    "bool": "i1",
}


def _dtype_name(x):
    # Var.dtype may stringify as 'float32' or (under torch-compat) 'torch.float32'
    return str(x).split(".")[-1].strip()


_JT_MOD = None
_JT_VAR_TYPE = None
_IS_ROCM_BACKEND = None


def _get_jt():
    global _JT_MOD, _JT_VAR_TYPE, _IS_ROCM_BACKEND
    if _JT_MOD is None:
        import jittor as jt
        _JT_MOD = jt
        _JT_VAR_TYPE = jt.Var
        _IS_ROCM_BACKEND = bool(getattr(jt.compiler, "has_rocm", False))
    return _JT_MOD


def _is_var(v):
    vt = _JT_VAR_TYPE
    if vt is None:
        _get_jt()
        vt = _JT_VAR_TYPE
    return type(v) is vt or isinstance(v, vt)


def _is_tensor(v):
    """True for a launchable tensor arg: a jittor ``Var`` *or* any torch-like
    tensor (duck-typed: has ``data_ptr`` + ``dtype`` + ``shape``).

    Under jittor's torch shim a "torch tensor" *is* a jittor ``Var``, so the
    isinstance branch already covers ``import jittor as torch`` code; the
    duck-typed branch additionally accepts a genuine torch.Tensor (or any
    tensor wrapper) so "torch-compatible triton" works regardless of how the
    tensor object is presented.
    """
    if _is_var(v):
        return True
    triton_pkg = sys.modules.get(__package__) or sys.modules.get("jittor.compat.triton")
    if triton_pkg is not None:
        checker = getattr(triton_pkg, "is_compile_only_descriptor", None)
        if checker is not None and checker(v):
            return False
    return hasattr(v, "data_ptr") and hasattr(v, "dtype") and hasattr(v, "shape")


def _tensor_ptr(v):
    """Device base pointer of a tensor arg.

    Jittor's legacy ``raw_ptr`` property is CPU-oriented: it materialises and
    migrates the Var to host before returning a pointer. Triton kernels need a
    CUDA device pointer, so prefer the torch-shim-only ``device_raw_ptr`` when a
    Jittor build provides it.
    """
    def _resolve():
        if _is_var(v):
            # The launch already syncs the graph once; reading the pointer per
            # operand through `device_raw_ptr` repeated that sync for every
            # argument (measured: the pack phase was ~99% of a 674 s decode).
            # The launch materialises the graph once above; `device_raw_ptr`
            # syncs the device on every read, and in the fast path
            # (`JITTOR_TORCH_SHIM`) that per-argument sync was the *only*
            # materialisation point -- so it flushed a larger and larger
            # pending graph (3.6 ms per pointer early in a VAE decode, ~1.3 s
            # later: 673 s of a 710 s request). `device_ptr_ready` reads the
            # device pointer and still migrates a host-resident operand.
            ready = getattr(v, "device_ptr_ready", None)
            if ready is not None:
                return int(ready)
            ptr = getattr(v, "device_raw_ptr", None)
            if ptr is not None:
                return int(ptr)
            return int(v.raw_ptr)
        return int(v.data_ptr())

    if not _stats_on():
        return _resolve()
    _t = time.perf_counter()
    _STATS["ptr_n"] += 1
    try:
        return _resolve()
    finally:
        _STATS["ptr_t"] += time.perf_counter() - _t


#: bytes per element, by triton type code (the value side of ``_DT``)
_TCODE_BYTES = {
    "fp64": 8, "fp32": 4, "fp16": 2, "bf16": 2,
    "i64": 8, "i32": 4, "i16": 2, "i8": 1,
    "u64": 8, "u32": 4, "u16": 2, "u8": 1, "i1": 1,
}


def _tensor_nbytes(v, ptr_sig):
    """Byte footprint of a tensor arg, from its element count and dtype width.

    ``ptr_sig`` is the ``"*xx"`` triton pointer signature already computed for the
    arg; we strip the ``*`` to size one element. Element count comes from the
    shape (contiguous tensors — which triton requires for these kernels anyway).
    """
    try:
        elsize = _TCODE_BYTES.get(ptr_sig[1:], 0)
        if elsize == 0:
            return 0
        shape = getattr(v, "shape", None)
        if shape is None:
            return 0
        n = 1
        for s in shape:
            n *= int(s)
        return n * elsize
    except EXPECTED as exc:
        swallowed("triton/backend.py _tensor_nbytes: elsize = _TCODE_BYTES.get(ptr_sig[1:], 0)", exc)
        return 0


def _tensor_byte_range(value, pointer, signature):
    """Conservative addressed bytes, including holes in a strided view."""
    itemsize = _TCODE_BYTES.get(signature[1:], 0)
    if not itemsize:
        return None
    shape = tuple(int(size) for size in value.shape)
    if any(size == 0 for size in shape):
        return pointer, pointer
    accessor = getattr(value, "_storage_strides" if _is_var(value) else "stride", None)
    if not callable(accessor):
        if _tensor_is_contiguous(value):
            return pointer, pointer + _tensor_nbytes(value, signature)
        return None
    strides = tuple(int(stride) for stride in accessor())
    if len(strides) != len(shape):
        return None
    extents = [(size - 1) * stride * itemsize for size, stride in zip(shape, strides)]
    return (pointer + sum(min(0, extent) for extent in extents),
            pointer + sum(max(0, extent) for extent in extents) + itemsize)


def _overlapping_argument_names(ranges):
    """Bouncing overlapping arguments independently changes pointer semantics."""
    if any(bounds is None for bounds in ranges.values()):
        # Unknown layouts cannot establish that another argument is disjoint.
        return set(ranges)
    overlaps = set()
    entries = list(ranges.items())
    for index, (name, (start, end)) in enumerate(entries):
        for other, (other_start, other_end) in entries[index + 1:]:
            if start < end and other_start < other_end and start < other_end and other_start < end:
                overlaps.update((name, other))
    return overlaps


def _tensor_is_cuda(v):
    ic = getattr(v, "is_cuda", None)
    if ic is not None:
        return bool(ic)
    dev = getattr(v, "device", None)
    return dev is not None and "cuda" in str(dev).lower()


def _tensor_is_contiguous(v):
    """Whether an operand's layout is flat, i.e. whether it may be bounced.

    The guard path copies an operand with one flat ``copy_dtod_async`` of
    ``numel * elsize`` bytes taken from ``data_ptr()`` and then hands the kernel
    the *bounce* pointer, while the caller's own stride arguments still describe
    the original layout. That is only self-consistent for a contiguous operand.

    On a non-contiguous operand the copy picks up the wrong elements -- a
    row-strided ``[M, H]`` view of a ``[M, k*H]`` buffer copies the first ``M*H``
    elements of the parent rather than the view's rows -- and the kernel then
    walks off the copied payload with the caller's strides, reading the zeroed
    guard. The launch succeeds and returns silently wrong numbers.

    Measured, MiniMax-H3's AdaLN modulation (``minimax_h3_modulation.py``): the
    DiT passes ``chunk`` views with row stride ``6 * hidden``, and the fused
    ``rms_norm_indexed_scale_shift`` then diverged from its own eager reference
    by 40 (cos 0.985) where the contiguous call agreed bitwise.

    Two operand flavours reach the launch: the shim's torch-shaped ``Tensor``
    (``is_contiguous``) and a raw jittor ``Var`` (``_storage_is_contiguous``).
    Only a genuine ``bool`` is trusted from either -- jittor's ``Var.__getattr__``
    synthesises a proxy for unknown names, so a plain ``getattr`` probe can
    return something that merely looks callable. Strides are the last resort, and
    an operand whose layout cannot be established is reported as non-contiguous:
    skipping the bounce only risks a masked over-read reaching the allocator's
    slack instead of the guard, whereas bouncing something strided corrupts
    results.
    """
    for name in ("_storage_is_contiguous", "is_contiguous"):
        accessor = getattr(v, name, None)
        if accessor is None:
            continue
        try:
            result = accessor() if callable(accessor) else accessor
        except EXPECTED as exc:
            swallowed("triton/backend.py _tensor_is_contiguous: %s" % name, exc)
            continue
        if isinstance(result, bool):
            return result
    strides = getattr(v, "stride", None)
    try:
        shape = [int(s) for s in v.shape]
        got = strides() if callable(strides) else getattr(v, "_storage_strides")
        got = [int(s) for s in (got() if callable(got) else got)]
    except EXPECTED as exc:
        swallowed("triton/backend.py _tensor_is_contiguous: shape/stride", exc)
        return False
    if len(shape) != len(got):
        return False
    # Row-major check: walking inward, each kept dim's stride must be the product
    # of the sizes already passed. Size-1 dims carry no information.
    want = 1
    for size, stride in zip(reversed(shape), reversed(got)):
        if size > 1 and stride != want:
            return False
        want *= max(size, 1)
    return True


_POINTER_SIGNATURES = {
    prefix + name: "*" + code
    for name, code in _DT.items()
    for prefix in ("", "torch.")
}


def _ptr_sig(var):
    # Native NanoString dtypes need not be hashable. Both launch paths
    # share the spelling table, including the torch-prefixed aliases.
    spelling = str(var.dtype)
    signature = _POINTER_SIGNATURES.get(spelling)
    if signature is None:
        name = _dtype_name(spelling)
        signature = _POINTER_SIGNATURES.get(name)
        if signature is None:
            raise JittorTritonError("unsupported jittor Var dtype for triton: %r" % name)
    return signature


def _scalar_sig(v):
    if isinstance(v, bool):
        return "i1"
    if isinstance(v, int):
        if -(2 ** 31) <= v < 2 ** 31:
            return "i32"
        if -(2 ** 63) <= v < 2 ** 63:
            return "i64"
        if 2 ** 63 <= v < 2 ** 64:
            return "u64"
        raise OverflowError("integer to be specialized too large to represent: %r" % (v,))
    if isinstance(v, float):
        return "fp32"
    raise JittorTritonError(
        "unsupported scalar kernel arg type %r (value %r); only int/float/bool "
        "scalars, jittor Vars, and tl.constexpr are supported." % (type(v).__name__, v))


def _reject_tensor_in_constexpr(value):
    """Reject tensors nested anywhere inside a compile-time constant."""
    import sys as _sys

    constexpr_types = tuple(
        cls for mod_name in ("triton.language", "triton.language.core", "jittor.compat.triton.language")
        for cls in (getattr(_sys.modules.get(mod_name), "constexpr", None),)
        if isinstance(cls, type)
    )
    seen = set()

    def contains_tensor(item):
        if _is_tensor(item):
            return True
        if constexpr_types and isinstance(item, constexpr_types):
            return contains_tensor(item.value)
        if isinstance(item, (tuple, list, set, frozenset)):
            obj_id = id(item)
            if obj_id in seen:
                return False
            seen.add(obj_id)
            return any(contains_tensor(child) for child in item)
        if isinstance(item, dict):
            obj_id = id(item)
            if obj_id in seen:
                return False
            seen.add(obj_id)
            return any(contains_tensor(k) or contains_tensor(v) for k, v in item.items())
        return False

    if contains_tensor(value):
        raise JittorTritonError("tensor cannot be a compile-time constant")
    return value


def _tuple_signature(name, value, index, constants, runtime):
    """Keep Triton's signature tree, emitting only ABI slots in depth-first order.

    ASTSource keys constexprs by integer path. Runtime names start with the
    Python parameter name so two leaves of one tuple never share a pointer slot.
    """
    from triton.language import constexpr

    def visit(item, path):
        if isinstance(item, tuple):
            if type(item) is not tuple:
                raise JittorTritonError("unsupported tuple subclass for kernel argument %r" % name)
            return tuple(visit(child, path + (i,)) for i, child in enumerate(item))
        # Triton specializes 1 inside a tuple even for do_not_specialize
        # parameters. A bool is a runtime u1, including True.
        if item is None or isinstance(item, constexpr) or (type(item) is int and item == 1):
            constant = item.value if isinstance(item, constexpr) else item
            _reject_tensor_in_constexpr(constant)
            constants[(index,) + path] = constant
            return "constexpr"
        if _is_tensor(item):
            kind = _ptr_sig(item)
        else:
            kind = "u1" if isinstance(item, bool) else _scalar_sig(item)
        runtime.append(((name,) + path, kind, item))
        return kind

    return visit(value, ())


def _pack_scalar(sig, v):
    """ctypes value object whose bytes are the kernel arg (width per ``sig``)."""
    if sig == "i64":
        return ctypes.c_int64(int(v))
    if sig == "u64":
        return ctypes.c_uint64(int(v))
    if sig in ("u32", "u16", "u8", "u1"):
        return ctypes.c_uint32(int(v))
    if sig in ("i32", "i16", "i8", "i1"):
        return ctypes.c_int32(int(v))
    if sig == "fp32":
        return ctypes.c_float(float(v))
    if sig == "fp64":
        return ctypes.c_double(float(v))
    raise JittorTritonError("cannot pack scalar of triton type %r" % sig)


# --------------------------------------------------------------------------- #
#  PTX parameter counting (safety net: detect arg-packing mismatch loudly)
# --------------------------------------------------------------------------- #
def _ptx_param_count(ptx, name):
    import re
    m = re.findall(re.escape(name) + r"_param_(\d+)", ptx)
    return (max(int(x) for x in m) + 1) if m else 0


# --------------------------------------------------------------------------- #
#  compile cache
# --------------------------------------------------------------------------- #
_COMPILE_CACHE = {}
_compile_lock = threading.Lock()

# --------------------------------------------------------------------------- #
#  over-read guard configuration
# --------------------------------------------------------------------------- #
# Many real-world triton GEMM kernels (notably flex_gemm's split-K /
# masked-implicit-gemm sparse-conv) seed a tile pointer slightly past the end of
# a *small* operand (e.g. ``weight + k_start * BK`` when ``BK > Ci``) and rely on
# the load mask to drop the over-hanging lanes. On a torch caching allocator the
# over-read lands inside the (rounded-up) allocation and is harmless; jittor's
# Vars are exactly sized, so the same masked over-read crosses into an unmapped
# page and faults (cudaErrorIllegalAddress) or returns NaN. To match torch's
# de-facto contract we route every *small* tensor arg through a pooled bounce
# buffer that carries a zeroed trailing guard, then copy the (masked-store) result
# back. Large tensors (feature maps / big outputs) are passed straight through:
# correct kernels never over-read them, and copying them would be wasteful.
#
# GUARD_BYTES — slack appended after each bounced tensor. Bounded by the largest
#   plausible single-tile over-hang: B_tile(<=256) * stride. 256 KiB is generous.
# GUARD_MAX_PAYLOAD — only tensors at/under this size are bounced. Weights and
#   index/segment tables (the operands that get over-read) are far smaller; this
#   keeps multi-MB/GB feature & output tensors on the zero-copy fast path.
GUARD_BYTES = 256 * 1024
GUARD_MAX_PAYLOAD = 64 * 1024 * 1024
#: opt-in over-read bounce-buffer guard (enable via JITTOR_TRITON_GUARD_ENABLE=1)
GUARD_ENABLE = False


#: Per-launch timing, printed under ``JITTOR_TRITON_STATS=1``. The bridge does
#: a device sync, a per-argument pointer lookup and (with the guard on) a
#: bounce copy for every launch, so "the decode is slow" is not actionable
#: without knowing which of them dominates.
_STATS = {"n": 0, "total": 0.0, "sync": 0.0, "pack": 0.0, "launch": 0.0,
          "final": 0.0, "ptr_t": 0.0, "ptr_n": 0, "alloc_t": 0.0, "alloc_n": 0,
          "memset_t": 0.0, "dtod_t": 0.0}
_STATS_ON = None
_STATS_EVERY = 50


def _stats_on():
    global _STATS_ON
    if _STATS_ON is None:
        _STATS_ON = _truthy_env("JITTOR_TRITON_STATS")
    return _STATS_ON


def _stats_atexit():
    if _stats_on():
        _stats_report(final=True)


import atexit as _atexit

_atexit.register(_stats_atexit)


def _stats_report(final=False):
    n = _STATS["n"]
    if not n:
        return
    print("[triton-stats]%s launches=%d total=%.1fs sync=%.1fs pack=%.1fs "
          "launch=%.1fs final=%.1fs avg=%.4fs | ptr=%.1fs/%d alloc=%.1fs/%d "
          "memset=%.1fs dtod=%.1fs"
          % (" final" if final else "", n, _STATS["total"], _STATS["sync"],
             _STATS["pack"], _STATS["launch"], _STATS["final"],
             _STATS["total"] / n, _STATS["ptr_t"], _STATS["ptr_n"],
             _STATS["alloc_t"], _STATS["alloc_n"], _STATS["memset_t"],
             _STATS["dtod_t"]), flush=True)


_ENV_FLAG_CACHE = {}


def _env_nonempty(name, _orig_env=os.environ, _env_data=getattr(os.environ, "_data", None), _name_bytes={}):
    if os.environ is _orig_env and _env_data is not None:
        bkey = _name_bytes.get(name)
        if bkey is None:
            bkey = os.fsencode(name)
            if len(_name_bytes) >= 256:
                _name_bytes.clear()
            _name_bytes[name] = bkey
        return bool(_env_data.get(bkey))
    return bool(os.environ.get(name))


def _env_flag(name, truthy,
              _orig_env=os.environ,
              _env_data=getattr(os.environ, "_data", None),
              _name_bytes={},
              _truthy_b=frozenset((b"1", b"true", b"yes", b"on", b"TRUE", b"True", b"YES", b"ON")),
              _falsey_b=frozenset((b"0", b"false", b"no", b"off", b"FALSE", b"False", b"NO", b"OFF"))):
    """A boolean environment flag, remembered per raw value.

    A padded serving loop reads these flags dozens of times per kernel
    launch; each read goes through ``os.environ`` and its name encoding.
    The raw value is part of the key, so changing the variable still takes
    effect, and the cache is cleared rather than grown without bound.
    """
    if os.environ is _orig_env and _env_data is not None:
        bkey = _name_bytes.get(name)
        if bkey is None:
            bkey = os.fsencode(name)
            if len(_name_bytes) >= 256:
                _name_bytes.clear()
            _name_bytes[name] = bkey
        raw_b = _env_data.get(bkey)
        if not raw_b:
            return False
        if truthy:
            if raw_b in _truthy_b:
                return True
            if raw_b in _falsey_b:
                return False
            return raw_b.strip().lower() in _truthy_b
        if raw_b in _falsey_b:
            return True
        if raw_b in _truthy_b:
            return False
        return raw_b.strip().lower() in _falsey_b
    raw = os.environ.get(name, "")
    key = (name, raw, truthy)
    hit = _ENV_FLAG_CACHE.get(key)
    if hit is not None:
        return hit
    words = ("1", "true", "yes", "on") if truthy else ("0", "false", "no", "off")
    value = str(raw).strip().lower() in words
    if len(_ENV_FLAG_CACHE) >= 256:
        _ENV_FLAG_CACHE.clear()
    _ENV_FLAG_CACHE[key] = value
    return value


def _truthy_env(name):
    return _env_flag(name, True)


def _falsey_env(name):
    return _env_flag(name, False)


def _int_env(name, default):
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return default
    try:
        return int(value)
    except EXPECTED as exc:
        swallowed("triton/backend.py _int_env: return int(value)", exc)
        return default


def _guard_enabled():
    if _truthy_env("JITTOR_TRITON_GUARD_ENABLE"):
        return True
    if _falsey_env("JITTOR_TRITON_GUARD_ENABLE"):
        return False
    return GUARD_ENABLE


def _guard_bytes():
    return max(0, _int_env("JITTOR_TRITON_GUARD_BYTES", GUARD_BYTES))


def _guard_max_payload():
    return max(0, _int_env("JITTOR_TRITON_GUARD_MAX_PAYLOAD", GUARD_MAX_PAYLOAD))


def _fast_sync_enabled():
    """Use the torch-shim/TRELLIS fast path for bridge-mode Triton launches.

    The conservative bridge serialises with Jittor before and after every
    kernel. The fast path relies on launch stream ordering. Guarded copy-back
    is independent of this choice.
    """
    if _falsey_env("JITTOR_TRITON_FAST_SYNC"):
        return False
    return _truthy_env("JITTOR_TRITON_FAST_SYNC") or _truthy_env("JITTOR_TORCH_SHIM")


def _copy_bounced_inputs_back():
    """Return the explicit copy-back override, or None to follow TTIR.

    Output names only control bouncing. A store through e.g. ``c_ptr`` or
    ``o_ptr`` still needs copy-back. Force all copies with ``=1``, or opt out
    with ``=0`` only when bounced operands are read-only. Migrated host writes
    always need their device payload back before the host transfer.
    """
    name = "JITTOR_TRITON_COPY_BOUNCED_INPUTS_BACK"
    if _falsey_env(name):
        return False
    if _truthy_env(name):
        return True
    return None


def _sync_after_launch_enabled(fast_sync=None):
    """Whether to wait for the device after a launch.

    Default: the conservative answer outside the shim, and no wait inside it.
    The launch, its bounce copies and the ops that produce its operands are all
    on ``_launch_stream()``, so the kernel is already ordered against them; the
    wait was there because the bridge used to launch on the legacy stream, which
    has no such order. Measured on the H3 VAE's kernel shape, the wait is 2.07 ms
    of a 2.50 ms launch while the launch stream drains in 0.008 ms -- so it buys
    nothing but latency. ``JITTOR_TRITON_SYNC_AFTER_LAUNCH=1`` restores it,
    ``=0`` removes it everywhere; a launch that allocates global scratch still
    waits, because ``drv.free`` returns that memory to the driver rather than to
    a stream.
    """
    if _truthy_env("JITTOR_TRITON_SYNC_AFTER_LAUNCH"):
        return True
    if _falsey_env("JITTOR_TRITON_SYNC_AFTER_LAUNCH"):
        return False
    return not (_fast_sync_enabled() if fast_sync is None else fast_sync)


def _sync_before_launch_enabled(fast_sync=None):
    if _truthy_env("JITTOR_TRITON_SYNC_BEFORE_LAUNCH"):
        return True
    if _falsey_env("JITTOR_TRITON_SYNC_BEFORE_LAUNCH"):
        return False
    return not (_fast_sync_enabled() if fast_sync is None else fast_sync)


def _looks_like_output_arg(name):
    n = str(name[0] if isinstance(name, tuple) else name).lower()
    return (
        n in ("out", "output", "y", "dst", "grad_input", "grad_weight", "grad_bias")
        or n.endswith("_out")
        or n.endswith("_output")
        or n.startswith("out_")
        or n.startswith("output_")
    )


def _launch_alignment(jitfn, runtime_vals, pointers, positions=None):
    """Return aligned argument positions for Triton's path-based attributes."""
    if positions is None:
        if not hasattr(jitfn, "_pack_args"):
            return ()
        positions = {param.name: i for i, param in enumerate(getattr(jitfn, "params", ()) or ())
                     if not getattr(param, "do_not_specialize", False)
                     and not getattr(param, "do_not_specialize_on_alignment", False)}
    if not positions:
        return ()
    aligned = []
    for name, sig, value in runtime_vals:
        index = positions.get(name[0] if isinstance(name, tuple) else name)
        if index is None:
            continue
        if isinstance(name, tuple):
            index = (index,) + name[1:]
        if sig.startswith("*"):
            ptr = pointers[name]
            if ptr and ptr % 16 == 0:
                aligned.append(index)
        elif type(value) is int and value % 16 == 0:
            aligned.append(index)
    return tuple(aligned)


def _make_ast_source(ASTSource, jitfn, signature, constants, aligned=()):
    """Construct a triton ``ASTSource`` across triton versions.

    triton 3.1 : ``ASTSource(fn, signature, constants, attrs)`` where ``attrs``
                 is a ``triton.compiler.AttrsDescriptor()`` (an opaque "no
                 special-case" specialization hint).
    triton 3.2+ : ``AttrsDescriptor`` was removed from ``triton.compiler``; the
                 4th positional became ``attrs`` (a plain dict, default {}), and
                 ``constants`` is passed as the keyword ``constexprs``. The exact
                 keyword names drifted again across 3.3/3.4, so we probe a few
                 conservative call forms and use the first that constructs.

    Modern compilers receive divisibility only for the verified launch values.
    Argument sizes and the runtime argument list are unchanged.
    """
    # 3.1 / 3.2: AttrsDescriptor is re-exported from triton.compiler and
    # ASTSource(fn, signature, constants, attrs) accepts it positionally.
    try:
        from triton.compiler import AttrsDescriptor as _AD
        return ASTSource(jitfn, signature, constants, _AD())
    except EXPECTED as exc:
        swallowed("triton/backend.py _make_ast_source: from triton.compiler import AttrsDescriptor as _AD", exc)
    if aligned:
        return ASTSource(jitfn, signature, constants,
                         {index if isinstance(index, tuple) else (index,): [("tt.divisibility", 16)]
                          for index in aligned})
    # 3.2+: attrs defaults to None (ASTSource auto-builds an empty descriptor);
    # constants stays positional, but the keyword name drifted across releases.
    last = None
    try:
        return ASTSource(jitfn, signature, constants, None)
    except EXPECTED as e:
        swallowed("triton/backend.py _make_ast_source: return ASTSource(jitfn, signature, constants, None)", e)
        last = e
    for kw in ("constexprs", "constants"):
        try:
            return ASTSource(jitfn, signature, **{kw: constants})
        except EXPECTED as e:
            swallowed("triton/backend.py _make_ast_source: return ASTSource(jitfn, signature, **{kw: constants})", e)
            last = e
    raise JittorTritonError(
        "could not construct triton ASTSource for kernel %r across known "
        "triton API versions: %s: %s" % (
            getattr(jitfn, "__name__", "?"),
            type(last).__name__ if last else "?", last))


def _drv_is_rocm(drv):
    return getattr(drv, "is_rocm", False) is True


def _drv_warp_size(drv, default=32):
    ws = getattr(drv, "warp_size", None)
    return ws if type(ws) is int else default


def _drv_target_backend(drv):
    tb = getattr(drv, "target_backend", None)
    return tb if isinstance(tb, str) else ("hip" if _drv_is_rocm(drv) else "cuda")


def _compile(jitfn, signature, constants, options=None, device=0, aligned=(), *, warmup=False):
    """Compile (cached) and return a dict with cubin/name/launch metadata.

    ``options`` is an optional dict of launch options forwarded to triton
    (currently ``num_warps`` / ``num_stages``); ``None``/empty lets triton pick
    its defaults.

    ``device`` is the device the kernel will be launched on. A cubin is built
    for one compute capability and the cache is keyed on it, so taking the
    capability from device 0 is only right while every device in the box is the
    same model -- and it also built (and primary-context-retained) a driver for
    device 0 in a rank that uses another device and may not be allowed near
    that one.
    """
    expected = {name for name, kind in signature.items() if kind == "constexpr"}
    tuple_abi = any(isinstance(kind, tuple) for kind in signature.values())
    if tuple_abi:
        def count_runtime(kind, path):
            if isinstance(kind, tuple):
                return sum(count_runtime(child, path + (i,)) for i, child in enumerate(kind))
            if kind == "constexpr":
                expected.add(path)
                return 0
            return 1

        runtime_count = sum(count_runtime(kind, (i,)) if isinstance(kind, tuple)
                            else int(kind != "constexpr")
                            for i, kind in enumerate(signature.values()))
    if expected != set(constants):
        raise JittorTritonError("Triton constants must match the constexpr signature slots")

    _insts = getattr(_Driver, "_insts", None)
    drv = _insts.get(device) if _insts is not None else None
    if drv is None:
        drv = _Driver.get(device)
    _ck = globals().get("_const_key_fast")
    if _ck is None and (constants or options):
        def _ck(v):
            if v is None:
                return None
            if isinstance(v, bool):
                return (bool, v)
            if isinstance(v, int):
                return (type(v), v)
            if isinstance(v, float):
                import struct as _struct
                return (type(v), _struct.pack("!d", v))
            if isinstance(v, tuple):
                return (type(v), tuple(_ck(x) for x in v))
            if hasattr(v, "tobytes") and hasattr(v, "dtype"):
                return (type(v), str(v.dtype), v.tobytes())
            return (type(v), v)
    _uncach = globals().get("_UNCACHEABLE_CONST")
    cacheable = True
    if constants:
        _c_pairs = []
        for k, v in constants.items():
            kv = _ck(v)
            if _uncach is not None and kv is _uncach:
                cacheable = False
                break
            _c_pairs.append((k, kv))
        const_items = frozenset(_c_pairs) if cacheable else None
    else:
        const_items = frozenset()
    if cacheable and options:
        _o_pairs = []
        for k, v in options.items():
            kv = _ck(v)
            if _uncach is not None and kv is _uncach:
                cacheable = False
                break
            _o_pairs.append((k, kv))
        opt_items = tuple(sorted(_o_pairs)) if cacheable else None
    else:
        opt_items = ()
    key = (id(jitfn), tuple(sorted(signature.items())),
           const_items, opt_items, drv.arch, aligned) if cacheable else None
    if cacheable:
        cached = _COMPILE_CACHE.get(key)
        if cached is not None:
            return cached

    with _compile_lock:
        if cacheable:
            cached = _COMPILE_CACHE.get(key)
            if cached is not None:
                return cached
        triton = real_triton()
        from triton.compiler import ASTSource
        from triton.backends.compiler import GPUTarget
        is_rocm_drv = _drv_is_rocm(drv)
        target = GPUTarget(
            _drv_target_backend(drv),
            drv.arch,
            _drv_warp_size(drv, 64 if is_rocm_drv else 32),
        )
        try:
            src = _make_ast_source(ASTSource, jitfn, signature, constants, aligned)
            compiled = triton.compile(src, target=target,
                                      options=dict(options) if options else None)
        except Exception as e:
            raise JittorTritonError(
                "upstream triton failed to compile kernel %r: %s: %s" % (
                    getattr(jitfn, "__name__", "?"), type(e).__name__, e)) from e
        md = compiled.metadata
        name = md.name
        ptx = compiled.asm.get("ptx", "")
        asm_key = (
            "hsaco"
            if (is_rocm_drv and ("hsaco" in compiled.asm or "cubin" not in compiled.asm))
            else "cubin"
        )
        binary = compiled.asm[asm_key]
        info = {
            # The key uses id(jitfn). Keep that identity alive while this entry
            # is reusable: otherwise a collected JITFunction's address can be
            # reused by a different kernel with the same argument signature,
            # silently launching the first kernel's cubin for the second one.
            "_kernel_owner": jitfn,
            "compiled": compiled,
            "cubin": binary,
            "name": name,
            "num_warps": int(md.num_warps),
            "shared": int(getattr(md, "shared", 0) or 0),
            "scratch": int(getattr(md, "global_scratch_size", 0) or 0),
            "scratch_align": int(getattr(md, "global_scratch_align", 1) or 1),
            # Which scratch pointers this triton version appends to the kernel's
            # parameter list -- presence of the metadata field is the signal, not
            # the size: a zero-size scratch is still a declared (null) parameter.
            # 3.2 has neither field, 3.7 has both. On ROCm/HCU (triton 3.8+),
            # the backend always emits a global_scratch arg even when metadata
            # omits global_scratch_size.
            "has_scratch": hasattr(md, "global_scratch_size") or is_rocm_drv,
            "profile_scratch": int(getattr(md, "profile_scratch_size", 0) or 0),
            "profile_scratch_align": int(
                getattr(md, "profile_scratch_align", 1) or 1),
            "has_profile_scratch": hasattr(md, "profile_scratch_size"),
            "launch_cooperative_grid": bool(getattr(md, "launch_cooperative_grid", False)),
            "launch_pdl": bool(getattr(md, "launch_pdl", False)),
            "has_tensordesc": bool(getattr(md, "tensordesc_meta", None)),
            "n_ptx_params": _ptx_param_count(ptx, name),
            "ttir": compiled.asm.get("ttir", ""),
            "_cache_key": key,
        }
        if tuple_abi:
            expected_count = runtime_count + info["has_scratch"] + info["has_profile_scratch"]
            if info["n_ptx_params"] != expected_count:
                raise JittorTritonError(
                    "triton tuple arg-count mismatch for %r: expected %d PTX parameters, verified %d"
                    % (name, expected_count, info["n_ptx_params"]))
        if cacheable:
            _COMPILE_CACHE[key] = info

    # Direct triton.compile bypasses JITFunction.run. As in Triton, publish
    # first, then notify outside the lock: hooks can launch kernels or raise.
    runtime = getattr(getattr(triton, "knobs", None), "runtime", None)
    hook = getattr(runtime, "jit_post_compile_hook", None)
    if hook is not None:
        from triton.compiler.compiler import make_backend
        from triton.runtime.jit import compute_cache_key

        # Reconstruct the binder's specialization from the actual ASTSource.
        # The bridge's internal cache key contains process-local identities.
        def specialization_value(kind, path):
            if isinstance(kind, tuple):
                return tuple(specialization_value(child, path + (i,)) for i, child in enumerate(kind))
            if kind == "constexpr":
                return src.constants[path]
            if len(path) > 1 and kind in ("u1", "i1", "fp32", "fp64"):
                return None
            return "D" if path in src.attrs else ""

        specialization = [(kind, specialization_value(kind, (i,)))
                          for i, kind in enumerate(src.signature.values())]
        raw_options = dict(sorted((options or {}).items()))
        hook_key = compute_cache_key({}, specialization, raw_options)
        parsed = make_backend(target).parse_options({**raw_options, **src.parse_options()})
        import contextlib as _contextlib
        import inspect as _inspect

        hook_params = _inspect.signature(jitfn._call_hook).parameters
        use_target = (
            "target" in hook_params
            or any(p.kind == _inspect.Parameter.VAR_POSITIONAL for p in hook_params.values())
            or sum(
                p.kind in (_inspect.Parameter.POSITIONAL_ONLY, _inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for p in hook_params.values()
            ) >= 9
        )
        suspend_batch = globals().get("_without_active_batch")
        batch_ctx = suspend_batch() if suspend_batch is not None else _contextlib.nullcontext()
        with batch_ctx:
            if use_target:
                jitfn._call_hook(hook, hook_key, src.signature, target, device,
                                 src.constants, parsed, [src.attrs], warmup)
            else:
                jitfn._call_hook(hook, hook_key, src.signature, device,
                                 src.constants, parsed, [src.attrs], warmup)
    return info


# --------------------------------------------------------------------------- #
#  the public entry point — called by the patched JITFunction.run
# --------------------------------------------------------------------------- #
def make_do_bench():
    """A torch-free replacement for ``triton.testing.do_bench``.

    Triton's own ``do_bench`` (used by ``@triton.autotune`` to time configs)
    routes through ``torch._dynamo`` for device/stream handling, which is not
    available / compatible in a jittor-without-torch (or mismatched-torch) env.
    Uses CUDA Events with L2 cache flush on the active device's launch stream
    for accurate, low-noise config ranking.
    """
    def _do_bench(fn, warmup=25, rep=100, quantiles=None, grad_to_none=None,
                  return_mode="mean", **kw):
        dev = _current_device(_ambient_runtime())
        dev_idx = 0 if dev is None else dev
        drv = _Driver.get(dev_idx)
        jt = _get_jt()
        bench_stream = _active_compute_stream(jt, dev_idx, _drv_is_rocm(drv))
        n_warm = max(1, min(int(warmup), 10)) if warmup else 5
        n_rep = max(1, min(int(rep), 40)) if rep else 20
        return drv.time_fn(
            fn,
            warmup=n_warm,
            rep=n_rep,
            flush_l2=True,
            stream=bench_stream,
            return_mode=return_mode,
            quantiles=quantiles,
        )

    return _do_bench


#: A ``libcudart`` handle used only to read back and restore the calling
#: thread's current device -- separate from any :class:`_Driver`, because the
#: reading happens before ``run`` knows which device it will launch on.
_AMBIENT_RT = None
_ambient_lock = threading.Lock()


def _ambient_runtime():
    """The cudart/hip handle for reading/restoring the thread's device, or None."""
    global _AMBIENT_RT
    if _AMBIENT_RT is None:
        with _ambient_lock:
            if _AMBIENT_RT is None:
                import jittor as _jt
                if getattr(_jt.compiler, "has_rocm", False):
                    hlib = None
                    for name in ("libamdhip64.so", "libamdhip64.so.6", "/opt/dtk/lib/libamdhip64.so"):
                        try:
                            hlib = ctypes.CDLL(name)
                            break
                        except OSError:
                            continue
                    _AMBIENT_RT = _HipRuntimeProxy(hlib) if hlib is not None else False
                else:
                    _AMBIENT_RT = _Driver._load_cudart() or False
    return _AMBIENT_RT or None


def _current_device(rt):
    """The CUDA device this host thread is bound to, or None if unknowable."""
    if rt is None:
        return None
    dev = ctypes.c_int(-1)
    try:
        if rt.cudaGetDevice(ctypes.byref(dev)) != 0:
            return None
    except EXPECTED as exc:
        swallowed("triton/backend.py _current_device: rt.cudaGetDevice", exc)
        return None
    return int(dev.value)


_FASTLAUNCH_MOD = None


def _fast_launcher():
    """The optional C launcher, or None when it is disabled or unbuildable."""
    global _FASTLAUNCH_MOD
    mod = _FASTLAUNCH_MOD
    if mod is None:
        from . import fastlaunch as mod
        _FASTLAUNCH_MOD = mod
    return mod.load()


_STRUCT_F32 = _struct.Struct("<f")
_STRUCT_U32 = _struct.Struct("<I")
_STRUCT_F64 = _struct.Struct("<d")
_STRUCT_U64 = _struct.Struct("<Q")


def _pack_fp32_bits(v):
    """Pack a Python scalar to IEEE-754 float32 bits matching Native Triton overflow."""
    fv = float(v)
    try:
        return _STRUCT_U32.unpack(_STRUCT_F32.pack(fv))[0]
    except OverflowError:
        return 0xFF800000 if math.copysign(1.0, fv) < 0.0 else 0x7F800000


def _pack_fp64_bits(v):
    """Pack a Python scalar to IEEE-754 float64 bits."""
    return _STRUCT_U64.unpack(_STRUCT_F64.pack(float(v)))[0]


def _make_fp_bits_packer(sig):
    """Shared signed-zero-safe, overflow-safe, thread-safe FP bit packer for generated launchers."""
    copysign = math.copysign
    if sig == "fp32":
        pack = _STRUCT_F32.pack
        unpack = _STRUCT_U32.unpack
        # Immutable (last_float, last_bits, last_sign) tuple swapped atomically
        # ONLY after conversion succeeds — never loses -0.0 and never poisons on error.
        box = [(None, 0, 1.0)]

        def _pack_f32_cached(v):
            fv = float(v)
            c_fv, c_bits, c_sign = box[0]
            if fv == c_fv and (fv != 0.0 or copysign(1.0, fv) == c_sign):
                return c_bits
            try:
                bits = unpack(pack(fv))[0]
            except OverflowError:
                bits = 0xFF800000 if copysign(1.0, fv) < 0.0 else 0x7F800000
            box[0] = (fv, bits, copysign(1.0, fv) if fv == 0.0 else 1.0)
            return bits

        return _pack_f32_cached
    if sig == "fp64":
        pack = _STRUCT_F64.pack
        unpack = _STRUCT_U64.unpack
        box = [(None, 0, 1.0)]

        def _pack_f64_cached(v):
            fv = float(v)
            c_fv, c_bits, c_sign = box[0]
            if fv == c_fv and (fv != 0.0 or copysign(1.0, fv) == c_sign):
                return c_bits
            bits = unpack(pack(fv))[0]
            box[0] = (fv, bits, copysign(1.0, fv) if fv == 0.0 else 1.0)
            return bits

        return _pack_f64_cached
    return None


def _scalar_bits(sig, v):
    """The kernel argument's bytes as one little-endian unsigned integer."""
    if sig in ("i64", "u64"):
        return int(v) & 0xFFFFFFFFFFFFFFFF
    if sig in ("i32", "u32", "i16", "u16", "i8", "u8", "i1", "u1"):
        return int(v) & 0xFFFFFFFF
    if sig == "fp32":
        return _pack_fp32_bits(v)
    if sig == "fp64":
        return _pack_fp64_bits(v)
    raise JittorTritonError("cannot pack scalar of triton type %r" % sig)


_TTIR_READ_OPS = frozenset((
    "tt.load",
    "tt.descriptor_load",
    "tt.experimental_descriptor_load",
))
_TTIR_PURE_PTR_OPS = frozenset((
    "tt.splat",
    "tt.addptr",
    "tt.make_tensor_ptr",
    "tt.advance",
    "tt.bitcast",
    "tt.broadcast",
    "tt.expand_dims",
    "tt.reshape",
    "tt.trans",
    "tt.view",
    "tt.join",
    "tt.split",
    "tt.cat",
    "tt.slice",
    "tt.unsplat",
    "arith.select",
    "scf.for",
    "scf.if",
    "scf.while",
))
_TTIR_CF_TERMINATORS = frozenset((
    "scf.yield",
    "scf.condition",
    "cf.br",
    "cf.cond_br",
    "tt.return",
    "tt.reduce.return",
    "tt.scan.return",
))


def _split_balanced_commas(text):
    parts = []
    depth_angle = 0
    depth_paren = 0
    depth_bracket = 0
    depth_brace = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch == "<":
            depth_angle += 1
        elif ch == ">" and depth_angle > 0:
            depth_angle -= 1
        elif ch == "(":
            depth_paren += 1
        elif ch == ")" and depth_paren > 0:
            depth_paren -= 1
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]" and depth_bracket > 0:
            depth_bracket -= 1
        elif ch == "{":
            depth_brace += 1
        elif ch == "}" and depth_brace > 0:
            depth_brace -= 1
        elif (ch == "," and depth_angle == 0 and depth_paren == 0
              and depth_bracket == 0 and depth_brace == 0):
            parts.append(text[start:idx].strip())
            start = idx + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _analyze_ttir_written_params(ttir, expected_runtime_count=None):
    """Conservatively return runtime parameter indices that may be written.

    Returns a frozenset of 0-based parameter indices in ``tt.func public``, or
    ``None`` when the IR cannot be proven safe to classify (e.g. interprocedural
    calls, int_to_ptr, or unparseable IR). Never produces false negatives.
    """
    import re

    if not ttir or not isinstance(ttir, str):
        return None
    if "tt.int_to_ptr" in ttir or "tt.call" in ttir or "llvm.inline_asm" in ttir:
        return None

    m_hdr = re.search(r"tt\.func\s+public\s+@[^\s(]+\s*\(", ttir)
    if not m_hdr:
        return None
    pos = m_hdr.end()
    depth = 1
    n = len(ttir)
    while pos < n and depth > 0:
        ch = ttir[pos]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    params_blob = ttir[m_hdr.end():pos - 1]
    raw_params = _split_balanced_commas(params_blob) if params_blob.strip() else []
    if expected_runtime_count is not None and len(raw_params) != expected_runtime_count:
        return None

    taint = {}
    for idx, decl in enumerate(raw_params):
        m_p = re.match(r"^(%[A-Za-z0-9_$.-]+)\s*:\s*(.*)$", decl)
        if not m_p:
            return None
        pname, ptype = m_p.group(1), m_p.group(2)
        # A dialect type or alias such as !p can hide a pointer parameter.
        if re.search(r"!(?!tt\.(?:ptr|tensordesc)<)", ptype):
            return None
        if "!tt.ptr<" in ptype or "!tt.tensordesc<" in ptype:
            taint[pname] = frozenset((idx,))

    header_end = ttir.find("\n", pos)
    if header_end < 0:
        header_end = n
    brace_start = ttir.rfind("{", pos, header_end)
    if brace_start < 0:
        brace_start = ttir.find("{", pos)
    if brace_start < 0:
        return None
    bdepth = 1
    body_end = brace_start + 1
    in_str = False
    while body_end < n and bdepth > 0:
        ch = ttir[body_end]
        if in_str:
            if ch == "\\":
                body_end += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                bdepth += 1
            elif ch == "}":
                bdepth -= 1
        body_end += 1
    if bdepth != 0:
        return None

    # Triton appends source locations even to closing braces and tt.return.
    loc_re = re.compile(r"\s+loc\(#[\w$.-]+\)$")
    body_lines = [loc_re.sub("", ln.strip())
                  for ln in ttir[brace_start + 1:body_end - 1].splitlines() if ln.strip()]
    # This parser consumes one operation per line. A compact or truncated
    # body can otherwise hide a store in the operands of a preceding load.
    if not body_lines or body_lines[-1] != "tt.return":
        return None
    # A second operation in the operand text is not parsed separately.
    # Descriptor atomics can also lower to descriptor_reduce.
    write_re = re.compile(r"\btt\.(?:\w+_)?(?:store|atomic|scatter|descriptor_reduce)(?:_\w+)?\b")
    ssa_re = re.compile(r"%[A-Za-z0-9_$.#-]+")
    lhs_item_re = re.compile(r"(%[A-Za-z0-9_$.-]+)(?::(\d+))?")
    iter_arg_re = re.compile(r"(%[A-Za-z0-9_$.#-]+)\s*=\s*(%[A-Za-z0-9_$.#-]+)")
    assign_re = re.compile(r"^((?:%[A-Za-z0-9_$.-]+(?::\d+)?(?:\s*,\s*)?)+)\s*=\s*(?:\"([A-Za-z0-9_$.-]+)\"|([A-Za-z0-9_$.-]+)\b)(.*)$")
    op_re = re.compile(r'^(?:"([A-Za-z0-9_$.-]+)"|([A-Za-z0-9_$.-]+)\b)(.*)$')
    else_re = re.compile(r"^\}\s*else\s*\{$")
    do_re = re.compile(r"^\}\s*do\s*\{$")
    bb_args_re = re.compile(r"\^[A-Za-z0-9_$.-]+\s*(?:\((.*)\))?\s*:")
    # Generic tt.reduce/tt.scan regions end in a type signature.
    combiner_end_re = re.compile(r"\}\)\s*:\s*\([\w<>, ]+\)\s*->\s*(?:\([\w<>, ]+\)|[\w<>]+)")
    extra_op_re = re.compile(
        r'%[\w$.#-]+(?::\d+)?\s*=|(?<![!#%@\w.])\w+\.[a-zA-Z_]\w*|""\s*\('
    )

    def _strip_mlir_strings(text):
        out = []
        i = 0
        ln = len(text)
        while i < ln:
            ch = text[i]
            if ch == '"':
                i += 1
                while i < ln:
                    c2 = text[i]
                    if c2 == "\\":
                        i += 2
                        continue
                    if c2 == '"':
                        i += 1
                        break
                    i += 1
                else:
                    return None
                out.append('""')
            else:
                out.append(ch)
                i += 1
        return "".join(out)

    inline_asm_pure_re = re.compile(r"\{[^{}]*\bpure\s*=\s*true\b[^{}]*\}")

    def _ssa_key(tok):
        # MLIR allows %v and %v#0 interchangeably for single values and the
        # first result of a multi-result op.
        return tok[:-2] if tok.endswith("#0") else tok

    def _taint_of(tok):
        return taint.get(_ssa_key(tok))

    def _valid_operands(op_name, rest):
        # Reject a second instruction before interpreting any SSA uses. Loop
        # bindings and attributes contain assignments of their own.
        text = _strip_mlir_strings(rest) if '"' in rest else rest
        if text is None or write_re.search(text):
            return False
        if op_name in ("scf.for", "scf.while"):
            text = iter_arg_re.sub("", text)
        if extra_op_re.search(re.sub(r"\{[^{}]*\}", "", text)):
            return False
        if write_re.fullmatch(op_name):
            # The value or mask may itself carry taint. Only the first SSA
            # operand proves the destination of a store or atomic is known.
            dst = ssa_re.search(text)
            return dst is not None and bool(_taint_of(dst.group()))
        return True

    def _expand_lhs(lhs_raw):
        tokens = []
        for m_l in lhs_item_re.finditer(lhs_raw):
            base, count = m_l.group(1), m_l.group(2)
            if count is not None:
                n_res = int(count)
                if n_res <= 0:
                    return None
                tokens.extend(base if i == 0 else "%s#%d" % (base, i) for i in range(n_res))
            else:
                tokens.append(base)
        return tokens

    def _merge_taint(dst_tok, src_taint):
        if not src_taint:
            return False
        key = _ssa_key(dst_tok)
        prev = taint.get(key, frozenset())
        merged = prev | src_taint
        if merged != prev:
            taint[key] = merged
            return True
        return False

    written = set()
    for _pass in range(16):
        changed = False
        scf_stack = []
        merge_edges = []
        for line in body_lines:
            if line.startswith("//") or line.startswith("#"):
                continue
            if line.startswith("}"):
                if else_re.match(line):
                    if not scf_stack or scf_stack[-1]["kind"] != "scf.if" or scf_stack[-1]["phase"] != "then":
                        return None
                    scf_stack[-1]["phase"] = "else"
                    continue
                if do_re.match(line):
                    if not scf_stack or scf_stack[-1]["kind"] != "scf.while" or scf_stack[-1]["phase"] != "before":
                        return None
                    scf_stack[-1]["phase"] = "do"
                    continue
                if not scf_stack:
                    return None
                frame = scf_stack[-1]
                if frame["kind"] in ("tt.reduce", "tt.scan"):
                    if not combiner_end_re.fullmatch(line):
                        return None
                elif line != "}":
                    return None
                if frame["kind"] == "scf.if" and frame["res"]:
                    if frame["phase"] != "else" or not (frame.get("yielded_then") and frame.get("yielded_else")):
                        return None
                if frame["kind"] == "scf.for" and (frame["res"] or frame["iter"]) and not frame.get("saw_yield"):
                    return None
                if frame["kind"] == "scf.while" and (not frame.get("saw_cond") or not frame.get("saw_yield")):
                    return None
                scf_stack.pop()
                continue
            if line.startswith("^"):
                if not scf_stack:
                    return None
                frame = scf_stack[-1]
                m_bb = bb_args_re.fullmatch(line)
                if not m_bb or re.search(r"\)\s*:", m_bb.group(1) or ""):
                    return None
                if frame["kind"] in ("tt.reduce", "tt.scan"):
                    if frame["phase"] != "body":
                        return None
                    if "!tt.ptr<" in line or "!tt.tensordesc<" in line:
                        return None
                    # Combiner block args receive non-pointer element scalars
                    # (input taint was already verified empty when opening the region).
                    continue
                if frame["kind"] != "scf.while" or frame["phase"] != "do":
                    return None
                do_args = []
                if m_bb.group(1):
                    for decl in _split_balanced_commas(m_bb.group(1)):
                        m_p = re.match(r"^(%[A-Za-z0-9_$.#-]+)\s*:", decl)
                        if not m_p:
                            return None
                        do_args.append(m_p.group(1))
                frame = scf_stack[-1]
                if not frame.get("saw_cond") or len(do_args) != len(frame["cond_toks"]):
                    return None
                frame["do_args"] = do_args
                for idx_a, ct in enumerate(frame["cond_taints"]):
                    if _merge_taint(do_args[idx_a], ct):
                        changed = True
                for idx_a, ctok in enumerate(frame["cond_toks"]):
                    merge_edges.append((do_args[idx_a], ctok))
                continue

            m_as = assign_re.match(line)
            if m_as:
                lhs_raw = m_as.group(1)
                op_name = m_as.group(2) or m_as.group(3)
                rest = m_as.group(4)
                if not _valid_operands(op_name, rest):
                    return None
                lhs_tokens = _expand_lhs(lhs_raw)
                if lhs_tokens is None:
                    return None
                iter_pairs = []
                if op_name == "scf.for":
                    m_ia = re.search(r"iter_args\s*\(([^)]*)\)", rest)
                    if m_ia:
                        for dst_tok, src_tok in iter_arg_re.findall(m_ia.group(1)):
                            iter_pairs.append((dst_tok, src_tok))
                            merge_edges.append((dst_tok, src_tok))
                            if _merge_taint(dst_tok, _taint_of(src_tok)):
                                changed = True
                elif op_name == "scf.while":
                    m_ia = re.match(r"^\s*\(([^)]*)\)", rest)
                    if m_ia:
                        for dst_tok, src_tok in iter_arg_re.findall(m_ia.group(1)):
                            iter_pairs.append((dst_tok, src_tok))
                            merge_edges.append((dst_tok, src_tok))
                            if _merge_taint(dst_tok, _taint_of(src_tok)):
                                changed = True
                if line.endswith("{"):
                    if op_name == "scf.if":
                        scf_stack.append({
                            "kind": "scf.if", "phase": "then",
                            "res": lhs_tokens, "iter": [], "do_args": [],
                            "cond_taints": [], "cond_toks": [],
                        })
                    elif op_name == "scf.for":
                        if len(lhs_tokens) != len(iter_pairs):
                            return None
                        # Zero-trip scf.for returns the initial iter_args directly.
                        for idx_p, (_dst_tok, src_tok) in enumerate(iter_pairs):
                            merge_edges.append((lhs_tokens[idx_p], src_tok))
                            if _merge_taint(lhs_tokens[idx_p], _taint_of(src_tok)):
                                changed = True
                        scf_stack.append({
                            "kind": "scf.for", "phase": "body",
                            "res": lhs_tokens, "iter": [p[0] for p in iter_pairs],
                            "do_args": [], "cond_taints": [], "cond_toks": [],
                        })
                    elif op_name == "scf.while":
                        scf_stack.append({
                            "kind": "scf.while", "phase": "before",
                            "res": lhs_tokens, "iter": [p[0] for p in iter_pairs],
                            "do_args": [], "cond_taints": [], "cond_toks": [],
                        })
                    elif op_name in ("tt.reduce", "tt.scan"):
                        if "!tt.ptr<" in rest or "!tt.tensordesc<" in rest:
                            return None
                        if any(_taint_of(tok) for tok in ssa_re.findall(rest)):
                            return None
                        scf_stack.append({
                            "kind": op_name, "phase": "body",
                            "res": lhs_tokens, "iter": [], "do_args": [],
                            "cond_taints": [], "cond_toks": [],
                        })
                    else:
                        return None
                    continue

                if op_name == "tt.elementwise_inline_asm":
                    rest_no_str = _strip_mlir_strings(rest)
                    if (rest_no_str is None
                            or not inline_asm_pure_re.search(rest_no_str)
                            or re.search(r"\bpure\s*=\s*false\b", rest_no_str)
                            or "!tt.ptr<" in rest_no_str
                            or "!tt.tensordesc<" in rest_no_str
                            or "!llvm.ptr" in rest_no_str
                            or "memref<" in rest_no_str):
                        return None
                    if any(_taint_of(tok) for tok in ssa_re.findall(rest_no_str)):
                        return None
                    continue

                rhs_tokens = ssa_re.findall(rest)
                in_taint = set()
                for tok in rhs_tokens:
                    t = _taint_of(tok)
                    if t:
                        in_taint.update(t)
                if not in_taint:
                    if "!tt.ptr<" in rest or "!tt.tensordesc<" in rest:
                        return None
                    continue
                if op_name == "arith.select":
                    # Pointer-valued select must know provenance for both
                    # alternatives; otherwise an unresolved arm could write.
                    if "{" in rest:
                        return None
                    sel_ops = ssa_re.findall(rest.split(":", 1)[0])
                    if len(sel_ops) != 3:
                        return None
                    for lt in lhs_tokens:
                        merge_edges.append((lt, sel_ops[1]))
                        merge_edges.append((lt, sel_ops[2]))
                in_frozen = frozenset(in_taint)
                if op_name in _TTIR_READ_OPS:
                    # `tt.load %ptr : tensor<128x!tt.ptr<f32>>` carries the
                    # pointer type on the op; only a pointer-to-pointer load
                    # (`!tt.ptr<!tt.ptr<...>>`) or explicit `-> ...!tt.ptr<`
                    # produces a pointer SSA value.
                    returns_ptr = (
                        "!tt.ptr<!tt.ptr<" in rest
                        or ("->" in rest and "!tt.ptr<" in rest.split("->", 1)[1])
                    )
                    if returns_ptr:
                        for lt in lhs_tokens:
                            if _merge_taint(lt, in_frozen):
                                changed = True
                elif op_name in _TTIR_PURE_PTR_OPS:
                    for lt in lhs_tokens:
                        if _merge_taint(lt, in_frozen):
                            changed = True
                elif op_name == "tt.ptr_to_int":
                    for lt in lhs_tokens:
                        if _merge_taint(lt, in_frozen):
                            changed = True
                else:
                    written.update(in_taint)
            else:
                m_op = op_re.match(line)
                if not m_op:
                    return None
                op_name = m_op.group(1) or m_op.group(2)
                rest = m_op.group(3)
                if not _valid_operands(op_name, rest):
                    return None
                if line.endswith("{"):
                    if op_name == "scf.if":
                        scf_stack.append({
                            "kind": "scf.if", "phase": "then",
                            "res": [], "iter": [], "do_args": [],
                            "cond_taints": [], "cond_toks": [],
                        })
                        continue
                    if op_name in ("scf.for", "scf.while"):
                        iter_dsts = []
                        m_ia = (re.search(r"iter_args\s*\(([^)]*)\)", rest)
                                if op_name == "scf.for"
                                else re.match(r"^\s*\(([^)]*)\)", rest))
                        if m_ia:
                            for dst_tok, src_tok in iter_arg_re.findall(m_ia.group(1)):
                                iter_dsts.append(dst_tok)
                                merge_edges.append((dst_tok, src_tok))
                                if _merge_taint(dst_tok, _taint_of(src_tok)):
                                    changed = True
                        if op_name == "scf.for" and iter_dsts:
                            return None
                        scf_stack.append({
                            "kind": op_name,
                            "phase": "body" if op_name == "scf.for" else "before",
                            "res": [], "iter": iter_dsts, "do_args": [],
                            "cond_taints": [], "cond_toks": [],
                        })
                        continue
                    return None
                if op_name == "scf.condition":
                    if not scf_stack or scf_stack[-1]["kind"] != "scf.while" or scf_stack[-1]["phase"] != "before":
                        return None
                    if "{" in rest:
                        return None
                    m_cond = re.match(r"^\s*\([^)]*\)(.*)$", rest)
                    if not m_cond:
                        return None
                    cond_vals = ssa_re.findall(m_cond.group(1).split(":", 1)[0])
                    frame = scf_stack[-1]
                    if len(cond_vals) != len(frame["res"]):
                        return None
                    if frame["do_args"] and len(cond_vals) != len(frame["do_args"]):
                        return None
                    cond_taints = []
                    for y_i, ytok in enumerate(cond_vals):
                        yt = _taint_of(ytok) or frozenset()
                        cond_taints.append(yt)
                        merge_edges.append((frame["res"][y_i], ytok))
                        if _merge_taint(frame["res"][y_i], yt):
                            changed = True
                        if frame["do_args"]:
                            merge_edges.append((frame["do_args"][y_i], ytok))
                            if _merge_taint(frame["do_args"][y_i], yt):
                                changed = True
                    frame["cond_taints"] = cond_taints
                    frame["cond_toks"] = cond_vals
                    frame["saw_cond"] = True
                    continue
                if op_name == "scf.yield":
                    if not scf_stack or "{" in rest:
                        return None
                    yield_toks = ssa_re.findall(rest.split(":", 1)[0])
                    frame = scf_stack[-1]
                    kind = frame["kind"]
                    if kind == "scf.if":
                        res_toks = frame["res"]
                        if len(yield_toks) != len(res_toks):
                            return None
                        frame["yielded_then" if frame["phase"] == "then" else "yielded_else"] = True
                        for y_i, ytok in enumerate(yield_toks):
                            merge_edges.append((res_toks[y_i], ytok))
                            if _merge_taint(res_toks[y_i], _taint_of(ytok)):
                                changed = True
                    elif kind == "scf.for":
                        res_toks = frame["res"]
                        iter_dsts = frame["iter"]
                        if len(yield_toks) != len(iter_dsts) or len(yield_toks) != len(res_toks):
                            return None
                        frame["saw_yield"] = True
                        for y_i, ytok in enumerate(yield_toks):
                            yt = _taint_of(ytok)
                            merge_edges.append((iter_dsts[y_i], ytok))
                            if _merge_taint(iter_dsts[y_i], yt):
                                changed = True
                            merge_edges.append((res_toks[y_i], ytok))
                            if _merge_taint(res_toks[y_i], yt):
                                changed = True
                    elif kind == "scf.while":
                        if frame["phase"] != "do":
                            return None
                        iter_dsts = frame["iter"]
                        if len(yield_toks) != len(iter_dsts):
                            return None
                        frame["saw_yield"] = True
                        for y_i, ytok in enumerate(yield_toks):
                            merge_edges.append((iter_dsts[y_i], ytok))
                            if _merge_taint(iter_dsts[y_i], _taint_of(ytok)):
                                changed = True
                    else:
                        return None
                    continue
                if op_name == "tt.elementwise_inline_asm":
                    return None
                if op_name in ("cf.br", "cf.cond_br"):
                    return None
                if op_name in ("tt.reduce.return", "tt.scan.return"):
                    expected_kind = "tt.reduce" if op_name == "tt.reduce.return" else "tt.scan"
                    if not scf_stack or scf_stack[-1]["kind"] != expected_kind:
                        return None
                    if any(_taint_of(tok) for tok in ssa_re.findall(rest)):
                        return None
                    continue
                if op_name in _TTIR_CF_TERMINATORS:
                    continue
                # An unrecognized side effect without a known destination
                # cannot establish that any parameter is read-only.
                in_taint = set()
                for tok in ssa_re.findall(rest):
                    in_taint.update(_taint_of(tok) or ())
                if not in_taint:
                    return None
                written.update(in_taint)
        if scf_stack:
            return None
        if not changed:
            for dst_tok, src_tok in merge_edges:
                if _taint_of(dst_tok) and not _taint_of(src_tok):
                    return None
            return frozenset(written)
    return None


def _written_param_indices(info, expected_runtime_count):
    cache_key = ("_written_params", expected_runtime_count)
    if cache_key in info:
        return info[cache_key]
    res = _analyze_ttir_written_params(info.get("ttir", ""), expected_runtime_count)
    info[cache_key] = res
    return res


def _var_is_aligned_16(value):
    if value.numel() <= 0:
        return False
    ptr = int(value._mem_ptr_now)
    if ptr != 0:
        return (ptr & 15) == 0
    return value._storage_offset() == 0 and not value._has_view_provenance()


def _pack_extra_meta_graph(aligned_slots, bound_pairs):
    if not aligned_slots and not bound_pairs:
        return ()
    meta = [len(aligned_slots)]
    meta.extend(aligned_slots)
    meta.append(0)
    meta.append(len(bound_pairs))
    for out_i, in_i in bound_pairs:
        meta.append(out_i)
        meta.append(in_i)
    return meta



_DEFAULT_COMPILE = _compile
_DEFAULT_DRIVER = _Driver
_DEFAULT_GUARD_ENABLED = _guard_enabled
_DEFAULT_STATS_ON = _stats_on

_HOT_FALSE_BYTES = frozenset((b"0", b"false", b"no", b"off"))
_HOT_TRUE_BYTES = frozenset((b"1", b"true", b"yes", b"on"))
_HOT_NONTRUTHY_BYTES = frozenset((b"", b"0", b"false", b"no", b"off"))
_HOT_TRUTHY_BLOCK_KEYS = (
    b"JITTOR_TRITON_LEGACY_STREAM",
    b"JITTOR_TRITON_SYNC_BEFORE_LAUNCH",
    b"JITTOR_TRITON_SYNC_AFTER_LAUNCH",
    b"JITTOR_TRITON_STATS",
)
_HOT_NONEMPTY_BLOCK_KEYS = (
    b"JT_TRITON_DEBUG",
    b"JT_TRITON_PTRTRACE",
)
_HOT_PRIMITIVE_CONST_TYPES = (type(None), bool, int, float, str)
_HOT_INT_BOUNDS = {
    "i8": (-(1 << 7), 1 << 7),
    "u8": (0, 1 << 8),
    "i16": (-(1 << 15), 1 << 15),
    "u16": (0, 1 << 16),
    "i32": (-(1 << 31), 1 << 31),
    "u32": (0, 1 << 32),
    "i64": (-(1 << 63), 1 << 63),
    "u64": (0, 1 << 64),
}


def _hot_graph_env_ok(in_capture):
    if _STATS_ON:
        return False
    d = getattr(os.environ, "_data", None)
    if d is None:
        return False
    g = d.get(b"JITTOR_TRITON_GRAPH_NODE")
    if g and g.strip().lower() in _HOT_FALSE_BYTES:
        return False
    for k in _HOT_TRUTHY_BLOCK_KEYS:
        v = d.get(k)
        if v and v.strip().lower() not in _HOT_NONTRUTHY_BYTES:
            return False
    for k in _HOT_NONEMPTY_BLOCK_KEYS:
        if d.get(k):
            return False
    if in_capture or (g and g.strip().lower() in _HOT_TRUE_BYTES):
        return True
    ge = d.get(b"JITTOR_TRITON_GUARD_ENABLE")
    if ge:
        ge_norm = ge.strip().lower()
        if ge_norm in _HOT_TRUE_BYTES:
            return False
        if ge_norm in _HOT_FALSE_BYTES:
            return True
    return not GUARD_ENABLE


def _try_hot_graph_node_launch(jitfn, args, kwargs, grid):
    if (_compile is not _DEFAULT_COMPILE
            or _Driver is not _DEFAULT_DRIVER
            or _guard_enabled is not _DEFAULT_GUARD_ENABLED
            or _stats_on is not _DEFAULT_STATS_ON):
        return False
    cache = getattr(jitfn, "_jt_hot_graph_cache", None)
    if not cache or callable(grid) or isinstance(grid, bool):
        return False
    import jittor as jt
    if not jt.flags.no_grad:
        return False
    if current_batch() is not None:
        return False
    from jittor._runtime.graph_replay import _capture_state
    in_capture = (
        bool(getattr(_capture_state, "stack", ()))
        or bool(jt.core.graph_capture_active())
        or bool(jt.core._state_capture_active())
    )
    if not _hot_graph_env_ok(in_capture):
        return False

    kw_keys = tuple(kwargs.keys()) if kwargs else ()
    plans = cache.get((len(args), kw_keys))
    if not plans:
        return False

    if type(grid) is int:
        gx, gy, gz = grid, 1, 1
    elif type(grid) is tuple:
        ng = len(grid)
        if ng == 1:
            gx, gy, gz = grid[0], 1, 1
        elif ng == 2:
            gx, gy, gz = grid[0], grid[1], 1
        elif ng == 3:
            gx, gy, gz = grid[0], grid[1], grid[2]
        else:
            return False
        if type(gx) is not int or type(gy) is not int or type(gz) is not int:
            return False
    else:
        return False
    if gx <= 0 or gy <= 0 or gz <= 0:
        return False

    cur_params = getattr(jitfn, "params", None)
    cur_sig = getattr(jitfn, "signature", None)
    Var = jt.Var
    for plan in plans:
        # 0. Verify kernel metadata, compile cache entry, and CUDA driver context are still live
        launch_dev = plan["launch_dev"]
        if (plan["params_ref"] is not cur_params
                or plan["sig_ref"] is not cur_sig
                or _COMPILE_CACHE.get(plan["compile_key"]) is not plan["info"]
                or _Driver._insts.get(launch_dev) is not plan["drv"]):
            continue

        # 1. Verify constexprs and launch options match strictly (type + value)
        ok = True
        for is_kw, key, expected in plan["const_checks"]:
            val = kwargs[key] if is_kw else args[key]
            if val is not expected:
                if type(val) is not type(expected) or val != expected:
                    ok = False
                    break
                if type(val) is float and val == 0.0 and math.copysign(1.0, val) != math.copysign(1.0, expected):
                    ok = False
                    break
        if not ok:
            continue

        # 2. Verify pointer Var operands, dtypes, devices, alignment, view provenance, aliasing
        var_vals = []
        id_map = {}
        alias_sig = []
        for is_kw, key, exp_dtype, is_written, exp_align in plan["var_specs"]:
            val = kwargs[key] if is_kw else args[key]
            if type(val) is not Var and not isinstance(val, Var):
                ok = False
                break
            pb = val.placement_backend
            if pb != 1 and not (pb == -1 and jt.flags.use_cuda):
                ok = False
                break
            dev = val.device_id
            if dev != launch_dev and not (dev < 0 and jt.current_device() == launch_dev):
                ok = False
                break
            if (val.dtype is not exp_dtype and val.dtype != exp_dtype) or val.numel() <= 0:
                ok = False
                break
            if is_written and val._has_view_provenance():
                ok = False
                break
            if exp_align is not None and (_var_is_aligned_16(val) != exp_align):
                ok = False
                break
            vid = id(val)
            slot = id_map.get(vid)
            if slot is None:
                slot = len(id_map)
                id_map[vid] = slot
            alias_sig.append(slot)
            var_vals.append(val)
        if not ok or tuple(alias_sig) != plan["alias_sig"]:
            continue

        # 3. Verify scalar arguments (type, width bounds, divisibility) & pack scalar bits
        param_values = list(plan["param_values_template"])
        for is_kw, key, slot_pos, sig, exp_type, exp_div16, int_lo, int_hi, excl_lo, excl_hi in plan["scalar_specs"]:
            val = kwargs[key] if is_kw else args[key]
            if type(val) is not exp_type:
                ok = False
                break
            if int_lo is not None:
                if val < int_lo or val >= int_hi:
                    ok = False
                    break
                if excl_lo is not None and excl_lo <= val < excl_hi:
                    ok = False
                    break
            if exp_div16 is not None and ((val % 16 == 0) != exp_div16):
                ok = False
                break
            if sig == "i32" or sig == "u32":
                param_values[slot_pos] = val & 0xFFFFFFFF
            elif sig == "i64" or sig == "u64":
                param_values[slot_pos] = val & 0xFFFFFFFFFFFFFFFF
            else:
                param_values[slot_pos] = _scalar_bits(sig, val)
        if not ok:
            continue

        # 4. Build read_buffers and write_buffers according to cached slot indices
        read_buffers = [var_vals[i] for i in plan["read_var_indices"]]
        write_buffers = [var_vals[i] for i in plan["write_var_indices"]]
        if len(write_buffers) > 1:
            identities = [v._saved_storage_version()[1] for v in write_buffers]
            if len(set(identities)) != len(identities):
                continue
            spans = []
            overlap = False
            for v in write_buffers:
                b = int(v._mem_ptr_now)
                if b:
                    e = b + int(v.nbytes)
                    for lo, hi in spans:
                        if b < hi and lo < e:
                            overlap = True
                            break
                    if overlap:
                        break
                    spans.append((b, e))
            if overlap:
                continue

        # 5. Launch native CudaLaunchOp graph node directly!
        launch_config = (
            plan["func_val"], plan["launcher_val"], plan["ctx_val"],
            gx, gy, gz,
            plan["bx"], 1, 1,
            plan["shared"],
            0, plan["scratch_align"],
            0, plan["prof_align"],
            launch_dev, plan["launch_flags"],
        )
        jt.ops.cuda_launch(
            read_buffers, write_buffers, launch_config,
            plan["param_kinds"], param_values, plan["extra_meta"],
        )
        return True
    return False


def _record_hot_graph_plan(
    jitfn, params, python_signature, args, kwargs, options,
    runtime_vals, aligned_rt_indices, written_indices,
    read_slot_by_id, write_slot_by_id,
    launch_config, param_kinds, param_values, extra_meta,
    info, drv, launch_dev,
):
    import inspect
    if (_compile is not _DEFAULT_COMPILE
            or _Driver is not _DEFAULT_DRIVER
            or _guard_enabled is not _DEFAULT_GUARD_ENABLED
            or _stats_on is not _DEFAULT_STATS_ON):
        return
    compile_key = info.get("_cache_key")
    if compile_key is None or _COMPILE_CACHE.get(compile_key) is not info:
        return
    if _Driver._insts.get(launch_dev) is not drv:
        return
    # Only cache straightforward positional/keyword bindings without dynamic scratch presence flips
    if info.get("has_scratch") and int(info.get("scratch") or 0) > 0:
        return
    if info.get("has_profile_scratch") and int(info.get("profile_scratch") or 0) > 0:
        return
    if len(args) > len(params):
        return
    sig_params = python_signature.parameters
    sig_param_list = list(sig_params.values())
    if any(sp.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
           for sp in sig_param_list):
        return
    # Map each param name to where it came from in (args, kwargs), skipping default-only params safely
    name_to_source = {}
    for pos, p in enumerate(params):
        if pos < len(args):
            sp = sig_params.get(p.name)
            if sp is None or sp.kind not in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                return
            if pos >= len(sig_param_list) or sig_param_list[pos].name != p.name:
                return
            name_to_source[p.name] = (False, pos)
        elif p.name in kwargs:
            name_to_source[p.name] = (True, p.name)
    # Any runtime arg not supplied directly in args/kwargs (came from default) -> skip caching
    supports_align = hasattr(jitfn, "_pack_args")
    param_by_name = {p.name: p for p in params}
    const_checks = []
    # Also lock option kwargs in kwargs (only primitive immutable values to avoid retaining refs)
    for k in kwargs:
        if k not in param_by_name:
            v = kwargs[k]
            if type(v) not in _HOT_PRIMITIVE_CONST_TYPES or (type(v) is float and math.isnan(v)):
                return
            const_checks.append((True, k, v))
    for p in params:
        is_ce = bool(getattr(p, "is_constexpr", False))
        src = name_to_source.get(p.name)
        if src is None:
            continue
        is_kw, key = src
        val = kwargs[key] if is_kw else args[key]
        if val is None or is_ce:
            if type(val) not in _HOT_PRIMITIVE_CONST_TYPES or (type(val) is float and math.isnan(val)):
                return
            const_checks.append((is_kw, key, val))

    var_specs = []
    var_id_map = {}
    alias_sig = []
    read_var_indices = [None] * len(read_slot_by_id)
    write_var_indices = [None] * len(write_slot_by_id)
    scalar_specs = []
    for rt_idx, (name, sig, val) in enumerate(runtime_vals):
        src = name_to_source.get(name)
        if src is None:
            return
        is_kw, key = src
        p = param_by_name[name]
        allow_align = (
            supports_align
            and not getattr(p, "do_not_specialize", False)
            and not getattr(p, "do_not_specialize_on_alignment", False)
        )
        if sig.startswith("*"):
            is_written = rt_idx in written_indices
            exp_align = (rt_idx in aligned_rt_indices) if allow_align else None
            v_pos = len(var_specs)
            var_specs.append((is_kw, key, val.dtype, is_written, exp_align))
            vid = id(val)
            slot = var_id_map.get(vid)
            if slot is None:
                slot = len(var_id_map)
                var_id_map[vid] = slot
            alias_sig.append(slot)
            r_slot = read_slot_by_id[vid]
            if read_var_indices[r_slot] is None:
                read_var_indices[r_slot] = v_pos
            if vid in write_slot_by_id:
                w_slot = write_slot_by_id[vid]
                if write_var_indices[w_slot] is None:
                    write_var_indices[w_slot] = v_pos
        else:
            raw_val = kwargs[key] if is_kw else args[key]
            exp_type = type(raw_val)
            if exp_type not in (int, float, bool):
                return
            exp_div16 = (raw_val % 16 == 0) if (allow_align and exp_type is int) else None
            int_lo = int_hi = excl_lo = excl_hi = None
            if exp_type is int:
                bounds = _HOT_INT_BOUNDS.get(sig)
                if bounds is None:
                    return
                int_lo, int_hi = bounds
                ann = getattr(p, "annotation_type", None)
                has_ann = isinstance(ann, str) and bool(ann)
                if not has_ann:
                    if sig == "i64":
                        excl_lo, excl_hi = -(1 << 31), (1 << 31)
                    elif sig == "u64":
                        int_lo = 1 << 63
            scalar_specs.append((
                is_kw, key, rt_idx, sig, exp_type, exp_div16,
                int_lo, int_hi, excl_lo, excl_hi,
            ))

    if any(i is None for i in read_var_indices) or any(i is None for i in write_var_indices):
        return

    plan_sig = (
        compile_key,
        tuple((is_kw, key, type(v), math.copysign(1.0, v) if (type(v) is float and v == 0.0) else v) for is_kw, key, v in const_checks),
        tuple((is_kw, key, str(dt), is_w, align) for is_kw, key, dt, is_w, align in var_specs),
        tuple(alias_sig),
        tuple(scalar_specs),
        launch_dev,
    )
    plan = {
        "plan_sig": plan_sig,
        "compile_key": compile_key,
        "info": info,
        "drv": drv,
        "params_ref": params,
        "sig_ref": python_signature,
        "const_checks": tuple(const_checks),
        "var_specs": tuple(var_specs),
        "alias_sig": tuple(alias_sig),
        "scalar_specs": tuple(scalar_specs),
        "read_var_indices": tuple(read_var_indices),
        "write_var_indices": tuple(write_var_indices),
        "param_kinds": tuple(param_kinds),
        "param_values_template": tuple(param_values),
        "extra_meta": extra_meta,
        "func_val": launch_config[0],
        "launcher_val": launch_config[1],
        "ctx_val": launch_config[2],
        "bx": launch_config[6],
        "shared": launch_config[9],
        "scratch_align": launch_config[11],
        "prof_align": launch_config[13],
        "launch_dev": launch_dev,
        "launch_flags": launch_config[15],
    }
    cache = getattr(jitfn, "_jt_hot_graph_cache", None)
    if cache is None:
        cache = {}
        try:
            setattr(jitfn, "_jt_hot_graph_cache", cache)
        except (AttributeError, TypeError):
            return
    kw_keys = tuple(kwargs.keys()) if kwargs else ()
    bucket = cache.setdefault((len(args), kw_keys), [])
    # Evict stale entries and deduplicate in place
    bucket[:] = [
        p for p in bucket
        if _COMPILE_CACHE.get(p["compile_key"]) is p["info"]
        and _Driver._insts.get(p["launch_dev"]) is p["drv"]
        and p["plan_sig"] != plan_sig
    ]
    if len(bucket) < 16:
        bucket.append(plan)

def _try_graph_node_launch(jitfn, args, kwargs, grid, _resolved=None):
    """Attempt to schedule a bridge launch as a native CudaLaunchOp graph node.

    Returns True if the launch was submitted into Jittor's graph (enabling
    CUDA Graph capture/replay and async_execution without an eager barrier),
    or False to fall back to the legacy eager bridge path.
    """
    if _force_eager_dispatch():
        return False
    if _IS_ROCM_BACKEND is None:
        _get_jt()
    if (not _IS_ROCM_BACKEND
            and not (_resolved and (_resolved.get("was_callable_grid") or _resolved.get("bound_arguments") is not None))
            and _try_hot_graph_node_launch(jitfn, args, kwargs, grid)):
        return True
    jt = _get_jt()
    if not jt.flags.no_grad:
        return False
    if _falsey_env("JITTOR_TRITON_GRAPH_NODE"):
        return False
    if current_batch() is not None:
        return False
    if (_truthy_env("JITTOR_TRITON_LEGACY_STREAM")
            or _truthy_env("JITTOR_TRITON_SYNC_BEFORE_LAUNCH")
            or _truthy_env("JITTOR_TRITON_SYNC_AFTER_LAUNCH")
            or _stats_on()
            or _env_nonempty("JT_TRITON_DEBUG")
            or _env_nonempty("JT_TRITON_PTRTRACE")):
        return False

    import inspect
    from jittor._runtime.graph_replay import _capture_state
    in_capture = (
        bool(getattr(_capture_state, "stack", ()))
        or bool(jt.core.graph_capture_active())
        or bool(jt.core._state_capture_active())
    )
    explicit_on = _truthy_env("JITTOR_TRITON_GRAPH_NODE")
    if not explicit_on and not in_capture and _guard_enabled():
        return False

    params = getattr(jitfn, "params", None)
    python_signature = getattr(jitfn, "signature", None)
    if not params or not isinstance(python_signature, inspect.Signature):
        return False

    kw = dict(kwargs)
    if kw.get("launch_pdl", False) and "launch_pdl" not in python_signature.parameters:
        raise JittorTritonError("CUDA programmatic dependent launch is not supported")
    if "num_ctas" in kw and "num_ctas" not in python_signature.parameters:
        nctas = kw.pop("num_ctas")
        if nctas is not None and int(nctas) != 1:
            raise JittorTritonError("num_ctas != 1 is not supported (got %r)" % (nctas,))
    options = {}
    for m in ("num_warps", "num_stages"):
        if m in kw and m not in python_signature.parameters:
            options[m] = kw.pop(m)
    if "maxnreg" in kw and "maxnreg" not in python_signature.parameters:
        mreg = kw.pop("maxnreg")
        if mreg is not None:
            options["maxnreg"] = mreg
    if "launch_cooperative_grid" in kw and "launch_cooperative_grid" not in python_signature.parameters:
        lcoop = kw.pop("launch_cooperative_grid")
        if lcoop:
            options["launch_cooperative_grid"] = True
    if "stream" in kw and "stream" not in python_signature.parameters:
        req_stream = kw.pop("stream")
        if req_stream is not None:
            # Explicit non-default streams must synchronize before launch;
            # fall back to the eager bridge which honors stream ordering.
            return False
    for m in ("warmup", "grid", "extern_libs",
              "num_buffers_warp_spec", "num_consumer_groups",
              "reg_dec_producer", "reg_inc_consumer",
              "launch_pdl", "profile_scratch"):
        if m not in python_signature.parameters:
            kw.pop(m, None)

    pre_bound = _resolved.get("bound_arguments") if _resolved is not None else None
    if pre_bound is not None:
        bound_arguments = dict(pre_bound)
    else:
        try:
            bound_arguments = bind_arguments(jitfn, python_signature, args, kw)
        except TypeError:
            return False

    already_called_grid = bool(_resolved and _resolved.get("was_callable_grid"))
    was_callable_grid = callable(grid) or already_called_grid
    if callable(grid) and not already_called_grid:
        constexpr_names = {p.name for p in params if getattr(p, "is_constexpr", False)}
        meta = {"num_warps": options.get("num_warps", 4),
                "num_stages": options.get("num_stages", 3)}
        meta.update(bound_arguments)
        grid = grid(meta)
        # Upstream Triton specializes constexpr arguments before invoking grid(meta),
        # so keep original constexpr bindings while allowing runtime operand updates.
        bound_arguments = {
            name: (
                orig_val
                if (name in constexpr_names or orig_val is None)
                else meta.get(name, orig_val)
            )
            for name, orig_val in bound_arguments.items()
        }
        if _resolved is not None:
            _resolved["grid"] = grid
            _resolved["was_callable_grid"] = True
            _resolved["bound_arguments"] = dict(bound_arguments)

    import operator as _operator
    if isinstance(grid, bool):
        return False
    if isinstance(grid, int):
        g = (grid, 1, 1)
    else:
        try:
            raw_grid = tuple(grid)
        except TypeError:
            return False
        if not 1 <= len(raw_grid) <= 3:
            return False
        try:
            gt = tuple(_operator.index(x) for x in raw_grid)
        except TypeError:
            return False
        if any(isinstance(x, bool) for x in raw_grid):
            return False
        g = (gt + (1, 1, 1))[:3]
    if g[0] < 0 or g[1] < 0 or g[2] < 0:
        return False

    supports_align = hasattr(jitfn, "_pack_args")
    signature = {}
    constants = {}
    runtime_vals = []
    aligned = []
    aligned_rt_indices = set()
    launch_dev = None
    saw_var = False

    for index, p in enumerate(params):
        name = p.name
        val = bound_arguments[name]
        is_ce = bool(getattr(p, "is_constexpr", False))
        allow_align = (
            supports_align
            and not getattr(p, "do_not_specialize", False)
            and not getattr(p, "do_not_specialize_on_alignment", False)
        )
        if val is None or is_ce:
            constant = getattr(val, "value", val)
            _reject_tensor_in_constexpr(constant)
            signature[name] = "constexpr"
            constants[name] = constant
            continue
        start = len(runtime_vals)
        if isinstance(val, tuple):
            signature[name] = _tuple_signature(name, val, index, constants, runtime_vals)
        elif _is_var(val):
            signature[name] = _ptr_sig(val)
            runtime_vals.append((name, signature[name], val))
        elif _is_tensor(val):
            return False
        else:
            val = getattr(val, "value", val)
            ann = getattr(p, "annotation_type", None)
            sig = ann if (isinstance(ann, str) and ann) else _scalar_sig(val)
            signature[name] = sig
            runtime_vals.append((name, sig, val))

        for rt_idx in range(start, len(runtime_vals)):
            key, sig, val = runtime_vals[rt_idx]
            position = (index,) + key[1:] if isinstance(key, tuple) else index
            if not sig.startswith("*"):
                if allow_align and type(val) is int and val % 16 == 0:
                    aligned.append(position)
                continue
            if not _is_var(val):
                return False
            pb = val.placement_backend
            if pb == 0 or pb not in (-1, 1, 3) or (pb == -1 and not jt.flags.use_cuda):
                return False
            if val.numel() <= 0:
                return False
            dev = int(val.device_id)
            if dev < 0:
                dev = int(jt.current_device())
            if dev < 0:
                return False
            if launch_dev is None:
                launch_dev = dev
            elif launch_dev != dev:
                return False
            saw_var = True
            if allow_align and _var_is_aligned_16(val):
                aligned.append(position)
                aligned_rt_indices.add(rt_idx)

    if not saw_var or launch_dev is None:
        return False

    rt = _ambient_runtime()
    before = _current_device(rt)
    try:
        drv = _Driver.get(launch_dev)
        drv.ensure_ctx()
        info = _compile(jitfn, signature, constants, options,
                        device=launch_dev, aligned=tuple(aligned))
        if info.get("launch_pdl"):
            raise JittorTritonError("CUDA programmatic dependent launch is not supported")
        if info.get("has_tensordesc"):
            raise JittorTritonError("TMA tensor descriptors are not supported yet")
        if g[0] == 0 or g[1] == 0 or g[2] == 0:
            drv.check_shared_memory(info["shared"])
            return True

        written_indices = _written_param_indices(info, len(runtime_vals))
        if not written_indices:
            return False

        read_buffers = []
        read_slot_by_id = {}
        write_buffers = []
        write_slot_by_id = {}
        bound_pairs = []

        for rt_idx, (_name, sig, val) in enumerate(runtime_vals):
            if not sig.startswith("*"):
                continue
            vid = id(val)
            if vid not in read_slot_by_id:
                read_slot_by_id[vid] = len(read_buffers)
                read_buffers.append(val)
            if rt_idx in written_indices and vid not in write_slot_by_id:
                if val._has_view_provenance():
                    return False
                write_slot_by_id[vid] = len(write_buffers)
                write_buffers.append(val)
                bound_pairs.append((write_slot_by_id[vid], read_slot_by_id[vid]))

        if not write_buffers:
            return False

        if len(write_buffers) > 1:
            identities = [v._saved_storage_version()[1] for v in write_buffers]
            if len(set(identities)) != len(identities):
                return False
            spans = []
            for v in write_buffers:
                b = int(v._mem_ptr_now)
                if b:
                    e = b + int(v.nbytes)
                    for lo, hi in spans:
                        if b < hi and lo < e:
                            return False
                    spans.append((b, e))

        param_kinds = []
        param_values = []
        aligned_slots = []
        for rt_idx, (_name, sig, val) in enumerate(runtime_vals):
            slot_pos = len(param_kinds)
            if sig.startswith("*"):
                vid = id(val)
                if vid in write_slot_by_id:
                    param_kinds.append(1)  # kOutputPtr
                    param_values.append(write_slot_by_id[vid])
                else:
                    param_kinds.append(0)  # kInputPtr
                    param_values.append(read_slot_by_id[vid])
                if rt_idx in aligned_rt_indices:
                    aligned_slots.append(slot_pos)
            else:
                if sig in ("i64", "u64", "fp64"):
                    param_kinds.append(6)  # kScalar64
                else:
                    param_kinds.append(5)  # kScalar32
                param_values.append(_scalar_bits(sig, val))

        grid_programs = g[0] * g[1] * g[2]
        scratch_bytes = int(info["scratch"]) * grid_programs if (info["has_scratch"] and info["scratch"] > 0) else 0
        prof_bytes = int(info["profile_scratch"]) * grid_programs if (info["has_profile_scratch"] and info["profile_scratch"] > 0) else 0
        if info["has_scratch"]:
            param_kinds.append(2 if scratch_bytes > 0 else 4)
            param_values.append(0)
        if info["has_profile_scratch"]:
            param_kinds.append(3 if prof_bytes > 0 else 4)
            param_values.append(0)

        n_ptx = info["n_ptx_params"]
        if n_ptx and n_ptx != len(param_kinds):
            return False

        drv.check_shared_memory(info["shared"])
        func = drv.get_function(info["cubin"], info["name"])
        drv.ensure_dynamic_shared(func, info["shared"])
        is_rocm_drv = _drv_is_rocm(drv)
        if is_rocm_drv:
            launcher = int(ctypes.cast(drv.lib.hipModuleLaunchKernel, ctypes.c_void_p).value)
            ctx_val = 0
            warp_size = _drv_warp_size(drv, 64)
        else:
            launcher = int(ctypes.cast(drv.lib.cuLaunchKernel, ctypes.c_void_p).value)
            ctx_val = int(drv.ctx.value)
            warp_size = _drv_warp_size(drv, 32)
        launch_flags = 1 if info.get("launch_cooperative_grid") else 0
        launch_config = (
            int(func.value), launcher, ctx_val,
            g[0], g[1], g[2],
            int(info["num_warps"]) * warp_size, 1, 1,
            int(info["shared"]),
            scratch_bytes, int(info["scratch_align"]),
            prof_bytes, int(info["profile_scratch_align"]),
            launch_dev, launch_flags,
        )
        extra_meta = _pack_extra_meta_graph(aligned_slots, bound_pairs)
        jt.ops.cuda_launch(
            read_buffers, write_buffers, launch_config,
            param_kinds, param_values, extra_meta,
        )
        # Cache this validated launch plan for future calls with identical layout.
        # Callable grids may mutate `meta` (e.g. overriding constexprs), so never
        # record plans produced from a callable grid under the original call args.
        if (not was_callable_grid and not isinstance(grid, bool)
                and not any(isinstance(kind, tuple) for kind in signature.values())):
            try:
                _record_hot_graph_plan(
                    jitfn, params, python_signature, args, kwargs, options,
                    runtime_vals, aligned_rt_indices, written_indices,
                    read_slot_by_id, write_slot_by_id,
                    launch_config, param_kinds, param_values, extra_meta,
                    info, drv, launch_dev,
                )
            except EXPECTED as exc:
                swallowed("triton/backend.py _try_graph_node_launch: _record_hot_graph_plan", exc)
        return True
    finally:
        if before is not None and _current_device(rt) != before:
            try:
                rt.cudaSetDevice(ctypes.c_int(before))
            except EXPECTED as exc:
                swallowed("triton/backend.py _try_graph_node_launch: rt.cudaSetDevice(before)", exc)


_KERNEL_META_CACHE = {}
_FAST_COMPILE_CACHE = {}
_GRAPH_REPLAY_BARRIER = None
_CAPTURE_STATE = None
_LAUNCH_META_DROP = frozenset((
    "grid", "extern_libs",
    "num_buffers_warp_spec", "num_consumer_groups",
    "reg_dec_producer", "reg_inc_consumer",
    "launch_pdl", "profile_scratch",
))
_FLOAT_STRUCT_PACK = None
_DOUBLE_STRUCT_PACK = None
_ORIG_ENV = os.environ
_ENV_DATA = getattr(os.environ, "_data", None)
_TRUTHY_BYTES = frozenset((b"1", b"true", b"yes", b"on", b"TRUE", b"True", b"YES", b"ON"))
_FALSEY_BYTES = frozenset((b"0", b"false", b"no", b"off", b"FALSE", b"False", b"NO", b"OFF"))
_I32_SIGS = frozenset(("i32", "u32", "i16", "u16", "i8", "u8", "i1", "u1"))
_I64_SIGS = frozenset(("i64", "u64"))


def _rocm_fast_env_allowed():
    if (_compile is not _DEFAULT_COMPILE
            or _Driver is not _DEFAULT_DRIVER
            or _guard_enabled is not _DEFAULT_GUARD_ENABLED
            or _stats_on is not _DEFAULT_STATS_ON):
        return False
    d = _ENV_DATA
    if os.environ is _ORIG_ENV and d is not None:
        if (d.get(b"JT_TRITON_DEBUG")
                or d.get(b"JT_TRITON_PTRTRACE")
                or d.get(b"JITTOR_TRITON_STATS") in _TRUTHY_BYTES
                or d.get(b"JITTOR_TRITON_LEGACY_STREAM") in _TRUTHY_BYTES
                or d.get(b"JITTOR_TRITON_SYNC_BEFORE_LAUNCH") in _TRUTHY_BYTES
                or d.get(b"JITTOR_TRITON_SYNC_AFTER_LAUNCH") in _TRUTHY_BYTES):
            return False
        if not _IS_ROCM_BACKEND and d.get(b"JITTOR_TRITON_FASTLAUNCH") == b"0":
            return False
        g = d.get(b"JITTOR_TRITON_GUARD_ENABLE")
        if g not in _FALSEY_BYTES:
            if g in _TRUTHY_BYTES or GUARD_ENABLE:
                return False
        fs = d.get(b"JITTOR_TRITON_FAST_SYNC")
        if fs in _FALSEY_BYTES:
            return False
        if fs not in _TRUTHY_BYTES and d.get(b"JITTOR_TORCH_SHIM") not in _TRUTHY_BYTES:
            return False
        return True
    env = os.environ
    if not _IS_ROCM_BACKEND and env.get("JITTOR_TRITON_FASTLAUNCH", "1") == "0":
        return False
    return not (
        env.get("JT_TRITON_DEBUG")
        or env.get("JT_TRITON_PTRTRACE")
        or _stats_on()
        or _guard_enabled()
        or not _fast_sync_enabled()
        or _sync_before_launch_enabled(True)
        or _sync_after_launch_enabled(True)
        or _truthy_env("JITTOR_TRITON_LEGACY_STREAM")
    )


_UNCACHEABLE_CONST = object()


def _const_key_fast(v):
    tv = type(v)
    if v is None:
        return None
    if tv is int:
        return (int, v)
    if tv is bool:
        return (bool, v)
    if tv is str:
        return (str, v)
    if tv is float or isinstance(v, float):
        import struct as _struct
        return (tv, _struct.pack("!d", v))
    if tv is tuple or isinstance(v, tuple):
        items = []
        for x in v:
            kx = _const_key_fast(x)
            if kx is _UNCACHEABLE_CONST:
                return _UNCACHEABLE_CONST
            items.append(kx)
        return (tv, tuple(items))
    if isinstance(v, list):
        items = []
        for x in v:
            kx = _const_key_fast(x)
            if kx is _UNCACHEABLE_CONST:
                return _UNCACHEABLE_CONST
            items.append(kx)
        return (tv, tuple(items))
    if isinstance(v, dict):
        pairs = []
        for k, val in v.items():
            kk = _const_key_fast(k)
            kv = _const_key_fast(val)
            if kk is _UNCACHEABLE_CONST or kv is _UNCACHEABLE_CONST:
                return _UNCACHEABLE_CONST
            pairs.append((kk, kv))
        return (tv, frozenset(pairs))
    if hasattr(v, "tobytes") and hasattr(v, "dtype"):
        return (tv, str(v.dtype), v.tobytes())
    try:
        hash(v)
        return (tv, v)
    except TypeError:
        return _UNCACHEABLE_CONST


def _get_kernel_meta(jitfn):
    raw_sig = getattr(jitfn, "signature", None)
    params = getattr(jitfn, "params", None)
    fast_cached = getattr(jitfn, "_jt_fast_meta", None)
    if (fast_cached is not None
            and fast_cached[0] is jitfn
            and fast_cached[1] is raw_sig
            and fast_cached[6] is params):
        return fast_cached
    import inspect
    has_canonical_sig = isinstance(raw_sig, inspect.Signature)
    has_pack_args = hasattr(jitfn, "_pack_args")
    params_key = None
    if params:
        params_key = (
            has_pack_args,
            tuple(
                (
                    p.name,
                    bool(getattr(p, "is_constexpr", False)),
                    getattr(p, "annotation_type", None),
                    bool(getattr(p, "do_not_specialize", False)),
                    bool(getattr(p, "do_not_specialize_on_alignment", False)),
                )
                for p in params
            ),
        )
    kid = id(jitfn)
    if has_canonical_sig:
        cached = _KERNEL_META_CACHE.get(kid)
        if (cached is not None
                and cached[0] is jitfn
                and cached[1] is raw_sig
                and cached[5] == params_key):
            try:
                setattr(jitfn, "_jt_fast_meta", cached)
            except (AttributeError, TypeError) as exc:
                swallowed("triton/backend.py _get_kernel_meta: cache _jt_fast_meta", exc)
            return cached
        py_sig = raw_sig
    else:
        fn = getattr(jitfn, "fn", jitfn)
        py_sig = inspect.signature(fn)
    param_specs = []
    if params:
        for idx, p in enumerate(params):
            is_ce = bool(getattr(p, "is_constexpr", False))
            ann = getattr(p, "annotation_type", None)
            ann = ann if (isinstance(ann, str) and ann) else None
            allow_align = (
                has_pack_args
                and not getattr(p, "do_not_specialize", False)
                and not getattr(p, "do_not_specialize_on_alignment", False)
            )
            param_specs.append((idx, p.name, is_ce, ann, allow_align))
    else:
        for idx, (n, p) in enumerate(py_sig.parameters.items()):
            is_ce = "constexpr" in str(p.annotation)
            param_specs.append((idx, n, is_ce, None, False))
    param_names_set = frozenset(py_sig.parameters)
    # Build a fast tuple-returning binder when possible.
    tuple_binder = None
    if all(p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                      inspect.Parameter.KEYWORD_ONLY)
           for p in py_sig.parameters.values()):
        decls = []
        defaults = []
        kw_only = False
        for p in py_sig.parameters.values():
            if p.kind == inspect.Parameter.KEYWORD_ONLY and not kw_only:
                decls.append("*")
                kw_only = True
            d = p.name
            if p.default is not inspect.Parameter.empty:
                d += "=_defaults[%d]" % len(defaults)
                defaults.append(p.default)
            decls.append(d)
        names_order = [spec[1] for spec in param_specs]
        ret_expr = "(" + ", ".join(names_order) + ("," if len(names_order) == 1 else "") + ")"
        src = "def _bind_t(%s):\n    return %s\n" % (", ".join(decls), ret_expr)
        ns = {"_defaults": defaults}
        exec(compile(src, "<jittor-triton-tuple-binder>", "exec"), ns)
        tuple_binder = ns["_bind_t"]
    meta = (jitfn, py_sig, tuple(param_specs), param_names_set, tuple_binder, params_key, params)
    if has_canonical_sig:
        with _ROCM_FAST_CACHE_LOCK:
            if len(_KERNEL_META_CACHE) >= 4096:
                _KERNEL_META_CACHE.clear()
            _KERNEL_META_CACHE[kid] = meta
        try:
            setattr(jitfn, "_jt_fast_meta", meta)
        except (AttributeError, TypeError) as exc:
            swallowed("triton/backend.py _get_kernel_meta: attach _jt_fast_meta", exc)
    return meta


_FAST_OPT_PAIR_KEYS = ("num_warps", "num_stages")
_ROCM_FAST_CACHE_LOCK = threading.Lock()
_JT_GRAPH_CAPTURE_ACTIVE = None
_JT_STATE_CAPTURE_ACTIVE = None
_POST_GRID_TAG = object()


def _emit_scalar_checks(lines, sn, exp_type, int_lo, int_hi, excl_lo, excl_hi,
                        exp_div16, fail_ret="False", indent="    "):
    """Emit exact-type, range, exclusion, and div16 guards for one runtime scalar."""
    if exp_type is int:
        lines.append(f"{indent}if _type({sn}) is not _int: return {fail_ret}")
        if int_lo is not None:
            lines.append(f"{indent}if {sn} < {int_lo} or {sn} >= {int_hi}: return {fail_ret}")
            if excl_lo is not None:
                lines.append(f"{indent}if {excl_lo} <= {sn} < {excl_hi}: return {fail_ret}")
        if exp_div16 is not None:
            if exp_div16:
                lines.append(f"{indent}if ({sn} & 15) != 0: return {fail_ret}")
            else:
                lines.append(f"{indent}if ({sn} & 15) == 0: return {fail_ret}")
    elif exp_type is float:
        lines.append(f"{indent}if _type({sn}) is not _float: return {fail_ret}")
    elif exp_type is bool:
        lines.append(f"{indent}if _type({sn}) is not _bool: return {fail_ret}")


def _emit_fast_grid_and_launch(
    ns, lines, *,
    is_callable_grid, meta_template, dyn_meta_specs,
    var_specs, var_names, scalar_specs, scalar_names,
    arg_plan, n_null_scratch,
    grid_expr, fallback_expr, fast_expr, cur_dev_expr, sync_expr, preserve_expr,
):
    """Shared codegen tail for all 3 generated Python launchers (direct, Autotuner, Heuristics).

    Guarantees:
    - Callable ``grid(meta)`` is invoked ONCE; any subsequent guard/validation miss
      returns ``fallback_expr`` carrying ``(gres, meta[, all_kw_snap])`` so the caller
      routes directly to resolved fallback without ever re-invoking ``grid(meta)``.
    - Mutated runtime tensor/scalar args in ``meta`` are rebound and fully revalidated
      (type, dtype, device/placement, numel, readiness, alignment, scalar bounds/div16).
    - Both ``tuple``, ``list``, and ``int`` grids are accepted.
    - Floating-point scalar packing uses one shared signed-zero-safe, overflow-safe,
      atomic-cache packer (``_make_fp_bits_packer``).
    """
    var_param_names = {}
    scalar_param_names = {}
    for pname, ref in dyn_meta_specs:
        if ref.startswith("_v"):
            var_param_names[int(ref[2:])] = pname
        elif ref.startswith("_s"):
            scalar_param_names[int(ref[2:])] = pname

    if is_callable_grid:
        md_items = []
        dyn_map = dict(dyn_meta_specs)
        for mk, mv in meta_template.items():
            if mk in dyn_map:
                ref_var = dyn_map[mk]
                md_items.append(f"{mk!r}: {ref_var}")
            else:
                mc = f"_mt_{len(md_items)}"
                ns[mc] = mv
                md_items.append(f"{mk!r}: {mc}")
        lines.append("    _md = {" + ", ".join(md_items) + "}")
        lines.append(f"    _g = {grid_expr}(_md)")
        fail_ret = fallback_expr

        # Re-check runtime environment/state/device/stream after grid(meta) side effects.
        lines.append(
            f"    if (_env_data is None or not {fast_expr}.env_ok(_env_data, _bmod.GUARD_ENABLE)"
            " or _getattr(_bscope, 'current', None) is not None"
            " or _getattr(_bscope, 'force_eager_depth', 0) > 0"
            " or _getattr(_cs, 'stack', None) or _gcap() or _scap()"
            " or _bmod._compile is not _def_compile or _bmod._Driver is not _def_drv"
            " or _bmod._guard_enabled is not _def_guard or _bmod._stats_on is not _def_stats"
            " or _COMPILE_CACHE.get(_compile_key) is not _info"
            " or _Driver_insts.get(_launch_dev) is not _drv"
            f" or {cur_dev_expr}() != _launch_dev): return {fail_ret}"
        )
        lines.append("    _gus_post = _jt_core_dict.get('_cuda_user_stream_get_current') if _jt_core_dict is not None else None")
        lines.append(f"    if _gus_post is not None and _gus_post(_launch_dev): return {fail_ret}")

        # Rebind and revalidate all runtime Var operands (covers both meta[name]=alt
        # and in-place Var mutation inside grid(meta)).
        for vi in range(len(var_specs)):
            pname = var_param_names[vi]
            vn = var_names[vi]
            vt = f"_vt{vi}"
            dt = f"_dt{vi}"
            lines.append(f"    _nv = _md.get({pname!r}, {vn})")
            lines.append(f"    if _nv is not {vn}: {vn} = _nv")
            lines.append(f"    if _type({vn}) is not {vt}: return {fail_ret}")
            lines.append(f"    _vd = {vn}.dtype")
            lines.append(
                f"    if ((_vd is not {dt} and _vd != {dt})"
                f" or ({vn}.device_id != _launch_dev and ({vn}.device_id >= 0"
                f" or ({vn}.placement_backend != 1 and ({vn}.placement_backend != -1 or not _jt_flags.use_cuda))))"
                f" or {vn}.numel() <= 0): return {fail_ret}"
            )

        # Rebind and revalidate any mutated runtime scalar operands.
        for si, (_is_kw, _key, _sig, exp_type, exp_div16, int_lo, int_hi, excl_lo, excl_hi) in enumerate(scalar_specs):
            pname = scalar_param_names[si]
            sn = scalar_names[si]
            lines.append(f"    _ns = _md.get({pname!r}, {sn})")
            lines.append(f"    if _ns is not {sn}:")
            lines.append(f"        {sn} = _ns")
            _emit_scalar_checks(
                lines, sn, exp_type, int_lo, int_hi, excl_lo, excl_hi, exp_div16,
                fail_ret=fail_ret, indent="        ",
            )
    else:
        lines.append(f"    _g = {grid_expr}")
        fail_ret = "False"

    lines.append("    _tg = _type(_g)")
    lines.append("    if _tg is _tuple or _tg is _list:")
    lines.append("        _lg = _len(_g)")
    lines.append("        if _lg == 1:")
    lines.append("            _gx = _g[0]; _gy = 1; _gz = 1")
    lines.append(f"            if _type(_gx) is not _int: return {fail_ret}")
    lines.append("        elif _lg == 2:")
    lines.append("            _gx = _g[0]; _gy = _g[1]; _gz = 1")
    lines.append(f"            if _type(_gx) is not _int or _type(_gy) is not _int: return {fail_ret}")
    lines.append("        elif _lg == 3:")
    lines.append("            _gx = _g[0]; _gy = _g[1]; _gz = _g[2]")
    lines.append(f"            if _type(_gx) is not _int or _type(_gy) is not _int or _type(_gz) is not _int: return {fail_ret}")
    lines.append(f"        else: return {fail_ret}")
    lines.append("    elif _tg is _int:")
    lines.append("        _gx = _g; _gy = 1; _gz = 1")
    lines.append(f"    else: return {fail_ret}")
    lines.append(
        "    if (_gx < 0 or _gy < 0 or _gz < 0"
        f" or _gx > 0xFFFFFFFF or _gy > 0xFFFFFFFF or _gz > 0xFFFFFFFF): return {fail_ret}"
    )
    lines.append("    if _gx == 0 or _gy == 0 or _gz == 0: return True")

    if var_names:
        fin_expr = " and ".join(f"{vn}.is_finished" for vn in var_names)
        vtuple = "(" + ", ".join(var_names) + (",)" if len(var_names) == 1 else ")")
        lines.append(f"    if not ({fin_expr}):")
        lines.append(f"        {sync_expr}([_v for _v in {vtuple} if not _v.is_finished], False, False)")
        lines.append(f"    {preserve_expr}({vtuple})")

    ptr_names = []
    for vi, (_is_kw, _key, _vtype, _exp_dt, exp_align) in enumerate(var_specs):
        pn = f"_p{vi}"
        vn = var_names[vi]
        ptr_names.append(pn)
        lines.append(f"    {pn} = {vn}.device_ptr_ready")
        if exp_align is True:
            lines.append(f"    if {pn} == 0 or ({pn} & 15) != 0: return {fail_ret}")
        elif exp_align is False:
            lines.append(f"    if {pn} == 0 or ({pn} & 15) == 0: return {fail_ret}")
        else:
            lines.append(f"    if {pn} == 0: return {fail_ret}")

    packed_scalars = []
    for si, (_is_kw, _key, sig, exp_type, _exp_div16, _lo, _hi, _elo, _ehi) in enumerate(scalar_specs):
        sn = scalar_names[si]
        bn = f"_b{si}"
        packed_scalars.append(bn)
        if sig in _I32_SIGS:
            if exp_type is bool:
                lines.append(f"    {bn} = 1 if {sn} else 0")
            else:
                lines.append(f"    {bn} = {sn} & 0xFFFFFFFF")
        elif sig in _I64_SIGS:
            if exp_type is bool:
                lines.append(f"    {bn} = 1 if {sn} else 0")
            else:
                lines.append(f"    {bn} = {sn} & 0xFFFFFFFFFFFFFFFF")
        elif sig == "fp32" or sig == "fp64":
            fp_fn = f"_fp_pack_{si}"
            ns[fp_fn] = _make_fp_bits_packer(sig)
            lines.append(f"    {bn} = {fp_fn}({sn})")
        else:
            return False

    slot_exprs = []
    for kind, idx in arg_plan:
        if kind == "var":
            slot_exprs.append(ptr_names[idx])
        else:
            slot_exprs.append(packed_scalars[idx])
    for _ in range(n_null_scratch):
        slot_exprs.append("0")
    vals_tuple = "(" + ", ".join(slot_exprs) + (",)" if len(slot_exprs) == 1 else ")")
    lines.append(
        f"    _rc = {fast_expr}.launch(_func_val, _gx, _gy, _gz, _bx, 1, 1, _shared, _stream, {vals_tuple})"
    )
    lines.append("    if _rc != 0: raise _Err('cuLaunchKernel -> cudaError %d' % _rc)")
    lines.append("    return True")
    return True


def _compile_hot_direct_fn(
    arg_plan, const_checks, var_specs, scalar_specs,
    is_callable_grid, meta_template, dyn_meta_specs,
    launch_dev, drv, compile_key, info, params_ref, sig_ref,
    func_val, bx, shared, n_null_scratch,
):
    """Compile a straight-line direct CUDA launcher for one (jitfn, call-shape, specialization)."""
    import sys as _sys
    _ensure_capture_hooks()
    _get_hot_hooks()
    _core_dict = getattr(_JT_HOT_CORE, "__dict__", None)
    ns = {
        "_bmod": _sys.modules[__name__],
        "_env_data": _ENV_DATA,
        "_bscope": _batch_scope,
        "_cs": _CAPTURE_STATE,
        "_gcap": _JT_GRAPH_CAPTURE_ACTIVE,
        "_scap": _JT_STATE_CAPTURE_ACTIVE,
        "_jt_core_dict": _core_dict if type(_core_dict) is dict else None,
        "_def_compile": _DEFAULT_COMPILE,
        "_def_drv": _DEFAULT_DRIVER,
        "_def_guard": _DEFAULT_GUARD_ENABLED,
        "_def_stats": _DEFAULT_STATS_ON,
        "_COMPILE_CACHE": _COMPILE_CACHE,
        "_compile_key": compile_key,
        "_info": info,
        "_Driver_insts": _Driver._insts,
        "_drv": drv,
        "_params_ref": params_ref,
        "_sig_ref": sig_ref,
        "_launch_dev": launch_dev,
        "_func_val": int(func_val),
        "_bx": int(bx),
        "_shared": int(shared),
        "_stream": _CUDA_STREAM_PER_THREAD,
        "_jt_flags": _get_jt().flags,
        "_copysign": math.copysign,
        "_Err": JittorTritonError,
        "_type": type,
        "_len": len,
        "_int": int,
        "_bool": bool,
        "_float": float,
        "_tuple": tuple,
        "_list": list,
        "_getattr": getattr,
    }
    lines = [
        "def _hot_exec(jitfn, args, kwargs, grid, fast, jt_cur_dev, sync_fn, preserve_fn, get_user_stream):",
        "    if (jitfn.params is not _params_ref"
        " or jitfn.signature is not _sig_ref"
        " or _COMPILE_CACHE.get(_compile_key) is not _info"
        " or _Driver_insts.get(_launch_dev) is not _drv"
        " or jt_cur_dev() != _launch_dev"
        " or (get_user_stream is not None and get_user_stream(_launch_dev))):",
        "        return False",
    ]
    for ci, (is_kw, key, expected) in enumerate(const_checks):
        cname = f"_c{ci}"
        tname = f"_ct{ci}"
        ns[cname] = expected
        ns[tname] = type(expected)
        expr = f"kwargs[{key!r}]" if is_kw else f"args[{key}]"
        if expected is None:
            lines.append(f"    if {expr} is not None: return False")
        elif type(expected) is float and expected == 0.0:
            sign_name = f"_cs{ci}"
            ns[sign_name] = math.copysign(1.0, expected)
            lines.append(f"    _v = {expr}")
            lines.append(f"    if _type(_v) is not {tname} or _v != 0.0 or _copysign(1.0, _v) != {sign_name}: return False")
        elif type(expected) is bool:
            lines.append(f"    if {expr} is not {cname}: return False")
        else:
            lines.append(f"    _v = {expr}")
            lines.append(f"    if _v is not {cname} and (_type(_v) is not {tname} or _v != {cname}): return False")

    var_names = []
    for vi, (is_kw, key, vtype, exp_dt, _exp_align) in enumerate(var_specs):
        vn = f"_v{vi}"
        vt = f"_vt{vi}"
        dt = f"_dt{vi}"
        ns[vt] = vtype
        ns[dt] = exp_dt
        var_names.append(vn)
        expr = f"kwargs[{key!r}]" if is_kw else f"args[{key}]"
        lines.append(f"    {vn} = {expr}")
        lines.append(f"    if _type({vn}) is not {vt}: return False")
        lines.append(f"    _vd = {vn}.dtype")
        lines.append(
            f"    if ((_vd is not {dt} and _vd != {dt})"
            f" or ({vn}.device_id != _launch_dev and ({vn}.device_id >= 0"
            f" or ({vn}.placement_backend != 1 and ({vn}.placement_backend != -1 or not _jt_flags.use_cuda))))"
            f" or {vn}.numel() <= 0): return False"
        )

    scalar_names = []
    for si, (is_kw, key, _sig, exp_type, exp_div16, int_lo, int_hi, excl_lo, excl_hi) in enumerate(scalar_specs):
        sn = f"_s{si}"
        scalar_names.append(sn)
        expr = f"kwargs[{key!r}]" if is_kw else f"args[{key}]"
        lines.append(f"    {sn} = {expr}")
        _emit_scalar_checks(lines, sn, exp_type, int_lo, int_hi, excl_lo, excl_hi, exp_div16)

    if not _emit_fast_grid_and_launch(
        ns, lines,
        is_callable_grid=is_callable_grid,
        meta_template=meta_template,
        dyn_meta_specs=dyn_meta_specs,
        var_specs=var_specs,
        var_names=var_names,
        scalar_specs=scalar_specs,
        scalar_names=scalar_names,
        arg_plan=arg_plan,
        n_null_scratch=n_null_scratch,
        grid_expr="grid",
        fallback_expr="(_g, _md)",
        fast_expr="fast",
        cur_dev_expr="jt_cur_dev",
        sync_expr="sync_fn",
        preserve_expr="preserve_fn",
    ):
        return None

    code = "\n".join(lines) + "\n"
    exec(compile(code, "<jittor-triton-hot-direct>", "exec"), ns)
    return ns["_hot_exec"]


def _mark_active_autograd_function_triton():
    import sys as _sys
    ag = _sys.modules.get("jittor.compat.torch.autograd")
    if ag is not None:
        tls = getattr(ag, "_ACTIVE_FUNCTION_TLS", None)
        if tls is not None:
            cls = getattr(tls, "cls", None)
            if cls is not None:
                cls._jt_uses_triton = True


def _record_hot_direct_plan(
    jitfn, py_sig, params_ref, param_specs,
    args, kwargs, options, bound_vals, key_parts, align_mask,
    is_callable_grid, launch_dev, drv, compile_key, info,
    func_val, bx, shared, n_null_scratch,
):
    import inspect
    _mark_active_autograd_function_triton()
    if not params_ref or not isinstance(py_sig, inspect.Signature):
        return
    if any(p.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
           for p in py_sig.parameters.values()):
        return
    param_names = list(py_sig.parameters.keys())
    pos_map = {name: i for i, name in enumerate(param_names) if i < len(args)}
    kw_names = set(kwargs.keys()) if kwargs else set()
    source_by_name = {}
    for name in param_names:
        if name in kw_names:
            source_by_name[name] = (True, name)
        elif name in pos_map:
            source_by_name[name] = (False, pos_map[name])
        else:
            source_by_name[name] = None

    const_checks = []
    if kwargs:
        for k, v in kwargs.items():
            if k not in source_by_name:
                if k in ("num_warps", "num_stages", "maxnreg", "num_ctas",
                         "launch_pdl", "launch_cooperative_grid", "warmup", "stream"):
                    if type(v) not in (int, float, bool, str, type(None)):
                        return
                    const_checks.append((True, k, v))
                elif k not in _LAUNCH_META_DROP:
                    return

    var_specs = []
    scalar_specs = []
    arg_plan = []
    meta_template = {}
    for _spec in param_specs:
        meta_template[_spec[1]] = None
    if options:
        for _name in ("num_warps", "num_stages"):
            if _name not in meta_template:
                meta_template[_name] = options.get(_name)
    dyn_meta_specs = []

    for (idx, name, is_ce, ann, allow_align), val, kp in zip(param_specs, bound_vals, key_parts):
        src_loc = source_by_name[name]
        if is_ce or val is None:
            meta_template[name] = val
            if src_loc is not None:
                raw_v = kwargs[src_loc[1]] if src_loc[0] else args[src_loc[1]]
                if type(raw_v) not in (int, float, bool, str, type(None)):
                    return
                const_checks.append((src_loc[0], src_loc[1], raw_v))
            continue
        if src_loc is None:
            return
        if isinstance(kp, str) and kp.startswith("*"):
            exp_align = bool(align_mask & (1 << idx)) if allow_align else None
            vi = len(var_specs)
            var_specs.append((src_loc[0], src_loc[1], type(val), val.dtype, exp_align))
            arg_plan.append(("var", vi))
            dyn_meta_specs.append((name, f"_v{vi}"))
        else:
            raw_v = kwargs[src_loc[1]] if src_loc[0] else args[src_loc[1]]
            exp_type = type(raw_v)
            if exp_type not in (int, float, bool):
                return
            exp_div16 = bool(align_mask & (1 << idx)) if (allow_align and exp_type is int) else None
            int_lo = int_hi = excl_lo = excl_hi = None
            if exp_type is int:
                bounds = _HOT_INT_BOUNDS.get(kp)
                if bounds is None:
                    return
                int_lo, int_hi = bounds
                if ann is None:
                    if kp == "i64":
                        excl_lo, excl_hi = -(1 << 31), (1 << 31)
                    elif kp == "u64":
                        int_lo = 1 << 63
            si = len(scalar_specs)
            scalar_specs.append((
                src_loc[0], src_loc[1], kp, exp_type, exp_div16,
                int_lo, int_hi, excl_lo, excl_hi,
            ))
            arg_plan.append(("scalar", si))
            dyn_meta_specs.append((name, f"_s{si}"))

    if not var_specs:
        return

    hot_fn = _compile_hot_direct_fn(
        arg_plan, const_checks, var_specs, scalar_specs,
        is_callable_grid, meta_template, dyn_meta_specs,
        launch_dev, drv, compile_key, info, params_ref, py_sig,
        func_val, bx, shared, n_null_scratch,
    )
    if hot_fn is None:
        return

    plan_sig = (
        compile_key, launch_dev, is_callable_grid,
        tuple((ik, k, type(v), math.copysign(1.0, v) if (type(v) is float and v == 0.0) else v)
              for ik, k, v in const_checks),
        tuple((ik, k, vt, str(dt), al) for ik, k, vt, dt, al in var_specs),
        tuple(scalar_specs),
    )
    cache = getattr(jitfn, "_jt_hot_direct_cache", None)
    if cache is None:
        cache = {}
        try:
            setattr(jitfn, "_jt_hot_direct_cache", cache)
        except (AttributeError, TypeError):
            return
    kw_keys = tuple(kwargs.keys()) if kwargs else ()
    bkey = (len(args), kw_keys, is_callable_grid)
    bucket = cache.setdefault(bkey, [])
    bucket[:] = [
        item for item in bucket
        if _COMPILE_CACHE.get(item[1]) is item[2]
        and _Driver._insts.get(item[3]) is item[4]
        and item[0] != plan_sig
    ]
    plan_desc = (
        arg_plan, const_checks, var_specs, scalar_specs,
        is_callable_grid, meta_template, dyn_meta_specs,
        launch_dev, drv, compile_key, info, params_ref, py_sig,
        func_val, bx, shared, n_null_scratch,
    )
    if len(bucket) < 16:
        bucket.append((plan_sig, compile_key, info, launch_dev, drv, hot_fn, plan_desc))


_JT_HOT_CUR_DEV = None
_JT_HOT_SYNC = None
_JT_HOT_PRESERVE = None
_JT_HOT_CORE = None


def _ensure_capture_hooks():
    global _CAPTURE_STATE, _GRAPH_REPLAY_BARRIER, _JT_GRAPH_CAPTURE_ACTIVE, _JT_STATE_CAPTURE_ACTIVE
    if _CAPTURE_STATE is None:
        from jittor._runtime.graph_replay import (
            _capture_state as _cs,
            graph_replay_barrier as _grb,
        )
        _CAPTURE_STATE = _cs
        _GRAPH_REPLAY_BARRIER = _grb
    if _JT_GRAPH_CAPTURE_ACTIVE is None:
        _core = _get_jt().core
        _JT_GRAPH_CAPTURE_ACTIVE = _core.graph_capture_active
        _JT_STATE_CAPTURE_ACTIVE = _core._state_capture_active


def _get_hot_hooks():
    global _JT_HOT_CUR_DEV, _JT_HOT_SYNC, _JT_HOT_PRESERVE, _JT_HOT_CORE
    jt = _get_jt()
    if _JT_HOT_CUR_DEV is None:
        _JT_HOT_CUR_DEV = jt.current_device
        _JT_HOT_SYNC = jt.sync
        _JT_HOT_PRESERVE = jt.core._preserve_step_readers
        _JT_HOT_CORE = jt.core
    get_user_stream = getattr(_JT_HOT_CORE, "_cuda_user_stream_get_current", None)
    return _JT_HOT_CUR_DEV, jt.sync, _JT_HOT_PRESERVE, get_user_stream


def _build_resolved_from_meta(jitfn, args, merged_kwargs, gres, meta):
    """Build a ``_resolved`` payload after a callable grid ran once inside a fast plan."""
    python_signature, param_names, constexpr_names, _, _ = _get_run_param_meta(jitfn)
    kw_for_bind = merged_kwargs
    if merged_kwargs and not param_names.issuperset(merged_kwargs):
        kw_for_bind = {k: v for k, v in merged_kwargs.items() if k in param_names}
    orig_bound = bind_arguments(jitfn, python_signature, args, kw_for_bind)
    rebound = {
        name: (
            orig_val
            if (name in constexpr_names or orig_val is None)
            else meta.get(name, orig_val)
        )
        for name, orig_val in orig_bound.items()
    }
    return {
        "grid": gres,
        "was_callable_grid": True,
        "bound_arguments": rebound,
    }


def _run_with_resolved_grid(jitfn, args, kwargs, gres, meta):
    """Complete a launch after a callable ``grid(meta)`` was already evaluated once."""
    resolved = _build_resolved_from_meta(jitfn, args, kwargs, gres, meta)
    return run(jitfn, args, kwargs, gres, warmup=False, _resolved=resolved)


def _try_hot_direct_run(jitfn, args, kwargs, grid, _resolved=None):
    cache = getattr(jitfn, "_jt_hot_direct_cache", None)
    if not cache:
        return False
    kw_keys = tuple(kwargs) if kwargs else ()
    bucket = cache.get((len(args), kw_keys, callable(grid)))
    if not bucket:
        return False
    fast = _fast_launcher()
    if fast is None:
        return False
    jt_cur_dev, sync_fn, preserve_fn, get_user_stream = _get_hot_hooks()
    for item in bucket:
        res = item[5](jitfn, args, kwargs, grid, fast, jt_cur_dev, sync_fn, preserve_fn, get_user_stream)
        if res is True:
            return True
        if res is not False:
            if _resolved is not None:
                _resolved.update(_build_resolved_from_meta(jitfn, args, kwargs, res[0], res[1]))
            return _POST_GRID_TAG
    return False


def _try_ultra_fast_direct_bkey(jitfn, args, kwargs, grid, cache, bkey):
    """Single-hop fast direct CUDA entry with precomputed bucket key.

    Returns:
    - ``plan_desc`` on launch/noop hit
    - ``None`` on pre-grid miss (``grid`` was NOT invoked)
    - ``(_POST_GRID_TAG, gres, meta)`` on post-grid fallback (``grid`` WAS invoked once)
    """
    if _IS_ROCM_BACKEND or _IS_ROCM_BACKEND is None:
        return None
    fast = _fast_launcher()
    if fast is None:
        return None
    d = _ENV_DATA
    if os.environ is not _ORIG_ENV or d is None or not fast.env_ok(d, GUARD_ENABLE):
        return None
    if current_batch() is not None or _force_eager_dispatch():
        return None
    cs = _CAPTURE_STATE
    if cs is None or _JT_GRAPH_CAPTURE_ACTIVE is None:
        return None
    if getattr(cs, "stack", None) or _JT_GRAPH_CAPTURE_ACTIVE() or _JT_STATE_CAPTURE_ACTIVE():
        return None
    if (_compile is not _DEFAULT_COMPILE
            or _Driver is not _DEFAULT_DRIVER
            or _guard_enabled is not _DEFAULT_GUARD_ENABLED
            or _stats_on is not _DEFAULT_STATS_ON):
        return None
    bucket = cache.get(bkey)
    if not bucket:
        return None
    jt_cur_dev, sync_fn, preserve_fn, get_user_stream = _get_hot_hooks()
    for bi, item in enumerate(bucket):
        res = item[5](jitfn, args, kwargs, grid, fast, jt_cur_dev, sync_fn, preserve_fn, get_user_stream)
        if res is True:
            if bi and bi < len(bucket) and bucket[bi] is item:
                bucket[0], bucket[bi] = bucket[bi], bucket[0]
            return item[6]
        if res is not False:
            return (_POST_GRID_TAG, res[0], res[1])
    return None


def _triton_cfg_val_fp(v):
    tv = type(v)
    if tv is float:
        return (float, _STRUCT_U64.unpack(_STRUCT_F64.pack(v))[0])
    if tv is int or tv is bool or tv is str or v is None or tv is bytes:
        return (tv, v)
    if tv is tuple:
        return (tuple, tuple(_triton_cfg_val_fp(x) for x in v))
    if tv is list:
        return (list, tuple(_triton_cfg_val_fp(x) for x in v))
    if tv is dict:
        return (dict, tuple(sorted((_triton_cfg_val_fp(k), _triton_cfg_val_fp(val)) for k, val in v.items())))
    return (tv, id(v), v)


def _triton_cfg_fingerprint(config):
    """Type- and IEEE-bit-sensitive fingerprint of a Triton Config's effective options."""
    all_kw = config.all_kwargs()
    return (
        tuple(sorted((k, _triton_cfg_val_fp(v)) for k, v in all_kw.items())),
        getattr(config, "pre_hook", None),
    )


_TRITON_CONFIG_ALL_KWARGS = None
_CFG_MISSING = object()


def _emit_inline_config_checks(config, ns, lines):
    """Emit zero-allocation Config mutation checks for stock triton.Config; returns True if emitted."""
    global _TRITON_CONFIG_ALL_KWARGS
    cfg_cls = type(config)
    if _TRITON_CONFIG_ALL_KWARGS is None:
        if cfg_cls.__name__ == "Config" and cfg_cls.__module__.endswith(".autotuner"):
            _TRITON_CONFIG_ALL_KWARGS = cfg_cls.all_kwargs
    if _TRITON_CONFIG_ALL_KWARGS is None or cfg_cls.all_kwargs is not _TRITON_CONFIG_ALL_KWARGS:
        return False
    ckw = getattr(config, "kwargs", None)
    if type(ckw) is not dict:
        return False
    _scalar_ok = (int, float, bool, str, type(None))
    for k, v in ckw.items():
        if type(v) not in _scalar_ok:
            return False
    for attr in ("num_warps", "num_ctas", "num_stages", "maxnreg"):
        av = getattr(config, attr, None)
        if type(av) not in _scalar_ok:
            return False
    ns["_exp_cfg_cls"] = cfg_cls
    ns["_orig_all_kw"] = _TRITON_CONFIG_ALL_KWARGS
    ns["_exp_ckw"] = ckw
    ns["_cfg_miss"] = _CFG_MISSING
    lines.append(
        "    if (_type(_exp_cfg) is not _exp_cfg_cls"
        " or _exp_cfg_cls.all_kwargs is not _orig_all_kw"
        " or _exp_cfg.pre_hook is not None"
        " or _exp_cfg.ir_override is not None): return False"
    )
    for attr in ("num_warps", "num_ctas", "num_stages", "maxnreg"):
        av = getattr(config, attr, None)
        an = f"_ca_{attr}"
        if av is None:
            lines.append(f"    if _exp_cfg.{attr} is not None: return False")
        elif type(av) is bool:
            ns[an] = av
            lines.append(f"    if _exp_cfg.{attr} is not {an}: return False")
        elif type(av) is float and av == 0.0:
            ns[f"{an}_s"] = math.copysign(1.0, av)
            lines.append(f"    _av = _exp_cfg.{attr}")
            lines.append(f"    if _type(_av) is not _float or _av != 0.0 or _copysign(1.0, _av) != {an}_s: return False")
        else:
            ns[an] = av
            ns[f"{an}_t"] = type(av)
            lines.append(f"    _av = _exp_cfg.{attr}")
            lines.append(f"    if _av is not {an} and (_type(_av) is not {an}_t or _av != {an}): return False")
    lines.append("    _ckw = _exp_cfg.kwargs")
    lines.append(f"    if _ckw is not _exp_ckw or _len(_ckw) != {len(ckw)}: return False")
    for ki, (k, v) in enumerate(ckw.items()):
        vn = f"_ckv{ki}"
        if v is None or type(v) is bool:
            ns[vn] = v
            lines.append(f"    if _ckw.get({k!r}, _cfg_miss) is not {vn}: return False")
        elif type(v) is float and v == 0.0:
            ns[f"{vn}_s"] = math.copysign(1.0, v)
            lines.append(f"    _cv = _ckw.get({k!r}, _cfg_miss)")
            lines.append(f"    if _type(_cv) is not _float or _cv != 0.0 or _copysign(1.0, _cv) != {vn}_s: return False")
        else:
            ns[vn] = v
            ns[f"{vn}_t"] = type(v)
            lines.append(f"    _cv = _ckw.get({k!r}, _cfg_miss)")
            lines.append(f"    if _cv is not {vn} and (_type(_cv) is not {vn}_t or _cv != {vn}): return False")
    return True


def _compile_at_fused_fn(at_obj, config, jitfn, caller_args, caller_kwargs, caller_kw_keys, all_kw, plan_desc):
    """Compile a single straight-line fused Autotuner -> cuLaunchKernel function."""
    import sys as _sys
    (
        arg_plan, const_checks, var_specs, scalar_specs,
        is_callable_grid, meta_template, dyn_meta_specs,
        launch_dev, drv, compile_key, info, params_ref, sig_ref,
        func_val, bx, shared, n_null_scratch,
    ) = plan_desc
    if "grid" not in caller_kw_keys:
        return None
    if _IS_ROCM_BACKEND or _IS_ROCM_BACKEND is None:
        return None
    _ensure_capture_hooks()
    if _ENV_DATA is None or _CAPTURE_STATE is None or _JT_GRAPH_CAPTURE_ACTIVE is None:
        return None
    fast_mod = _fast_launcher()
    if fast_mod is None:
        return None

    arg_names = at_obj.arg_names
    pos_limit = min(len(caller_args), len(arg_names))
    arg_set = set(arg_names)
    loc = {}
    for i in range(pos_limit):
        loc[arg_names[i]] = (False, i)
    for k in caller_kw_keys:
        if k in arg_set:
            loc[k] = (True, k)
    seen = set()
    ordered_locs = []
    for i in range(pos_limit):
        nm = arg_names[i]
        seen.add(nm)
        ordered_locs.append(loc[nm])
    for k in caller_kw_keys:
        if k in arg_set and k not in seen:
            seen.add(k)
            ordered_locs.append((True, k))
    key_locs = [loc[k] for k in at_obj.keys if k in loc]

    var_by_loc = {}
    for vi, (is_kw, key, vtype, exp_dt, _exp_align) in enumerate(var_specs):
        var_by_loc[(is_kw, key)] = (vi, vtype, exp_dt)

    _scalar_types = (int, float, bool, str, type(None))
    at_key_elems = []
    extra_at_checks = []
    jt_cur_dev, _sync_fn, preserve_fn, _ = _get_hot_hooks()
    _core_dict = getattr(_JT_HOT_CORE, "__dict__", None)
    ns = {
        "_bmod": _sys.modules[__name__],
        "_fast": fast_mod,
        "_jt_cur_dev": jt_cur_dev,
        "_jt_mod": _get_jt(),
        "_preserve_fn": preserve_fn,
        "_jt_core_dict": _core_dict if type(_core_dict) is dict else None,
        "_env_data": _ENV_DATA,
        "_bscope": _batch_scope,
        "_cs": _CAPTURE_STATE,
        "_gcap": _JT_GRAPH_CAPTURE_ACTIVE,
        "_scap": _JT_STATE_CAPTURE_ACTIVE,
        "_def_compile": _DEFAULT_COMPILE,
        "_def_drv": _DEFAULT_DRIVER,
        "_def_guard": _DEFAULT_GUARD_ENABLED,
        "_def_stats": _DEFAULT_STATS_ON,
        "_jitfn": jitfn,
        "_exp_cfg": config,
        "_all_kw_snap": dict(all_kw),
        "_COMPILE_CACHE": _COMPILE_CACHE,
        "_compile_key": compile_key,
        "_info": info,
        "_Driver_insts": _Driver._insts,
        "_drv": drv,
        "_params_ref": params_ref,
        "_sig_ref": sig_ref,
        "_launch_dev": launch_dev,
        "_func_val": int(func_val),
        "_bx": int(bx),
        "_shared": int(shared),
        "_stream": _CUDA_STREAM_PER_THREAD,
        "_jt_flags": _get_jt().flags,
        "_copysign": math.copysign,
        "_Err": JittorTritonError,
        "_type": type,
        "_len": len,
        "_int": int,
        "_bool": bool,
        "_float": float,
        "_tuple": tuple,
        "_list": list,
        "_callable": callable,
        "_getattr": getattr,
        "_scalar_types": _scalar_types,
    }
    for is_kw, k in key_locs:
        at_key_elems.append(f"kwargs[{k!r}]" if is_kw else f"args[{k}]")
    for oi, (is_kw, k) in enumerate(ordered_locs):
        expr = f"kwargs[{k!r}]" if is_kw else f"args[{k}]"
        sample = caller_kwargs[k] if is_kw else caller_args[k]
        ts = type(sample)
        if ts in _scalar_types:
            extra_at_checks.append(f"    if _type({expr}) not in _scalar_types: return False")
        elif hasattr(sample, "dtype"):
            ds = str(sample.dtype)
            at_key_elems.append(repr(ds))
            if (is_kw, k) not in var_by_loc:
                vt = f"_avt{oi}"
                adt = f"_adt{oi}"
                ns[vt] = ts
                ns[adt] = sample.dtype
                extra_at_checks.append(f"    _aa{oi} = {expr}")
                extra_at_checks.append(f"    if _type(_aa{oi}) is not {vt}: return False")
                extra_at_checks.append(f"    _aad{oi} = _aa{oi}.dtype")
                extra_at_checks.append(f"    if _aad{oi} is not {adt} and _aad{oi} != {adt}: return False")
        else:
            return None

    at_key_expr = "(" + ", ".join(at_key_elems) + ("," if len(at_key_elems) == 1 else "") + ")"
    cfg_all_kw_snap = dict(config.all_kwargs())
    if cfg_all_kw_snap.get("ir_override") is not None:
        return None
    lines = ["def _at_fused(at_obj, args, kwargs):"]
    all_kw_keys = set(all_kw.keys())
    caller_kw_set = set(caller_kw_keys)
    for ci, (is_kw, key, expected) in enumerate(const_checks):
        if is_kw and key in all_kw_keys and key not in caller_kw_set:
            continue
        if is_kw and key not in caller_kw_set:
            return None
        cname = f"_c{ci}"
        tname = f"_ct{ci}"
        ns[cname] = expected
        ns[tname] = type(expected)
        expr = f"kwargs[{key!r}]" if is_kw else f"args[{key}]"
        if expected is None:
            lines.append(f"    if {expr} is not None: return False")
        elif type(expected) is float and expected == 0.0:
            sign_name = f"_cs{ci}"
            ns[sign_name] = math.copysign(1.0, expected)
            lines.append(f"    _v = {expr}")
            lines.append(f"    if _type(_v) is not {tname} or _v != 0.0 or _copysign(1.0, _v) != {sign_name}: return False")
        elif type(expected) is bool:
            lines.append(f"    if {expr} is not {cname}: return False")
        else:
            lines.append(f"    _v = {expr}")
            lines.append(f"    if _v is not {cname} and (_type(_v) is not {tname} or _v != {cname}): return False")

    if "warmup" in caller_kw_keys:
        lines.append("    if kwargs['warmup']: return False")
    lines.append("    _grid = kwargs['grid']")
    if is_callable_grid:
        lines.append("    if not _callable(_grid): return False")
    else:
        lines.append("    if _callable(_grid): return False")

    lines.append("    if not _fast.env_ok(_env_data, _bmod.GUARD_ENABLE): return False")
    lines.append(
        "    if (_getattr(_bscope, 'current', None) is not None"
        " or _getattr(_bscope, 'force_eager_depth', 0) > 0"
        " or _getattr(_cs, 'stack', None) or _gcap() or _scap()): return False"
    )
    lines.append(
        "    if (_bmod._compile is not _def_compile or _bmod._Driver is not _def_drv"
        " or _bmod._guard_enabled is not _def_guard or _bmod._stats_on is not _def_stats): return False"
    )
    lines.append(
        "    if (at_obj.fn is not _jitfn"
        " or _jitfn.params is not _params_ref or _jitfn.signature is not _sig_ref"
        " or _COMPILE_CACHE.get(_compile_key) is not _info"
        " or _Driver_insts.get(_launch_dev) is not _drv"
        " or _jt_cur_dev() != _launch_dev): return False"
    )
    lines.append("    _gus = _jt_core_dict.get('_cuda_user_stream_get_current') if _jt_core_dict is not None else None")
    lines.append("    if _gus is not None and _gus(_launch_dev): return False")
    if not _emit_inline_config_checks(config, ns, lines):
        ns["_cfg_fp"] = _triton_cfg_fingerprint
        ns["_exp_cfg_fp"] = _triton_cfg_fingerprint(config)
        lines.append("    if _exp_cfg.pre_hook is not None or _cfg_fp(_exp_cfg) != _exp_cfg_fp: return False")

    var_names = []
    for vi, (is_kw, key, vtype, exp_dt, _exp_align) in enumerate(var_specs):
        if is_kw and key not in caller_kw_set:
            return None
        vn = f"_v{vi}"
        vt = f"_vt{vi}"
        dt = f"_dt{vi}"
        ns[vt] = vtype
        ns[dt] = exp_dt
        var_names.append(vn)
        expr = f"kwargs[{key!r}]" if is_kw else f"args[{key}]"
        lines.append(f"    {vn} = {expr}")
        lines.append(f"    if _type({vn}) is not {vt}: return False")
        lines.append(f"    _vd = {vn}.dtype")
        lines.append(
            f"    if ((_vd is not {dt} and _vd != {dt})"
            f" or ({vn}.device_id != _launch_dev and ({vn}.device_id >= 0"
            f" or ({vn}.placement_backend != 1 and ({vn}.placement_backend != -1 or not _jt_flags.use_cuda))))"
            f" or {vn}.numel() <= 0): return False"
        )

    lines.extend(extra_at_checks)
    lines.append(f"    if at_obj.cache.get({at_key_expr}) is not _exp_cfg: return False")

    scalar_names = []
    for si, (is_kw, key, _sig, exp_type, exp_div16, int_lo, int_hi, excl_lo, excl_hi) in enumerate(scalar_specs):
        if is_kw and key in all_kw_keys and key not in caller_kw_set:
            sn = f"_s{si}"
            cfg_sn = f"_cfg_s{si}"
            scalar_names.append(sn)
            ns[cfg_sn] = all_kw[key]
            lines.append(f"    {sn} = {cfg_sn}")
            continue
        if is_kw and key not in caller_kw_set:
            return None
        sn = f"_s{si}"
        scalar_names.append(sn)
        expr = f"kwargs[{key!r}]" if is_kw else f"args[{key}]"
        lines.append(f"    {sn} = {expr}")
        _emit_scalar_checks(lines, sn, exp_type, int_lo, int_hi, excl_lo, excl_hi, exp_div16)

    lines.append("    at_obj.best_config = _exp_cfg")

    if not _emit_fast_grid_and_launch(
        ns, lines,
        is_callable_grid=is_callable_grid,
        meta_template=meta_template,
        dyn_meta_specs=dyn_meta_specs,
        var_specs=var_specs,
        var_names=var_names,
        scalar_specs=scalar_specs,
        scalar_names=scalar_names,
        arg_plan=arg_plan,
        n_null_scratch=n_null_scratch,
        grid_expr="_grid",
        fallback_expr="(_g, _md, _all_kw_snap)",
        fast_expr="_fast",
        cur_dev_expr="_jt_cur_dev",
        sync_expr="_jt_mod.sync",
        preserve_expr="_preserve_fn",
    ):
        return None

    exec(compile("\n".join(lines) + "\n", "<jittor-triton-at-fused>", "exec"), ns)
    return ns["_at_fused"]


def _compile_heur_fused_fn(heur_obj, jitfn, caller_kw_keys, plan_desc):
    """Compile a straight-line fused Heuristics -> cuLaunchKernel function (kwarg-only JITFunction)."""
    import sys as _sys
    (
        arg_plan, const_checks, var_specs, scalar_specs,
        is_callable_grid, meta_template, dyn_meta_specs,
        launch_dev, drv, compile_key, info, params_ref, sig_ref,
        func_val, bx, shared, n_null_scratch,
    ) = plan_desc
    if "grid" not in caller_kw_keys:
        return None
    if _IS_ROCM_BACKEND or _IS_ROCM_BACKEND is None:
        return None
    _ensure_capture_hooks()
    if _ENV_DATA is None or _CAPTURE_STATE is None or _JT_GRAPH_CAPTURE_ACTIVE is None:
        return None
    fast_mod = _fast_launcher()
    if fast_mod is None:
        return None

    caller_kw_set = set(caller_kw_keys)
    jt_cur_dev, _sync_fn, preserve_fn, _ = _get_hot_hooks()
    _core_dict = getattr(_JT_HOT_CORE, "__dict__", None)
    ns = {
        "_bmod": _sys.modules[__name__],
        "_fast": fast_mod,
        "_jt_cur_dev": jt_cur_dev,
        "_jt_mod": _get_jt(),
        "_preserve_fn": preserve_fn,
        "_jt_core_dict": _core_dict if type(_core_dict) is dict else None,
        "_env_data": _ENV_DATA,
        "_bscope": _batch_scope,
        "_cs": _CAPTURE_STATE,
        "_gcap": _JT_GRAPH_CAPTURE_ACTIVE,
        "_scap": _JT_STATE_CAPTURE_ACTIVE,
        "_def_compile": _DEFAULT_COMPILE,
        "_def_drv": _DEFAULT_DRIVER,
        "_def_guard": _DEFAULT_GUARD_ENABLED,
        "_def_stats": _DEFAULT_STATS_ON,
        "_jitfn": jitfn,
        "_COMPILE_CACHE": _COMPILE_CACHE,
        "_compile_key": compile_key,
        "_info": info,
        "_Driver_insts": _Driver._insts,
        "_drv": drv,
        "_params_ref": params_ref,
        "_sig_ref": sig_ref,
        "_launch_dev": launch_dev,
        "_func_val": int(func_val),
        "_bx": int(bx),
        "_shared": int(shared),
        "_stream": _CUDA_STREAM_PER_THREAD,
        "_jt_flags": _get_jt().flags,
        "_copysign": math.copysign,
        "_Err": JittorTritonError,
        "_type": type,
        "_len": len,
        "_int": int,
        "_bool": bool,
        "_float": float,
        "_tuple": tuple,
        "_list": list,
        "_callable": callable,
        "_getattr": getattr,
    }
    lines = ["def _heur_fused(heur_obj, kwargs):"]
    for ci, (is_kw, key, expected) in enumerate(const_checks):
        if not is_kw or key not in caller_kw_set:
            return None
        cname = f"_c{ci}"
        tname = f"_ct{ci}"
        ns[cname] = expected
        ns[tname] = type(expected)
        expr = f"kwargs[{key!r}]"
        if expected is None:
            lines.append(f"    if {expr} is not None: return False")
        elif type(expected) is float and expected == 0.0:
            sign_name = f"_cs{ci}"
            ns[sign_name] = math.copysign(1.0, expected)
            lines.append(f"    _v = {expr}")
            lines.append(f"    if _type(_v) is not {tname} or _v != 0.0 or _copysign(1.0, _v) != {sign_name}: return False")
        elif type(expected) is bool:
            lines.append(f"    if {expr} is not {cname}: return False")
        else:
            lines.append(f"    _v = {expr}")
            lines.append(f"    if _v is not {cname} and (_type(_v) is not {tname} or _v != {cname}): return False")

    if "warmup" in caller_kw_keys:
        lines.append("    if kwargs['warmup']: return False")
    lines.append("    _grid = kwargs['grid']")
    if is_callable_grid:
        lines.append("    if not _callable(_grid): return False")
    else:
        lines.append("    if _callable(_grid): return False")

    lines.append("    if not _fast.env_ok(_env_data, _bmod.GUARD_ENABLE): return False")
    lines.append(
        "    if (_getattr(_bscope, 'current', None) is not None"
        " or _getattr(_bscope, 'force_eager_depth', 0) > 0"
        " or _getattr(_cs, 'stack', None) or _gcap() or _scap()): return False"
    )
    lines.append(
        "    if (_bmod._compile is not _def_compile or _bmod._Driver is not _def_drv"
        " or _bmod._guard_enabled is not _def_guard or _bmod._stats_on is not _def_stats): return False"
    )
    lines.append(
        "    if (heur_obj.fn is not _jitfn"
        " or _jitfn.params is not _params_ref or _jitfn.signature is not _sig_ref"
        " or _COMPILE_CACHE.get(_compile_key) is not _info"
        " or _Driver_insts.get(_launch_dev) is not _drv"
        " or _jt_cur_dev() != _launch_dev): return False"
    )
    lines.append("    _gus = _jt_core_dict.get('_cuda_user_stream_get_current') if _jt_core_dict is not None else None")
    lines.append("    if _gus is not None and _gus(_launch_dev): return False")

    var_names = []
    for vi, (is_kw, key, vtype, exp_dt, _exp_align) in enumerate(var_specs):
        if not is_kw or key not in caller_kw_set:
            return None
        vn = f"_v{vi}"
        vt = f"_vt{vi}"
        dt = f"_dt{vi}"
        ns[vt] = vtype
        ns[dt] = exp_dt
        var_names.append(vn)
        lines.append(f"    {vn} = kwargs[{key!r}]")
        lines.append(f"    if _type({vn}) is not {vt}: return False")
        lines.append(f"    _vd = {vn}.dtype")
        lines.append(
            f"    if ((_vd is not {dt} and _vd != {dt})"
            f" or ({vn}.device_id != _launch_dev and ({vn}.device_id >= 0"
            f" or ({vn}.placement_backend != 1 and ({vn}.placement_backend != -1 or not _jt_flags.use_cuda))))"
            f" or {vn}.numel() <= 0): return False"
        )

    scalar_names = []
    for si, (is_kw, key, _sig, exp_type, exp_div16, int_lo, int_hi, excl_lo, excl_hi) in enumerate(scalar_specs):
        if not is_kw or key not in caller_kw_set:
            return None
        sn = f"_s{si}"
        scalar_names.append(sn)
        lines.append(f"    {sn} = kwargs[{key!r}]")
        _emit_scalar_checks(lines, sn, exp_type, int_lo, int_hi, excl_lo, excl_hi, exp_div16)

    if not _emit_fast_grid_and_launch(
        ns, lines,
        is_callable_grid=is_callable_grid,
        meta_template=meta_template,
        dyn_meta_specs=dyn_meta_specs,
        var_specs=var_specs,
        var_names=var_names,
        scalar_specs=scalar_specs,
        scalar_names=scalar_names,
        arg_plan=arg_plan,
        n_null_scratch=n_null_scratch,
        grid_expr="_grid",
        fallback_expr="(_g, _md)",
        fast_expr="_fast",
        cur_dev_expr="_jt_cur_dev",
        sync_expr="_jt_mod.sync",
        preserve_expr="_preserve_fn",
    ):
        return None

    exec(compile("\n".join(lines) + "\n", "<jittor-triton-heur-fused>", "exec"), ns)
    return ns["_heur_fused"]


def _build_c_plan_common(
    mode, owner, jitfn, caller_args, caller_kw_keys, all_kw, plan_desc,
):
    """Build common C FastPlan specification dict, or return None if unsupported."""
    import sys as _sys
    (
        arg_plan, const_checks, var_specs, scalar_specs,
        is_callable_grid, meta_template, dyn_meta_specs,
        launch_dev, drv, compile_key, info, params_ref, sig_ref,
        func_val, bx, shared, n_null_scratch,
    ) = plan_desc
    if "grid" not in caller_kw_keys:
        return None
    if _IS_ROCM_BACKEND or _IS_ROCM_BACKEND is None:
        return None
    _ensure_capture_hooks()
    if _ENV_DATA is None or _CAPTURE_STATE is None or _JT_GRAPH_CAPTURE_ACTIVE is None:
        return None
    fast_mod = _fast_launcher()
    if fast_mod is None or not hasattr(fast_mod, "make_plan"):
        return None
    total_slots = len(arg_plan) + n_null_scratch
    if total_slots > 256:
        return None

    var_slot = {}
    scalar_slot = {}
    for slot_i, (kind, idx) in enumerate(arg_plan):
        if kind == "var":
            var_slot[idx] = slot_i
        else:
            scalar_slot[idx] = slot_i

    caller_kw_set = set(caller_kw_keys)
    all_kw_keys = set(all_kw.keys()) if all_kw else set()
    checked_kw = {"grid"}
    if "warmup" in caller_kw_set:
        checked_kw.add("warmup")

    c_consts = []
    const_by_loc = {}
    for is_kw, key, expected in const_checks:
        if mode == 0:
            if is_kw and key in all_kw_keys and key not in caller_kw_set:
                continue
            if is_kw and key not in caller_kw_set:
                return None
        else:
            if not is_kw or key not in caller_kw_set:
                return None
        c_consts.append((bool(is_kw), key, expected))
        const_by_loc[(bool(is_kw), key)] = expected
        if is_kw:
            checked_kw.add(key)

    c_vars = []
    var_by_loc = set()
    for vi, (is_kw, key, vtype, exp_dt, exp_align) in enumerate(var_specs):
        if mode == 0:
            if is_kw and key not in caller_kw_set:
                return None
        else:
            if not is_kw or key not in caller_kw_set:
                return None
        if vi not in var_slot:
            return None
        al_i = -1 if exp_align is None else (1 if exp_align else 0)
        c_vars.append((bool(is_kw), key, vtype, exp_dt, al_i, var_slot[vi]))
        var_by_loc.add((bool(is_kw), key))
        if is_kw:
            checked_kw.add(key)

    c_scalars = []
    for si, (is_kw, key, sig, exp_type, exp_div16, int_lo, int_hi, excl_lo, excl_hi) in enumerate(scalar_specs):
        if si not in scalar_slot:
            return None
        if mode == 0 and is_kw and key in all_kw_keys and key not in caller_kw_set:
            is_kw_mode = 2
            key_or_idx = 0
            const_val = all_kw[key]
        else:
            if mode == 0:
                if is_kw and key not in caller_kw_set:
                    return None
            else:
                if not is_kw or key not in caller_kw_set:
                    return None
            is_kw_mode = 1 if is_kw else 0
            key_or_idx = key
            const_val = None
            if is_kw:
                checked_kw.add(key)
        if exp_type is int:
            et_i = 0
        elif exp_type is float:
            et_i = 1
        elif exp_type is bool:
            et_i = 2
        else:
            return None
        if sig in _I32_SIGS:
            pk_i = 0
        elif sig in _I64_SIGS:
            pk_i = 1
        elif sig == "fp32":
            pk_i = 2
        elif sig == "fp64":
            pk_i = 3
        else:
            return None
        div16_i = -1 if exp_div16 is None else (1 if exp_div16 else 0)
        has_bounds = int_lo is not None
        is_u64 = False
        u64_lo = 0
        c_int_lo = 0
        c_int_hi_incl = 0
        if has_bounds:
            if int_hi > (1 << 63):
                if int_lo < 0 or int_hi != (1 << 64):
                    return None
                is_u64 = True
                u64_lo = int(int_lo)
            else:
                if int_lo < -(1 << 63):
                    return None
                c_int_lo = int(int_lo)
                c_int_hi_incl = int(int_hi) - 1
        has_excl = excl_lo is not None
        c_excl_lo = int(excl_lo) if has_excl else 0
        c_excl_hi_incl = (int(excl_hi) - 1) if has_excl else 0
        c_scalars.append((
            is_kw_mode, key_or_idx, const_val, et_i, pk_i, div16_i,
            has_bounds, is_u64, u64_lo, c_int_lo, c_int_hi_incl,
            has_excl, c_excl_lo, c_excl_hi_incl, scalar_slot[si],
        ))

    dyn_meta = []
    if is_callable_grid:
        for pname, ref in dyn_meta_specs:
            if ref.startswith("_v"):
                dyn_meta.append((pname, True, int(ref[2:])))
            elif ref.startswith("_s"):
                dyn_meta.append((pname, False, int(ref[2:])))
            else:
                return None

    jt_cur_dev, sync_fn, preserve_fn, _ = _get_hot_hooks()
    jt_core_dict = getattr(_JT_HOT_CORE, "__dict__", None)
    jt_mod_dict = getattr(_get_jt(), "__dict__", None)
    spec = {
        "mode": mode,
        "n_pos": len(caller_args),
        "n_kw": len(caller_kw_keys),
        "has_warmup_kw": "warmup" in caller_kw_set,
        "is_callable_grid": bool(is_callable_grid),
        "bmod_dict": _sys.modules[__name__].__dict__,
        "env_data": _ENV_DATA,
        "bscope": _batch_scope,
        "cs": _CAPTURE_STATE,
        "gcap": _JT_GRAPH_CAPTURE_ACTIVE,
        "scap": _JT_STATE_CAPTURE_ACTIVE,
        "jt_cur_dev": jt_cur_dev,
        "jt_core_dict": jt_core_dict if type(jt_core_dict) is dict else None,
        "jt_mod_dict": jt_mod_dict if type(jt_mod_dict) is dict else None,
        "sync_fn": sync_fn,
        "preserve_fn": preserve_fn,
        "jt_flags": _get_jt().flags,
        "def_compile": _DEFAULT_COMPILE,
        "def_drv": _DEFAULT_DRIVER,
        "def_guard": _DEFAULT_GUARD_ENABLED,
        "def_stats": _DEFAULT_STATS_ON,
        "jitfn": jitfn,
        "owner_cls": type(owner),
        "compile_cache": _COMPILE_CACHE,
        "compile_key": compile_key,
        "info": info,
        "driver_insts": _Driver._insts,
        "drv": drv,
        "params_ref": params_ref,
        "sig_ref": sig_ref,
        "launch_dev": int(launch_dev),
        "err_cls": JittorTritonError,
        "func_val": int(func_val),
        "bx": int(bx),
        "shared": int(shared),
        "stream": int(_CUDA_STREAM_PER_THREAD),
        "total_slots": total_slots,
        "n_null_scratch": int(n_null_scratch),
        "const_checks": c_consts,
        "var_specs": c_vars,
        "scalar_specs": c_scalars,
        "dyn_meta": dyn_meta,
    }
    if is_callable_grid:
        spec["meta_template"] = meta_template
    return fast_mod, spec, checked_kw, const_by_loc, var_by_loc


def _compile_at_c_plan(at_obj, config, jitfn, caller_args, caller_kwargs, caller_kw_keys, all_kw, plan_desc):
    """Compile a C FastPlan for Autotuner -> cuLaunchKernel; returns None if ineligible."""
    global _TRITON_CONFIG_ALL_KWARGS
    cfg_cls = type(config)
    if _TRITON_CONFIG_ALL_KWARGS is None:
        if cfg_cls.__name__ == "Config" and cfg_cls.__module__.endswith(".autotuner"):
            _TRITON_CONFIG_ALL_KWARGS = cfg_cls.all_kwargs
    if _TRITON_CONFIG_ALL_KWARGS is None or cfg_cls.all_kwargs is not _TRITON_CONFIG_ALL_KWARGS:
        return None
    if getattr(config, "pre_hook", None) is not None or getattr(config, "ir_override", None) is not None:
        return None
    ckw = getattr(config, "kwargs", None)
    if type(ckw) is not dict:
        return None
    _scalar_ok = (int, float, bool, str, type(None))
    for k, v in ckw.items():
        if type(k) is not str or type(v) not in _scalar_ok:
            return None
    cfg_attrs = []
    for attr in ("num_warps", "num_ctas", "num_stages", "maxnreg"):
        av = getattr(config, attr, None)
        if type(av) not in _scalar_ok:
            return None
        cfg_attrs.append((attr, av))

    built = _build_c_plan_common(0, at_obj, jitfn, caller_args, caller_kw_keys, all_kw, plan_desc)
    if built is None:
        return None
    fast_mod, spec, checked_kw, const_by_loc, var_by_loc = built

    arg_names = at_obj.arg_names
    pos_limit = min(len(caller_args), len(arg_names))
    arg_set = set(arg_names)
    loc = {}
    for i in range(pos_limit):
        loc[arg_names[i]] = (False, i)
    for k in caller_kw_keys:
        if k in arg_set:
            loc[k] = (True, k)
    seen = set()
    ordered_locs = []
    for i in range(pos_limit):
        name = arg_names[i]
        seen.add(name)
        ordered_locs.append(loc[name])
    for k in caller_kw_keys:
        if k in arg_set and k not in seen:
            seen.add(k)
            ordered_locs.append((True, k))
    key_locs = [loc[k] for k in at_obj.keys if k in loc]

    _scalar_types = (int, float, bool, str, type(None))
    extra_at = []
    at_key_elems = []
    all_key_const = True
    for is_kw, k in key_locs:
        lk = (bool(is_kw), k)
        if lk in const_by_loc:
            at_key_elems.append((True, const_by_loc[lk]))
        else:
            all_key_const = False
            at_key_elems.append((False, bool(is_kw), k))
            if is_kw:
                checked_kw.add(k)
    for is_kw, k in ordered_locs:
        sample = caller_kwargs[k] if is_kw else caller_args[k]
        ts = type(sample)
        if ts in _scalar_types:
            extra_at.append((bool(is_kw), k, 0))
            if is_kw:
                checked_kw.add(k)
        elif hasattr(sample, "dtype"):
            at_key_elems.append((True, str(sample.dtype)))
            if (bool(is_kw), k) not in var_by_loc:
                extra_at.append((bool(is_kw), k, 1, ts, sample.dtype))
                if is_kw:
                    checked_kw.add(k)
        else:
            return None

    spec["extra_kw_keys"] = [k for k in caller_kw_keys if k not in checked_kw]
    spec["kw_order_keys"] = list(caller_kw_keys)
    spec["exp_cfg"] = config
    spec["exp_cfg_cls"] = cfg_cls
    spec["orig_all_kw"] = _TRITON_CONFIG_ALL_KWARGS
    spec["exp_ckw"] = ckw
    spec["all_kw_snap"] = dict(all_kw)
    spec["cfg_attrs"] = cfg_attrs
    spec["cfg_kw_checks"] = list(ckw.items())
    spec["extra_at"] = extra_at
    if all_key_const:
        spec["static_at_key"] = tuple(el[1] for el in at_key_elems)
        spec["at_key_elems"] = []
    else:
        spec["static_at_key"] = None
        spec["at_key_elems"] = at_key_elems
    return fast_mod.make_plan(spec)


def _compile_heur_c_plan(heur_obj, jitfn, caller_kw_keys, plan_desc):
    """Compile a C FastPlan for Heuristics -> JITFunction direct launch."""
    built = _build_c_plan_common(1, heur_obj, jitfn, (), caller_kw_keys, None, plan_desc)
    if built is None:
        return None
    fast_mod, spec, checked_kw, _, _ = built
    spec["extra_kw_keys"] = [k for k in caller_kw_keys if k not in checked_kw]
    return fast_mod.make_plan(spec)


def _try_ultra_fast_direct(jitfn, args, kwargs, grid, cache):
    """Single-hop fast direct CUDA entry from JITFunction._bridge_run.

    Returns:
    - ``True`` on launch/noop hit
    - ``False`` on pre-grid miss (``grid`` was NOT invoked)
    - ``(gres, meta)`` on post-grid fallback (``grid`` WAS invoked once)
    """
    kw_keys = tuple(kwargs) if kwargs else ()
    res = _try_ultra_fast_direct_bkey(jitfn, args, kwargs, grid, cache, (len(args), kw_keys, callable(grid)))
    if res is None:
        return False
    if res[0] is _POST_GRID_TAG:
        return (res[1], res[2])
    return True


def _try_rocm_fast_run(jitfn, args, kwargs, grid, *, _skip_cap_check=False, _resolved=None):
    """Low-overhead direct launch path for CUDA/ROCm when guards/debug/syncs are off."""
    global _GRAPH_REPLAY_BARRIER, _CAPTURE_STATE
    global _JT_GRAPH_CAPTURE_ACTIVE, _JT_STATE_CAPTURE_ACTIVE
    if not _rocm_fast_env_allowed():
        return False
    if not _IS_ROCM_BACKEND and _skip_cap_check:
        _hd_res = _try_hot_direct_run(jitfn, args, kwargs, grid, _resolved=_resolved)
        if _hd_res is True:
            return True
        if _hd_res is _POST_GRID_TAG:
            return False
    _orig_grid = grid

    jt = _get_jt()
    var_type = _JT_VAR_TYPE
    if not _skip_cap_check:
        _ensure_capture_hooks()
        cs = _CAPTURE_STATE
        if getattr(cs, "stack", None) or _JT_GRAPH_CAPTURE_ACTIVE() or _JT_STATE_CAPTURE_ACTIVE():
            return False

    _jt_core = getattr(jt, "core", None)
    _get_user_stream = None if _IS_ROCM_BACKEND else getattr(_jt_core, "_cuda_user_stream_get_current", None)
    if _get_user_stream is not None:
        cur_dev_fn = getattr(jt, "current_device", None)
        if cur_dev_fn is not None and int(_get_user_stream(int(cur_dev_fn())) or 0) != 0:
            return False

    if jitfn is None:
        return False
    _owner, py_sig, param_specs, param_names_set, tuple_binder, _pk, _params_ref = _get_kernel_meta(jitfn)
    if tuple_binder is None:
        return False

    options = None
    if kwargs:
        kw = None
        for m in kwargs:
            if m not in param_names_set:
                if kw is None:
                    kw = dict(kwargs)
                if m == "launch_pdl" and kw[m]:
                    return False
                if m == "num_ctas":
                    nctas = kw.pop(m)
                    if nctas is not None and int(nctas) != 1:
                        return False
                elif m in ("num_warps", "num_stages"):
                    if options is None:
                        options = {}
                    options[m] = kw.pop(m)
                elif m == "maxnreg":
                    v = kw.pop(m)
                    if v is not None:
                        if options is None:
                            options = {}
                        options[m] = v
                elif m == "launch_cooperative_grid":
                    if kw.pop(m):
                        return False
                elif m == "warmup":
                    if kw.pop(m):
                        return False
                elif m == "stream":
                    if kw.pop(m) is not None:
                        return False
                elif m in _LAUNCH_META_DROP:
                    kw.pop(m, None)
        call_kw = kwargs if kw is None else kw
    else:
        call_kw = None

    try:
        if call_kw:
            bound_vals = tuple_binder(*args, **call_kw)
        else:
            bound_vals = tuple_binder(*args)
    except TypeError:
        return False

    grid_mutated = False
    if callable(grid):
        meta_d = {}
        for spec, v in zip(param_specs, bound_vals):
            meta_d[spec[1]] = v
        if options:
            for _name in ("num_warps", "num_stages"):
                if _name not in meta_d:
                    meta_d[_name] = options.get(_name)
        grid = grid(meta_d)
        # Preserve explicit constexpr and implicit None specializations across
        # callable grid(meta), matching upstream Triton and _try_graph_node_launch.
        new_bound = []
        for spec, original in zip(param_specs, bound_vals):
            if spec[2] or original is None:
                nv = original
            else:
                nv = meta_d.get(spec[1], original)
                if nv is not original:
                    grid_mutated = True
            new_bound.append(nv)
        bound_vals = tuple(new_bound)
        if _resolved is not None:
            _resolved["grid"] = grid
            _resolved["was_callable_grid"] = True
            _resolved["bound_arguments"] = {
                spec[1]: v for spec, v in zip(param_specs, bound_vals)
            }
        # Re-check env/capture in case grid(meta) toggled guards or capture state.
        if not _rocm_fast_env_allowed():
            return False
        if _CAPTURE_STATE is not None and (
            getattr(_CAPTURE_STATE, "stack", None)
            or (_JT_GRAPH_CAPTURE_ACTIVE is not None and _JT_GRAPH_CAPTURE_ACTIVE())
            or (_JT_STATE_CAPTURE_ACTIVE is not None and _JT_STATE_CAPTURE_ACTIVE())
        ):
            return False

    tg = type(grid)
    if tg is tuple or tg is list:
        lg = len(grid)
        if not (1 <= lg <= 3):
            return False
        if any(isinstance(g, bool) or not isinstance(g, int) for g in grid):
            return False
        gx = int(grid[0])
        gy = int(grid[1]) if lg >= 2 else 1
        gz = int(grid[2]) if lg == 3 else 1
    elif tg is int:
        gx, gy, gz = grid, 1, 1
    else:
        return False
    if gx < 0 or gy < 0 or gz < 0 or gx > 0xFFFFFFFF or gy > 0xFFFFFFFF or gz > 0xFFFFFFFF:
        return False

    key_parts = []
    operand_vars = []
    tensor_fixups = []
    vals = []
    align_mask = 0
    launch_dev = -1
    i32_sigs = _I32_SIGS
    i64_sigs = _I64_SIGS

    for (idx, _name, is_ce, ann, allow_align), val in zip(param_specs, bound_vals):
        if val is None:
            key_parts.append(None)
            continue
        if is_ce:
            tv = type(val)
            if tv is int:
                key_parts.append((int, val))
            elif tv is bool:
                key_parts.append((bool, val))
            elif tv is str:
                key_parts.append((str, val))
            else:
                if tv is not float:
                    val = getattr(val, "value", val)
                _kv = _const_key_fast(val)
                if _kv is _UNCACHEABLE_CONST:
                    return False
                key_parts.append(_kv)
            continue
        tv = type(val)
        if tv is var_type or isinstance(val, var_type):
            pb = getattr(val, "placement_backend", None)
            if pb is not None:
                if pb not in (1, 3) and not (pb == -1 and jt.flags.use_cuda):
                    return False
            elif not getattr(val, "is_cuda", False):
                return False
            if val.numel() <= 0:
                return False
            d = val.device_id
            if d < 0:
                d = int(jt.current_device())
            if launch_dev < 0:
                launch_dev = d
            elif d != launch_dev:
                return False
            key_parts.append(_ptr_sig(val))
            operand_vars.append(val)
            tensor_fixups.append((len(vals), val, idx, allow_align))
            vals.append(0)
        elif tv is int:
            if ann is not None:
                sig = ann
            elif -2147483648 <= val < 2147483648:
                sig = "i32"
            elif -9223372036854775808 <= val < 9223372036854775808:
                sig = "i64"
            elif 0 <= val < 18446744073709551616:
                sig = "u64"
            else:
                return False
            key_parts.append(sig)
            if sig in i32_sigs:
                vals.append(val & 0xFFFFFFFF)
            elif sig in i64_sigs:
                vals.append(val & 0xFFFFFFFFFFFFFFFF)
            elif sig == "fp32":
                vals.append(_pack_fp32_bits(val))
            elif sig == "fp64":
                vals.append(_pack_fp64_bits(val))
            else:
                return False
            if allow_align and (val & 15) == 0:
                align_mask |= (1 << idx)
        elif tv is float:
            sig = ann if ann is not None else "fp32"
            key_parts.append(sig)
            if sig == "fp32":
                vals.append(_pack_fp32_bits(val))
            elif sig == "fp64":
                vals.append(_pack_fp64_bits(val))
            else:
                return False
        elif tv is bool:
            sig = ann if ann is not None else "i1"
            key_parts.append(sig)
            if sig == "fp32":
                vals.append(_pack_fp32_bits(1.0 if val else 0.0))
            elif sig == "fp64":
                vals.append(_pack_fp64_bits(1.0 if val else 0.0))
            elif sig in i32_sigs or sig in i64_sigs:
                vals.append(1 if val else 0)
            else:
                return False
        elif hasattr(val, "data_ptr") and hasattr(val, "dtype") and hasattr(val, "shape"):
            return False
        else:
            val = getattr(val, "value", val)
            tv = type(val)
            if not isinstance(val, (bool, int, float)):
                return False
            sig = ann if ann is not None else _scalar_sig(val)
            key_parts.append(sig)
            if sig in i32_sigs:
                vals.append(int(val) & 0xFFFFFFFF)
                if allow_align and tv is int and (val & 15) == 0:
                    align_mask |= (1 << idx)
            elif sig in i64_sigs:
                vals.append(int(val) & 0xFFFFFFFFFFFFFFFF)
                if allow_align and tv is int and (val & 15) == 0:
                    align_mask |= (1 << idx)
            elif sig == "fp32":
                vals.append(_pack_fp32_bits(val))
            elif sig == "fp64":
                vals.append(_pack_fp64_bits(val))
            else:
                return False

    if not operand_vars:
        return False
    if _get_user_stream is not None and int(_get_user_stream(int(launch_dev)) or 0) != 0:
        return False
    if gx == 0 or gy == 0 or gz == 0:
        return True

    pending_vars = [v for v in operand_vars if not v.is_finished]
    if pending_vars:
        jt.sync(pending_vars, False, False)
    jt.core._preserve_step_readers(operand_vars)

    for slot_pos, val, idx, allow_align in tensor_fixups:
        ptr = val.device_ptr_ready
        vals[slot_pos] = ptr
        if allow_align and ptr and (ptr & 15) == 0:
            align_mask |= (1 << idx)

    if not options:
        opt_key = None
    elif len(options) == 1:
        k, v = next(iter(options.items()))
        _ov = (int, v) if type(v) is int else _const_key_fast(v)
        if _ov is _UNCACHEABLE_CONST:
            return False
        opt_key = ((k, _ov),)
    elif len(options) == 2 and "num_warps" in options and "num_stages" in options:
        ns, nw = options["num_stages"], options["num_warps"]
        _nsv = (int, ns) if type(ns) is int else _const_key_fast(ns)
        _nwv = (int, nw) if type(nw) is int else _const_key_fast(nw)
        if _nsv is _UNCACHEABLE_CONST or _nwv is _UNCACHEABLE_CONST:
            return False
        opt_key = (
            ("num_stages", _nsv),
            ("num_warps", _nwv),
        )
    else:
        _opt_pairs = []
        for k, v in options.items():
            _ov = (int, v) if type(v) is int else _const_key_fast(v)
            if _ov is _UNCACHEABLE_CONST:
                return False
            _opt_pairs.append((k, _ov))
        _opt_pairs.sort()
        opt_key = tuple(_opt_pairs)
    fast_key = (id(jitfn), launch_dev, opt_key, align_mask, tuple(key_parts))
    entry = _FAST_COMPILE_CACHE.get(fast_key)
    drv = _Driver._insts.get(launch_dev)
    if drv is None:
        drv = _Driver.get(launch_dev)

    is_rocm = bool(getattr(drv, "is_rocm", _IS_ROCM_BACKEND))
    fast_mod = None
    if not is_rocm:
        fast_mod = _fast_launcher()
        if fast_mod is None:
            return False

    cur_dev_fn = getattr(jt, "current_device", None)
    same_dev = (not is_rocm) and cur_dev_fn is not None and (int(cur_dev_fn()) == launch_dev)
    rt = None if (not is_rocm and same_dev) else _ambient_runtime()
    before = None if rt is None else _current_device(rt)
    try:
        if (entry is not None
                and entry[0] is jitfn
                and _COMPILE_CACHE.get(entry[1]) is entry[2]
                and entry[3] is drv):
            _own, compile_key, info, _drv_ref, func, bx, shared, n_null_scratch = entry
        else:
            signature = {}
            constants = {}
            aligned_list = []
            for (idx, name, is_ce, _ann, _aa), val, kp in zip(param_specs, bound_vals, key_parts):
                if is_ce or val is None:
                    signature[name] = "constexpr"
                    constants[name] = getattr(val, "value", val) if val is not None else None
                else:
                    signature[name] = kp
                    if align_mask & (1 << idx):
                        aligned_list.append(idx)
            drv.ensure_ctx()
            info = _compile(jitfn, signature, constants, options,
                            device=launch_dev, aligned=tuple(aligned_list))
            if (info.get("launch_pdl")
                    or info.get("has_tensordesc")
                    or info.get("launch_cooperative_grid")
                    or info["scratch"] > 0
                    or info["profile_scratch"] > 0):
                return False
            drv.check_shared_memory(info["shared"])
            func = drv.get_function(info["cubin"], info["name"])
            if not is_rocm:
                drv.ensure_dynamic_shared(func, info["shared"])
            bx = info["num_warps"] * _drv_warp_size(drv, 64 if is_rocm else 32)
            shared = info["shared"]
            n_null_scratch = (1 if info["has_scratch"] else 0) + (1 if info["has_profile_scratch"] else 0)
            n_ptx = info.get("n_ptx_params", 0)
            if n_ptx and n_ptx != (len(vals) + n_null_scratch):
                return False
            compile_key = info.get("_cache_key")
            if compile_key is None:
                for _ck, _ci in _COMPILE_CACHE.items():
                    if _ci is info:
                        compile_key = _ck
                        info["_cache_key"] = _ck
                        break
            entry = (jitfn, compile_key, info, drv, func, bx, shared, n_null_scratch)
            with _ROCM_FAST_CACHE_LOCK:
                if len(_FAST_COMPILE_CACHE) >= 8192:
                    _FAST_COMPILE_CACHE.clear()
                _FAST_COMPILE_CACHE[fast_key] = entry

        if n_null_scratch == 2:
            vals.append(0)
            vals.append(0)
        elif n_null_scratch == 1:
            vals.append(0)

        if is_rocm:
            drv.ensure_ctx()
            drv.launch_rocm_fast(func, gx, gy, gz, bx, 1, 1, shared, _CUDA_STREAM_PER_THREAD, vals)
        else:
            if not same_dev:
                drv.ensure_ctx()
            rc = fast_mod.launch(
                func.value, gx, gy, gz, bx, 1, 1, shared, _CUDA_STREAM_PER_THREAD, vals
            )
            if rc != 0:
                raise JittorTritonError("cuLaunchKernel -> cudaError %d" % rc)
            if compile_key is not None and same_dev and not grid_mutated:
                try:
                    _record_hot_direct_plan(
                        jitfn, py_sig, _params_ref, param_specs,
                        args, kwargs, options, bound_vals, key_parts, align_mask,
                        callable(_orig_grid), launch_dev, drv, compile_key, info,
                        func.value, bx, shared, n_null_scratch,
                    )
                except EXPECTED as exc:
                    swallowed("triton/backend.py _try_rocm_fast_run: _record_hot_direct_plan", exc)
    finally:
        if before is not None and rt is not None and _current_device(rt) != before:
            try:
                rt.cudaSetDevice(ctypes.c_int(before))
            except EXPECTED as exc:
                swallowed("triton/backend.py _try_rocm_fast_run: rt.cudaSetDevice(before)", exc)
    return True


def run(jitfn, args, kwargs, grid, warmup=False, _resolved=None):
    """Launch on the operands' device, and leave the caller's device current.

    :func:`_run` makes the operands' device current (``_Driver.ensure_ctx``)
    because that is where the launch, its module handles and its bounce buffers
    have to be. A CUDA device is current per *host thread* until something sets
    it back, and jittor caches which device each of its threads is bound to
    (``tls_bound_device`` in ``backends/cuda/runtime/driver.cc``): it only
    re-issues ``cudaSetDevice`` when its own bookkeeping moves, so a device this
    bridge switched behind its back is one jittor never switches back. Every
    later allocation, copy, event and library handle on this thread would then
    run on the operands' device under the other device's bookkeeping -- the
    cross-device mismatch whose signature is a Xid 31 and a sticky
    ``cudaErrorIllegalAddress`` reported far from the launch that caused it.

    Restoring the runtime device also restores the driver context, since both
    devices' contexts here are the primary ones the runtime keeps current. A
    failed launch leaves the switch behind exactly like a successful one, hence
    the ``finally``.
    """
    is_warmup = bool(warmup)
    if not is_warmup and kwargs.get("warmup", False):
        sig = getattr(jitfn, "signature", None)
        params_map = getattr(sig, "parameters", None)
        if not params_map or "warmup" not in params_map:
            is_warmup = True
    if is_warmup:
        rt = _ambient_runtime()
        before = _current_device(rt)
        try:
            return _run(jitfn, args, kwargs, grid, warmup=True)
        finally:
            if before is not None and _current_device(rt) != before:
                try:
                    rt.cudaSetDevice(ctypes.c_int(before))
                except EXPECTED as exc:
                    swallowed("triton/backend.py run: rt.cudaSetDevice(before)", exc)
    if _IS_ROCM_BACKEND is None:
        _get_jt()
    resolved = {} if _resolved is None else _resolved
    if (not resolved.get("was_callable_grid")
            and current_batch() is None
            and not _force_eager_dispatch()):
        _ensure_capture_hooks()
        cs = _CAPTURE_STATE
        _env_d = _ENV_DATA
        _graph_node_env = (
            (_env_d.get(b"JITTOR_TRITON_GRAPH_NODE") in _TRUTHY_BYTES)
            if (os.environ is _ORIG_ENV and _env_d is not None) else _truthy_env("JITTOR_TRITON_GRAPH_NODE")
        )
        _in_cap = (
            bool(getattr(cs, "stack", ()))
            or bool(_JT_GRAPH_CAPTURE_ACTIVE())
            or bool(_JT_STATE_CAPTURE_ACTIVE())
            or _graph_node_env
        )
        if not _in_cap and _try_rocm_fast_run(
                jitfn, args, kwargs, grid, _skip_cap_check=True, _resolved=resolved):
            return None
    resolved_grid = resolved.get("grid", grid)
    if not _force_eager_dispatch() and _try_graph_node_launch(
            jitfn, args, kwargs, resolved_grid, _resolved=resolved):
        return None
    resolved_grid = resolved.get("grid", resolved_grid)
    resolved_bound = resolved.get("bound_arguments")
    grid_resolved = bool(resolved.get("was_callable_grid"))
    from jittor._runtime.graph_replay import graph_replay_barrier
    graph_replay_barrier("Triton launch is not recorded in the native graph")
    batch = current_batch()
    if batch is not None:
        if resolved_bound is None and not grid_resolved and batch.enqueue(jitfn, args, kwargs, resolved_grid):
            return None
        batch.flush()
    rt = _ambient_runtime()
    before = _current_device(rt)
    try:
        return _run(
            jitfn, args, kwargs, resolved_grid,
            _bound_arguments=resolved_bound,
            _grid_resolved=grid_resolved,
        )
    finally:
        if before is not None and _current_device(rt) != before:
            try:
                rt.cudaSetDevice(ctypes.c_int(before))
            except EXPECTED as exc:
                swallowed("triton/backend.py run: rt.cudaSetDevice(before)", exc)


_RUN_META_CACHE = weakref.WeakKeyDictionary()
_LAST_RUN_META = None  # (weakref_to_jitfn, raw_sig, params_obj, params_key, result_tuple)


def _get_run_param_meta(jitfn):
    """Cached signature/constexpr/annotation/alignment metadata for ``_run()``."""
    global _LAST_RUN_META
    raw_sig = getattr(jitfn, "signature", None)
    params = getattr(jitfn, "params", None)
    has_pack = hasattr(jitfn, "_pack_args")
    last = _LAST_RUN_META
    if (last is not None and last[0]() is jitfn and last[1] is raw_sig
            and last[2] is params and last[3] == has_pack):
        if params is None:
            return last[5]
        cur_pk = tuple(
            (p.name, bool(getattr(p, "is_constexpr", False)),
             getattr(p, "annotation_type", None),
             bool(getattr(p, "do_not_specialize", False)),
             bool(getattr(p, "do_not_specialize_on_alignment", False)))
            for p in params
        )
        if cur_pk == last[4]:
            return last[5]
    has_canonical = isinstance(raw_sig, _inspect.Signature)
    params_key = None
    if params:
        params_key = tuple(
            (p.name, bool(getattr(p, "is_constexpr", False)),
             getattr(p, "annotation_type", None),
             bool(getattr(p, "do_not_specialize", False)),
             bool(getattr(p, "do_not_specialize_on_alignment", False)))
            for p in params
        )
    weak_ok = False
    if has_canonical:
        try:
            hit = _RUN_META_CACHE.get(jitfn)
            weak_ok = True
        except TypeError:
            hit = None
        if hit is not None and hit[0] is raw_sig and hit[1] == params_key and hit[2] == has_pack:
            res = hit[3]
            if weak_ok:
                try:
                    _LAST_RUN_META = (weakref.ref(jitfn), raw_sig, params, has_pack, params_key, res)
                except TypeError as exc:
                    swallowed("triton/backend.py _get_run_param_meta: weakref.ref(jitfn)", exc)
            return res
        python_signature = raw_sig
    else:
        fn = getattr(jitfn, "fn", jitfn)
        python_signature = _inspect.signature(fn)
    param_names = frozenset(python_signature.parameters)
    constexpr_names = set()
    param_annotations = {}
    align_positions = {}
    if params:
        for idx, p in enumerate(params):
            if getattr(p, "is_constexpr", False):
                constexpr_names.add(p.name)
            ann = getattr(p, "annotation_type", None)
            if isinstance(ann, str) and ann:
                param_annotations[p.name] = ann
            if (has_pack
                    and not getattr(p, "do_not_specialize", False)
                    and not getattr(p, "do_not_specialize_on_alignment", False)):
                align_positions[p.name] = idx
    else:
        for n, p in python_signature.parameters.items():
            if "constexpr" in str(p.annotation):
                constexpr_names.add(n)
    ce_frozen = frozenset(constexpr_names)
    res = (python_signature, param_names, ce_frozen, param_annotations, align_positions)
    if has_canonical and weak_ok:
        try:
            _RUN_META_CACHE[jitfn] = (raw_sig, params_key, has_pack, res)
            _LAST_RUN_META = (weakref.ref(jitfn), raw_sig, params, has_pack, params_key, res)
        except TypeError:
            return res
    return res


def _run(jitfn, args, kwargs, grid, *, warmup=False, _bound_arguments=None,
         _grid_resolved=False,
         _orig_env=os.environ,
         _env_data=getattr(os.environ, "_data", None),
         _drop_kwargs=frozenset((
             "grid", "extern_libs",
             "num_buffers_warp_spec", "num_consumer_groups",
             "reg_dec_producer", "reg_inc_consumer",
             "launch_pdl", "profile_scratch",
         ))):
    """Compile + launch a real ``@triton.jit`` kernel on jittor Vars.

    ``jitfn`` is the upstream triton ``JITFunction``; ``args``/``kwargs`` are the
    launch arguments; ``grid`` is the tuple or callable from ``kernel[grid]``.
    Returns ``None`` — results are written in place into the output Var(s),
    matching real triton's pointer-output convention.
    """
    _get_jt_fn = globals().get("_get_jt")
    if _get_jt_fn is not None:
        jt = _get_jt_fn()
    else:
        import jittor as jt
    fn = getattr(jitfn, "fn", jitfn)
    kname = getattr(jitfn, "__name__", getattr(fn, "__name__", "triton_kernel"))
    _meta_fn = globals().get("_get_run_param_meta")
    if _meta_fn is not None:
        python_signature, param_names, constexpr_names, param_annotations, align_positions = _meta_fn(jitfn)
    else:
        import inspect
        python_signature = getattr(jitfn, "signature", None)
        if not isinstance(python_signature, inspect.Signature):
            python_signature = inspect.signature(fn)
        param_names = frozenset(python_signature.parameters)
        constexpr_names = set()
        param_annotations = {}
        params = getattr(jitfn, "params", None)
        if params:
            for p in params:
                if getattr(p, "is_constexpr", False):
                    constexpr_names.add(p.name)
                ann = getattr(p, "annotation_type", None)
                if isinstance(ann, str) and ann:
                    param_annotations[p.name] = ann
        else:
            for n, p in python_signature.parameters.items():
                if "constexpr" in str(p.annotation):
                    constexpr_names.add(n)
        align_positions = None

    if os.environ is _orig_env and _env_data is not None:
        ptrtrace = bool(_env_data.get(b"JT_TRITON_PTRTRACE"))
        debug_on = bool(_env_data.get(b"JT_TRITON_DEBUG"))
    else:
        ptrtrace = bool(os.environ.get("JT_TRITON_PTRTRACE"))
        debug_on = bool(os.environ.get("JT_TRITON_DEBUG"))
    stats_on = _stats_on()

    if ptrtrace:
        import sys as _sys
        for _a in list(args) + list(kwargs.values()):
            try:
                if _is_var(_a) and tuple(_a.shape) == (64,) and "int" in _jittor_dtype_name(_a.dtype):
                    print("  PTRTRACE run() ENTRY sorted_idx-like rp=%x" % _tensor_ptr(_a),
                          file=_sys.stderr)
            except EXPECTED as exc:
                swallowed("triton/backend.py run: if _is_var(_a) and tuple(_a.shape) == (64,) and 'int' i...", exc)

    # -- separate launch-meta kwargs (num_warps/...) from real kernel kwargs --
    options = {}
    requested_stream = None
    if kwargs and not param_names.issuperset(kwargs):
        kwargs = dict(kwargs)
        if kwargs.get("launch_pdl", False) and "launch_pdl" not in param_names:
            raise JittorTritonError("CUDA programmatic dependent launch is not supported")
        if "num_ctas" in kwargs and "num_ctas" not in param_names:
            _nctas = kwargs.pop("num_ctas")
            if _nctas is not None and int(_nctas) != 1:
                raise JittorTritonError("num_ctas != 1 is not supported (got %r)" % (_nctas,))
        for m in ("num_warps", "num_stages"):
            if m in kwargs and m not in param_names:
                options[m] = kwargs.pop(m)
        if "maxnreg" in kwargs and "maxnreg" not in param_names:
            _mreg = kwargs.pop("maxnreg")
            if _mreg is not None:
                options["maxnreg"] = _mreg
        if "launch_cooperative_grid" in kwargs and "launch_cooperative_grid" not in param_names:
            _lcoop = kwargs.pop("launch_cooperative_grid")
            if _lcoop:
                options["launch_cooperative_grid"] = True
        if "warmup" in kwargs and "warmup" not in param_names:
            warmup = bool(warmup or kwargs.pop("warmup"))
        if "stream" in kwargs and "stream" not in param_names:
            requested_stream = kwargs.pop("stream")
        for m in _drop_kwargs:
            if m in kwargs and m not in param_names:
                kwargs.pop(m, None)

    # -- bind call args to parameter names ---------------------------------- #
    if _bound_arguments is not None:
        bound_arguments = dict(_bound_arguments)
    else:
        try:
            bound_arguments = bind_arguments(jitfn, python_signature, args, kwargs)
        except TypeError as e:
            raise JittorTritonError(
                "could not bind args for triton kernel %r: %s" % (kname, e))

    if not warmup and not _grid_resolved and callable(grid):
        # Match Triton's callable-grid contract. Buffer setup in the callback
        # must also precede device submission and argument pointer collection.
        # Upstream specializes constexpr arguments before calling grid(meta), so
        # keep original constexpr bindings while allowing runtime operand updates.
        meta = {"num_warps": options.get("num_warps", 4),
                "num_stages": options.get("num_stages", 3)}
        meta.update(bound_arguments)
        grid = grid(meta)
        bound_arguments = {
            name: (
                orig_val
                if (name in constexpr_names or orig_val is None)
                else meta.get(name, orig_val)
            )
            for name, orig_val in bound_arguments.items()
        }

    signature = {}        # every param name -> runtime type or "constexpr"
    constants = {}        # explicit constexpr or implicit None -> python value
    runtime_vals = []     # (name, sig, value) in param order, runtime only
    out_vars = []         # jittor Vars touched (kept alive across launch)
    migrated_host = []    # (rt_idx, orig_host_var, gpu_copy) for write-back
    migrated_by_id = {}   # id(orig_host_var) -> gpu_copy (preserve aliasing)

    def _unwrap_constexpr(v):
        # tl.constexpr(value) -> value
        val = getattr(v, "value", v)
        return val

    for index, (name, val) in enumerate(bound_arguments.items()):
        if name in constexpr_names or val is None:
            # Upstream specializes an unannotated Python None as constexpr
            # None. A null runtime pointer is different: `ptr is not None`
            # then retains a branch which can load/store address zero. Keep
            # Keep the constexpr slot in ASTSource's complete signature, but
            # out of runtime_vals/argument packing. Upstream's disk-cache hash
            # sorts signature *values*: dropping names lets (ptr, None) and
            # (None, ptr) collide and reuse a cubin with a different ABI.
            constant = _unwrap_constexpr(val)
            _reject_tensor_in_constexpr(constant)
            signature[name] = "constexpr"
            constants[name] = constant
            continue
        if isinstance(val, tuple):
            signature[name] = _tuple_signature(name, val, index, constants, runtime_vals)
            continue
        if _is_tensor(val):
            sig = _ptr_sig(val)
        else:
            val = _unwrap_constexpr(val)
            sig = param_annotations.get(name) or _scalar_sig(val)
        signature[name] = sig
        runtime_vals.append((name, sig, val))

    for rt_idx, (name, sig, val) in enumerate(runtime_vals):
        if sig.startswith("*"):
            if os.environ.get("JT_TRITON_PTRTRACE") and _is_var(val) and \
               tuple(getattr(val, "shape", ())) == (64,) and "int" in _jittor_dtype_name(val.dtype):
                import sys as _sys
                print("  PTRTRACE arg %s rp=%x is_cuda=%r" % (
                    name, _tensor_ptr(val), _tensor_is_cuda(val)), file=_sys.stderr)
            if not _tensor_is_cuda(val):
                # A jittor Var can be host-resident even under use_cuda=1 (e.g. a
                # `jt.array(...)` not yet consumed by a GPU op, or one that a C++
                # extension or a prior sync_all migrated to CPU — which happens
                # between an autotuner's benchmark re-launches). The bridge
                # launches on CUDA and the kernel reads/writes through the arg
                # pointer, so migrate the operand onto the GPU rather than failing.
                # Migrate to GPU via a SEPARATE, fully-materialised copy that we
                # bind to a LOCAL ``val`` only — we do NOT ``val.assign(...)`` the
                # caller's Var. Two reasons:
                #
                #  (1) Correctness of the caller's Var. ``assign(self.cuda())``
                #      rebinds the held Var to a fresh GPU buffer whose raw
                #      ``mem_ptr`` is NOT reliably committed (the cuda-copy is a lazy
                #      graph op; jittor's own ``.numpy()`` re-runs the graph so it
                #      reads correctly, but a *raw* device read of ``mem_ptr`` — e.g.
                #      a C++/CUDA extension that reads ``tensor.data_ptr()`` directly,
                #      like flex_gemm's ``neighbor_map_post_process`` reading a
                #      ``sorted_idx`` index buffer — sees garbage and dereferences it
                #      out of bounds → cudaErrorIllegalAddress). A CPU-resident Var
                #      handed to the bridge (flex_gemm returns its neighbor-cache
                #      index tensors host-resident) would thus be silently corrupted
                #      for every later native consumer. Leaving the caller's Var
                #      untouched and launching on a private copy avoids that entirely.
                #
                #  (2) Inputs don't need write-back. A real *output* is always a
                #      freshly-allocated GPU tensor (under use_cuda=1 ``jt.empty``
                #      lands on the GPU), so it never reaches this CPU-migration
                #      branch; the operands that do (weights / index & segment
                #      tables) are read-only, so a detached GPU copy as the kernel
                #      arg is exactly correct.
                moved = False
                orig_host_val = None
                if _is_var(val):
                    try:
                        import jittor as _jt
                        if getattr(_jt.flags, "use_cuda", 0):
                            orig_id = id(val)
                            gpu = migrated_by_id.get(orig_id)
                            if gpu is None:
                                gpu = val.detach().cuda()
                                gpu.sync(True)
                            if bool(_tensor_is_cuda(gpu)):
                                migrated_by_id[orig_id] = gpu
                                orig_host_val = val
                                val = gpu
                                moved = True
                    except EXPECTED as exc:
                        swallowed("triton/backend.py run: import jittor as _jt", exc)
                        moved = False
                if not moved:
                    raise JittorTritonError(
                        "triton kernel %r received a CPU tensor argument %r; the "
                        "jittor triton backend launches on CUDA only. Set "
                        "`jt.flags.use_cuda = 1` before allocating the tensors (or "
                        "move them to GPU)." % (kname, name))
                if orig_host_val is not None:
                    migrated_host.append((rt_idx, orig_host_val, val))
                    runtime_vals[rt_idx] = (name, sig, val)
            out_vars.append(val)

    # Device the launch must happen on: the operands'. The driver context, its
    # module/function handles and the guard buffers are all per-device.
    _launch_dev = None
    # These are the actual tensor operands, including any materialized CUDA
    # copies above. Reuse that classification without caching tensor metadata
    # or pointers across launches.
    for _v in out_vars:
        _d = int(getattr(_v, "device_id", 0) or 0)
        if _launch_dev is None:
            _launch_dev = _d
        elif _d != _launch_dev:
            raise JittorTritonError(
                "triton kernel %r has operands on devices %d and %d; the "
                "jittor triton backend launches one kernel on one device"
                % (kname, _launch_dev, _d))
    if _launch_dev is None:
        _launch_dev = 0
    # Operands' device current before anything else touches a device: the
    # materialising ``sync_all`` below and the compilation path must not run
    # with another device (or context) current.
    drv = _Driver.get(_launch_dev)
    drv.ensure_ctx()

    if not out_vars:
        raise JittorTritonError(
            "triton kernel %r launched with no tensor arguments; the jittor "
            "triton backend needs at least one device tensor (jittor Var or a "
            "torch-shim tensor) to launch on." % kname)

    _stats_t0 = time.perf_counter() if stats_on else 0.0
    # -- materialise Var memory so device pointers are valid + inputs computed ---- #
    _ptrtrace = ptrtrace
    if _ptrtrace:
        import sys as _sys
        def _ptd():
            return {n: (_tensor_ptr(v) if _is_tensor(v) else -1)
                    for (n, s, v) in runtime_vals if _is_tensor(v)}
        print("  PTRTRACE before materialize: %r" % {k: hex(x) for k, x in _ptd().items()}, file=_sys.stderr)
    # Materialise the graph exactly once, then every operand's device pointer is
    # read without syncing again. Leaving that to the per-argument accessor is
    # what made a 710 s VAE decode: see `_tensor_ptr`.
    #
    # In the fast path this is a *submission*, not a wait. jittor puts its own
    # launches, copies and library calls on `cudaStreamPerThread`, and the
    # bridge launches the kernel on that same stream (see `_launch_stream`), so
    # the kernel and its bounce copies are already ordered behind the ops that
    # produce the operands. Waiting here would only idle the device: the
    # producers are submitted by this very call and there is nothing else on the
    # stream to overlap them with. On MiniMax-H3's video VAE the waiting form
    # measured 41.9 s of a 59.4 s bridge total -- four times the next-largest
    # phase. `sync_all(False)` still plans, allocates and enqueues; it skips
    # only the trailing device wait (`sync_all` in `core/var_holder.cc`).
    #
    # Target the operands rather than the process. `sync_all` collects *every*
    # leaf var alive -- it walks `runtime_holder_state().holders()` and keeps
    # each one with no consumers -- so what it costs is the size of the live
    # holder set, not the work this launch needs. Measured on an idle graph:
    # 1.2 us with nothing alive, 138 us at 10,000 live holders, 752 us at
    # 50,000. One autocast VAE decode reaches here 4,536 times at 331 us each
    # (1.50 s, 15% of the decode) to sweep holders this kernel never touches.
    # `jt.sync` takes the operand list instead, and `_is_var` already says which
    # operands are jittor Vars -- under the shim, all of them.
    operand_vars = [v for v in out_vars if _is_var(v)]
    fast_sync = _fast_sync_enabled()
    sync_before = _sync_before_launch_enabled(fast_sync)
    if operand_vars:
        # A weak sync also submits older, unrelated pending holders. The
        # foreign launch needs only these operands and their dependencies.
        jt.sync(operand_vars, not fast_sync, False)
        # Materialize views before walking their sharing rings. Any pointer
        # parameter may be written, so retain its pending readers' old bytes.
        jt.core._preserve_step_readers(operand_vars)
    elif out_vars:
        # A launchable tensor that is not a jittor Var (a genuine torch.Tensor)
        # cannot be named to `jt.sync`; keep the broad sweep for that case.
        jt.sync_all(not fast_sync)
    if sync_before:
        jt.sync_all(True)
    _stats_t1 = time.perf_counter() if stats_on else 0.0
    if _ptrtrace:
        import sys as _sys
        print("  PTRTRACE after  materialize: %r" % {k: hex(x) for k, x in _ptd().items()}, file=_sys.stderr)

    # -- pack kernel params (in param order; pointers first only if scratch) - #
    keepalive = []
    cvals = []
    # bounced tensors to copy back + guard buffers to recycle after the launch:
    #   (runtime_index, orig_ptr, bounce_ptr, payload_bytes, bounce_cap)
    bounced = []
    pointers = {name: _tensor_ptr(value) for name, signature, value in runtime_vals
                if signature.startswith("*") and value is not None}
    # ASTSource needs the JITFunction itself (it reads .cache_key), not fn.
    alignment = _launch_alignment(jitfn, runtime_vals, pointers, positions=align_positions)
    compile_started = time.perf_counter() if _stats_t0 else 0.0
    if warmup:
        info = _compile(jitfn, signature, constants, options, device=_launch_dev,
                        aligned=alignment, warmup=True)
    else:
        info = _compile(jitfn, signature, constants, options, device=_launch_dev,
                        aligned=alignment)
    compile_time = time.perf_counter() - compile_started if compile_started else 0.0
    if info.get("launch_pdl"):
        raise JittorTritonError("CUDA programmatic dependent launch is not supported")
    if info.get("has_tensordesc"):
        raise JittorTritonError("TMA tensor descriptors are not supported yet")
    drv.check_shared_memory(info["shared"])

    if warmup:
        del keepalive, out_vars
        return info.get("compiled", info)

    if debug_on:
        import sys as _sys
        print("[JT_TRITON_DEBUG] kernel=%s" % kname, file=_sys.stderr)
        try:
            pnames = [getattr(p, "name", "?") for p in (jitfn.params or [])]
            print("  jitfn.params order: %r" % pnames, file=_sys.stderr)
        except EXPECTED as exc:
            swallowed("triton/backend.py run: pnames = [getattr(p, 'name', '?') for p in (jitfn.param...", exc)
        print("  constexpr_names: %r" % sorted(constexpr_names), file=_sys.stderr)
        print("  signature (runtime order): %r" % list(signature.items()),
              file=_sys.stderr)
        print("  constants: %r" % constants, file=_sys.stderr)
        print("  runtime_vals order: %r" % [
            (n, s, ("TENSOR%s" % (tuple(getattr(v, "shape", ())),)) if _is_tensor(v) else v)
            for (n, s, v) in runtime_vals], file=_sys.stderr)
        print("  compiled name=%s n_ptx_params=%d num_warps=%d shared=%d scratch=%d" % (
            info["name"], info["n_ptx_params"], info["num_warps"], info["shared"],
            info["scratch"]), file=_sys.stderr)

    # The callable case was resolved before materializing its operands.
    import operator as _operator
    g = grid
    if isinstance(g, bool):
        raise JittorTritonError(
            "invalid triton grid %r for kernel %r: bool is not a valid grid" % (grid, kname))
    if isinstance(g, int):
        g = (g,)
    else:
        try:
            raw_g = tuple(g)
        except TypeError as e:
            raise JittorTritonError(
                "invalid triton grid %r for kernel %r: %s" % (grid, kname, e))
        if any(isinstance(x, bool) for x in raw_g):
            raise JittorTritonError(
                "invalid triton grid %r for kernel %r: bool is not a valid grid" % (grid, kname))
        try:
            g = tuple(_operator.index(x) for x in raw_g)
        except TypeError as e:
            raise JittorTritonError(
                "invalid triton grid %r for kernel %r: grid dimensions must be integers (%s)"
                % (grid, kname, e))
    if not 1 <= len(g) <= 3:
        raise JittorTritonError(
            "triton grid for kernel %r must have 1 to 3 dimensions, got %r" % (kname, g))
    g = (g + (1, 1, 1))[:3]
    if g[0] < 0 or g[1] < 0 or g[2] < 0:
        raise JittorTritonError(
            "triton grid dimensions for kernel %r must be non-negative, got %r" % (kname, g))
    if g[0] == 0 or g[1] == 0 or g[2] == 0:
        del keepalive, out_vars
        return None

    guard_enabled = _guard_enabled()
    written_indices = None
    if migrated_host or guard_enabled:
        written_indices = _written_param_indices(info, len(runtime_vals))

    migrated_written = []
    migrated_written_ptrs = set()
    if migrated_host:
        for rt_idx, orig_host_val, gpu_copy in migrated_host:
            if written_indices is None or rt_idx in written_indices:
                migrated_written.append((orig_host_val, gpu_copy))
                migrated_written_ptrs.add(pointers[runtime_vals[rt_idx][0]])

    launch_coop = bool(info.get("launch_cooperative_grid", False))
    is_rocm_drv = _drv_is_rocm(drv)
    # The C path packs the same slots without a ctypes array per launch.  The
    # guard path rewrites pointers and cooperative launch uses a different API.
    fast = None if (guard_enabled or launch_coop or is_rocm_drv) else _fast_launcher()
    fast_vals = [] if fast is not None else None
    overlapping = _overlapping_argument_names({
        name: _tensor_byte_range(value, pointers[name], signature)
        for name, signature, value in runtime_vals if name in pointers
    }) if guard_enabled else set()
    default_launch = _launch_stream()
    base_stream = _active_compute_stream(jt, _launch_dev, is_rocm_drv)
    if requested_stream is not None:
        stream_ptr = int(getattr(requested_stream, "cuda_stream", requested_stream))
        target_stream = default_launch if stream_ptr == 0 else stream_ptr
    elif default_launch is None and base_stream is not None:
        target_stream = None
    else:
        target_stream = base_stream
    target_int = 0 if target_stream is None else int(target_stream)
    base_int = 0 if base_stream is None else int(base_stream)
    default_int = 0 if default_launch is None else int(default_launch)
    cross_stream = (target_int != base_int)
    pass_stream = cross_stream or (target_int != default_int)

    scratch_bases = []
    failed_bounced = []
    launched = False
    synced = False
    ordered_back = False
    failed = False
    # Always re-establish device context before device-side operations because
    # operand materialization, grid __index__, _preserve_step_readers, or
    # compilation may have switched the active CUDA/HIP device on multi-GPU runs.
    drv.ensure_ctx()
    try:
        if cross_stream:
            # Order the caller's requested stream after Jittor's compute stream
            # using a non-blocking GPU event so the kernel and bounce copies see
            # Jittor's materialized writes without stalling the host CPU.
            drv.order_stream_after(target_stream, base_stream)

        guard_max_payload = _guard_max_payload() if guard_enabled else 0
        guard_slack = _guard_bytes() if guard_enabled else 0
        for rt_idx, (name, sig, val) in enumerate(runtime_vals):
            if sig.startswith("*"):
                if val is None:
                    raise JittorTritonError(
                        "None argument %r escaped constexpr specialization" % name)
                ptr = pointers[name]
                if fast_vals is not None:
                    fast_vals.append(ptr)
                    continue
                nbytes = _tensor_nbytes(val, sig) if guard_enabled else 0
                if name not in overlapping and (not _looks_like_output_arg(name)) \
                        and 0 < nbytes <= guard_max_payload and _tensor_is_contiguous(val):
                    bbase = None
                    bcap = 0
                    try:
                        bbase, bcap = drv.guard_acquire(
                            nbytes, guard_slack, stream=target_stream
                        )
                        # Register ownership immediately before copy_dtod_async so even
                        # non-EXPECTED exceptions (e.g. KeyboardInterrupt) release or
                        # quarantine the buffer and preserve reverse stream ordering.
                        failed_bounced.append((bbase, bcap))
                        _t_dtod = time.perf_counter() if stats_on else 0.0
                        drv.copy_dtod_async(bbase, ptr, nbytes, stream=target_stream)
                        if stats_on:
                            _STATS["dtod_t"] += time.perf_counter() - _t_dtod
                        failed_bounced.pop()
                        bounced.append((rt_idx, ptr, bbase, nbytes, bcap))
                        cv = ctypes.c_uint64(bbase)
                    except _TritonStreamOrderError:
                        raise
                    except EXPECTED as exc:
                        swallowed("triton/backend.py run: bbase, bcap = drv.guard_acquire(nbytes, _guard_bytes())", exc)
                        cv = ctypes.c_uint64(ptr)
                else:
                    cv = ctypes.c_uint64(ptr)
            else:
                if fast_vals is not None:
                    fast_vals.append(_scalar_bits(sig, val))
                    continue
                cv = _pack_scalar(sig, val)
            keepalive.append(cv)
            cvals.append(cv)

        n_expected = len(fast_vals) if fast_vals is not None else len(cvals)
        grid_programs = g[0] * g[1] * g[2]
        for have, size in ((info["has_scratch"], info["scratch"]),
                           (info["has_profile_scratch"], info["profile_scratch"])):
            if not have:
                continue
            base = 0
            if size > 0:
                base = drv.alloc(size * grid_programs)
                scratch_bases.append(base)
            if fast_vals is not None:
                fast_vals.append(base)
                n_expected += 1
                continue
            cv = ctypes.c_uint64(base)
            keepalive.append(cv)
            cvals.append(cv)
            n_expected += 1

        n_ptx = info["n_ptx_params"]
        if n_ptx and n_ptx != n_expected:
            raise JittorTritonError(
                "arg-count mismatch launching triton kernel %r: packed %d params but "
                "the compiled kernel declares %d (signature=%r, constants=%r). This "
                "usually means an unsupported arg kind or a global-scratch layout the "
                "jittor backend doesn't model yet — refusing to launch rather than "
                "corrupt memory." % (kname, n_expected, n_ptx, signature, constants))

        if fast_vals is not None:
            params = None
        else:
            params = (ctypes.c_void_p * len(cvals))(
                *[ctypes.cast(ctypes.byref(cv), ctypes.c_void_p) for cv in cvals])

        warp_size = _drv_warp_size(drv, 64 if is_rocm_drv else 32)
        block = (info["num_warps"] * warp_size, 1, 1)
        func = drv.get_function(info["cubin"], info["name"])
        drv.ensure_dynamic_shared(func, info["shared"])
        if debug_on:
            import sys as _sys
            print("  grid=%r block=%r shared=%d n_cvals=%d bounced=%d" % (
                g, block, info["shared"], len(cvals), len(bounced)), file=_sys.stderr)
            _sys.stderr.flush()
        _stats_t2 = time.perf_counter() if stats_on else 0.0
        # Mark potentially submitted BEFORE entering the async driver call so a
        # mid-submission KeyboardInterrupt still establishes reverse ordering / sync.
        launched = True
        if fast_vals is not None:
            rc = fast.launch(func.value, g[0], g[1], g[2],
                             block[0], block[1], block[2],
                             info["shared"], target_int, fast_vals)
            if rc != 0:
                raise JittorTritonError("cuLaunchKernel -> cudaError %d" % rc)
        elif launch_coop:
            if pass_stream:
                drv.launch_cooperative(func, g, block, info["shared"], params, stream=target_stream)
            else:
                drv.launch_cooperative(func, g, block, info["shared"], params)
        else:
            if pass_stream:
                drv.launch(func, g, block, info["shared"], params, stream=target_stream)
            else:
                drv.launch(func, g, block, info["shared"], params)
        _stats_t3 = time.perf_counter() if stats_on else 0.0

        if bounced:
            override = _copy_bounced_inputs_back()
            for rt_idx, orig_ptr, bbase, nbytes, _bcap in bounced:
                if override is False and orig_ptr not in migrated_written_ptrs:
                    continue
                if override is None and written_indices is not None and rt_idx not in written_indices:
                    continue
                _t_dtod = time.perf_counter() if stats_on else 0.0
                drv.copy_dtod_async(orig_ptr, bbase, nbytes, stream=target_stream)
                if stats_on:
                    _STATS["dtod_t"] += time.perf_counter() - _t_dtod

        need_sync_after_launch = (
            _sync_after_launch_enabled(fast_sync)
            or bool(scratch_bases)
            or bool(migrated_written)
        )
        if need_sync_after_launch:
            drv.synchronize()
            synced = True
        elif cross_stream:
            drv.order_stream_after(base_stream, target_stream)
            ordered_back = True

        if migrated_written:
            seen_host = set()
            for orig_host_val, gpu_copy in migrated_written:
                oid = id(orig_host_val)
                if oid in seen_host:
                    continue
                seen_host.add(oid)
                with jt.no_grad():
                    if (getattr(orig_host_val, "_has_view_provenance", None)
                            and orig_host_val._has_view_provenance()):
                        host_copy = gpu_copy.cpu()
                        host_copy.sync(True)
                        if not orig_host_val._copy_view_into(host_copy):
                            orig_host_val._copy_into(host_copy, False)
                    else:
                        orig_host_val._copy_into(gpu_copy, False)
        if _ptrtrace:
            import sys as _sys
            print("  PTRTRACE after  launch  : %r" % {k: hex(x) for k, x in _ptd().items()}, file=_sys.stderr)

        if not fast_sync:
            jt.sync_all(True)
    except BaseException:
        failed = True
        raise
    finally:
        any_bounced = bool(bounced) or bool(failed_bounced)
        scratch_safe = (not scratch_bases) or (not launched) or synced
        bounce_safe = (not any_bounced) or (not cross_stream) or synced or ordered_back
        if scratch_bases and launched and not synced:
            try:
                drv.synchronize()
                synced = True
                scratch_safe = True
                bounce_safe = True
            except EXPECTED as exc:
                if failed:
                    swallowed("triton/backend.py _run finally: drv.synchronize", exc)
                else:
                    raise
        if cross_stream and (launched or any_bounced) and not synced and not ordered_back:
            try:
                drv.order_stream_after(base_stream, target_stream)
                ordered_back = True
                bounce_safe = True
            except EXPECTED as exc:
                try:
                    drv.synchronize()
                    synced = True
                    scratch_safe = True
                    bounce_safe = True
                except EXPECTED as sync_exc:
                    if failed:
                        swallowed("triton/backend.py _run finally: order_stream_after", exc)
                        swallowed("triton/backend.py _run finally: fallback drv.synchronize", sync_exc)
                    else:
                        raise
        cleanup_exc = None
        all_guards = [(bbase, bcap) for _rt_idx, _orig_ptr, bbase, _nbytes, bcap in bounced]
        all_guards.extend(failed_bounced)
        if bounce_safe and all_guards:
            rel_stream = _UNBOUND_GUARD_STREAM if synced else target_stream
            sync_attempted = False
            for bbase, bcap in all_guards:
                try:
                    drv.guard_release(bbase, bcap, stream=rel_stream)
                except EXPECTED as exc:
                    if cleanup_exc is None:
                        cleanup_exc = exc
                    if not synced and not sync_attempted:
                        sync_attempted = True
                        try:
                            drv.synchronize()
                            synced = True
                            scratch_safe = True
                            rel_stream = _UNBOUND_GUARD_STREAM
                        except EXPECTED as sync_exc:
                            swallowed("triton/backend.py _run finally: guard_release fallback sync", sync_exc)
                    if synced:
                        drv.guard_release(bbase, bcap, stream=_UNBOUND_GUARD_STREAM)
                    else:
                        quar = getattr(drv, "_quarantine_guard", None)
                        if quar is not None:
                            quar(bbase, bcap)
        elif all_guards:
            quar = getattr(drv, "_quarantine_guard", None)
            if quar is not None:
                for bbase, bcap in all_guards:
                    quar(bbase, bcap)
        if scratch_safe and scratch_bases:
            free_fn = getattr(drv, "_free_checked", None) or drv.free
            quar_s = getattr(drv, "_quarantine_scratch", None)
            for _sb in scratch_bases:
                try:
                    free_fn(_sb)
                except EXPECTED as exc:
                    if quar_s is not None:
                        quar_s(_sb)
                    if cleanup_exc is None:
                        cleanup_exc = exc
                    else:
                        swallowed("triton/backend.py _run finally: drv._free_checked", exc)
        elif scratch_bases:
            quar_s = getattr(drv, "_quarantine_scratch", None)
            if quar_s is not None:
                for _sb in scratch_bases:
                    quar_s(_sb)
        if synced:
            reclaim_g = getattr(drv, "_reclaim_quarantined_guards", None)
            if reclaim_g is not None:
                reclaim_g()
            reclaim_s = getattr(drv, "_reclaim_quarantined_scratch", None)
            if reclaim_s is not None:
                reclaim_s()
        if cleanup_exc is not None:
            if failed:
                swallowed("triton/backend.py _run finally: cleanup_exc", cleanup_exc)
            else:
                raise cleanup_exc

    if _ptrtrace:
        import sys as _sys
        print("  PTRTRACE after  final   : %r" % {k: hex(x) for k, x in _ptd().items()}, file=_sys.stderr)

    if stats_on:
        _stats_t4 = time.perf_counter()
        _STATS["n"] += 1
        _STATS["sync"] += _stats_t1 - _stats_t0
        _STATS["pack"] += _stats_t2 - _stats_t1 - compile_time
        _STATS["launch"] += _stats_t3 - _stats_t2
        _STATS["final"] += _stats_t4 - _stats_t3
        _STATS["total"] += _stats_t4 - _stats_t0 - compile_time
        if _STATS["n"] % _STATS_EVERY == 0:
            _stats_report()

    # keep Vars alive until the (synchronous) launch is done
    del keepalive, out_vars
    return None
