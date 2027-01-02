"""Native tensor factories, operations and Var protocol bindings."""
from contextlib import contextmanager
from contextvars import ContextVar as _ContextVar
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._core.dtypes import dtype_for_compute as _dtype_for_compute
from jittor._core.dtypes import is_dtype as _is_dtype

import functools as _functools
import numbers
from collections.abc import Iterable as _Iterable, Sequence
from builtins import bool as ori_bool, complex as ori_complex, float as ori_float, int as ori_int

import numpy as np
import jittor_core as core
from jittor_core import NanoString, NanoVector, Var, ops
from jittor_core import _fast_permute, _fast_transpose, _fast_unsqueeze, _fast_view
from .flags import flag_scope, flags as _runtime_flags
from .._runtime.acl_clamp import dispatch_acl_clamp
from .._runtime.backend_libraries import get_library as _get_library
from .._runtime.dispatch import backend_op as _backend_op, register_kernel as _register_kernel, try_dispatch as _try_dispatch
from .._runtime.dispatch import dispatch_context as _dispatch_context

# NanoVector supports Python's sequence iteration protocol via __getitem__.
# Let ABC consumers recognize it without replacing the native shape descriptor.
_Iterable.register(NanoVector)

_BACKEND_UNARY_EXT = _backend_op("unary_ext")
_BACKEND_LINALG_PAIR = _backend_op("linalg_pair")
_BACKEND_MASKED_FILL = _backend_op("masked_fill")

unary = ops.unary
int32 = ops.int32
float16 = ops.float16
float32 = ops.float32
float64 = ops.float64
bool = ops.bool
reshape = ops.reshape
transpose = ops.transpose
index = ops.index
arg_reduce = ops.arg_reduce
where = ops.where
floor_int = ops.floor_int
sigmoid = ops.sigmoid

# `bool` above is the native cast op. `int` in annotations below is still the
# Python builtin until the historical dtype aliases are installed at the end.

cast = unary

Var.cast = Var.cast


def _is_floating_point(self):
    return _jittor_dtype_name(self.dtype) in ("float16", "bfloat16", "float32", "float64")


def _is_complex(self):
    return _jittor_dtype_name(self.dtype) in ("complex64", "complex128")


def _is_signed(self):
    return _jittor_dtype_name(self.dtype) not in ("bool", "uint8", "uint16", "uint32", "uint64")


# Dtype queries belong to the native tensor; installing another frontend must
# not mutate its class or change the identity of these methods.
Var.is_floating_point = _is_floating_point
Var.is_complex = _is_complex
Var.is_signed = _is_signed

def _wrap_unsigned_nep50_ints(obj):
    if isinstance(obj, (ori_bool, np.bool_)):
        return ori_int(obj)
    if isinstance(obj, (ori_int, np.integer)):
        iv = ori_int(obj)
        if iv < -(1 << 63) or iv >= (1 << 64):
            raise OverflowError(f"Python integer {iv} out of bounds for uint64")
        return iv & 0xFFFFFFFFFFFFFFFF
    if isinstance(obj, (list, range, core.NanoVector)):
        return [_wrap_unsigned_nep50_ints(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_wrap_unsigned_nep50_ints(item) for item in obj)
    if isinstance(obj, np.ndarray) and obj.dtype.kind == "i":
        return obj.astype(np.uint64)
    return obj


def array(data, dtype=None):
    ''' Constructs a jittor Var from a number, List, numpy array or another jittor Var.

    :param data: The data to initialize the Var.
    :type data: number, list, numpy.ndarray, or jittor.Var.
    :param dtype: The data type of the Var. If None, the data type will be inferred from the data.
    :type dtype: str, jittor type-cast function, or None.

    ----------------

    Example::

        >>> jt.array(1)
        jt.Var([1], dtype=int32)
        >>> jt.array([0, 2.71, 3.14])
        jt.Var([0.   2.71 3.14], dtype=float32)
        >>> jt.array(np.arange(4, dtype=np.uint8))
        jt.Var([0 1 2 3], dtype=uint8)
    '''
    # torch accepts a range/generator in tensor(...); jittor's core array op
    # rejects them -> materialise to a list first (mmdet pisa_loss: jt.array(range(...))).
    import types as _types_arr
    if isinstance(data, (range, _types_arr.GeneratorType, map, filter, zip)):
        data = list(data)
    elif isinstance(data, core.NanoVector):     # e.g. jt.array(some_var.shape)
        data = list(data)                       # NB: `int` is shadowed by the dtype here
    if isinstance(data, core.Var):
        if dtype is None:
            # A new Var over the same storage, as before `Var.clone()` started
            # copying: `torch.as_tensor` in the compatibility layer aliases
            # through here.
            ret = ops.clone(data)
        else:
            ret = cast(data, dtype)
    elif dtype is not None:
        dtype = _dtype_for_compute(dtype)
        with flag_scope(auto_convert_64_to_32=0):
            if dtype == "bfloat16":
                ret = ops.array(np.array(data, "float32")).cast(dtype)
            else:
                try:
                    arr = np.array(data, dtype)
                except OverflowError:
                    target = np.dtype(dtype)
                    if target.kind not in ("i", "u"):
                        raise
                    try:
                        arr = np.array(data, np.int64).astype(target)
                    except OverflowError:
                        if target.kind == "u":
                            try:
                                arr = np.array(data, np.uint64).astype(target)
                            except OverflowError:
                                arr = np.array(_wrap_unsigned_nep50_ints(data), np.uint64).astype(target)
                        else:
                            raise
                ret = ops.array(arr)
    else:
        ret = ops.array(data)
    # TODO: move those code to core
    return _amp_array_preference(ret)

class amp_flags:
    """Named bits of ``jt.flags.amp_reg``, the auto-mixed-precision register.

    The register is a bit field, and every reader in the tree used to spell its
    bits as bare integers -- ``amp_reg & 16``, ``amp_reg | 36``, ``amp_reg=4``
    -- across six files, with the meaning written down only in the flag's
    description string in ``src/var.cc``. ``36`` is ``keep_reduce |
    array_prefer``; you had to know that.

    These MUST match ``amp_prefer32`` .. ``amp_array_prefer`` in
    ``src/type/nano_string.h`` and the ``auto_mixed_precision_level`` setter in
    ``src/var.cc``; ``tests/core/test_amp_reg_bits.py`` reads the header and
    fails if they drift.
    """

    #: disable every automatic mixed-precision preference in a scoped opmath path
    disabled = 0
    #: force float32 for ops whose inputs are all non-scalar floats
    prefer32 = 1
    #: force float16 (bfloat16 if an input is bfloat16) for the same
    prefer16 = 2
    #: let a reduce keep its input's float type instead of accumulating in f32
    keep_reduce = 4
    #: let "white list" ops (exp, log, pow, ...) follow the preference too,
    #: instead of always computing in float32
    keep_white = 8
    #: apply the preference to array-like producers (jt.array, jt.random) too
    array_prefer = 16
    #: a float16 sum/mean does NOT use a float32 intermediate accumulator
    #: (read directly as ``amp_reg & 32`` in src/ops/reduce_op.cc)
    reduce16_no_fp32_acc = 32
    #: force bfloat16 even when every input is float32
    prefer_bfloat16 = 64

def _amp_array_preference(ret):
    """Apply the array-like AMP preference to a freshly produced Var.

    ``array()`` and ``random()`` each carried their own copy of this, and the
    copies had drifted: ``array()`` skipped one-element and non-float results,
    ``random()`` did not. So under ``auto_mixed_precision_level=5``,
    ``jt.array([1.0])`` stayed float32 while ``jt.random((1,))`` came back
    float16 -- the same value, produced two ways, with two dtypes.

    ``array()``'s guards are the ones that survive. A Var of one element is a
    scalar as far as jittor's dtype inference is concerned (``dtype_infer``
    passes ``has_scalar`` and then skips the preference entirely), so casting
    one down here would make ``jt.array(1e-8) * x`` disagree with
    ``1e-8 * x``; and a non-float result has no float preference to apply.
    """
    import jittor as jt
    amp_reg = jt.flags.amp_reg
    if not (amp_reg & amp_flags.array_prefer):
        return ret
    if ret.numel() == 1 or not ret.dtype.is_float():
        return ret
    if amp_reg & amp_flags.prefer32:
        return ret if _jittor_dtype_name(ret.dtype) == "float32" else ret.float32()
    if amp_reg & amp_flags.prefer_bfloat16:
        return ret if _jittor_dtype_name(ret.dtype) == "bfloat16" else ret.bfloat16()
    if amp_reg & amp_flags.prefer16:
        return ret if _jittor_dtype_name(ret.dtype) == "float16" else ret.float16()
    return ret

def random(shape, dtype="float32", type="uniform", generator=None, *, _torch_normal=False):
    ''' Constructs a random jittor Var.

    :param shape: The shape of the random Var.
    :type shape: list or tuple.
    :param dtype: The data type of the random Var.
    :type dtype: str, jittor type-cast function, or None.
    :param type: The random distribution, can be 'uniform' or 'normal'.
    :type type: str
    :param generator: an optional jt.Generator: when given, draws consume
        (and advance) that generator's own independent, device-native RNG
        state instead of the global one -- two generators seeded identically
        produce identical sequences, and interleaved draws from different
        generators never share state.
    :type generator: jt.Generator, optional

    ----------------

    Example::

        >>> jt.random((2, 3))
        jt.Var([[0.96788853 0.28334728 0.30482838]
                [0.46107793 0.62798643 0.03457401]], dtype=float32)
    '''
    for dim in shape:
        if dim < 0:
            raise RuntimeError(f"Trying to create tensor with negative dimension {dim}: {shape}")
    dtype = _dtype_for_compute(dtype)
    name = _jittor_dtype_name(dtype)
    draw = "float32" if name in ("float16", "bfloat16") else name
    # A captured step replays its own Philox stream, which knows nothing of an
    # explicit generator's state: only the global stream is captured.
    if _checkpoint_draw.get() is not None:
        from jittor._runtime.graph_replay import graph_replay_barrier
        graph_replay_barrier("checkpoint contains an unstaged random draw")
    ret = _captured_draw(shape, draw, type) if generator is None else None
    if ret is None:
        ret = (ops.random(shape, draw, type, generator, True) if _torch_normal
               else ops.random(shape, draw, type, generator))
    if draw != name:
        # The CPU and accelerator random engines generate standard floating
        # types; low-precision outputs use their regular cast kernels.
        ret = ret.cast(dtype)
    return _amp_array_preference(ret)


_checkpoint_draw = _ContextVar("checkpoint_draw", default=None)


def _captured_draw(shape, dtype, type):
    """A draw a captured step can replay (see step_capture.random_draw), or None."""
    from jittor._runtime import step_capture
    if not step_capture.active() or not _draws_on_device():
        return None
    return step_capture.random_draw(tuple(ori_int(s) for s in shape), dtype, type)


def _captured_keep(shape, p):
    """``random(shape) > p`` a captured step can replay (see step_capture.random_keep), or None."""
    draw = _checkpoint_draw.get()
    if draw is not None and _draws_on_device():
        return draw(shape, p)
    from jittor._runtime import step_capture
    if not step_capture.active() or not _draws_on_device():
        return None
    return step_capture.random_keep(tuple(ori_int(s) for s in shape), ori_float(p))


def _draws_on_device():
    placement = core._current_tensor_placement()
    if placement is not None:
        return placement[0] != 0
    return ori_bool(_runtime_flags.use_cuda)

_core_to_device = Var.to_device

def to_device(self, device):
    ''' Return this Var on CUDA device ``device`` -- an index, or anything
    with an ``index`` attribute such as a torch device. A Var already on that
    device is returned unchanged; otherwise the data is copied there by the
    ``device_copy`` op, whose gradient is a copy back.

    Devices are independent: an op takes its inputs' device and mixing two
    devices in one op is an error, as in torch. This is the only way data
    changes device. '''
    # `from jittor import *` shadows the builtin int with the cast op.
    device = ori_int(getattr(device, "index", device))
    if device < 0:
        raise RuntimeError("CUDA device index must be non-negative")
    # A host-resident Var remembers the CUDA device it belongs to.  Returning
    # it unchanged merely because the index matches would make ``x.cpu().cuda()``
    # stay on the host.  DeviceCopyOp has an explicit host-to-device path.
    #
    # The skip therefore needs the Var to be *known* to sit on that device.
    # Testing `location() != "cpu"` also accepted "none", which is what an
    # unmaterialized Var reports -- so `x.cpu().cuda()` with no sync in between
    # matched the index, skipped the copy and silently stayed on the host.
    if self.placement_backend > 0 and device == self.device_id and self.location() == "device":
        return self
    return _core_to_device(self, device)

Var.to_device = to_device

def _copy_to_cpu(self):
    '''Return a differentiable, independently allocated host copy.'''
    out = _core_to_device(self, -1)
    # Until it is materialized there is no allocation for :meth:`location` to
    # ask about, so :attr:`device` falls back to "where will this land" -- and
    # ``device_id`` cannot answer for this one, because a host copy
    # deliberately *keeps* the device it came from so it can go back there.
    # Without this mark a fresh ``x.cuda(3).cpu()`` reported ``cuda:3`` right
    # up to the sync that put it in host memory, which is the one reading a
    # caller uses it for. It is only consulted while ``location()`` is
    # ``"none"``; once the copy runs, the allocator is the authority.
    try:
        out._pending_host_copy = True
    except (AttributeError, TypeError):
        pass
    return out

Var._copy_to_cpu = _copy_to_cpu


def _logical_device_spelling(var):
    '''Logical placement of ``var`` as ``"cpu"``, ``"cuda:N"``, or ``"npu:N"``.

    Explicit placement (``placement_backend >= 0``) is authoritative even when
    the executor temporarily parked the bytes in host memory (e.g., via
    ``migrate_to_cpu()``) or before materialization. Unplaced native Vars follow
    the ambient runtime backend rather than temporary host staging.
    '''
    pb = ori_int(var.placement_backend)
    if pb == 0:
        return "cpu"
    if pb > 0:
        backend = "npu" if pb == 2 else "cuda"
        index = ori_int(var.device_id)
        if index < 0:
            cur_fn = getattr(core, "current_device", None)
            index = ori_int(cur_fn()) if cur_fn is not None else 0
        return "%s:%d" % (backend, index if index >= 0 else 0)
    if getattr(var, "_pending_host_copy", False):
        return "cpu"
    import jittor as _jt
    if not _jt.flags.use_cuda:
        return "cpu"
    accel_kind = "npu" if getattr(_jt.compiler, "has_acl", False) else "cuda"
    index = ori_int(var.device_id)
    if index < 0:
        cur_fn = getattr(core, "current_device", None)
        index = ori_int(cur_fn()) if cur_fn is not None else 0
    return "%s:%d" % (accel_kind, index if index >= 0 else 0)


Var.device = property(_logical_device_spelling)

def float_auto(x):
    import jittor as jt
    register = jt.flags.amp_reg
    if register and _jittor_dtype_name(x.dtype) == "float64":
        from jittor._runtime.amp_context import torch_autocast_active
        if torch_autocast_active():
            return x
    if register & amp_flags.prefer32:
        return x.float32()
    if register & amp_flags.prefer_bfloat16:
        return x.bfloat16()
    if register & amp_flags.prefer16:
        return x.float16()
    return x.float32()

Var.float_auto = float_auto

def array64(data, dtype=None):
    with flag_scope(auto_convert_64_to_32=0):
        return array(data, dtype)

def grad(loss, targets, retain_graph=True):
    if isinstance(targets, core.Var):
        return core.grad(loss, [targets], retain_graph)[0]
    return core.grad(loss, targets, retain_graph)


def submit_pending(*vars, device_sync=False):
    """Submit exactly the pending subgraphs rooted at ``vars``.

    This is the explicit partial-graph boundary used by Function callbacks and
    custom execution bridges. It does not flush unrelated holder roots or alter
    the normal lazy/auto-flush policy. Set ``device_sync`` only when the caller
    immediately consumes host-visible data.
    """
    if not vars:
        raise ValueError("submit_pending requires at least one Var")
    for var in vars:
        if not isinstance(var, Var):
            raise TypeError("submit_pending expects Var arguments")
        submit = getattr(var, "submit_pending", None)
        # Older generated bindings expose only the C++ executor entry point on
        # the holder; keep the public API compatible with that shape.
        if submit is None:
            submit = lambda: core.submit_pending(var)
        if not callable(submit):
            raise RuntimeError("partial graph submission is unavailable in this core")
        submit()
    if device_sync:
        for var in vars:
            var.sync()
    return vars[0] if len(vars) == 1 else tuple(vars)

#: `ArrayOp` reads a python number as its own type: a float becomes float32,
#: an int becomes int32, a bool becomes bool. Spelling the constant as that
#: python type is what lets it be built in the requested dtype for free.
_CONSTANT_PY_TYPES = {"float32": float, "int32": int, "bool": bool}


def _constant_scalar(value, dtype):
    """A rank-0 constant of `dtype`, with no cast node behind it.

    `unary(value, dtype)` reads the python number as its *own* type and then
    casts, so `jt.zeros(shape)` was three nodes: an int32 `array`, a
    `unary.cast` to the requested dtype, and the broadcast. The cast is free on
    CPU and CUDA, where the JIT emits the constant inside the consuming kernel,
    but on an accelerator that dispatches one operator at a time it is a real
    launch moving four bytes. `Optimizer.zero_grad` calls `zeros_like` once per
    parameter, so a 35-parameter transformer step carried 18 of them.

    Only the three dtypes a python literal maps to directly are handled, and
    the conversion is the python builtin rather than numpy: a numpy round trip
    reaches `ArrayOp` through its array branch, and that costs more host time
    than the launch it saves -- measured, on this same benchmark. Every other
    dtype keeps the cast.
    """
    name = _jittor_dtype_name(dtype)
    builder = _CONSTANT_PY_TYPES.get(name)
    if builder is None:
        scalar = unary(value, dtype)
        # A folded literal cast is stopped, but the factory creates a new
        # floating tensor. Leave explicit tensor inputs and no_grad alone.
        if (name in ("float16", "bfloat16", "float64")
                and isinstance(value, (ori_int, ori_float))
                and not _runtime_flags.no_grad and scalar.is_stop_grad()):
            scalar.start_grad()
        return scalar
    try:
        native = builder(value)
    except (ValueError, OverflowError):
        #: e.g. int(float("nan")). Let the cast op answer for it, as before.
        return unary(value, dtype)
    return array(native)


def _creation_shape(fn, shape, dtype):
    '''(shape, dtype) from the ``*shape`` arguments of ones/zeros/empty, which
    accept ``(2, 3)``, ``((2, 3),)`` and a trailing dtype.'''
    for dim in shape:
        if dim.__class__ is not ori_int:     # this module's `int` is int32
            break
    else:
        # `ones(2, 3)`: nothing below applies to plain ints but the dtype check.
        if dtype.__class__ is str and dtype not in _KNOWN_DTYPE_STRINGS:
            _check_dtype_string(fn, dtype)
        return shape, dtype
    # is_dtype accepts any str, so a lone string would become the dtype of a
    # 0-d result instead of being reported as a bad shape.
    if len(shape) == 1 and isinstance(shape[0], str):
        raise TypeError(f"{fn}(): shape must be a sequence of ints, "
                        f"but got str {shape[0]!r}")
    if shape and _is_dtype(shape[-1]):
        dtype = shape[-1]
        shape = shape[:-1]
    if len(shape) == 1 and isinstance(shape[0], (Sequence, NanoVector)):
        shape = shape[0]
    for dim in shape:
        if isinstance(dim, str):
            raise TypeError(f"{fn}(): shape must be a sequence of ints, "
                            f"but found element of type str: {dim!r}")
    if dtype.__class__ is str and dtype not in _KNOWN_DTYPE_STRINGS:
        _check_dtype_string(fn, dtype)
    return shape, dtype


#: dtype strings already accepted by the native converter. Only valid names
#: are added, so it stays as small as the set of dtypes.
_KNOWN_DTYPE_STRINGS = set()


def _check_dtype_string(fn, dtype):
    '''Name ``fn`` when ``dtype`` is not a dtype. Otherwise the error came from
    the internal op the value is built with, ``unary()``, listing its C++
    signature.'''
    import jittor_utils
    try:
        _dtype_for_compute(dtype)
    except jittor_utils.cc.JittorTypeError:
        raise TypeError(f"{fn}(): unknown dtype {dtype!r}; expected a jittor "
                        f"dtype such as 'float32', 'int64' or 'bool'") from None
    _KNOWN_DTYPE_STRINGS.add(dtype)

def ones(*shape, dtype="float32"):
    ''' Constructs a jittor Var with all elements set to 1.

    :param shape: The shape of the output Var.
    :type shape: list or tuple.
    :param dtype: The data type of the output Var.
    :type dtype: str, jittor type-cast function, or None.
    :return: The output Var.
    :rtype: jittor.Var
    '''
    shape, dtype = _creation_shape("ones", shape, dtype)
    for dim in shape:
        if dim < 0:
            raise RuntimeError(f"Trying to create tensor with negative dimension {dim}: {shape}")
    # A factory result is a tensor, not the wrapped number it was built from:
    # without `_as_tensor` the rank-zero constant's `_is_scalar` survives the
    # broadcast and `jt.ones(4) * 0.1` promotes like the Python `1`.
    # Placement still follows the operand's device because
    # `_is_constant` carries through the broadcast.
    return _constant_scalar(1, dtype).broadcast(shape)._as_tensor()

_SCOPE_CORE_FUNCS = None


def _get_scope_core_funcs():
    global _SCOPE_CORE_FUNCS
    funcs = _SCOPE_CORE_FUNCS
    if funcs is None:
        import jittor as jt
        core = jt.core
        funcs = (
            core._current_tensor_placement,
            core._set_tensor_placement,
            core._reset_tensor_placement,
            core._set_construction_placement,
            core._restore_construction_placement,
            jt.current_device,
            jt.flags,
        )
        _SCOPE_CORE_FUNCS = funcs
    return funcs


class placement_scope_like:
    """Run a block under `x`'s explicit tensor placement, if it has one.

    Allocation helpers (`jt.empty`, `jt.ones`, ...) follow the *ambient*
    placement rather than the inputs' device. When one input was placed
    explicitly while the ambient is something else -- MiniMax-H3 builds its
    sigma schedule with `device="cpu"` inside a CUDA process -- a helper that
    allocates for that input then produces a tensor on the ambient device and
    `dispatch_context` rejects the op for mixing two placements. Allocating
    inside this scope keeps the result on `x`'s device.

    The reference tensor is a *default*, so a placement the caller asked for
    outranks it: `torch.zeros_like(gpu, device="cpu")` has already placed the
    construction on the host, and re-scoping to the source's device would hand
    back a CUDA tensor.

    Internal sampling operations with no device override may set
    `prefer_reference` so the explicit input placement takes precedence.
    """
    __slots__ = ("_x", "_prefer_reference", "_token", "_prev_construction")

    def __init__(self, x, *, prefer_reference=False):
        self._x = x
        self._prefer_reference = prefer_reference
        self._token = None
        self._prev_construction = None

    def __enter__(self):
        cur_p, set_p, reset_p, set_c, _, _, _ = _SCOPE_CORE_FUNCS or _get_scope_core_funcs()
        x = self._x
        backend = ori_int(x.placement_backend)
        if backend < 0 or (not self._prefer_reference and cur_p() is not None):
            self._token = None
            return None
        dev = ori_int(x.device_id)
        if dev < 0:
            dev = 0
        token = set_p(backend, dev)
        try:
            # The request alone reaches only bindings inside a frontend scope; a
            # native constructor (`zeros` is `array(0).broadcast`) stamps the
            # construction placement, so set that too.
            prev_c = set_c(backend, dev)
        except BaseException:
            reset_p(token)
            raise
        self._token = token
        self._prev_construction = prev_c
        return None

    def __exit__(self, exc_type, exc_val, exc_tb):
        token = self._token
        if token is not None:
            _, _, reset_p, _, restore_c, _, _ = _SCOPE_CORE_FUNCS
            prev_c = self._prev_construction
            self._token = None
            self._prev_construction = None
            try:
                restore_c(prev_c)
            finally:
                reset_p(token)
        return False


_META_SCOPE = object()


class device_scope_like:
    """Run a block so that constructors allocate on `x`'s device.

    `torch.ones_like` and the rest of the `*_like` family preserve the reference
    tensor's *device*, not only its shape and dtype, and so do the `x.new_*`
    methods. jittor's constructors take their device from the ambient one, and
    `to_device` does not move the ambient -- it is the caller's, and `run_sync`
    restores it -- so on a rank whose device is not the process default
    `ones_like(x)` came back on the wrong device. jittor's own ops reject the
    mixture in `dispatch_context`; the flash-attn extension does not check (it
    forms its launch guard from one input's device), and there the mixture is a
    kernel on one device reading another device's pointers, i.e. an illegal
    address.

    An explicit request still wins over both: `device=` names the device the
    caller wants. Internal operations whose output must share an input's
    placement may set `prefer_reference`.

    Two scopes, because a Var can be off the ambient device with nothing
    recording it: `placement_scope_like` covers an *explicit* placement, while a
    tensor moved with `.to_device(1)` keeps `placement_backend == -1` and needs
    the runtime flag. `device_id` starts at -1 and its setter ignores negative
    values, so the flag is restored by hand.
    """
    __slots__ = ("_x", "_prefer_reference", "_token", "_prev_construction", "_restore_dev")

    def __init__(self, x, *, prefer_reference=False):
        self._x = x
        self._prefer_reference = prefer_reference
        self._token = None
        self._prev_construction = None
        self._restore_dev = -1

    def __enter__(self):
        cur_p, set_p, reset_p, set_c, restore_c, cur_dev_fn, flags_obj = (
            _SCOPE_CORE_FUNCS or _get_scope_core_funcs()
        )
        x = self._x
        prefer = self._prefer_reference
        saved = core._try_enter_device_scope_like(x, prefer)
        if saved is not NotImplemented and saved is not None:
            self._token, self._prev_construction = saved
            return None

        # Meta has no physical placement token. An explicit factory device
        # (e.g. zeros_like(meta, device="cpu")) still takes precedence.
        if getattr(x, "_is_meta", False) and (prefer or cur_p() is None):
            self._prev_construction = core._set_meta_construction(True)
            self._token = _META_SCOPE
            return None
        if saved is None:
            return None

        requested = cur_p()
        dev_id_raw = getattr(x, "device_id", -1)
        device_id = ori_int(dev_id_raw) if dev_id_raw is not None else -1
        backend = ori_int(x.placement_backend)
        token = None
        prev_c = None
        has_construction = False
        restore_dev = -1
        try:
            if backend >= 0 and (prefer or requested is None):
                dev = device_id if device_id >= 0 else 0
                token = set_p(backend, dev)
                prev_c = set_c(backend, dev)
                has_construction = True
            if (prefer or requested is None) and device_id >= 0:
                previous = ori_int(cur_dev_fn())
                if device_id != previous:
                    restore_dev = previous
                    flags_obj.device_id = device_id
        except BaseException:
            if restore_dev >= 0:
                try:
                    flags_obj.device_id = restore_dev
                except Exception:
                    pass
            if has_construction:
                try:
                    restore_c(prev_c)
                finally:
                    reset_p(token)
            elif token is not None:
                reset_p(token)
            self._token = None
            self._prev_construction = None
            self._restore_dev = -1
            raise
        self._token = token
        self._prev_construction = prev_c
        self._restore_dev = restore_dev
        return None

    def __exit__(self, exc_type, exc_val, exc_tb):
        restore_dev = self._restore_dev
        token = self._token
        self._restore_dev = -1
        self._token = None
        try:
            if restore_dev >= 0:
                _SCOPE_CORE_FUNCS[6].device_id = restore_dev
        finally:
            if token is not None:
                prev_c = self._prev_construction
                self._prev_construction = None
                if token is _META_SCOPE:
                    core._set_meta_construction(prev_c)
                else:
                    _, _, reset_p, _, restore_c, _, _ = _SCOPE_CORE_FUNCS
                    try:
                        restore_c(prev_c)
                    finally:
                        reset_p(token)
        return False


def new_ones(x, size):
    with device_scope_like(x):
        return ones(size, x.dtype)

Var.new_ones = new_ones

def ones_like(x):
    ''' Constructs a jittor Var with all elements set to 1 and shape same with x.

    :param x: The reference jittor Var.
    :type x: jt.Var
    :return: The output Var.
    :rtype: jittor.Var
    '''
    with device_scope_like(x):
        return ones(x.shape,x.dtype)

def zeros(*shape, dtype="float32"):
    ''' Constructs a jittor Var with all elements set to 0.

    :param shape: The shape of the output Var.
    :type shape: list or tuple.
    :param dtype: The data type of the output Var.
    :type dtype: str, jittor type-cast function, or None.
    :return: The output Var.
    :rtype: jittor.Var
    '''
    shape, dtype = _creation_shape("zeros", shape, dtype)
    for dim in shape:
        if dim < 0:
            raise RuntimeError(f"Trying to create tensor with negative dimension {dim}: {shape}")
    # See `ones`: the result is a tensor, not a wrapped number.
    return _constant_scalar(0, dtype).broadcast(shape)._as_tensor()

def new_zeros(x, size):
    with device_scope_like(x):
        return zeros(size, x.dtype)

Var.new_zeros = new_zeros

def empty(*shape, dtype="float32"):
    shape, dtype = _creation_shape("empty", shape, dtype)
    return ops.empty(shape, dtype)

def new_empty(x, size):
    with device_scope_like(x):
        return empty(size, x.dtype)

Var.new_empty = new_empty

def full(shape,val,dtype="float32"):
    ''' Constructs a jittor Var with all elements set to val.

    :param shape: The shape of the output Var.
    :type shape: list or tuple.
    :param val: The value of the output Var.
    :type val: number.
    :param dtype: The data type of the output Var. Defaults to jt.float32.
    :type dtype: str, jittor type-cast function, or None.
    :return: The output Var.
    :rtype: jittor.Var
    '''
    if not isinstance(shape, (NanoVector, Sequence)):
        shape = (shape,)
    for dim in shape:
        if dim < 0:
            raise RuntimeError(f"Trying to create tensor with negative dimension {dim}: {shape}")
    # See `ones`: the result is a tensor, not a wrapped number.
    return _constant_scalar(val, dtype).broadcast(shape)._as_tensor()

def new_full(x, size, val):
    with device_scope_like(x):
        return full(size, val, x.dtype)

Var.new_full = new_full

def ne(x,y):
    return x!=y

Var.ne = ne

def full_like(x, val, dtype=None) -> Var:
    ''' Constructs a jittor Var with all elements set to val and shape same with x.

    :param x: The reference jittor Var.
    :type x: jt.Var.
    :param val: The value of the output Var.
    :type val: number.
    :param dtype: if None, the dtype of the output is the same as x.
        Otherwise, use the specified dtype. Defaults to None.
    :type dtype: str, optional
    :return: The output Var.
    :rtype: jittor.Var
    '''
    if dtype is None: dtype = x.dtype
    with device_scope_like(x):
        return full(x.shape, val, dtype)

def zeros_like(x, dtype=None) -> Var:
    ''' Constructs a jittor Var with all elements set to 0 and shape same with x.

    :param x: The reference jittor Var.
    :type x: jt.Var
    :param dtype: if None, the dtype of the output is the same as x.
        Otherwise, use the specified dtype. Defaults to None.
    :type dtype: str, optional
    :return: The output Var.
    :rtype: jittor.Var
    '''
    if dtype is None: dtype = x.dtype
    with device_scope_like(x):
        return zeros(x.shape, dtype)

def _abs_sq(diff):
    """Squared magnitude ``|diff|^2`` (real for complex inputs, ``diff**2`` otherwise)."""
    return (diff * diff.conj()).real if diff.dtype.is_complex() else diff.sqr()


_STD_SQRT_CLS = None


def _std_sqrt(v):
    global _STD_SQRT_CLS
    if _STD_SQRT_CLS is None:
        from .function import Function as _Function

        class _StdSqrt(_Function):
            """Square root for ``std`` with zero gradient at ``v == 0`` (matching PyTorch)."""

            def _run_call(self, x):
                self.saved_v = ops.reshape(x, x.shape)
                return super()._run_call(x)

            def execute(self, x):
                self.out = x.sqrt()
                return self.out

            def grad(self, g):
                import jittor as jt
                x = self.saved_v
                out = x.sqrt() if not jt.flags.no_grad else self.out
                pos = x > 0
                safe_denom = jt.ternary(pos, 2.0 * out, jt.ones_like(out))
                return jt.ternary(pos, g / safe_denom, jt.zeros_like(g))

        _STD_SQRT_CLS = _StdSqrt
    return _STD_SQRT_CLS.apply(v)


def var(x, dim=None, dims=None, unbiased=False, keepdims=False, keepdim=None, correction=None):
    """ return the sample variance. If unbiased is True, Bessel's correction will be used.

    :param x: the input jittor Var.
    :type x: jt.Var.
    :param dim: the dimension to compute the variance. If both dim and dims are None, the variance of the whole tensor will be computed.
    :type dim: int.
    :param dims: the dimensions to compute the variance. If both dim and dims are None, the variance of the whole tensor will be computed.
    :type dims: tuple of int.
    :param unbiased: if True, Bessel's correction will be used.
    :type unbiased: bool.
    :param keepdim: if True, the output shape is same as input shape except for the dimension in dim.
    :type keepdim: bool.

    Example::

        >>> a = jt.rand(3)
        >>> a
        jt.Var([0.79613626 0.29322362 0.19785859], dtype=float32)
        >>> a.var()
        jt.Var([0.06888353], dtype=float32)
        >>> a.var(unbiased=True)
        jt.Var([0.10332529], dtype=float32)
    """
    import jittor as jt
    shape = x.shape
    new_shape = list(x.shape)

    # `keepdim` is torch's spelling of `keepdims`; see jittor/ops/numerical.py:all.
    if keepdim is not None:
        keepdims = keepdim
    if dim is not None and dims is not None:
        raise ValueError("dim and dims can not be both set")
    if dim is None and dims is None:
        dims = list(range(len(shape)))
    elif dim is not None:
        dims = [dim]
    elif len(dims) == 0:
        dims = list(range(len(shape)))

    ndim = len(shape)
    norm_dims = _normalize_reduce_dims(dims, ndim)
    n = 1
    for d in norm_dims:
        n *= shape[d]
        new_shape[d] = 1

    diff = _compensated_centered(x, norm_dims)
    sqr = _abs_sq(diff)
    if norm_dims:
        sqr = jt.sum(sqr, dims=norm_dims, keepdims=False)
    if correction is not None:
        denom = ori_float(n) - ori_float(correction)
        if denom < 0.0:
            denom = 0.0
        sqr = sqr / denom
    else:
        if unbiased:
            n -= 1
        sqr /= n

    if keepdims:
        sqr = sqr.view(new_shape)
    return sqr


def _normalize_reduce_dims(dims, ndim):
    """Validate and normalize reduction axes once without double-wrapping negative dims."""
    import operator as _operator
    lo, hi = (-1, 0) if ndim == 0 else (-ndim, ndim - 1)
    out = []
    seen = set()
    for raw_d in dims:
        d = _operator.index(raw_d)
        if d < lo or d > hi:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{lo}, {hi}], but got {d})"
            )
        nd_d = 0 if ndim == 0 else (d + ndim if d < 0 else d)
        if nd_d in seen:
            raise RuntimeError(f"dim {d} appears multiple times in the list of dims")
        seen.add(nd_d)
        if ndim > 0:
            out.append(nd_d)
    return out


def _compensated_centered(x, norm_dims):
    """Two-pass compensated centering along ``norm_dims`` preventing large-mean overflow and cancellation."""
    import builtins as _builtins
    import jittor as jt
    if not norm_dims:
        return x - x
    if x.numel() > 0 and (x.dtype.is_float() or x.dtype.is_complex()):
        with device_scope_like(x, prefer_reference=True):
            mean1 = jt.mean(x, norm_dims, keepdims=True)
            n = 1
            for d in norm_dims:
                n *= _builtins.int(x.shape[d])
            scaled_mean = jt.sum(x * (1.0 / ori_float(n)), dims=norm_dims, keepdims=True)
            if x.dtype.is_complex():
                m1_finite = jt.isfinite(mean1.real) & jt.isfinite(mean1.imag)
                sm_finite = jt.isfinite(scaled_mean.real) & jt.isfinite(scaled_mean.imag)
            else:
                m1_finite = jt.isfinite(mean1)
                sm_finite = jt.isfinite(scaled_mean)
            anchor = jt.where(m1_finite, mean1, jt.where(sm_finite, scaled_mean, jt.zeros_like(mean1))).stop_grad()
            shifted = x - anchor
            return shifted - jt.mean(shifted, norm_dims, keepdims=True)
    return x - jt.mean(x, norm_dims, keepdims=True)

Var.var = var

def std(x, dim=None, keepdim=False, keepdims=None):
    """Sample standard deviation with Bessel's correction.

    Preserve small variances in the forward pass. Only the derivative at
    zero needs special handling, provided by ``_std_sqrt``.
    """
    import jittor as jt
    # This one took `keepdim` and rejected `keepdims` -- the opposite of `var`
    # right above it. See jittor/ops/numerical.py:all.
    if keepdims is not None:
        keepdim = keepdims
    if dim is None:
        norm_dims = list(range(x.ndim))
        diff = _compensated_centered(x, norm_dims)
        out = _abs_sq(diff).sum() if norm_dims else _abs_sq(diff)
        result = _std_sqrt(out / (x.numel() - 1))
        return result.reshape((1,) * x.ndim) if keepdim and x.ndim else result
    else:
        norm_dims = _normalize_reduce_dims([dim], x.ndim)
        if not norm_dims:
            out = _abs_sq(x - x) / 0
            return _std_sqrt(out)
        d = norm_dims[0]
        dimsize = x.size(d)
        diff = _compensated_centered(x, [d])
        out = _abs_sq(diff).sum(dim=d, keepdim=keepdim)
        out = out / (dimsize - 1)
        out = _std_sqrt(out)
        return out

Var.std = std

def norm(x, p=2, dim=-1, keepdims=False, eps=1e-30, keepdim=False):
    '''Compute the p-norm (p=1 or p=2) of ``x`` along ``dim``.

    By default ``dim=-1`` reduces over the last dimension of ``x``. Pass a
    tuple/list of dimensions to reduce over multiple axes.
    '''
    keepdim = keepdim or keepdims
    if p not in (1, 2):
        raise ValueError("norm: only p=1 and p=2 are supported")
    if p==1:
        if _jittor_dtype_name(x.dtype) == "float32" and _dispatch_context(x).backend == "cpu":
            # Long FP32 absolute sums lose low bits in a serial accumulator.
            # Accumulate on the host in double and retain the public dtype.
            return x.float64().abs().sum(dim, keepdim).float32()
        return x.abs().sum(dim, keepdim)
    if p==2:
        # |x|**2, not x*x: for a complex x the square is complex and has no
        # order to clamp with `maximum`. The norm is real either way.
        # Re(x * conj x), not |x|**2 through `abs`: abs's backward is z/|z|,
        # NaN at an exact zero, which a state vector is mostly made of. Three
        # native ops that fuse into one kernel.
        sq = (x * x.conj()).real if x.dtype.is_complex() else x.sqr()
        return sq.sum(dim, keepdim).maximum(eps).sqrt()

Var.norm = norm

origin_reshape = reshape

#: The genuine builtin `int`, and the two concrete sequence types a shape
#: arrives as. In this namespace `int`/`all`/`any` are shadowed by jittor's
#: dtype and reductions, so the builtin has to be reached through an instance;
#: hoisting it out of `view` keeps that lookup off a path every reshape takes.
_pyint = (0).__class__


def view(x, *shape):
    # A contiguous plain Var to a shape of exact ints is built natively
    # (`_fast_view`, src/bindings/pyjt/py_compat_fast.h): the reshape below and
    # its storage-view record, without these frames. It answers None for
    # anything else -- a strided Var, a coerced or empty shape -- which the
    # code below handles.
    if x.__class__ is Var:
        out = _fast_view(x, shape)
        if out is not None:
            return out
    # `type(...) is tuple or list` before the abstract check: `Sequence` is an
    # ABC, and an `isinstance` against an ABC goes through `_abc_instancecheck`
    # -- an order of magnitude dearer than an identity test, on a path every
    # `reshape`, `view` and internal flatten takes. Measured at ~5 us per pure
    # view, which a `matmul_transpose` pays twice. The ABC branch is kept for
    # the shapes that really are some other sequence.
    if len(shape) == 1:
        first = shape[0]
        tf = type(first)
        if tf is tuple or tf is list or isinstance(first, (Sequence, NanoVector)):
            shape = first
    # torch accepts 0-d int tensors / numpy ints as shape elements (e.g. longformer's
    # `_chunk` passes torch.div(size, n) into .view); jittor's core reshape needs plain
    # int64. Coerce only when a non-int element is present — plain-int shapes (the hot
    # path) are untouched, so this can't change existing behavior, only un-break it.
    coerce = False
    for s in shape:
        if type(s) is not _pyint:
            coerce = True
            break
    if coerce:
        shape = tuple(_pyint(s.item()) if isinstance(s, Var) else _pyint(s) for s in shape)
    result = origin_reshape(x, shape)
    result._set_storage_view_of(x, False)
    return result

view.__doc__ = origin_reshape.__doc__

def reshape(x, *shape):
    source = x if x._storage_is_contiguous() else x.contiguous()
    return view(source, *shape)

reshape.__doc__ = origin_reshape.__doc__
Var.view = view
Var.reshape = reshape

_accelerator_transpose_tried = False

def _load_accelerator_transpose():
    """Build cuTT, which provides the accelerated CUDA transpose kernel.

    TransposeOp looks the kernel up through OpCapability::Transpose, and that
    capability only exists once the cuTT module has been compiled and loaded.
    Loading downloads and builds cutt-1.2, so it does not happen during import
    (9.01); the first transpose pays for it, the same way the first CPU float32
    batched matmul pays for MKL. setup_cutt() decides whether this
    configuration has CUDA at all, so there is nothing to test for here.

    Failing to build cuTT is not fatal -- TransposeOp has its own kernel -- so
    it is reported once and not retried.
    """
    global _accelerator_transpose_tried
    if _accelerator_transpose_tried:
        return
    _accelerator_transpose_tried = True
    # The import is inside the guard: it walks `sys.modules` and does an
    # attribute lookup, and it used to run on every transpose in every model
    # rather than on the one call that actually builds cuTT.
    from jittor.compiler import LOG
    try:
        _get_library("cutt", load=True)
    except Exception as e:
        LOG.w("cuTT is unavailable, transposing with the built-in kernel:", e)

def _with_accelerator_kernel_loaded(func):
    """Load cuTT around ``transpose`` rather than inside it.

    ``transpose`` below is the argument adapter -- axis forms, shapes, backend
    dispatch -- and its dependencies are kept to what that needs. Building a
    backend is a different concern and stays outside the function.
    """
    @_functools.wraps(func)
    def transpose_with_accelerator_kernel(x, *dim):
        # Two axes, once cuTT has been asked for: the native transpose
        # (`_fast_transpose` in src/bindings/pyjt/py_compat_fast.h) builds
        # what `transpose` below does, without its frames.
        if _accelerator_transpose_tried:
            if len(dim) == 2 and type(dim[0]) is _pyint and type(dim[1]) is _pyint:
                out = _fast_transpose(x, dim[0], dim[1])
            elif len(dim) > 2:
                out = _fast_permute(x, dim)
            elif len(dim) == 1 and type(dim[0]) in (tuple, list):
                out = _fast_permute(x, dim[0])
            else:
                out = None
            if out is not None:
                return out
        _load_accelerator_transpose()
        return func(x, *dim)
    return transpose_with_accelerator_kernel

origin_transpose = transpose


def _transpose_axis(value, ndim, position):
    """One axis argument of ``transpose``/``permute``, normalised to ``[0, ndim)``.

    Every rejection here used to be a raw container error raised a frame
    deeper: ``axes[a]`` gave ``IndexError: list index out of range`` for an axis
    past the end and ``TypeError: list indices must be integers or slices, not
    str`` for a non-integer, neither of which names the operation, the axis, or
    the rank it was measured against. The exception *types* are the ones torch
    raises for the same mistakes, so an ``except IndexError`` around a dim
    calculation keeps working; only the text changes.
    """
    if isinstance(value, Var):
        if value.numel() != 1:
            raise TypeError(
                "transpose: dim (argument %d) must be a single integer, got a "
                "Var of shape %s" % (position, list(value.shape)))
        value = value.item()
    if not isinstance(value, numbers.Integral):
        raise TypeError(
            "transpose: dim (argument %d) must be an integer, got %s"
            % (position, type(value).__name__))
    value = ori_int(value)
    if ndim == 0:
        # ``transpose_op.cc`` requires rank >= 1 (unlike torch, which returns a
        # 0-D tensor unchanged). Say so instead of letting ``axes[0]`` on an
        # empty list answer for it.
        raise IndexError(
            "transpose: dim %d (argument %d) is out of range: a 0-D var has "
            "no dims to transpose" % (value, position))
    if not -ndim <= value < ndim:
        raise IndexError(
            "transpose: dim %d (argument %d) is out of range for a %d-D var "
            "(expected a dim in [%d, %d])"
            % (value, position, ndim, -ndim, ndim - 1))
    return value + ndim if value < 0 else value


def _transpose_permutation(dim, ndim, shape):
    """The axis *sequence* form: a permutation of ``range(ndim)``, validated.

    ``transpose_op.cc`` checks the cardinality (``axes.size() == xdim``) but
    its diagnostic carries no sentence of its own, and nothing checked for a
    repeated axis at all -- ``jt.ones((3,4)).permute((0, 0))`` silently
    produced a var whose contents are not a permutation of the input. Both are
    caller mistakes, so they are reported here, where the argument still has a
    name and the var still has a shape to print.
    """
    # A permutation of exact, in-range, distinct python ints -- which is what
    # `x.transpose(0, 2, 1, 3)` and every framework-generated permutation is --
    # is accepted here. `numbers.Integral` is an ABC, so the isinstance below
    # reaches `ABCMeta.__instancecheck__` for every axis of every transpose;
    # the loop after it then builds a dict to find repeats. Anything this does
    # not accept (a negative axis, a numpy integer, a Var, a wrong count, a
    # repeat) falls through to the checks below, which own every diagnostic.
    if len(dim) == ndim:
        fast = []
        seen_mask = 0
        for value in dim:
            if type(value) is not _pyint or not 0 <= value < ndim:
                break
            bit = 1 << value
            if seen_mask & bit:
                break
            seen_mask |= bit
            fast.append(value)
        else:
            return tuple(fast)

    axes = []
    for position, value in enumerate(dim):
        if isinstance(value, Var):
            if value.numel() != 1:
                raise TypeError(
                    "transpose: dims[%d] must be a single integer, got a Var "
                    "of shape %s" % (position, list(value.shape)))
            value = value.item()
        if not isinstance(value, numbers.Integral):
            raise TypeError(
                "transpose: dims[%d] must be an integer, got %s"
                % (position, type(value).__name__))
        axes.append(ori_int(value))
    if len(axes) != ndim:
        raise RuntimeError(
            "transpose: dims has %d entries %s but the var is %d-D with shape "
            "%s; a permutation needs exactly one entry per dim"
            % (len(axes), tuple(axes), ndim, list(shape)))
    seen = {}
    for position, value in enumerate(axes):
        if not -ndim <= value < ndim:
            raise IndexError(
                "transpose: dims[%d] is %d, out of range for a %d-D var of "
                "shape %s (expected a dim in [%d, %d])"
                % (position, value, ndim, list(shape), -ndim, ndim - 1))
        normalized = value + ndim if value < 0 else value
        if normalized in seen:
            raise RuntimeError(
                "transpose: dims %s names dim %d twice (entries %d and %d); a "
                "permutation of a %d-D var of shape %s uses each dim once"
                % (tuple(axes), normalized, seen[normalized], position,
                   ndim, list(shape)))
        seen[normalized] = position
        axes[position] = normalized
    return tuple(axes)


def transpose(x, *dim):
    ndim = x.ndim
    if len(dim) == 1 and isinstance(dim[0], (Sequence, NanoVector)):
        dim = _transpose_permutation(dim[0], ndim, x.shape)
    elif len(dim) == 2:
        a = _transpose_axis(dim[0], ndim, 1)
        b = _transpose_axis(dim[1], ndim, 2)
        axes = list(range(ndim))
        axes[a], axes[b] = axes[b], axes[a]
        dim = axes
    elif dim:
        dim = _transpose_permutation(dim, ndim, x.shape)
    if not dim:
        dim = tuple(reversed(range(ndim)))
    # NumPy helpers such as np.argsort return numpy.integer axis values.  The
    # C++ transpose binding requires exact Python ints, while torch accepts any
    # integral sequence in Tensor.permute().
    coerce = False
    for d in dim:
        if type(d) is not _pyint:
            coerce = True
            break
    if coerce:
        dim = tuple(_pyint(d.item()) if isinstance(d, Var) else _pyint(d) for d in dim)
    # A transpose of a transpose is one transpose of the source, and none at
    # all when the two cancel: `attn(q.transpose(1, 2), ...).transpose(1, 2)`
    # otherwise ran two copies to put the heads back where they started.
    # The view record keeps writes reaching the root; where it is gone with
    # the root's holder, the graph still says what the Var is a transpose of.
    # Not when `x` tracks a gradient: the result would then no longer depend
    # on `x`, and `jt.grad(loss, x)` came back zero.
    source = None
    view_axes = getattr(x, "_transpose_view_axes", None)
    if view_axes is not None and (_runtime_flags.no_grad or x.is_stop_grad()):
        prior = view_axes()
        if prior:
            source = x._transpose_view_source
        else:
            prior = x._producer_transpose_axes()
            if prior:
                source = lambda: x._input(0)
    if source is not None and len(prior) == len(dim):
        composed = tuple(prior[d] for d in dim)
        source = source()
        if composed == tuple(range(len(dim))):
            return source
        x, dim = source, composed
    out = _try_dispatch("tensor.transpose", x, dim)
    if out is None:
        out = origin_transpose(x, dim)
    out._set_transpose_view_of(x, NanoVector(dim))
    return out

transpose.__doc__ = origin_transpose.__doc__

transpose = _with_accelerator_kernel_loaded(transpose)

Var.transpose = Var.permute = permute = transpose

def _flatten_cpu(input, start_dim=0, end_dim=-1):
    '''flatten dimentions by reshape'''
    import builtins as _builtins
    import operator
    if (isinstance(start_dim, _builtins.bool) or not hasattr(type(start_dim), "__index__")
            or isinstance(end_dim, _builtins.bool) or not hasattr(type(end_dim), "__index__")):
        raise TypeError(
            f"flatten() received an invalid combination of arguments - got "
            f"(Tensor, {type(start_dim).__name__}, {type(end_dim).__name__}), "
            f"but expected one of:\n * (Tensor input, int start_dim = 0, int end_dim = -1)"
        )
    start_dim = operator.index(start_dim)
    end_dim = operator.index(end_dim)
    in_shape = input.shape
    ndim = len(in_shape)
    if ndim == 0:
        if start_dim not in (-1, 0):
            raise IndexError(
                "Dimension out of range (expected to be in range of [-1, 0], "
                f"but got {start_dim})")
        if end_dim not in (-1, 0):
            raise IndexError(
                "Dimension out of range (expected to be in range of [-1, 0], "
                f"but got {end_dim})")
        return input.reshape((1,))
    orig_start = start_dim
    orig_end = end_dim
    if start_dim < 0:
        start_dim += ndim
    if end_dim < 0:
        end_dim += ndim
    if start_dim < 0 or start_dim >= ndim:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {orig_start})")
    if end_dim < 0 or end_dim >= ndim:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {orig_end})")
    if end_dim < start_dim:
        raise RuntimeError("flatten() has invalid args: start_dim cannot come after end_dim")
    if start_dim == end_dim:
        return input
    dims = 1
    for i in range(start_dim, end_dim + 1):
        dims *= in_shape[i]
    if start_dim == 0 and end_dim == ndim - 1:
        return input.reshape((dims,))
    out_shape = list(in_shape[:start_dim])
    out_shape.append(dims)
    if end_dim + 1 < ndim:
        out_shape.extend(in_shape[end_dim + 1:])
    return input.reshape(out_shape)

_register_kernel("flatten", "*", _flatten_cpu)

def flatten(input, start_dim=0, end_dim=-1):
    sole_default = getattr(_try_dispatch, "_sole_default", None)
    if sole_default is not None and sole_default("flatten", _flatten_cpu):
        return _flatten_cpu(input, start_dim, end_dim)
    return _try_dispatch("flatten", input, start_dim, end_dim)

Var.flatten = flatten

Var.detach_inplace = Var.start_grad

def detach(x):
    return x.detach()

def unsqueeze(x, dim):
    if type(dim) is _pyint:
        out = _fast_unsqueeze(x, dim)
        if out is not None:
            return out
    ushape = list(x.uncertain_shape)
    if any(s < 0 for s in ushape):
        if dim < 0: dim += len(ushape) + 1
        if dim < 0 or dim > len(ushape):
            raise IndexError("unsqueeze: dimension {} out of range".format(dim))
        if sum(1 for s in ushape if s < 0) == 1 and all(s != 0 for s in ushape):
            target = [-1 if s < 0 else s for s in ushape]
            return x.reshape(target[:dim] + [1] + target[dim:])
        slices = (slice(None),) * dim + (None,) + (slice(None),) * (len(ushape) - dim)
        return x.getitem(slices)
    shape = list(x.shape)
    if dim < 0: dim += len(shape) + 1
    if dim < 0 or dim > len(shape):
        raise IndexError("unsqueeze: dimension {} out of range".format(dim))
    return x.reshape(shape[:dim] + [1] + shape[dim:])

Var.unsqueeze = unsqueeze

def squeeze(x, dim=None):
    shape = list(x.shape)
    if dim is None:
        # squeeze removes ONLY size-1 dims (size-0 dims must be kept, else an
        # empty tensor like [0,1] reshapes to the wrong size). An all-ones
        # shape leaves nothing, which is the 0-d value torch returns -- this
        # used to collapse to [1] because jittor had no 0-d Var.
        return x.reshape([s for s in shape if s != 1])
    dims = dim if isinstance(dim, (tuple, list)) else (dim,)
    nd = len(shape)
    if nd == 0:
        seen_0d = False
        for d in dims:
            if ori_int(d) not in (0, -1):
                raise IndexError("squeeze: dimension {} out of range".format(d))
            if seen_0d:
                raise RuntimeError("dim 0 appears multiple times in the list of dims")
            seen_0d = True
        return x
    norm = set()
    for d in dims:
        d = ori_int(d)
        if d < 0:
            d += nd
        if d < 0 or d >= nd:
            raise IndexError("squeeze: dimension {} out of range".format(d))
        if d in norm:
            raise RuntimeError("dim {} appears multiple times in the list of dims".format(d))
        norm.add(d)
    new_shape = [s for i, s in enumerate(shape) if not (i in norm and s == 1)]
    if len(new_shape) == nd:
        return x
    return x.reshape(new_shape)

Var.squeeze = squeeze

_CLAMP_INT_DTYPES = frozenset(("int8", "int16", "int32", "int64",
                               "uint8", "uint16", "uint32", "uint64"))

def _zeros_with_frontend(ref, shape, dtype):
    import jittor as jt
    with device_scope_like(ref, prefer_reference=True):
        token = jt.core._set_tensor_frontend_type(type(ref)) if type(ref) is not Var else None
        try:
            return jt.zeros(shape, dtype=dtype)
        finally:
            if token is not None:
                jt.core._reset_tensor_frontend_type(token)


def _clamp_cpu(x, min_v=None, max_v=None):
    import jittor as jt
    if _jittor_dtype_name(x.dtype) in ("complex64", "complex128"):
        raise NotImplementedError("clamp is not supported for complex types")
    for bound in (min_v, max_v):
        if isinstance(bound, jt.Var) and _jittor_dtype_name(bound.dtype) in ("complex64", "complex128"):
            raise NotImplementedError("clamp is not supported for complex types")
        if isinstance(bound, (complex, np.complexfloating)):
            raise RuntimeError("value cannot be converted to type float without overflow")
    any_empty = (
        x.numel() == 0
        or (isinstance(min_v, jt.Var) and min_v.numel() == 0)
        or (isinstance(max_v, jt.Var) and max_v.numel() == 0)
    )
    if any_empty:
        out_shape = [ori_int(s) for s in x.shape]
        out_dtype = x.dtype
        var_inputs = [x]
        for bound in (min_v, max_v):
            if isinstance(bound, jt.Var):
                var_inputs.append(bound)
                if _jittor_dtype_name(bound.dtype) != _jittor_dtype_name(out_dtype):
                    out_dtype = jt.binary_dtype_infer("add", out_dtype, bound.dtype)
                na, nb = len(out_shape), len(bound.shape)
                nd = max(na, nb)
                merged = []
                for k in range(nd):
                    da = out_shape[na - nd + k] if k >= nd - na else 1
                    db = ori_int(bound.shape[nb - nd + k]) if k >= nd - nb else 1
                    if da == db:
                        merged.append(da)
                    elif da == 1:
                        merged.append(db)
                    elif db == 1:
                        merged.append(da)
                    else:
                        raise RuntimeError(f"clamp: shapes {out_shape} and {list(bound.shape)} are not broadcastable")
                out_shape = merged
            elif (bound is not None
                  and "float" not in _jittor_dtype_name(out_dtype)
                  and isinstance(bound, numbers.Real)
                  and not isinstance(bound, numbers.Integral)):
                out_dtype = "float32"
        out_shape_t = tuple(out_shape)
        needs_grad = (not jt.flags.no_grad) and any(not v.is_stop_grad() for v in var_inputs)
        if not needs_grad:
            if (out_shape_t == tuple(ori_int(s) for s in x.shape)
                    and _jittor_dtype_name(out_dtype) == _jittor_dtype_name(x.dtype)):
                return x
            out = _zeros_with_frontend(x, out_shape_t, out_dtype)
            out.stop_grad()
            return out

        class _EmptyClamp(jt.Function):
            def execute(self, *args):
                self._inputs = args
                out = _zeros_with_frontend(args[0], out_shape_t, out_dtype)
                out.start_grad()
                return out

            def grad(self, grad_output):
                grads = []
                for a in self._inputs:
                    if a.is_stop_grad():
                        grads.append(None)
                    else:
                        grads.append(_zeros_with_frontend(a, tuple(ori_int(s) for s in a.shape), a.dtype))
                return tuple(grads) if len(grads) > 1 else grads[0]

        return _EmptyClamp.apply(*var_inputs)
    # An integer tensor between two Python ints in order -- index clamping,
    # the common call -- needs none of the promotion below. The bounds still
    # go through `jt.unary` at x's dtype exactly as `prepare_bound` sends
    # them, and for an integer there is no NaN to carry, so the two selects
    # are maximum and minimum: the same values and dtype from two ops fewer
    # per bound. Anything else -- a bool or float tensor, a Var or numpy
    # bound, reversed bounds -- takes the general path.
    if type(min_v) is ori_int and type(max_v) is ori_int and min_v <= max_v \
            and _jittor_dtype_name(x.dtype) in _CLAMP_INT_DTYPES:
        with device_scope_like(x, prefer_reference=True):
            min_v = jt.unary(min_v, x.dtype).stop_grad()
            max_v = jt.unary(max_v, x.dtype).stop_grad()
        result = dispatch_acl_clamp(x, min_v, max_v)
        if result is not None:
            return result
        return jt.minimum(jt.maximum(x, min_v), max_v)
    # Torch allows tensor bounds and reversed scalar bounds. Applying the lower
    # then upper bound also gives Torch's all-max result when min_v > max_v.

    def prepare_bound(value, bound):
        if isinstance(bound, jt.Var):
            dtype = jt.binary_dtype_infer("add", value.dtype, bound.dtype)
            if _jittor_dtype_name(value.dtype) != _jittor_dtype_name(dtype):
                value = value.cast(dtype)
            if _jittor_dtype_name(bound.dtype) != _jittor_dtype_name(dtype):
                bound = bound.cast(dtype)
            return value, bound
        if ("float" not in _jittor_dtype_name(value.dtype)
                and isinstance(bound, numbers.Real)
                and not isinstance(bound, numbers.Integral)):
            value = value.cast("float32")
        with device_scope_like(value, prefer_reference=True):
            if (_jittor_dtype_name(value.dtype) == "float64"
                    and isinstance(bound, (ori_float, ori_int))
                    and not isinstance(bound, ori_bool)):
                bound = jt.array(np.asarray(bound, dtype=np.float64), dtype="float64").stop_grad()
            else:
                bound = jt.unary(bound, value.dtype).stop_grad()
        return value, bound

    scalar_bounds = (
        min_v is not None
        and max_v is not None
        and not isinstance(min_v, jt.Var)
        and not isinstance(max_v, jt.Var)
        and min_v <= max_v
    )
    if min_v is not None:
        x, min_v = prepare_bound(x, min_v)
    if max_v is not None:
        x, max_v = prepare_bound(x, max_v)

    if scalar_bounds:
        result = dispatch_acl_clamp(x, min_v, max_v)
        if result is not None:
            return result

    def select_bound(value, bound, lower):
        keep = value >= bound if lower else value <= bound
        result = jt.ternary(keep, value, bound)
        if "float" in _jittor_dtype_name(value.dtype):
            nan_value = ops.clone(value).stop_grad()  # read-only: a view is enough
            result = jt.ternary(value != value, nan_value, result)
        return result

    if min_v is not None:
        x = select_bound(x, min_v, True)
    if max_v is not None:
        x = select_bound(x, max_v, False)
    return x

_register_kernel("clamp", "*", _clamp_cpu)

def clamp(x, min_v=None, max_v=None):
    # Unified differentiable backend clamp for scalar float/int bounds.
    # Preserve pending binary.add chains so downstream residual_layer_norm
    # and elementwise fusion can absorb clamp(a + b, lo, hi).
    if (isinstance(x, Var) and (min_v is not None or max_v is not None)
            and not (not x.is_finished and x._producer_op() == "binary.add")
            and (min_v is None or (isinstance(min_v, (ori_int, ori_float)) and not isinstance(min_v, ori_bool)))
            and (max_v is None or (isinstance(max_v, (ori_int, ori_float)) and not isinstance(max_v, ori_bool)))):
        lo = 0.0 if min_v is None else ori_float(min_v)
        hi = 0.0 if max_v is None else ori_float(max_v)
        cflags = (1 if min_v is not None else 0) | (2 if max_v is not None else 0)
        if (not (cflags == 3 and lo > hi)) and (lo == lo) and (hi == hi):
            res = _BACKEND_UNARY_EXT(x, 27, lo, hi, cflags)
            if res is not None:
                return res
    # `_clamp_cpu`'s graph built natively, when nothing but `_clamp_cpu` could
    # be dispatched to. The native path declines (NotImplemented) for any
    # input it does not render exactly -- a Var or numpy bound, a bool, an
    # empty Var -- and a replaced `_try_dispatch` has no shortcut to skip.
    native = getattr(_try_dispatch, "_native_clamp", None)
    if native is not None and _try_dispatch._sole_default("clamp", _clamp_cpu):
        out = native(x, min_v, max_v)
        if out is not NotImplemented:
            return out
    return _try_dispatch("clamp", x, min_v, max_v)

Var.clamp = clamp

def clamp_(x, min_v=None, max_v=None):
    ''' In-place version of clamp().

    Args:
        x (Jittor Var):
            the input var
        min_v ( Number or Var, optional) - lower-bound of clamp range
        max_v ( Number or Var, optional) - upper-bound of clamp range

    Return:
        x itself after clamp.

    '''
    return x.assign(x.clamp(min_v=min_v, max_v=max_v))

Var.clamp_ = clamp_

def _outer_cpu(x, y):
    ''' Returns the outer product of two 1-D vectors.

    :param x: the input Var.
    :type x: jt.Var, numpy array, or python sequence.
    :param y: the input Var.
    :type y: jt.Var, numpy array, or python sequence.


    Example::

    >>> x = jt.arange(3)
    >>> y = jt.arange(4)
    >>> jt.outer(x, y)
    jt.Var([[0 0 0 0]
            [0 1 2 3]
            [0 2 4 6]], dtype=int32)
    >>> x.outer(y)
    jt.Var([[0 0 0 0]
            [0 1 2 3]
            [0 2 4 6]], dtype=int32)
    '''
    import jittor as jt
    return jt.multiply(x.unsqueeze(1), y.unsqueeze(0))

_register_kernel("outer", "*", _outer_cpu)

def outer(x, y):
    if isinstance(x, Var) and isinstance(y, Var) and x.ndim == 1 and y.ndim == 1:
        res = _BACKEND_LINALG_PAIR(x, y, 0, 0)
        if res is not None:
            return res
    return _try_dispatch("outer", x, y)

Var.outer = outer

_native_index = index

_native_arg_reduce = arg_reduce

_native_where = where

_native_floor_int = floor_int

_native_sigmoid = sigmoid

def index(inshape=None, dim=None, dtype="int32", **kwargs):
    if "shape" in kwargs or "a" in kwargs:
        if inshape is not None or ("shape" in kwargs and "a" in kwargs):
            raise TypeError("index received its input twice")
        inshape = kwargs.pop("shape") if "shape" in kwargs else kwargs.pop("a")
    if kwargs:
        raise TypeError("index got an unexpected keyword argument: " + next(iter(kwargs)))
    if isinstance(dim, (str, NanoString, np.dtype)) or callable(dim):
        dtype, dim = dim, None
    result = _try_dispatch("tensor.index", inshape, dim, dtype)
    if result is not None:
        return result
    if dim is None:
        return _native_index(inshape, dtype=dtype)
    return _native_index(inshape, dim, dtype)

def arg_reduce(x, op, dim, keepdims=False):
    result = _try_dispatch("tensor.arg_reduce", x, op, dim, keepdims)
    if result is not None:
        return result
    return _native_arg_reduce(x, op, dim, keepdims)

def where(condition=None, x=None, y=None, dtype=None, **kwargs):
    if "cond" in kwargs:
        if condition is not None:
            raise TypeError("where received its condition twice")
        condition = kwargs.pop("cond")
    if kwargs:
        raise TypeError("where got an unexpected keyword argument: " + next(iter(kwargs)))
    if y is None and dtype is None and (isinstance(x, (str, NanoString, np.dtype)) or callable(x)):
        dtype, x = x, None
    if x is None and y is None:
        # The native coordinate overload converts Python sequences and
        # creates dynamic outputs. A tensor backend needs a placed Var.
        result = _try_dispatch("tensor.where", condition) if isinstance(condition, Var) else None
        if result is None:
            result = _native_where(condition) if dtype is None else _native_where(condition, dtype)
            from jittor._runtime.step_capture import _observe_dynamic_indices
            _observe_dynamic_indices(result)
            return result
        if dtype is not None:
            return tuple(value.cast(dtype) for value in result)
        return tuple(result)
    if dtype is not None:
        raise TypeError("where dtype is only valid for the coordinate overload")
    if x is None or y is None:
        raise TypeError("where requires both x and y")
    result = _try_dispatch("tensor.where", condition, x, y)
    return _native_where(condition, x, y) if result is None else result

def floor_int(x):
    result = _try_dispatch("tensor.floor_int", x)
    return _native_floor_int(x) if result is None else result

def sigmoid(x):
    result = _try_dispatch("tensor.sigmoid", x)
    return _native_sigmoid(x) if result is None else result

index.__doc__ = _native_index.__doc__

arg_reduce.__doc__ = _native_arg_reduce.__doc__

where.__doc__ = _native_where.__doc__

floor_int.__doc__ = _native_floor_int.__doc__

sigmoid.__doc__ = _native_sigmoid.__doc__

Var.index = index

Var.arg_reduce = arg_reduce

Var.where = where

Var.floor_int = floor_int

Var.sigmoid = sigmoid

def erfinv_(x):
    ''' In-place version of erfinv().
    '''
    recv = x._inplace_view_receiver()
    return x.assign((x if recv is None else recv).erfinv())

Var.erfinv_ = erfinv_

def erf_(x):
    ''' In-place version of erf().
    '''
    return x.assign(x.erf())

Var.erf_ = erf_

def abs_(x):
    ''' In-place version of abs().
    '''
    return x.assign(x.abs())

Var.abs_ = abs_

def sigmoid_(x):
    ''' In-place version of sigmoid().
    '''
    return x.assign(x.sigmoid())

Var.sigmoid_ = sigmoid_

def sqrt_(x):
    ''' In-place version of sqrt().
    '''
    return x.assign(x.sqrt())

Var.sqrt_ = sqrt_

def add_(x, y):
    ''' In-place version of add().
    '''
    return x.assign(x.add(y))

Var.add_ = add_

def multiply_(x, y):
    ''' In-place version of multiply().
    '''
    return x.assign(x.multiply(y))

Var.multiply_ = multiply_

def type_as(a, b):
    return a.unary(op=b.dtype)

Var.type_as = type_as

Var.astype = Var.cast

def masked_fill(x, mask, value):
    if (
        isinstance(x, Var)
        and isinstance(mask, Var)
        and isinstance(value, (ori_int, ori_float, ori_bool))
        and x.shape == mask.shape
        and (_jittor_dtype_name(x.dtype) != "int64" or not isinstance(value, ori_int) or abs(value) <= (1 << 53))
    ):
        res = _BACKEND_MASKED_FILL(x, mask, ori_float(value))
        if res is not None:
            return res
    import jittor as jt
    # Torch integer fills truncate before selection. Keep native promotion
    # and the scalar fast path above unchanged.
    if getattr(type(x), "_frontend_backend", None) is not None:
        dtype = _jittor_dtype_name(x.dtype)
        if dtype.startswith(("int", "uint")):
            if isinstance(value, Var):
                value = value.cast(dtype)
            elif isinstance(value, ori_float):
                with device_scope_like(x):
                    value = jt.array(value, dtype=dtype)
    return jt.ternary(mask, value, x)

Var.masked_fill = masked_fill

def sqr(x): return x*x

Var.sqr = sqr

def pow(x, y):
    ''' computes x^y, element-wise.

    This operation is equivalent to ``x ** y``.

    :param x: the first input.
    :type x: a python number or jt.Var.
    :param y: the second input.
    :type y: a python number or jt.Var.
    '''
    if isinstance(x,Var) and isinstance(y, (ori_int, ori_float, ori_complex)):
        _can_mul_shortcut = (
            _runtime_flags.no_grad
            or not x.requires_grad
            or getattr(type(x), "_frontend_backend", None) is None
        )
        if y == 2 and _can_mul_shortcut:
            return x.sqr()
        if y == 3 and _can_mul_shortcut and _jittor_dtype_name(x.dtype) == "float32":
            return x*x*x
        if (y == 0 or y == 1) and _jittor_dtype_name(x.dtype).startswith("complex"):
            # torch special-cases these two Python-scalar exponents of a
            # complex tensor: x ** 0 is ones (with a zero gradient) and
            # x ** 1 is x. A tensor exponent goes through the kernel, where a
            # zero base gives 0 ** 0 = nan+nanj and a NaN gradient at 0 ** 1,
            # as torch's tensor pow does.
            if y == 1:
                return x.clone()
            import jittor as jt
            return jt.ternary(jt.ones(x.shape, "bool"), jt.ones(x.shape, x.dtype), x)
    return core.ops.pow(x, y)

Var.pow = Var.__pow__ = pow

def _check_arg_reduce_is_answerable(op, x, dim):
    """``argmax``/``argmin`` over zero elements: there is no index to return.

    ``arg_reduce`` seeds the scan with element 0 and never writes to it when
    the extent is empty, so ``jt.zeros(0).argmax(0)`` answered index 0 -- a
    position that does not exist -- and a value of 0.0 that is not in the
    input. sum/prod/mean are different and stay as they are: add and multiply
    have identities (0 and 1), and a mean of nothing is nan in numpy and torch
    too. ``max`` and ``argmax`` have no identity, so both raise, and torch
    raises ``IndexError`` here for exactly this case.
    """
    shape = x.shape
    if shape[dim] == 0:
        raise IndexError(
            "%s: dim %d of the input is empty (shape %s); %s over zero "
            "elements has no index to return"
            % (op, dim, list(shape), op))


def argmax(x: Var, dim: int, keepdims:bool=False, keepdim=None):
    ''' Returns the indices and values of the maximum elements along the specified dimension.

    :param x: the input Var.
    :type x: jt.Var, numpy array, or python sequence.
    :param dim: the dimension to reduce.
    :type dim: int.
    :param keepdims: whether the output Var has dim retained or not. Defaults to False
    :type keepdims: bool, optional

    Example::

        >>> a = jt.randn((2, 4))
        >>> a
        jt.Var([[-0.33272865 -0.4951588   1.4128606   0.13734372]
                [-1.633469    0.19593953 -0.7803732  -0.5260756 ]], dtype=float32)
        >>> a.argmax(dim=0)
        (jt.Var([0 1 0 0], dtype=int32), jt.Var([-0.33272865  0.19593953  1.4128606   0.13734372], dtype=float32))
        >>> a.argmax(dim=1)
        (jt.Var([2 1], dtype=int32), jt.Var([1.4128606  0.19593953], dtype=float32))
    '''
    import jittor as jt
    if dim is None:
        dim = 0
        x = x.flatten()
    elif hasattr(x, "shape"):
        nd = len(x.shape)
        if not (-nd <= dim < nd):
            # clear error instead of the cryptic cutt_transpose "axes != xdim"
            raise IndexError(f"argmax: dim {dim} out of range for a {nd}-D "
                             f"input (expected dim in [{-nd}, {nd-1}])")
        # normalize negative dim: arg_reduce's internal transpose miscomputes the
        # axes for negative dims other than -1 -> cryptic cutt_transpose crash
        if dim < 0:
            dim += nd
        _check_arg_reduce_is_answerable("argmax", x, dim)
    # `keepdim` is torch's spelling of `keepdims`; the native ops take either,
    # so the python wrappers must too. See jittor/ops/numerical.py:all.
    if keepdim is not None:
        keepdims = keepdim
    return jt.arg_reduce(x, "max", dim, keepdims)

Var.argmax = argmax

def argmin(x, dim: int, keepdims:bool=False, keepdim=None):
    ''' Returns the indices and values of the minimum elements along the specified dimension.

    :param x: the input Var.
    :type x: jt.Var, numpy array, or python sequence.
    :param dim: the dimension to reduce.
    :type dim: int.
    :param keepdims: whether the output Var has dim retained or not. Defaults to False
    :type keepdims: bool, optional

    Example::

        >>> a = jt.randn((2, 4))
        >>> a
        jt.Var([[-0.33272865 -0.4951588   1.4128606   0.13734372]
                [-1.633469    0.19593953 -0.7803732  -0.5260756 ]], dtype=float32)
        >>> a.argmin(dim=0)
        (jt.Var([1 0 1 1], dtype=int32), jt.Var([-1.633469  -0.4951588 -0.7803732 -0.5260756], dtype=float32))
        >>> a.argmin(dim=1)
        (jt.Var([1 0], dtype=int32), jt.Var([-0.4951588 -1.633469 ], dtype=float32))
    '''
    import jittor as jt
    if dim is not None and hasattr(x, "shape"):
        nd = len(x.shape)
        if not (-nd <= dim < nd):
            raise IndexError(f"argmin: dim {dim} out of range for a {nd}-D "
                             f"input (expected dim in [{-nd}, {nd-1}])")
        if dim < 0:
            dim += nd
        _check_arg_reduce_is_answerable("argmin", x, dim)
    # `keepdim` is torch's spelling of `keepdims`; the native ops take either,
    # so the python wrappers must too. See jittor/ops/numerical.py:all.
    if keepdim is not None:
        keepdims = keepdim
    return jt.arg_reduce(x, "min", dim, keepdims)

Var.argmin = argmin

def randn(*size, dtype="float32", requires_grad=True) -> Var:
    ''' samples random numbers from a standard normal distribution.

    :param size: shape of the output.
    :type size: int or a sequence of int

    :param dtype: data type, defaults to "float32".
    :type dtype: str, optional

    :param requires_grad: whether to enable gradient back-propgation, defaults to True.
    :type requires_grad: bool, optional

    Example::

        >>> jt.randn(3)
        jt.Var([-1.019889   -0.30377278 -1.4948598 ], dtype=float32)
        >>> jt.randn(2, 3)
        jt.Var([[-0.15989183 -1.5010914   0.5476955 ]
         [-0.612632   -1.1471151  -1.1879086 ]], dtype=float32)
    '''
    import jittor as jt
    if isinstance(size, tuple) and isinstance(size[0], (tuple, list, NanoVector)): size = size[0]
    for dim in size:
        if dim < 0:
            raise RuntimeError(f"Trying to create tensor with negative dimension {dim}: {size}")
    arr = jt.random(size, dtype, "normal")
    if not requires_grad: return arr.stop_grad()
    return arr

def rand(*size, dtype="float32", requires_grad=True) -> Var:
    ''' samples random numbers from a uniform distribution on the interval [0, 1).

    :param size: shape of the output.
    :type size: int or a sequence of int

    :param dtype: data type, defaults to "float32".
    :type dtype: str, optional

    :param requires_grad: whether to enable gradient back-propgation. defaults to True.
    :type requires_grad: bool, optional

    Example::

        >>> jt.rand(3)
        jt.Var([0.31005102 0.02765604 0.8150749 ], dtype=float32)
        >>> jt.rand(2, 3)
        jt.Var([[0.96414304 0.3519264  0.8268017 ]
         [0.05658621 0.04449705 0.86190987]], dtype=float32)
    '''
    import jittor as jt
    if isinstance(size, tuple) and isinstance(size[0], (tuple, list, NanoVector)): size = size[0]
    arr = jt.random(size, dtype)
    if not requires_grad: return arr.stop_grad()
    return arr

def rand_like(x, dtype=None) -> Var:
    ''' samples random values from standard uniform distribution with the same shape as x.

    :param x: reference variable.
    :type x: jt.Var

    :param dtype: if None, the dtype of the output is the same as x.
        Otherwise, use the specified dtype. Defaults to None.
    :type dtype: str, optional

    Example::

        >>> x = jt.zeros((2, 3))
        >>> jt.rand_like(x)
        jt.Var([[0.6164821  0.21476883 0.61959815]
         [0.58626485 0.35345772 0.5638483 ]], dtype=float32)
    '''
    import jittor as jt
    if dtype is None: dtype = x.dtype
    with device_scope_like(x):
        return jt.random(x.shape, dtype)

def randn_like(x, dtype=None) -> Var:
    ''' samples random values from standard normal distribution with the same shape as x.

    :param x: reference variable.
    :type x: jt.Var

    :param dtype: if None, the dtype of the output is the same as x.
        Otherwise, use the specified dtype. Defaults to None.
    :type dtype: str, optional

    Example::

        >>> x = jt.zeros((2, 3))
        >>> jt.randn_like(x)
        jt.Var([[-1.1647032   0.34847224 -1.3061888 ]
         [ 1.068085   -0.34366122  0.13172573]], dtype=float32)
    '''
    import jittor as jt
    if dtype is None: dtype = x.dtype
    with device_scope_like(x):
        return jt.random(x.shape, dtype, "normal")

def randint(low, high=None, shape=(1,), dtype="int32", generator=None) -> Var:
    ''' samples random integers from a uniform distribution on the interval [low, high).

    :param low: lowest intergers to be drawn from the distribution, defaults to 0.
    :type low: int, optional

    :param high: One above the highest integer to be drawn from the distribution.
    :type high: int

    :param shape: shape of the output size, defaults to (1,).
    :type shape: tuple, optional

    :param dtype: data type of the output, defaults to "int32".
    :type dtype: str, optional

    Example::

        >>> jt.randint(3, shape=(3, 3))
        jt.Var([[2 0 2]
                [2 1 2]
                [2 0 1]], dtype=int32)
        >>> jt.randint(1, 3, shape=(3, 3))
        jt.Var([[2 2 2]
                [1 1 2]
                [1 1 1]], dtype=int32)
    '''
    import jittor as jt
    if high is None: low, high = 0, low
    for dim in shape:
        if dim < 0:
            raise RuntimeError(f"Trying to create tensor with negative dimension {dim}: {shape}")
    span = high - low
    # Draw 62 independent bits from two float64 uniforms. Each float64 uniform
    # has 53 random mantissa bits, and the 31-bit chunks are exactly representable
    # before conversion to int64. Rejection at the largest multiple of ``span``
    # removes modulo bias while preserving the native Jittor generator stream.
    if span > (1 << 31) or low < -(1 << 31) or high > (1 << 31):
        modulus = 1 << 62
        limit = modulus - (modulus % span) if span <= modulus else modulus
        hi = (jt.random(shape, dtype="float64", generator=generator) * float(1 << 31)).int64()
        lo = (jt.random(shape, dtype="float64", generator=generator) * float(1 << 31)).int64()
        raw = hi * (1 << 31) + lo
        # A bounded fixed retry keeps this path graph-friendly. The final draw
        # is still range-safe even for the vanishingly rare retry exhaustion.
        for _ in range(8):
            rejected = raw >= limit
            if not bool(rejected.any().item()):
                break
            nhi = (jt.random(shape, dtype="float64", generator=generator) * float(1 << 31)).int64()
            nlo = (jt.random(shape, dtype="float64", generator=generator) * float(1 << 31)).int64()
            replacement = nhi * (1 << 31) + nlo
            raw = jt.where(rejected, replacement, raw)
        v = raw % span + low
    else:
        v = (jt.random(shape, generator=generator) * span + low).clamp(low, high - 0.5)
        v = jt.floor_int(v).int64()
    return v.astype(_jittor_dtype_name(dtype))

def randint_like(x, low, high=None) -> Var:
    ''' samples random values from standard normal distribution with the same shape as x.

    :param x: reference variable.
    :type x: jt.Var

    :param low: lowest intergers to be drawn from the distribution, defaults to 0.
    :type low: int, optional

    :param high: One above the highest integer to be drawn from the distribution.
    :type high: int

    Example::

        >>> x = jt.zeros((2, 3))
        >>> jt.randint_like(x, 10)
        jt.Var([[9. 3. 4.]
                [4. 8. 5.]], dtype=float32)
        >>> jt.randint_like(x, 10, 20)
        jt.Var([[17. 11. 18.]
                [14. 17. 15.]], dtype=float32)
     '''

    with device_scope_like(x):
        return randint(low, high, x.shape, x.dtype)

def normal(mean, std, size=None, dtype="float32", generator=None) -> Var:
    ''' samples random values from a normal distribution.

    :param mean: means of the normal distributions.
    :type mean: int or jt.Var

    :param std: standard deviations of the normal distributions.
    :type std: int or jt.Var

    :param size: shape of the output size. if not specified, the
        shape of the output is determined by mean or std. Exception will be
        raised if mean and std are all integers or have different shape in
        this case. Defaults to None
    :type size: tuple, optional

    :param dtype: data type of the output, defaults to "float32".
    :type dtype: str, optional

    Example::

        >>> jt.normal(5, 3, size=(2,3))
        jt.Var([[ 8.070848   7.654219  10.252696 ]
                [ 6.383718   7.8817277  3.0786133]], dtype=float32)
        >>> mean = jt.randint(low=0, high=10, shape=(10,))
        >>> jt.normal(mean, 0.1)
        jt.Var([1.9524184 1.0749301 7.9864206 5.9407325 8.1596155 4.824019  7.955083
                8.972998  6.0674286 8.88026  ], dtype=float32)
    '''
    import jittor as jt
    if size is None:
        if isinstance(mean, Var) and isinstance(std, Var):
            if mean.shape != std.shape:
                raise ValueError("normal: mean and std tensors must have matching shapes")
            size = mean.shape
        else:
            if isinstance(mean, Var): size = mean.shape
            if isinstance(std, Var): size = std.shape
    return jt.init.gauss(size, dtype, mean, std, generator=generator)

def attrs(var):
    return {
        "is_stop_fuse": var.is_stop_fuse(),
        "is_stop_grad": var.is_stop_grad(),
        "shape": var.shape,
        "dtype": var.dtype,
    }

Var.attrs = attrs

def fetch(*args):
    ''' Async fetch vars with function closure.

Example 1::

    for img,label in enumerate(your_dataset):
        pred = your_model(img)
        loss = critic(pred, label)
        acc = accuracy(pred, label)
        jt.fetch(acc, loss,
            lambda acc, loss:
                print(f"loss:{loss} acc:{acc}"
        )

Example 2::

    for i,(img,label) in enumerate(your_dataset):
        pred = your_model(img)
        loss = critic(pred, label)
        acc = accuracy(pred, label)
        # variable i will be bind into function closure
        jt.fetch(i, acc, loss,
            lambda i, acc, loss:
                print(f"#{i}, loss:{loss} acc:{acc}"
        )
    '''
    if len(args) < 1:
        raise ValueError("fetch requires at least one Var and a callback")
    func = args[-1]
    if not callable(func):
        raise TypeError("fetch callback must be callable")
    args = list(args[:-1])
    if len(args)>0 and isinstance(args[0], Sequence) \
        and len(args[0])>=1 and isinstance(args[0][0], Var):
        raise TypeError("jt.Var should not inside a list or tuple.")

    var_map = []
    variables = []
    for i, v in enumerate(args):
        if isinstance(v, Var):
            variables.append(v)
            var_map.append(i)
            args[i] = None
    def callback(*results):
        for i,v in enumerate(results):
            args[var_map[i]] = v
        func(*args)
    core.ops.fetch(variables, callback)
    core.submit_pending_fetches()

Var.fetch = fetch

def vtos(v):
    data_str = f"jt.Var({v.numpy()}, dtype={_jittor_dtype_name(v.dtype)})"
    data_str = data_str.replace("\n", "\n       ")
    return data_str

Var.__str__ = vtos

Var.__repr__ = vtos

Var.peek = lambda x: f"{_jittor_dtype_name(x.dtype)}{x.shape}"

def size(v, dim=None):
    if dim is None:
        return v.shape
    return v.shape[dim]

Var.size = size

def to_int(v):
    return ori_int(v.item())

def to_float(v):
    return ori_float(v.item())

def to_complex(v):
    # Without this `complex(v)` fell back to __float__, which rejects a
    # complex value -- and NumPy builds an array from a list of 0-d complex
    # Vars through exactly that call.
    return ori_complex(v.item())

def to_bool(v):
    if not (v.dtype.is_int() or v.dtype.is_bool()):
        raise TypeError("bool conversion requires an integer or boolean Var")
    return ori_bool(v.item())

Var.__int__ = to_int

Var.__float__ = to_float

Var.__complex__ = to_complex

Var.__bool__ = to_bool

def format(v, spec):
    if v.numel() == 1:
        return v.item().__format__(spec)
    # A multi-element Var has no scalar to format; behave like
    # object.__format__ (and torch): f"{v}" is str(v), a spec is an error.
    if spec:
        raise TypeError("unsupported format string passed to Var.__format__")
    return str(v)

Var.__format__ = format

def get_len(var):
    if len(var.shape) == 0:
        raise TypeError("len() of a 0-d tensor")
    return var.shape[0]

Var.__len__ = get_len

int = int32

Var.int = Var.int32

Var.long = Var.int32

float = float32

Var.float = Var.float32

double = float64

Var.double = Var.float64

half = float16

Var.half = Var.float16

def is_var(v):
    return isinstance(v, Var)

def _var__array__(self, dtype=None, copy=None):
    if copy is False:
        raise ValueError("Unable to avoid copy while creating an array as requested.")
    a = self.numpy()
    if dtype is not None:
        if not (isinstance(dtype, np.dtype) or (isinstance(dtype, type) and issubclass(dtype, (np.generic, np.dtype)))):
            dtype = _jittor_dtype_name(dtype)
        a = a.astype(dtype, copy=False)
    return a

Var.__array__ = _var__array__

Var.__array_priority__ = 2000

Var.__module__ = "jittor"

Var.__reduce__ = lambda self: (Var, (self.data,))

# DLPack. Var.dlpack()/dlpack_device() are the real pyjt-bound C++ methods
# (bindings/pyjt/dlpack.cc); aliased to the protocol's actual dunder names
# here rather than binding them directly, because pyjt_compiler.py treats
# any "__xxx__" @pyjt name as a CPython type slot and only recognizes a
# fixed whitelist (__init__, __repr__, __len__, __getitem__, ...) -- an
# unrecognized one is a hard compile error, not a fallback to a plain method.
Var.__dlpack__ = Var.dlpack
Var.__dlpack_device__ = Var.dlpack_device
to_dlpack = core.to_dlpack


def _dlpack_flat_span(shape, strides):
    # The minimum and maximum ELEMENT offset (relative to the DLTensor's own
    # byte_offset) reachable by any legal index into `shape` under `strides`
    # -- i.e. the inclusive [min_off, max_off] range of flat positions a
    # producer's strided view can touch. Handles negative strides (a
    # reversed/flipped view) correctly, not just the common "all strides >=
    # 0" case. Zero-length axes are excluded from both min and max: an axis
    # with shape[i]==0 contributes no actual index (0..shape[i]-1 is empty),
    # so its stride must not be allowed to inflate/deflate the span -- a
    # wholly empty tensor is aliasable (dlpack_peek) and never reaches this
    # function for exactly this reason.
    min_off = 0
    max_off = 0
    for s, st in zip(shape, strides):
        if s <= 1:
            continue
        term = st * (s - 1)
        if term < 0:
            min_off += term
        else:
            max_off += term
    return min_off, max_off


def from_dlpack(obj, *, copy=None):
    ''' Import a tensor from another array library via the DLPack protocol.
    Accepts either a raw DLPack capsule (the legacy
    torch.utils.dlpack.from_dlpack(capsule) style) or any object
    implementing __dlpack__/__dlpack_device__ (numpy/cupy ndarrays, torch
    tensors, ...), matching numpy.from_dlpack/torch.from_dlpack's own dual
    calling convention, on CPU or an accelerator device.

    A contiguous source, and a strided one with non-negative strides (a
    transposed, permuted or step-sliced torch tensor), is imported zero-copy:
    the result aliases the producer's memory, as a storage view when it is
    strided, and the producer's DLPack deleter runs once this Var's storage
    is no longer referenced. A source with a negative stride, which a Jittor
    Var cannot alias, is gathered into an independent contiguous copy.

    `copy` follows the array API: True always returns an independent copy,
    False requires an alias and raises BufferError when there can be none, and
    None (the default) aliases whenever it can.

    A CUDA producer is handed Jittor's compute stream (`__dlpack__(stream=)`),
    so its pending work is ordered before Jittor's without waiting for the
    whole device; a producer that does not take the argument is waited for.

    The returned Var is explicitly pinned to the source's physical device
    (see Var.to_device) when that device is a GPU. '''
    if copy not in (None, True, False):
        raise TypeError("from_dlpack: copy must be None, True or False")
    ordered = False
    if hasattr(obj, "__dlpack__"):
        kwargs = {"max_version": (1, 0)}
        device = getattr(obj, "__dlpack_device__", None)
        if device is not None:
            device_type, device_id = device()
            if device_type == 2:  # kDLCUDA
                kwargs["stream"] = core.dlpack_consumer_stream(ori_int(device_id))
        if copy is not None:
            kwargs["copy"] = copy
        # A producer older than the array API takes fewer keywords; drop them
        # one at a time, `copy` first, and remember what it did honour.
        capsule = None
        for drop in ((), ("copy",), ("copy", "max_version"),
                     ("copy", "max_version", "stream")):
            attempt = {k: v for k, v in kwargs.items() if k not in drop}
            try:
                capsule = obj.__dlpack__(**attempt)
            except TypeError:
                continue
            ordered = "stream" in attempt
            copied = "copy" in attempt and copy is True
            break
        if capsule is None:
            capsule = obj.__dlpack__()
            ordered = copied = False
    else:
        capsule = obj
        copied = False

    shape, strides, aliasable, read_only = core.dlpack_peek(capsule, True)
    if copy is False and read_only:
        raise BufferError(
            "from_dlpack(copy=False): cannot zero-copy alias a read-only DLPack buffer")
    if aliasable:
        result = core.from_dlpack_capsule(capsule, None, 0, ordered)
        if copy is True and not copied and not (read_only and result._storage_is_contiguous()):
            result = result.clone()
            result.sync()
        return result
    if copy is False:
        raise BufferError(
            "from_dlpack(copy=False): the tensor has negative strides %s, which a "
            "Jittor Var cannot alias" % (tuple(strides),))

    # A negative stride: import the flat element span the strides reach,
    # zero-copy, and gather the logical tensor out of it with one
    # device-side advanced-index op.
    min_off, max_off = _dlpack_flat_span(shape, strides)
    flat_len = max_off - min_off + 1
    flat = core.from_dlpack_capsule(capsule, flat_len, min_off, ordered)

    with device_scope_like(flat, prefer_reference=True):
        idx = None
        for d, st in enumerate(strides):
            if st == 0:
                continue
            term = index(shape, d, dtype="int64") * st
            idx = term if idx is None else idx + term
        if idx is None:
            # Every stride is 0 -- a fully broadcast/degenerate view where every
            # logical element aliases the same single underlying element.
            idx = zeros(shape, dtype="int64")
        else:
            idx = idx - min_off
        result = flat[idx]
    # Lazy execution would run the gather whenever the caller first reads
    # the result, by which time the producer may have reused its memory.
    # Run it now, so the copy is a copy when from_dlpack() returns.
    result.sync()
    return result

__all__ = (
    'abs_',
    'add_',
    'amp_flags',
    'arg_reduce',
    'argmax',
    'argmin',
    'array',
    'array64',
    'attrs',
    'cast',
    'clamp',
    'clamp_',
    'detach',
    'double',
    'empty',
    'erf_',
    'erfinv_',
    'fetch',
    'flatten',
    'float',
    'float_auto',
    'floor_int',
    'format',
    'from_dlpack',
    'full',
    'full_like',
    'get_len',
    'grad',
    'half',
    'int',
    'index',
    'is_var',
    'masked_fill',
    'multiply_',
    'ne',
    'new_empty',
    'new_full',
    'new_ones',
    'new_zeros',
    'norm',
    'normal',
    'ones',
    'ones_like',
    'origin_reshape',
    'origin_transpose',
    'outer',
    'permute',
    'pow',
    'rand',
    'rand_like',
    'randint',
    'randint_like',
    'randn',
    'randn_like',
    'random',
    'reshape',
    'sigmoid',
    'sigmoid_',
    'size',
    'sqr',
    'sqrt_',
    'squeeze',
    'std',
    'to_bool',
    'to_device',
    'to_dlpack',
    'to_float',
    'to_int',
    'transpose',
    'type_as',
    'unsqueeze',
    'var',
    'view',
    'vtos',
    'where',
    'zeros',
    'zeros_like',
)
