"""Family-owned Torch compatibility installer.

This module contains source moved from the former monolithic installer without
changing the compatibility semantics.
"""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from collections.abc import Mapping as _Mapping
from functools import lru_cache
from importlib import import_module as _import_module
from typing import List, Tuple, Union

import jittor as jt
import types as _types_misc
import numpy as _np

from ..functional import (
    _torch_norm_impl,
    _torch_where_select,
)
from ..grad_scaler import _GradScaler
from ..amp import (
    autocast_cache_enabled as _autocast_cache_enabled,
    autocast_configured_dtype as _autocast_configured_dtype,
    autocast_decrement_nesting,
    autocast_increment_nesting,
    autocast_is_enabled as _autocast_is_enabled,
    clear_autocast_cache,
    is_autocast_available,
    set_autocast_cache_enabled_state as _set_autocast_cache_enabled,
    set_autocast_dtype_state as _set_autocast_dtype,
    set_autocast_enabled_state as _set_autocast_enabled,
)
from ..types import (
    _dtype_to_str,
    _make_dtypes, device, dtype, make_torch_types_module,
    SymBool, SymFloat, SymInt,
)
from ..core_install_api import bind_core_install_api
from ..context import get_install_context
from ..tensor_state import _CONTEXT_CACHE
from ..generator import Generator as _Generator
from ..nested import _TorchSize
from ..fidelity import Fidelity, register_fidelity
from ...diagnostics import EXPECTED, swallowed
from ...transaction import set_flag


_LN2 = 0.6931471805599453
_INV_LN10 = 0.4342944819032518
_UNARY_MATH_FIDELITY_DETAIL = (
    "matches Torch elementwise values and preserves the input dtype for "
    "supported real tensors, including sign(NaN) == 0 as Torch 2.x returns; "
    "device, layout, dtype-keyword, and out semantics are not implemented"
)


from jittor._runtime.dispatch import backend_op

_CUDA_EAGER_UNARY = getattr(jt.core, "_cuda_eager_unary", None)
_BACKEND_UNARY_EXT = backend_op("unary_ext")


def sign(input):
    """Return -1/0/+1 elementwise, in the input's own dtype.

    Casting each comparison back to ``input.dtype`` is what keeps
    ``torch.sign(int_tensor)`` integral, the way Torch does it. The float-valued
    ``(x > 0) * 1.0 - (x < 0) * 1.0`` form this replaced returned float32 for
    every input, so the module-level function and ``Tensor.sign`` -- which came
    from a second copy in installers/tensor.py -- disagreed on integer tensors.
    """
    if _CUDA_EAGER_UNARY is not None:
        res = _CUDA_EAGER_UNARY(input, 22)
        if res is not None:
            return res
    res = _BACKEND_UNARY_EXT(input, 22, 0.0, 0.0, 0)
    if res is not None:
        return res
    from jittor._runtime.dispatch import try_dispatch
    fast = try_dispatch("math.sign", input)
    if fast is not None:
        return fast
    return (input > 0).cast(input.dtype) - (input < 0).cast(input.dtype)


def trunc(input):
    """Round toward zero elementwise."""
    if _CUDA_EAGER_UNARY is not None:
        res = _CUDA_EAGER_UNARY(input, 21)
        if res is not None:
            return res
    res = _BACKEND_UNARY_EXT(input, 21, 0.0, 0.0, 0)
    if res is not None:
        return res
    from jittor._runtime.dispatch import try_dispatch
    fast = try_dispatch("math.trunc", input)
    if fast is not None:
        return fast
    return jt.ternary(input >= 0, jt.floor(input), jt.ceil(input))


def frac(input):
    """Return the fractional part, carrying the sign of ``input``."""
    return input - trunc(input)


def exp2(input):
    """Return ``2 ** input`` elementwise."""
    if _CUDA_EAGER_UNARY is not None:
        res = _CUDA_EAGER_UNARY(input, 4)
        if res is not None:
            return res
    res = _BACKEND_UNARY_EXT(input, 4, 0.0, 0.0, 0)
    if res is not None:
        return res
    return jt.exp(input * _LN2)


def log10(input):
    """Return the base-10 logarithm elementwise."""
    return jt.log(input) * _INV_LN10


for _unary_api, _unary_impl in (
    ("torch.sign", sign),
    ("torch.trunc", trunc),
    ("torch.Tensor.frac", frac),
    ("torch.exp2", exp2),
    ("torch.log10", log10),
):
    register_fidelity(
        _unary_api, _unary_impl, Fidelity.APPROXIMATE,
        _UNARY_MATH_FIDELITY_DETAIL)
del _unary_api, _unary_impl


def _set_install_flag(ctx, name, value):
    """Record install-time flag mutations when a transaction is active."""
    set_flag(ctx.native_backend.flags, name, value, context=ctx)


def install(ctx):
    g = ctx.jittor_module
    ctx.registry.publish("torch", g)
    g.torch = g
    ctx.registry.publish("torch.torch", g)
    types_module = make_torch_types_module()
    types_module._device = device
    types_module._dtype = dtype
    types_module._size = Union[_TorchSize, List[int], Tuple[int, ...]]
    ctx.registry.publish("torch.types", types_module)

    # Escape hatch for the APIs this layer refuses to fake.  See
    # jittor/compat/stub_policy.py; JITTOR_TORCH_ALLOW_STUB=1 does the same.
    from ...stub_policy import (
        registry as _unimplemented_registry,
        approximate_registry as _approximate_registry,
    )

    bind_core_install_api(ctx)
    g.compat_unimplemented_apis = _unimplemented_registry
    g.compat_approximate_apis = _approximate_registry

    # Every failure this layer decided to continue past, on the record. The
    # handlers used to be `except Exception: pass`, so a marker that failed to
    # propagate or a dtype that failed to restore left nothing behind at all.
    # See jittor/compat/diagnostics.py; JITTOR_COMPAT_DEBUG=1 also prints them.
    from ...diagnostics import (
        records as _swallowed_records,
        counts as _swallowed_counts,
        set_debug as _set_compat_debug,
    )
    g.compat_swallowed = _swallowed_records
    g.compat_swallowed_counts = _swallowed_counts
    g.compat_debug = _set_compat_debug

    # Who owns what `torch.__version__` reports.
    #
    # `torch` IS this module, so `torch.__version__ = x` is `jittor.__version__
    # = x`: it changes the framework's own version number for every user in the
    # process. An adapter used to do exactly that (the vLLM one), which is why
    # the boundary rules now forbid a staged adapter from assigning to any
    # attribute of torch/jittor at all. The decision belongs here, in the layer
    # that knows both numbers, and it is explicit, idempotent and reversible.
    #
    # By default `torch.__version__` keeps Jittor's version (that is what this
    # module is) and the torch API level lives at `torch.__torch_version__` /
    # `torch.version.__version__`. A caller that must present the API level --
    # a library that gates features on `torch.__version__` and cannot be told
    # otherwise -- asks for it here.
    if "core_native_api" not in ctx.state:
        from types import MappingProxyType
        ctx.state["core_native_api"] = MappingProxyType({
            name: getattr(g, name, None)
            for name in ("load", "save", "where", "nonzero", "seed")
        })

    # Critical: jittor dispatches every op to CPU unless flags.use_cuda is set.
    # The accelerator (Ascend NPU via jt.compiler.has_acl, or NVIDIA GPU via
    # jt.has_cuda) is present, but use_cuda defaults to 0 -- so `import torch` +
    # model.to("cuda") (a no-op here) would silently run the ENTIRE model on CPU,
    # ~10000x slower (a 2048^3 matmul: 20s CPU vs 2ms NPU). Enable device dispatch
    # globally whenever an accelerator exists, so tensors/ops land on it by default,
    # matching what torch users expect from .cuda()/.to(device).
    try:
        # Don't force CUDA when NO device is visible at runtime: an explicit
        # empty CUDA_VISIBLE_DEVICES (e.g. a CPU-only Ray orchestrator actor,
        # num_gpus=0) means no GPU -- forcing use_cuda=1 then crashes on the
        # first CUDA op (cudaErrorNoDevice). Unset/non-empty => devices present.
        import os as _os
        _cvd = _os.environ.get("CUDA_VISIBLE_DEVICES", None)
        _no_gpu = _cvd is not None and _cvd.strip() == ""
        if (getattr(jt.compiler, "has_acl", 0) or getattr(jt, "has_cuda", 0)) and not _no_gpu:
            _set_install_flag(ctx, "use_cuda", 1)
    except EXPECTED as exc:
        swallowed("torch/installers/core.py install: import os as _os", exc)
    _DTYPE_OBJS = _make_dtypes(g)
    g.dtype = dtype
    g.device = device
    g.SymInt = SymInt
    g.SymFloat = SymFloat
    g.SymBool = SymBool
    g.GradScaler = _GradScaler        # picked up by torch.amp/torch.cuda.amp in the shim
    try:
        import jittor.nn as _jt_nn_top
        for _conv_name in ("conv1d", "conv2d", "conv3d",
                           "conv_transpose1d", "conv_transpose2d", "conv_transpose3d"):
            if not hasattr(g, _conv_name) and hasattr(_jt_nn_top, _conv_name):
                setattr(g, _conv_name, getattr(_jt_nn_top, _conv_name))
    except (AttributeError, TypeError) as exc:
        swallowed("torch/installers/core.py install: import jittor.nn as _jt_nn_top", exc)
    ctx.state["dtypes"] = _DTYPE_OBJS
    from ..frontend import make_tensor_type
    tensor_type = make_tensor_type(ctx.native_backend)
    ctx.state["Var"] = tensor_type
    g.Var = g.Tensor = tensor_type
    g.clone = tensor_type.clone


# Public misc objects have one module owner. Mutable policy and seed
# state belong to the active installation, never a captured installer closure.
_types_random = _types_misc
_seed_sentinel = object()


def _misc_context():
    return get_install_context(jt)


_FINFO_SPECIAL = {
    "bfloat16": (
        -3.3895313892515355e38,
        3.3895313892515355e38,
        0.0078125,
        1.1754943508222875e-38,
        16,
    ),
    "float8_e4m3fn": (-448.0, 448.0, 0.125, 0.015625, 8),
    "float8_e4m3fnuz": (-240.0, 240.0, 0.125, 0.0078125, 8),
    "float8_e5m2": (-57344.0, 57344.0, 0.25, 6.103515625e-05, 8),
    "float8_e5m2fnuz": (-57344.0, 57344.0, 0.25, 6.103515625e-05, 8),
    "float8_e8m0fnu": (-3.4e38, 3.4e38, 1.0, 1e-38, 8),
    "float4_e2m1fn_x2": (-6.0, 6.0, 0.5, 0.5, 4),
}

_PROMO_ORDER = [
    "bool",
    "uint8",
    "int8",
    "int16",
    "int32",
    "int64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
]

_PROMO_ROWS = {
    "bool": [
        "bool",
        "uint8",
        "int8",
        "int16",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    ],
    "uint8": [
        "uint8",
        "uint8",
        "int16",
        "int16",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    ],
    "int8": [
        "int8",
        "int16",
        "int8",
        "int16",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    ],
    "int16": [
        "int16",
        "int16",
        "int16",
        "int16",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    ],
    "int32": [
        "int32",
        "int32",
        "int32",
        "int32",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    ],
    "int64": [
        "int64",
        "int64",
        "int64",
        "int64",
        "int64",
        "int64",
        "float16",
        "bfloat16",
        "float32",
        "float64",
    ],
    "float16": [
        "float16",
        "float16",
        "float16",
        "float16",
        "float16",
        "float16",
        "float16",
        "float32",
        "float32",
        "float64",
    ],
    "bfloat16": [
        "bfloat16",
        "bfloat16",
        "bfloat16",
        "bfloat16",
        "bfloat16",
        "bfloat16",
        "float32",
        "bfloat16",
        "float32",
        "float64",
    ],
    "float32": [
        "float32",
        "float32",
        "float32",
        "float32",
        "float32",
        "float32",
        "float32",
        "float32",
        "float32",
        "float64",
    ],
    "float64": [
        "float64",
        "float64",
        "float64",
        "float64",
        "float64",
        "float64",
        "float64",
        "float64",
        "float64",
        "float64",
    ],
}

_PROMO_IDX = {n: i for i, n in enumerate(_PROMO_ORDER)}


class UntypedStorage:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def _typed_storage(self):
        return TypedStorage(wrap_storage=self)


class TypedStorage:
    def __init__(
        self, *args, wrap_storage=None, dtype=None, device=None, _internal=False, **kwargs
    ):
        ctx = _misc_context()
        g = ctx.jittor_module
        self._untyped_storage = wrap_storage
        self.dtype = dtype if dtype is not None else getattr(g, "float32", "float32")
        self.device = device
        self.args = args
        self.kwargs = kwargs

    def untyped(self):
        return self._untyped_storage


class _RandomModule(_types_random.ModuleType):
    def __call__(self, *args, **kwargs):
        ctx = _misc_context()
        _native_random_fn = ctx.state["core_misc_native_random"]
        if callable(_native_random_fn):
            return _native_random_fn(*args, **kwargs)
        raise TypeError("torch.random is not callable")


def _normalize_seed(value, *, integer=False):
    """Torch's signed-input/unsigned-state seed domain, before any mutation."""
    if integer and (not isinstance(value, int) or isinstance(value, bool)):
        if isinstance(value, (bool, float, str)):
            raise RuntimeError("manual_seed expected a long, but got %s" % type(value).__name__)
        raise TypeError("an integer is required")
    value = int(value)
    if value < -(1 << 63) or value >= (1 << 64):
        raise ValueError("Overflow when unpacking long long")
    return value & ((1 << 64) - 1)


def _manual_seed(s):
    ctx = _misc_context()
    value = _normalize_seed(s)
    # One physical owner resets CPU, accelerator defaults and callbacks. This
    # never calls the convenience API that also reseeds Python and NumPy.
    jt.core._set_seed64(value)
    ctx.state["core_misc"]["seed"] = value
    return ctx.target_namespace.default_generator


def _manual_seed_cpu(s):
    value = _normalize_seed(s, integer=True)
    jt.core.rng_manual_seed("cpu", value)
    _misc_context().state["core_misc"]["seed"] = value


def _torch_seed():
    import secrets

    value = secrets.randbits(64)
    _manual_seed(value)
    return value


def _seed(value=_seed_sentinel):
    ctx = _misc_context()
    if value is _seed_sentinel:
        return _torch_seed()
    value = int(value)
    ctx.state["core_misc"]["seed"] = value
    native_seed = ctx.state["core_native_api"]["seed"]
    if callable(native_seed):
        return native_seed(value)
    return jt.set_seed(value)


def _get_rng_state():
    """A CPU ByteTensor holding the native host engine's complete state."""
    g = _misc_context().target_namespace
    payload = jt.core.rng_state("cpu").encode("ascii")
    return g.tensor(_np.frombuffer(payload, dtype=_np.uint8).copy(),
                    dtype=g.uint8, device="cpu")


def _set_rng_state(state):
    ctx = _misc_context()
    if not isinstance(state, jt.Var):
        raise TypeError("RNG state must be a CPU ByteTensor")
    if _jittor_dtype_name(state.dtype) != "uint8" or len(state.shape) != 1:
        raise TypeError("RNG state must be a one-dimensional ByteTensor; legacy seed-only states cannot restore a stream")
    if state.device.type != "cpu":
        raise TypeError("RNG state must be a CPU ByteTensor")
    try:
        payload = state.numpy().tobytes().decode("ascii")
    except UnicodeDecodeError as error:
        raise ValueError("RNG state is not a native CPU generator snapshot") from error
    # Native validation is atomic and synchronizes pending random work before
    # restoring the host engine. Reseeding here would reset CUDA streams too.
    jt.core.set_rng_state("cpu", payload)
    ctx.state["core_misc"]["seed"] = int(jt.core.rng_initial_seed("cpu"))


class PyTorchFileReader:
    """ZIP-backed reader matching ``torch.PyTorchFileReader``."""

    def __init__(self, file_or_buffer):
        import zipfile
        self._zip = zipfile.ZipFile(file_or_buffer, "r")
        names = self._zip.namelist()
        self._all_records = list(names)
        self._prefix = ""
        if names:
            first_parts = names[0].split("/", 1)
            if len(first_parts) == 2 and all(n.startswith(first_parts[0] + "/") for n in names):
                self._prefix = first_parts[0] + "/"

    def _resolve_name(self, name):
        name = str(name)
        if name in self._zip.namelist():
            return name
        if self._prefix and (self._prefix + name) in self._zip.namelist():
            return self._prefix + name
        raise RuntimeError(f"PyTorchFileReader: record {name!r} not found in archive")

    def has_record(self, name):
        name = str(name)
        names = self._zip.namelist()
        return name in names or (bool(self._prefix) and (self._prefix + name) in names)

    def get_all_records(self):
        if self._prefix:
            plen = len(self._prefix)
            return [n[plen:] for n in self._all_records]
        return list(self._all_records)

    def get_record(self, name):
        return self._zip.read(self._resolve_name(name))

    def get_storage_from_record(self, name, numel, dtype):
        import numpy as np
        raw = self.get_record(name)
        dt_str = _dtype_to_str(dtype) if not isinstance(dtype, str) else dtype
        np_map = {
            "float32": np.float32, "float64": np.float64, "float16": np.float16,
            "bfloat16": np.uint16, "int64": np.int64, "int32": np.int32,
            "int16": np.int16, "int8": np.int8, "uint8": np.uint8,
            "bool": np.bool_, "complex64": np.complex64, "complex128": np.complex128,
        }
        np_dt = np_map.get(dt_str, np.uint8)
        n = int(numel)
        arr = np.frombuffer(raw, dtype=np_dt, count=n).copy()
        if dt_str == "bfloat16":
            u32 = arr.astype(np.uint32) << 16
            t = jt.array(u32.view(np.float32)).cast("bfloat16")
        else:
            t = jt.array(arr)
        return t.untyped_storage() if hasattr(t, "untyped_storage") else t

    def version(self):
        if self.has_record("version"):
            return int(self.get_record("version").decode("utf-8").strip())
        return 3

    def serialization_id(self):
        if self.has_record(".data/serialization_id"):
            return self.get_record(".data/serialization_id").decode("utf-8").strip()
        return ""

    def close(self):
        self._zip.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def norm(input, p="fro", dim=None, keepdim=False, dtype=None, out=None, **kw):
    return _torch_norm_impl(input, p=p, dim=dim, keepdim=keepdim, dtype=dtype)


def _is_autocast_enabled(device_type=None, *a, **k):
    return _autocast_is_enabled(device_type)


def _torch_dtype_object(name):
    """The torch dtype object for a jittor dtype name, e.g. "float16"."""
    return getattr(_misc_context().jittor_module, name, name)


def _get_autocast_dtype(device_type, *a, **k):
    """torch.get_autocast_dtype: the *configured* fast dtype for that device.

    It used to return the dtype only while a region was open and float32
    otherwise, which is not what torch answers -- torch keeps a per-device
    setting that defaults to float16 (bfloat16 on the CPU) and that
    ``set_autocast_dtype`` mutates, and transformers reads it *before*
    entering a region to decide what to cast weights to.
    """
    return _torch_dtype_object(_autocast_configured_dtype(device_type))


def set_autocast_dtype(device_type, dtype=None, *a, **k):
    """torch.set_autocast_dtype: set the fast dtype for one device type."""
    return _set_autocast_dtype(device_type, dtype)


def get_autocast_cpu_dtype(*a, **k):
    """Deprecated torch spelling of get_autocast_dtype("cpu")."""
    return _torch_dtype_object(_autocast_configured_dtype("cpu"))


def set_autocast_cpu_dtype(dtype, *a, **k):
    """Deprecated torch spelling of set_autocast_dtype("cpu", dtype)."""
    return _set_autocast_dtype("cpu", dtype)


def set_autocast_gpu_dtype(dtype, *a, **k):
    """Deprecated torch spelling of set_autocast_dtype("cuda", dtype)."""
    return _set_autocast_dtype("cuda", dtype)


def is_autocast_cpu_enabled(*a, **k):
    """Deprecated torch spelling of is_autocast_enabled("cpu")."""
    return _autocast_is_enabled("cpu")


def set_autocast_cpu_enabled(enabled, *a, **k):
    """Deprecated torch spelling of set_autocast_enabled("cpu", enabled)."""
    return _set_autocast_enabled("cpu", enabled)


def is_autocast_cache_enabled(*a, **k):
    """torch.is_autocast_cache_enabled."""
    return _autocast_cache_enabled()


def set_autocast_cache_enabled(enabled, *a, **k):
    """torch.set_autocast_cache_enabled."""
    return _set_autocast_cache_enabled(enabled)


def where(condition, input=None, other=None, *, out=None):
    if input is None and other is None:
        if isinstance(condition, jt.Var) and condition.placement_backend in (1, 2) and condition._is_view():
            from jittor._runtime.host_cache import try_host_where
            cached = try_host_where(condition)
            if cached is not None:
                return cached
        native = _misc_context().state["core_native_api"]
        native_where = native["where"]
        native_nonzero = native["nonzero"]
        if native_where is not None:
            idx = native_where(condition)
        elif native_nonzero is not None:
            idx = native_nonzero(condition)
        else:
            idx = condition.nonzero()
        if isinstance(idx, (tuple, list)):
            return tuple(idx)
        if getattr(idx, "ndim", 0) == 2:
            return tuple((idx[:, d] for d in range(idx.shape[1])))
        return (idx.reshape(-1),)
    if input is None or other is None:
        raise TypeError("torch.where expected either 1 or 3 arguments")
    return _torch_where_select(condition, input, other)


def fill(input, value):
    """Return a filled tensor while retaining Torch's autograd relationships."""
    if not isinstance(input, jt.Var):
        raise TypeError("fill(): input must be a Tensor")
    if isinstance(value, jt.Var) and value.ndim != 0:
        raise RuntimeError("fill_ only supports 0-dimension value tensor but got tensor with %s dimensions." % value.ndim)
    from jittor._core.var import device_scope_like
    with device_scope_like(input):
        if not isinstance(value, jt.Var):
            value = jt.array(value)
        value = value.cast(input.dtype)
        mask = jt.zeros_like(input).bool()
        result = _torch_where_select(mask, input, value)
        if tuple(result.shape) != tuple(input.shape):
            result = result.reshape(input.shape)
        return result


def fill_(input, value):
    """In-place form of :func:`fill`."""
    if not isinstance(input, jt.Var):
        raise TypeError("fill_(): input must be a Tensor")
    return input.fill_(value)


def bincount(input, weights=None, minlength=0):
    import operator
    from ..frontend import tensor_frontend
    if input.ndim != 1 or _jittor_dtype_name(input.dtype) not in (
            "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"):
        raise RuntimeError("bincount only supports 1-d non-negative integral inputs.")
    ml = operator.index(minlength)
    if ml < 0:
        raise RuntimeError("minlength should be >= 0")
    if weights is not None and (weights.ndim != 1 or int(weights.shape[0]) != int(input.shape[0])):
        raise RuntimeError("weights should be 1-d and have the same length as input")
    x = input.reshape(-1).int64()
    with tensor_frontend(type(input), device=input.device):
        if x.numel() == 0:
            # PyTorch returns int64 zeros for empty input even when weights are given.
            return jt.zeros((ml,), dtype=jt.int64)
        if int(x.min().item()) < 0:
            raise RuntimeError("bincount only supports 1-d non-negative integral inputs.")
        n = max(int(x.max().item()) + 1, ml)
        if weights is not None:
            wname = _jittor_dtype_name(weights.dtype)
            acc_dtype = "float32" if wname == "float32" else "float64"
            out = jt.zeros((n,), dtype=acc_dtype)
            src = weights.reshape(-1).cast(acc_dtype)
        else:
            out = jt.zeros((n,), dtype=jt.int64)
            src = jt.ones((x.shape[0],), dtype=jt.int64)
        return out.scatter_add(0, x, src)


_SEGMENT_REDUCE_OPS = {
    "sum": "sum",
    "mean": "mean",
    "prod": "prod",
    "max": "max",
    "amax": "max",
    "min": "min",
    "amin": "min",
}
_SEGMENTED_NATIVE_DTYPES = frozenset(("float32", "float16", "bfloat16", "float64"))


def _segmented_native_fn(op_name):
    return getattr(jt, "segmented_" + op_name)


def _segment_reduce_strict_index(value, label):
    import operator as _op
    if isinstance(value, bool):
        raise TypeError(f"segment_reduce(): {label} must be an integer, not bool")
    try:
        return _op.index(value)
    except TypeError as exc:
        raise TypeError(f"segment_reduce(): {label} must be an integer, got {type(value).__name__}") from exc


def _segment_reduce_validate_initial(initial):
    if initial is None:
        return None
    if (isinstance(initial, (jt.Var, complex, _np.complexfloating, _np.ndarray))
            or not isinstance(initial, (int, float, _np.number))):
        raise TypeError(
            f"segment_reduce(): initial must be a real scalar number, got {type(initial).__name__}"
        )
    return float(initial) if isinstance(initial, (float, _np.floating)) else initial


def _segment_reduce_validate_host_meta(meta_host, n_tokens, use_offsets, unsafe):
    if use_offsets:
        if len(meta_host) < 1:
            raise RuntimeError("segment_reduce(): offsets must have at least 1 element.")
        if not unsafe:
            if any(v < 0 or v > n_tokens for v in meta_host):
                raise RuntimeError(
                    "segment_reduce(): offsets must be within [0, data.size(axis)] when unsafe=False."
                )
            for idx in range(len(meta_host) - 1):
                if meta_host[idx + 1] < meta_host[idx]:
                    raise RuntimeError(
                        "segment_reduce(): offsets must be nondecreasing when unsafe=False."
                    )
            return list(meta_host)
        safe = []
        cur = 0
        for v in meta_host:
            clamped = n_tokens if v > n_tokens else (0 if v < 0 else v)
            if clamped > cur:
                cur = clamped
            safe.append(cur)
        return safe

    if len(meta_host) == 0:
        if not unsafe:
            raise RuntimeError("segment_reduce(): lengths must be non-empty when unsafe=False.")
        return [0]
    if not unsafe:
        if any(v < 0 for v in meta_host):
            raise RuntimeError("segment_reduce(): lengths contains negative value!")
        total = sum(meta_host)
        if total != n_tokens:
            raise RuntimeError(
                "segment_reduce(): Expected all rows of lengths along axis to sum to "
                "data.size(lengths.dim()-1) when !unsafe."
            )
        offsets_host = [0]
        acc = 0
        for v in meta_host:
            acc += v
            offsets_host.append(acc)
        return offsets_host

    offsets_host = [0]
    acc = 0
    for v in meta_host:
        step = n_tokens if v > n_tokens else (0 if v < 0 else v)
        acc = n_tokens if acc + step > n_tokens else acc + step
        offsets_host.append(acc)
    return offsets_host


def _segment_reduce_fallback_1d(data, op_name, meta, use_offsets, unsafe, initial):
    from jittor._core.var import device_scope_like

    n_tokens = int(data.shape[0])
    if isinstance(meta, jt.Var):
        meta_host = [int(v) for v in meta.stop_grad().numpy().reshape(-1).tolist()]
    else:
        meta_host = [_segment_reduce_strict_index(v, "offsets" if use_offsets else "lengths") for v in meta]
    offsets_host = _segment_reduce_validate_host_meta(meta_host, n_tokens, use_offsets, unsafe)
    num_segments = len(offsets_host) - 1
    if num_segments == 0:
        return data[:0]

    tail = list(data.shape[1:])
    need_grad = (not jt.flags.no_grad) and bool(data.requires_grad)
    with device_scope_like(data, prefer_reference=True):
        zero_tail = (
            data[:0].sum(dim=0).cast(data.dtype)
            if need_grad
            else jt.zeros(tail, dtype=data.dtype)
        )
        init_is_nan = False
        init_scalar = None
        if initial is not None:
            init_is_nan = bool(initial != initial)
            init_scalar = jt.array(initial, dtype=data.dtype).stop_grad()

        nan_scalar = None
        one_scalar = None
        ninf_scalar = None
        pinf_scalar = None
        is_float_data = _jittor_dtype_name(data.dtype) in _SEGMENTED_NATIVE_DTYPES
        if is_float_data:
            nan_scalar = jt.array(float("nan"), dtype=data.dtype).stop_grad()
            ninf_scalar = jt.array(float("-inf"), dtype=data.dtype).stop_grad()
            pinf_scalar = jt.array(float("inf"), dtype=data.dtype).stop_grad()
        one_scalar = jt.array(1, dtype=data.dtype).stop_grad()

        segs = []
        for seg_idx in range(num_segments):
            lo = offsets_host[seg_idx]
            hi = offsets_host[seg_idx + 1]
            length = hi - lo
            if length == 0:
                if initial is not None:
                    r = zero_tail + init_scalar
                elif op_name == "sum":
                    r = zero_tail
                elif op_name == "mean":
                    if not is_float_data:
                        raise RuntimeError("segment_reduce(): empty mean requires floating dtype")
                    r = zero_tail + nan_scalar
                elif op_name == "prod":
                    r = zero_tail + one_scalar
                elif op_name == "max":
                    if not is_float_data:
                        raise RuntimeError("segment_reduce(): empty max without initial requires floating dtype")
                    r = zero_tail + ninf_scalar
                else:
                    if not is_float_data:
                        raise RuntimeError("segment_reduce(): empty min without initial requires floating dtype")
                    r = zero_tail + pinf_scalar
            else:
                chunk = data[lo:hi]
                if op_name == "sum":
                    r = chunk.sum(dim=0)
                    if initial is not None:
                        r = r + init_scalar
                elif op_name == "mean":
                    if initial is not None:
                        r = (chunk.sum(dim=0) + init_scalar) / length
                    else:
                        r = chunk.mean(dim=0)
                elif op_name == "prod":
                    r = chunk.prod(dim=0)
                    if initial is not None:
                        r = r * init_scalar
                elif op_name in ("max", "min"):
                    r = chunk.amax(dim=0) if op_name == "max" else chunk.amin(dim=0)
                    if is_float_data:
                        # ReduceOp::grad checks equality against the winning value,
                        # which misses NaN winners (NaN != NaN). Route gradients
                        # explicitly to NaN input elements when any NaN is present.
                        nan_mask = chunk != chunk
                        has_nan = nan_mask.any(dim=0)
                        nan_cnt = nan_mask.cast(data.dtype).sum(dim=0).stop_grad()
                        zero_s = jt.array(0, dtype=data.dtype).stop_grad()
                        nan_val = jt.where(nan_mask, chunk, zero_s).sum(dim=0) / jt.maximum(nan_cnt, one_scalar)
                        r = jt.where(has_nan, nan_val, r)
                        if initial is not None:
                            if init_is_nan:
                                r = jt.where(has_nan, nan_val, zero_tail + nan_scalar)
                            elif op_name == "max":
                                r = jt.where(r < init_scalar, init_scalar, r)
                            else:
                                r = jt.where(r > init_scalar, init_scalar, r)
                    elif initial is not None:
                        if init_is_nan:
                            r = zero_tail + nan_scalar
                        elif op_name == "max":
                            r = jt.where(r < init_scalar, init_scalar, r)
                        else:
                            r = jt.where(r > init_scalar, init_scalar, r)
            segs.append(r.reshape([1] + tail))
        return jt.concat(segs, dim=0)


def _segment_reduce_native_1d(data, op_name, meta, use_offsets, unsafe):
    from jittor._core.var import device_scope_like

    n_tokens = int(data.shape[0])
    seg_fn = _segmented_native_fn(op_name)

    if not isinstance(meta, jt.Var):
        meta_host = [_segment_reduce_strict_index(v, "offsets" if use_offsets else "lengths") for v in meta]
        offsets_host = _segment_reduce_validate_host_meta(meta_host, n_tokens, use_offsets, unsafe)
        num_segments = len(offsets_host) - 1
        if num_segments == 0 or offsets_host[0] != 0 or offsets_host[-1] != n_tokens:
            packed_host = [0] + offsets_host + [n_tokens]
            slice_kind = "both"
        else:
            packed_host = offsets_host
            slice_kind = "none"
        with jt.no_grad(), device_scope_like(data, prefer_reference=True):
            packed_offsets = jt.array(packed_host, dtype="int64").stop_grad()
        out = seg_fn(data, packed_offsets)
        if slice_kind == "both":
            out = out[1:-1]
        if op_name == "mean" and num_segments > 0 and out.numel() > 0:
            empty_flags = [offsets_host[i] == offsets_host[i + 1] for i in range(num_segments)]
            if any(empty_flags):
                with jt.no_grad(), device_scope_like(data, prefer_reference=True):
                    empty = jt.array(empty_flags, dtype="bool").reshape(
                        [num_segments] + [1] * (data.ndim - 1)
                    ).stop_grad()
                    nan_fill = jt.array(float("nan"), dtype=data.dtype).stop_grad()
                out = jt.where(empty, nan_fill, out)
        return out

    if use_offsets:
        num_offsets = int(meta.shape[0])
        if num_offsets < 1:
            raise RuntimeError("segment_reduce(): offsets must have at least 1 element.")
        num_segments = num_offsets - 1
        with jt.no_grad(), device_scope_like(data, prefer_reference=True):
            off_i64 = (
                meta.stop_grad()
                if _jittor_dtype_name(meta.dtype) == "int64"
                else meta.stop_grad().cast("int64")
            )
            if not unsafe:
                bad = ((off_i64 < 0) | (off_i64 > n_tokens)).any()
                if num_segments > 0:
                    bad = bad | (off_i64[1:] < off_i64[:-1]).any()
                if bool(bad.item()):
                    raise RuntimeError(
                        "segment_reduce(): offsets must be nondecreasing and within "
                        "[0, data.size(axis)] when unsafe=False."
                    )
                safe_off = off_i64
            else:
                clamped_off = off_i64.clamp(0, n_tokens)
                safe_off = (
                    jt.associative_scan(clamped_off, dim=0, op="max")
                    if num_segments > 0
                    else clamped_off
                )
            zero_i64 = jt.zeros((1,), dtype="int64").stop_grad()
            n_i64 = jt.full((1,), n_tokens, dtype="int64").stop_grad()
            packed_offsets = jt.concat([zero_i64, safe_off, n_i64], dim=0).stop_grad()
        out = seg_fn(data, packed_offsets)[1:-1]
        if op_name == "mean" and num_segments > 0 and out.numel() > 0:
            with jt.no_grad(), device_scope_like(data, prefer_reference=True):
                empty = (safe_off[1:] == safe_off[:-1]).reshape(
                    [num_segments] + [1] * (data.ndim - 1)
                ).stop_grad()
                nan_fill = jt.array(float("nan"), dtype=data.dtype).stop_grad()
            out = jt.where(empty, nan_fill, out)
        return out

    num_segments = int(meta.shape[0])
    if num_segments == 0:
        if not unsafe:
            raise RuntimeError("segment_reduce(): lengths must be non-empty when unsafe=False.")
        with jt.no_grad(), device_scope_like(data, prefer_reference=True):
            packed_offsets = jt.array([0, 0, n_tokens], dtype="int64").stop_grad()
        return seg_fn(data, packed_offsets)[1:-1]

    with jt.no_grad(), device_scope_like(data, prefer_reference=True):
        len_i64 = (
            meta.stop_grad()
            if _jittor_dtype_name(meta.dtype) == "int64"
            else meta.stop_grad().cast("int64")
        )
        zero_i64 = jt.zeros((1,), dtype="int64").stop_grad()
        if not unsafe:
            ends = jt.associative_scan(len_i64, dim=0, op="add")
            bad = (
                ((len_i64 < 0) | (len_i64 > n_tokens) | (ends < 0)).any()
                | (ends[-1] != n_tokens)
            )
            if bool(bad.item()):
                raise RuntimeError(
                    "segment_reduce(): Expected all rows of lengths along axis to sum to "
                    "data.size(lengths.dim()-1) and be non-negative when !unsafe."
                )
            packed_offsets = jt.concat([zero_i64, ends], dim=0).stop_grad()
            drop_tail = False
        else:
            clamped_len = len_i64.clamp(0, n_tokens)
            ends = jt.associative_scan(clamped_len, dim=0, op="add")
            safe_ends = jt.associative_scan(ends.clamp(0, n_tokens), dim=0, op="max")
            n_i64 = jt.full((1,), n_tokens, dtype="int64").stop_grad()
            packed_offsets = jt.concat([zero_i64, safe_ends, n_i64], dim=0).stop_grad()
            drop_tail = True

    out = seg_fn(data, packed_offsets)
    if drop_tail:
        out = out[:-1]
    if op_name == "mean" and out.numel() > 0:
        with jt.no_grad(), device_scope_like(data, prefer_reference=True):
            if drop_tail:
                empty_1d = packed_offsets[1:-1] == packed_offsets[:-2]
            else:
                empty_1d = len_i64 == 0
            empty = empty_1d.reshape([num_segments] + [1] * (data.ndim - 1)).stop_grad()
            nan_fill = jt.array(float("nan"), dtype=data.dtype).stop_grad()
        out = jt.where(empty, nan_fill, out)
    return out


def segment_reduce(
    data,
    reduce="sum",
    *,
    lengths=None,
    indices=None,
    offsets=None,
    axis=0,
    unsafe=False,
    initial=None,
):
    from jittor._runtime.dispatch import dispatch_context

    op_name = _SEGMENT_REDUCE_OPS.get(reduce)
    if op_name is None:
        raise ValueError(f"Unsupported segment_reduce op: {reduce}")
    if indices is not None:
        raise NotImplementedError("segment_reduce(): indices is not supported")
    if offsets is None and lengths is None:
        raise RuntimeError("segment_reduce(): Either lengths or offsets must be defined.")
    if not isinstance(data, jt.Var):
        raise TypeError("segment_reduce(): data must be a Tensor")
    if not isinstance(unsafe, bool):
        raise TypeError(f"segment_reduce(): unsafe must be a bool, got {type(unsafe).__name__}")
    initial = _segment_reduce_validate_initial(initial)
    if data.ndim < 1:
        raise RuntimeError("segment_reduce(): Expected data.dim() >= 1")

    axis = _segment_reduce_strict_index(axis, "axis")
    if axis < 0:
        axis += data.ndim
    if axis < 0 or axis >= data.ndim:
        raise IndexError(
            f"segment_reduce(): axis {axis} out of range for {data.ndim}-D input"
        )

    use_offsets = offsets is not None
    meta = offsets if use_offsets else lengths
    meta_name = "offsets" if use_offsets else "lengths"

    if isinstance(meta, jt.Var):
        if _jittor_dtype_name(meta.dtype) not in ("int32", "int64"):
            raise RuntimeError(
                f"segment_reduce(): {meta_name} must have int32 or int64 dtype, "
                f"got {meta.dtype}"
            )
        data_dev = getattr(data, "device", None)
        meta_dev = getattr(meta, "device", None)
        if data_dev is not None and meta_dev is not None and data_dev != meta_dev:
            raise RuntimeError(
                f"segment_reduce(): Expected data and {meta_name} to be on the same device, "
                f"got {data_dev} and {meta_dev}."
            )
        if meta.ndim < 1:
            raise RuntimeError(
                f"segment_reduce(): Expected {meta_name} to have at least 1 dimension."
            )
        if axis != meta.ndim - 1:
            raise RuntimeError(
                f"segment_reduce(): Expected axis to be the last dimension of "
                f"{meta_name} but got {axis}."
            )
        if meta.ndim > 1:
            lead = tuple(data.shape[:axis])
            if tuple(meta.shape[:-1]) != lead:
                raise RuntimeError(
                    f"segment_reduce(): Expected leading dimensions of {meta_name} "
                    f"{tuple(meta.shape[:-1])} to match data.shape[:axis] {lead}."
                )
            batch = 1
            for s in lead:
                batch *= int(s)
            flat_data = data.reshape([batch] + list(data.shape[axis:]))
            flat_meta = meta.reshape([batch, int(meta.shape[-1])])
            kw = {"offsets": None, "lengths": None}
            rows = []
            for idx in range(batch):
                kw[meta_name] = flat_meta[idx]
                rows.append(
                    segment_reduce(
                        flat_data[idx],
                        reduce,
                        lengths=kw["lengths"],
                        offsets=kw["offsets"],
                        axis=0,
                        unsafe=unsafe,
                        initial=initial,
                    )
                )
            if use_offsets and int(meta.shape[-1]) < 1:
                raise RuntimeError("segment_reduce(): offsets must have at least 1 element.")
            if not use_offsets and int(meta.shape[-1]) == 0 and not unsafe:
                raise RuntimeError("segment_reduce(): lengths must be non-empty when unsafe=False.")
            seg_out_len = int(meta.shape[-1]) - (1 if use_offsets else 0)
            if batch == 0:
                return data.reshape(list(lead) + [seg_out_len] + list(data.shape[axis + 1 :]))
            return jt.stack(rows, dim=0).reshape(
                list(lead) + [seg_out_len] + list(data.shape[axis + 1 :])
            )
    else:
        if axis != 0:
            raise RuntimeError(
                f"segment_reduce(): Expected axis to be the last dimension of "
                f"{meta_name} but got {axis}."
            )

    backend = dispatch_context(data).backend
    native_backend_ok = (
        _jittor_dtype_name(data.dtype) in _SEGMENTED_NATIVE_DTYPES
        and (
            backend == "cpu"
            or (
                backend == "cuda"
                and not getattr(jt.compiler, "has_rocm", False)
                and not getattr(jt.compiler, "has_corex", False)
            )
        )
    )
    if native_backend_ok and op_name in ("sum", "mean", "max", "min"):
        if initial is None:
            return _segment_reduce_native_1d(data, op_name, meta, use_offsets, unsafe)
        if op_name in ("max", "min"):
            from jittor._core.var import device_scope_like

            out = _segment_reduce_native_1d(data, op_name, meta, use_offsets, unsafe)
            if out.numel() > 0:
                init_is_nan = bool(initial != initial)
                with jt.no_grad(), device_scope_like(data, prefer_reference=True):
                    init_scalar = jt.array(initial, dtype=data.dtype).stop_grad()
                if init_is_nan:
                    # Keep native SegmentedOp gradient path wherever the segment
                    # already produced NaN (winning NaN input elements), while
                    # returning NaN with zero grad for non-NaN/empty segments.
                    out = jt.where(out != out, out, init_scalar)
                elif op_name == "max":
                    out = jt.where(out < init_scalar, init_scalar, out)
                else:
                    out = jt.where(out > init_scalar, init_scalar, out)
            return out
    return _segment_reduce_fallback_1d(data, op_name, meta, use_offsets, unsafe, initial)


@lru_cache(maxsize=32)
def _numpy_finfo_fields(dtype_name):
    info = _np.finfo(_np.dtype(dtype_name))
    return (float(info.min), float(info.max), float(info.eps),
            float(info.tiny), float(info.resolution), info.bits)


class finfo:
    def __init__(self, dt):
        # A range query computes nothing: resolve the name without demanding
        # compute support, or the float8/float4 entries in _FINFO_SPECIAL are
        # unreachable and `torch.finfo(torch.float8_e4m3fn)` raises.
        ds = _dtype_to_str(dt, require_compute=False) or "float32"
        if ds in _FINFO_SPECIAL:
            mn, mx, eps, tiny, bits = _FINFO_SPECIAL[ds]
            self.min, self.max, self.eps, self.tiny, self.smallest_normal = (
                mn,
                mx,
                eps,
                tiny,
                tiny,
            )
            self.bits, self.dtype = (bits, ds)
            self.resolution = eps
            return
        self.min, self.max, self.eps, self.tiny, self.resolution, self.bits = _numpy_finfo_fields(ds)
        self.smallest_normal = self.tiny
        self.dtype = ds


class iinfo:
    def __init__(self, dt):
        # Same as finfo: an integer range query computes nothing.
        ds = _dtype_to_str(dt, require_compute=False) or "int64"
        info = _np.iinfo(_np.dtype(ds))
        self.min = int(info.min)
        self.max = int(info.max)
        self.bits = info.bits


def _promote_pair(a, b):
    if a == b:
        return a
    ia, ib = (_PROMO_IDX.get(a), _PROMO_IDX.get(b))
    if ia is not None and ib is not None:
        return _PROMO_ROWS[a][ib]
    if a.startswith("complex") or b.startswith("complex"):
        wide = "complex128" if "128" in a or "128" in b or "float64" in (a, b) else "complex64"
        return wide
    return a if ib is None else b


def promote_types(t1, t2):
    ctx = _misc_context()
    _DTYPE_OBJS = ctx.state["dtypes"]
    return _DTYPE_OBJS.get(
        _promote_pair(_dtype_to_str(t1), _dtype_to_str(t2)),
        _promote_pair(_dtype_to_str(t1), _dtype_to_str(t2)),
    )


def _category(name):
    if name == "bool":
        return 0
    if name.startswith(("int", "uint")):
        return 1
    if name.startswith("complex"):
        return 3
    return 2


def _result_type_many(*operands):
    """Torch c10 ResultTypeState across 1+ tensors/scalars; returns dtype name string."""
    tiers = [None, None, None]
    for op in operands:
        name, tier = _result_type_info(op)
        tiers[tier] = name if tiers[tier] is None else _promote_pair(tiers[tier], name)
    res = None
    for name in tiers:
        if name is None:
            continue
        if res is None:
            res = name
        elif _category(name) > _category(res):
            res = _promote_pair(res, name)
    return res or "float32"


def _promote_to_float_dtype(*operands):
    """Promote operands via Torch result_type, mapping int/bool to Torch default float dtype."""
    dn = _result_type_many(*operands)
    if dn in ("float16", "bfloat16", "float32", "float64"):
        return dn
    ctx = _misc_context()
    return _dtype_to_str(ctx.jittor_module.get_default_dtype()) or "float32"


def result_type(a, b):
    """torch's ``result_type`` for two operands.

    torch ranks operands in three tiers -- tensors with dimensions, 0-dim
    tensors, Python scalars (c10 ``ResultTypeState``: dimResult, zeroResult,
    wrappedResult). A weaker operand joins promotion only when its category
    is higher than the stronger one's; within a tier the pair promotes as
    usual. So ``half_tensor * torch.tensor(2.0)`` is half, like
    ``half_tensor * 2.0``. The 0-dim tier used to count as a full tensor:
    diffusers' schedulers multiply float16 latents by 0-dim float32 entries of
    ``alphas_cumprod``, which turned every sampling step's latents float32.
    """
    ctx = _misc_context()
    _DTYPE_OBJS = ctx.state["dtypes"]
    (na, la), (nb, lb) = (_result_type_info(a), _result_type_info(b))
    if la > lb:
        res = _promote_pair(na, nb) if _category(na) > _category(nb) else nb
    elif lb > la:
        res = _promote_pair(na, nb) if _category(nb) > _category(na) else na
    else:
        res = _promote_pair(na, nb)
    return _DTYPE_OBJS.get(res, res)


def can_cast(from_dtype, to_dtype):
    """torch's ``canCast``: three refusals by category, not by width.

    This is not numpy's "safe cast" rule. ``c10/core/ScalarType.h`` refuses
    exactly complex -> non-complex, floating -> integral, and non-bool -> bool;
    everything else is allowed, so ``can_cast(int64, int32)`` is True in torch
    and was False here, and so was every other narrowing pair. Verified
    against torch 2.13 over the whole 10x10 table.
    """
    f, t = (_dtype_to_str(from_dtype), _dtype_to_str(to_dtype))
    source, target = _category(f), _category(t)
    if source == 3 and target != 3:
        return False
    if source == 2 and target == 1:
        return False
    return not (source != 0 and target == 0)


def _write_tensor_out(out, result, op_name, inputs=()):
    """Validate and write a tensor result into an ``out=`` buffer with Torch rules."""
    ctx = _misc_context()
    jt = ctx.native_backend
    if not isinstance(out, jt.Var):
        raise TypeError(f"{op_name}(): argument 'out' must be Tensor, not {type(out).__name__}")
    if not jt.flags.no_grad and any(
        bool(getattr(t, "requires_grad", False)) for t in (out, result, *inputs)
    ):
        raise RuntimeError(
            f"{op_name}(): functions with out=... arguments don't support "
            "automatic differentiation, but one of the arguments requires grad."
        )
    check_inplace = getattr(out, "_check_inplace_autograd", None)
    if callable(check_inplace):
        check_inplace()
    res_dev = getattr(result, "device", None)
    out_dev = getattr(out, "device", None)
    if res_dev is not None and out_dev is not None and out_dev != res_dev:
        raise RuntimeError(
            f"{op_name}(): expected out on device {res_dev}, got {out_dev}"
        )
    if not can_cast(result.dtype, out.dtype):
        raise RuntimeError(
            f"result type {result.dtype} can't be cast to the desired output type {out.dtype}"
        )
    if tuple(out.shape) != tuple(result.shape):
        out.resize_(result.shape)
    out.copy_(result)
    return out


def set_default_dtype(d):
    ctx = _misc_context()
    _state = ctx.state["core_misc"]
    if not isinstance(d, dtype) or _dtype_to_str(d) not in (
        "float16",
        "bfloat16",
        "float32",
        "float64",
    ):
        raise TypeError("only floating-point types are supported as the default type")
    _state["dtype"] = d


def get_default_device():
    """Report the public device context before the persistent factory default.

    Enabling CUDA alone still leaves the default on CPU. A public
    ``with torch.device(...)`` overrides it until that context exits; internal
    input-specific allocation scopes do not constitute such an override.
    """
    ctx = _misc_context()
    g = ctx.jittor_module
    from ..types import _DEFAULT_DEVICE_CONTEXT
    # This thread-local stack contains only public torch.device contexts,
    # including meta. Preserve their full metadata, not the allocation stack.
    public_stack = getattr(_DEFAULT_DEVICE_CONTEXT, "all_stack", None)
    active = public_stack[-1] if public_stack else None
    if active is not None and active.type in ("cpu", "cuda", "npu", "meta"):
        if active.index is not None or active.type in ("cpu", "meta"):
            return g.device(active)
        # Native resolves an unindexed accelerator through a factory. Keep
        # the public request explicit so input-local construction placement
        # cannot masquerade as the default device or leak into this query.
        return g.device(g.empty((0,), device=active).device)
    from ..frontend import default_device as _recorded_default
    spelling = _recorded_default()
    if str(spelling).split(":")[0] == "cpu":
        return g.device("cpu")
    if not jt.flags.use_cuda:
        return g.device("cpu")
    try:
        index = int(jt.current_device())
    except EXPECTED as exc:
        swallowed(
            "torch/installers/core.py get_default_device: index = int(jt.current_device())",
            exc,
            "reporting cuda:0, which is wrong on any other device",
        )
        index = 0
    return g.device("cuda", index if index >= 0 else 0)


def get_device_module(device=None):
    """Return the requested runtime, defaulting to the current accelerator."""
    g = _misc_context().target_namespace
    if device is None:
        # A factory context (including cpu or meta) does not change the
        # accelerator whose streams and events are in use.
        device = g.accelerator.current_accelerator(check_available=True)
        if device is None:
            return g.cpu
    name = getattr(device, "type", None) or str(device).split(":")[0]
    if name in ("cuda", "gpu"):
        return g.cuda
    if name == "npu" and hasattr(g, "npu"):
        return g.npu
    if name == "cpu":
        return g.cpu
    raise NotImplementedError(
        "torch.get_device_module(%r): unsupported device type %r" % (device, name))


def as_strided(input, size, stride, storage_offset=None):
    """torch.as_strided -- a tensor with the requested size and strides.

    vLLM-Omni's CPU offload rebuilds a possibly strided parameter from its
    packed host buffer through this entry point. ``Tensor.as_strided``
    materializes the window with a gather, so reads are exact; the result does
    not alias ``input`` the way a real strided view does.

    The default offset is 0, not ``input.storage_offset()`` as in torch: jittor
    materializes slices, so ``input``'s own data already starts at its first
    element. Torch's default would apply the parent-relative storage offset a
    second time -- the offload passes ``gpu_weight[offset:offset+numel]`` and
    then indexed past the end of it ("index 10751 is out of bounds for
    dimension 0 with size 5376").
    """
    return input.as_strided(size, stride, storage_offset)


def empty_strided(size, stride, *, dtype=None, layout=None, device=None,
                  requires_grad=False, pin_memory=False):
    """torch.empty_strided -- a tensor with the requested size and strides.

    jittor tensors are contiguous, so `stride` cannot be honored: the result
    has `size` with contiguous strides. vLLM-Omni's offload calls this only to
    get an independent buffer and then `copy_`s into it, so the values are
    exact. A non-strided `layout` is refused rather than silently ignored.
    """
    if layout is not None and "strided" not in str(layout):
        raise NotImplementedError(
            "torch.empty_strided(layout=%r): only the strided layout exists"
            % (layout,))
    g = _misc_context().target_namespace
    return g.empty(tuple(size), dtype=dtype, device=device,
                   requires_grad=requires_grad, pin_memory=pin_memory)


def _restore_default_device_index(ctx):
    """Put back the current device an indexed default device took over."""
    state = ctx.state["core_misc"]
    saved = state.pop("default_device_saved_index", None)
    if saved is None or saved < 0:
        return
    try:
        if int(jt.current_device()) != saved:
            jt.set_device(saved)
    except EXPECTED as exc:
        swallowed("torch/installers/core.py _restore_default_device_index: "
                  "jt.set_device(%r)" % (saved,), exc,
                  "the default device's index stays current after it is cleared")


def _record_default_device(spelling):
    """Tell the tensor factories where a `device=`-less tensor belongs."""
    from ..frontend import set_default_device_spelling
    set_default_device_spelling(spelling)


def set_default_device(device=None):
    """torch.set_default_device -- now actually moves the default.

    Was `lambda *a, **k: None` while get_default_device() reported the real
    residency, so set/get openly contradicted each other: a script that set
    the default to "cuda" allocated on the CPU and was told it had not.
    Jittor's default residency is the global use_cuda flag, so this sets it.
    """
    ctx = _misc_context()
    if device is None:
        _set_install_flag(ctx, "use_cuda", 0)
        _restore_default_device_index(ctx)
        _record_default_device(None)
        return None
    if isinstance(device, str):
        name, _, raw_index = device.partition(":")
        index = int(raw_index) if raw_index.isdigit() else None
    else:
        name = getattr(device, "type", None) or str(device)
        index = getattr(device, "index", None)
        if not isinstance(index, int) or isinstance(index, bool):
            index = None
        if index is None and ":" in str(name):
            name, _, raw_index = str(name).partition(":")
            index = int(raw_index) if raw_index.isdigit() else None
    name = str(name).split(":")[0]
    if name == "cpu":
        _set_install_flag(ctx, "use_cuda", 0)
        _restore_default_device_index(ctx)
        _record_default_device('cpu')
        return None
    if name in ("cuda", "gpu", "npu"):
        if not jt.has_cuda:
            raise RuntimeError(
                "torch.set_default_device(%r): this build has no CUDA/NPU device available."
                % (device,)
            )
        _set_install_flag(ctx, "use_cuda", 1)
        if index is not None:
            # Remember what was current *before* the first indexed default, so
            # clearing the default puts it back. Without this, the index
            # leaked: `set_default_device("cuda:4")` followed by
            # `set_default_device(None)` left jittor's current device at 4, so
            # the next tensor built after CUDA came back on -- through
            # `.cuda()`, say -- landed on cuda:4 while `get_default_device()`
            # had already said "cpu". torch's default device is a separate
            # thing from `torch.cuda.current_device()` and clearing one never
            # strands the other.
            state = ctx.state["core_misc"]
            if state.get("default_device_saved_index") is None:
                try:
                    state["default_device_saved_index"] = int(jt.current_device())
                except EXPECTED as exc:
                    swallowed("torch/installers/core.py set_default_device: "
                              "state['default_device_saved_index']", exc,
                              "clearing the default will not restore the current device")
            try:
                jt.set_device(int(index))
            except (AttributeError, RuntimeError, TypeError, ValueError) as error:
                raise RuntimeError("torch.set_default_device(%r): %s" % (device, error))
        _record_default_device(name if index is None else "%s:%d" % (name, index))
        return None
    from ...stub_policy import unimplemented

    return unimplemented(
        "torch.set_default_device(%r)" % (name,),
        "silently keep the previous default device",
        "Only 'cpu' and 'cuda' defaults are supported.",
    )


def set_printoptions(precision=None, threshold=None, edgeitems=None,
                     linewidth=None, profile=None, sci_mode=None):
    """Configure NumPy-backed tensor printing options (matches torch.set_printoptions)."""
    if profile == "default":
        precision = 4 if precision is None else precision
        threshold = 1000 if threshold is None else threshold
        edgeitems = 3 if edgeitems is None else edgeitems
        linewidth = 80 if linewidth is None else linewidth
    elif profile == "short":
        precision = 2 if precision is None else precision
        threshold = 1000 if threshold is None else threshold
        edgeitems = 2 if edgeitems is None else edgeitems
        linewidth = 80 if linewidth is None else linewidth
    elif profile == "full":
        precision = 4 if precision is None else precision
        threshold = float("inf") if threshold is None else threshold
        edgeitems = 3 if edgeitems is None else edgeitems
        linewidth = 80 if linewidth is None else linewidth
    kwargs = {}
    if precision is not None:
        kwargs["precision"] = int(precision)
    if threshold is not None:
        kwargs["threshold"] = int(threshold) if threshold != float("inf") else 10**9
    if edgeitems is not None:
        kwargs["edgeitems"] = int(edgeitems)
    if linewidth is not None:
        kwargs["linewidth"] = int(linewidth)
    if sci_mode is not None:
        kwargs["suppress"] = not bool(sci_mode)
    if kwargs:
        import numpy as _np
        _np.set_printoptions(**kwargs)


def _result_type_info(x):
    ctx = _misc_context()
    g = ctx.jittor_module
    Var = ctx.state["Var"]
    _DTYPE_OBJS = ctx.state["dtypes"]
    # (dtype name, tier): 0 a tensor with dimensions (or a bare dtype),
    # 1 a 0-dim tensor, 2 a Python scalar. See `result_type`.
    # Any Var, not only the frontend's Tensor type: the binary operators pass
    # native Vars through here too, and one that fell to the fallback below
    # lost its dtype.
    if isinstance(x, (Var, jt.Var)):
        return (_dtype_to_str(x.dtype), 1 if len(x.shape) == 0 else 0)
    if isinstance(x, dtype) or (
        isinstance(x, str) and _dtype_to_str(x) in _jittor_dtype_name(_DTYPE_OBJS)
    ):
        return (_dtype_to_str(x), 0)
    if isinstance(x, bool):
        return ("bool", 2)
    if isinstance(x, int):
        return ("int64", 2)
    if isinstance(x, float):
        return (_dtype_to_str(g.get_default_dtype()) or "float32", 2)
    if isinstance(x, complex):
        return ("complex64", 2)
    return (_dtype_to_str(x) or "float32", 0)


def initial_seed():
    return int(jt.core.rng_initial_seed("cpu"))


def is_tensor(value):
    return isinstance(value, get_install_context(jt).state["Var"])


_python_is_tensor = is_tensor
if hasattr(jt.core, "_make_fast_is_tensor"):
    # The native predicate reads this module's live jt and _CONTEXT_CACHE
    # bindings and delegates misses and keyword calls to the Python owner.
    is_tensor = jt.core._make_fast_is_tensor(_import_module(__name__))


def numel(value):
    return value.numel()


def set_autocast_enabled(device_type, enabled=None, *a, **k):
    """torch.set_autocast_enabled: turn autocast on or off for one device.

    This was a registered no-op, so a script that opened its mixed-precision
    region with the setter instead of the context manager trained in float32
    while ``is_autocast_enabled()`` agreed with it. It now moves the same
    per-device state ``torch.autocast`` moves. The pre-2.4 one-argument form
    (``set_autocast_enabled(True)``) still means "cuda", as it does in torch.
    """
    if enabled is None and not isinstance(device_type, str):
        device_type, enabled = "cuda", device_type
    return _set_autocast_enabled(device_type, enabled)


def is_grad_enabled():
    return not bool(getattr(jt.flags, "no_grad", 0))


def is_inference_mode_enabled():
    fn = getattr(jt.core, "_is_inference_mode_enabled", None)
    if fn is not None:
        return bool(fn())
    return False


def _set_no_grad_flag(disabled):
    jt.flags.no_grad = 1 if disabled else 0


class _SetGradEnabled:
    """Context manager, bare toggle, and decorator matching ``torch.set_grad_enabled``."""

    def __init__(self, mode):
        self.prev = is_grad_enabled()
        self.mode = bool(mode)
        _set_no_grad_flag(not self.mode)

    def __enter__(self):
        _set_no_grad_flag(not self.mode)
        return None

    def __exit__(self, exc_type, exc_value, traceback):
        _set_no_grad_flag(not self.prev)
        return False

    def __call__(self, func):
        _set_no_grad_flag(not self.prev)
        import functools
        import inspect
        from ..grad import _ScopedGenerator

        if inspect.isgeneratorfunction(func):
            scope_factory = self.clone

            @functools.wraps(func)
            def gen_wrapped(*args, **kwargs):
                return _ScopedGenerator(func(*args, **kwargs), scope_factory)

            return gen_wrapped

        @functools.wraps(func)
        def wrapped(*args, **kwargs):
            with self.clone():
                return func(*args, **kwargs)

        return wrapped

    def clone(self):
        return _SetGradEnabled(self.mode)

    def __repr__(self):
        return f"set_grad_enabled(mode={self.mode})"


def set_grad_enabled(mode):
    return _SetGradEnabled(mode)


def get_autocast_gpu_dtype(*args, **kwargs):
    """Deprecated torch spelling of get_autocast_dtype("cuda")."""
    return _torch_dtype_object(_autocast_configured_dtype("cuda"))


def are_deterministic_algorithms_enabled():
    """Read the accelerator's own policy, not a flag kept here.

    Torch's query is answered on every device; only the CPU backend has no
    runtime knob here, so "not supported" means "not enabled" rather than an
    error. Libraries such as torchmetrics ask this unconditionally.
    """
    try:
        return bool(jt.core.backend_get_deterministic_algorithms())
    except RuntimeError as error:
        if "does not support deterministic algorithm policy" in str(error):
            return False
        raise


def is_deterministic_algorithms_warn_only_enabled():
    return False


def use_deterministic_algorithms(mode, *, warn_only=False):
    if type(mode) is not bool or type(warn_only) is not bool:
        raise TypeError("mode and warn_only must be bool")
    if warn_only:
        raise NotImplementedError(
            "Backend deterministic warn_only policy is not implemented")
    # Work already built was planned under the old policy; run it before the
    # option changes underneath it.
    jt.sync_all(True)
    try:
        jt.core.backend_set_deterministic_algorithms(mode)
    except RuntimeError as error:
        # Disabling a policy that was never available is already the state the
        # caller asked for. Enabling it must still fail loudly.
        if not mode and "does not support deterministic algorithm policy" in str(error):
            return
        raise


def is_floating_point(value):
    return "float" in _jittor_dtype_name(value.dtype)


def get_default_dtype():
    return _misc_context().state["core_misc"]["dtype"]


manual_seed = _manual_seed
seed = _seed
get_rng_state = _get_rng_state
set_rng_state = _set_rng_state
is_autocast_enabled = _is_autocast_enabled
get_autocast_dtype = _get_autocast_dtype


class DoubleStorage(TypedStorage):
    pass


class FloatStorage(TypedStorage):
    pass


class HalfStorage(TypedStorage):
    pass


class BFloat16Storage(TypedStorage):
    pass


class LongStorage(TypedStorage):
    pass


class IntStorage(TypedStorage):
    pass


class ShortStorage(TypedStorage):
    pass


class CharStorage(TypedStorage):
    pass


class ByteStorage(TypedStorage):
    pass


class BoolStorage(TypedStorage):
    pass


_STORAGE_TYPES = (
    UntypedStorage,
    TypedStorage,
    DoubleStorage,
    FloatStorage,
    HalfStorage,
    BFloat16Storage,
    LongStorage,
    IntStorage,
    ShortStorage,
    CharStorage,
    ByteStorage,
    BoolStorage,
)


def fork_rng(devices=None, enabled=True, _caller="fork_rng",
             _devices_kw="devices", device_type="cuda"):
    """torch.random.fork_rng: run a block, then put the RNG back.

    A context manager, not a function -- callers write
    `with torch.random.fork_rng(devices=[0]):`. MiniMax-H3's reference-to-video
    path uses it around its sampling, and without it the request died with
    `module 'torch.random' has no attribute 'fork_rng'`.

    `devices=None` means every visible device of `device_type`, which is what
    torch does; passing an explicit list is cheaper and is what callers that
    care do. `enabled=False` makes the whole thing a no-op, again as torch
    does, so a caller can keep one code path for both.
    """
    return _ForkRng(devices, enabled, device_type)


class _ForkRng:
    """The context manager behind :func:`fork_rng`.

    Written as a class rather than `@contextlib.contextmanager` so that the
    state is captured on `__enter__`, not when the generator object is made.
    `with fork_rng():` and `cm = fork_rng(); with cm:` then behave the same,
    which a generator-based one would not.
    """

    def __init__(self, devices, enabled, device_type):
        self._devices = devices
        self._enabled = bool(enabled)
        self._device_type = device_type
        self._cpu_state = None
        self._device_states = ()
        self._targets = ()

    def _accelerator(self):
        if self._device_type != "cuda":
            return None
        cuda = getattr(_misc_context().jittor_module, "cuda", None)
        if cuda is None or not getattr(cuda, "is_available", lambda: False)():
            return None
        return cuda

    def __enter__(self):
        if not self._enabled:
            return self
        self._cpu_state = get_rng_state()
        cuda = self._accelerator()
        if cuda is not None:
            devices = self._devices
            if devices is None:
                devices = range(int(cuda.device_count()))
            # Passed through as given, not coerced with `int()`. Callers hand
            # this whatever torch accepts -- MiniMax-H3's VAE passes
            # `[torch.device('cuda:0')]` -- and `int()` on a device object
            # raises "int() argument must be ... not 'device'". The accessors
            # below already take an index, a device or a string.
            self._targets = tuple(devices)
            self._device_states = tuple(
                cuda.get_rng_state(device) for device in self._targets)
        return self

    def __exit__(self, exc_type, exc, traceback):
        if not self._enabled:
            return False
        # Restore on the way out of a failure too: a block that raised has
        # still consumed randomness, and leaving the stream advanced would make
        # the next draw depend on whether an unrelated error happened.
        set_rng_state(self._cpu_state)
        cuda = self._accelerator()
        if cuda is not None:
            for device, state in zip(self._targets, self._device_states):
                cuda.set_rng_state(state, device)
        return False


_MISC_DEFAULTS = {
    "manual_seed": manual_seed,
    "initial_seed": initial_seed,
    "seed": seed,
    "get_rng_state": get_rng_state,
    "set_rng_state": set_rng_state,
    "fork_rng": fork_rng,
    "default_generator": _Generator._from_global_cpu(),
    "is_tensor": is_tensor,
    "numel": numel,
    "PyTorchFileReader": PyTorchFileReader,
    "norm": norm,
    "where": where,
    "fill": fill,
    "fill_": fill_,
    "bincount": bincount,
    "segment_reduce": segment_reduce,
    "is_autocast_enabled": is_autocast_enabled,
    "set_autocast_enabled": set_autocast_enabled,
    "is_grad_enabled": is_grad_enabled,
    "is_inference_mode_enabled": is_inference_mode_enabled,
    "set_grad_enabled": set_grad_enabled,
    "get_autocast_dtype": get_autocast_dtype,
    "set_autocast_dtype": set_autocast_dtype,
    "get_autocast_gpu_dtype": get_autocast_gpu_dtype,
    "set_autocast_gpu_dtype": set_autocast_gpu_dtype,
    "get_autocast_cpu_dtype": get_autocast_cpu_dtype,
    "set_autocast_cpu_dtype": set_autocast_cpu_dtype,
    "is_autocast_cpu_enabled": is_autocast_cpu_enabled,
    "set_autocast_cpu_enabled": set_autocast_cpu_enabled,
    "is_autocast_cache_enabled": is_autocast_cache_enabled,
    "set_autocast_cache_enabled": set_autocast_cache_enabled,
    "clear_autocast_cache": clear_autocast_cache,
    "autocast_increment_nesting": autocast_increment_nesting,
    "autocast_decrement_nesting": autocast_decrement_nesting,
    "is_autocast_available": is_autocast_available,
    "are_deterministic_algorithms_enabled": are_deterministic_algorithms_enabled,
    "is_deterministic_algorithms_warn_only_enabled": is_deterministic_algorithms_warn_only_enabled,
    "use_deterministic_algorithms": use_deterministic_algorithms,
    "is_floating_point": is_floating_point,
    "finfo": finfo,
    "iinfo": iinfo,
    "promote_types": promote_types,
    "result_type": result_type,
    "can_cast": can_cast,
    "get_default_dtype": get_default_dtype,
    "set_default_dtype": set_default_dtype,
    "get_default_device": get_default_device,
    "set_default_device": set_default_device,
    "get_device_module": get_device_module,
    "as_strided": as_strided,
    "empty_strided": empty_strided,
    "set_printoptions": set_printoptions,
}
_MISC_DETAILS = {
    "PyTorchFileReader": "ZIP-backed archive reader supporting get_record, has_record, get_all_records, and get_storage_from_record",
    "is_autocast_enabled": "per-device-type autocast flag; the no-argument form answers for cuda as torch's does",
    "set_autocast_enabled": "moves the same per-device autocast state torch.autocast moves; one amp register serves every device type",
    "get_autocast_dtype": "the configured per-device fast dtype, answered whether or not a region is open",
    "set_autocast_dtype": "records the per-device fast dtype; a dtype jittor cannot express is refused rather than ignored",
    "get_autocast_gpu_dtype": "deprecated spelling of get_autocast_dtype('cuda')",
    "set_autocast_gpu_dtype": "deprecated spelling of set_autocast_dtype('cuda', dtype)",
    "get_autocast_cpu_dtype": "deprecated spelling of get_autocast_dtype('cpu')",
    "set_autocast_cpu_dtype": "deprecated spelling of set_autocast_dtype('cpu', dtype)",
    "is_autocast_cpu_enabled": "deprecated spelling of is_autocast_enabled('cpu')",
    "set_autocast_cpu_enabled": "deprecated spelling of set_autocast_enabled('cpu', enabled)",
    "is_autocast_cache_enabled": "the recorded preference; jittor casts an operand per operator and has no weight cast cache",
    "set_autocast_cache_enabled": "records the preference; there is no weight cast cache to enable, so disabling it is exact and enabling it asks for an absent optimisation",
    "clear_autocast_cache": "jittor keeps no cached weight casts, so the postcondition already holds",
    "autocast_increment_nesting": "real thread-local nesting depth, as torch's counter",
    "autocast_decrement_nesting": "real thread-local nesting depth, as torch's counter",
    "use_deterministic_algorithms": "sets the accelerator runtime's own deterministic option; warn_only is refused",
    "get_rng_state": "versioned native CPU generator snapshot in a CPU ByteTensor; bytes are not portable to PyTorch",
    "set_rng_state": "restores the native CPU generator seed and exact stream position; foreign or legacy seed-only states are refused",
    "norm": "existing Torch norm adapter; out and extra keyword semantics are not implemented",
    "where": "existing one- or three-argument selection; out is not implemented",
    "fill": "out-of-place fill with scalar value and input/value autograd; device and dtype edge cases remain under validation",
    "fill_": "in-place tensor fill; inherits Tensor.fill_ device and autograd limitations",
    "bincount": "native scatter-add implementation; existing flatten/minlength behavior retained",
    "segment_reduce": "lengths/offsets reductions with axis, unsafe, and initial; CPU/CUDA float sum/mean/max/min (and float max/min with initial) lower to native SegmentedOp (FP32 accumulation for FP16/BF16, equal tie-splitting for both positive and negative extrema gradients); initial is applied after segment reduction (matching CUDA overflow ordering); non-empty integer data and Python list/tuple metadata are retained as compatibility extensions; indices and second-order gradients are not implemented",
    "finfo": "NumPy limits plus declared metadata-only low-precision specs; this does not enable their computation",
    "iinfo": "NumPy integer-limit metadata for supported dtype names",
    "is_autocast_available": "answers for the backends this build can run -- cpu and cuda always, npu when ACL is built -- so it is False for the xpu/mps/xla/ipu/mtia device types torch answers True for",
    "are_deterministic_algorithms_enabled": "reads the accelerator runtime's own deterministic option",
    "as_strided": "gather-based view; reads are exact but the result does not alias the input storage",
    "empty_strided": "contiguous allocation; the requested strides are not honored",
    "set_printoptions": "delegates precision, threshold, edgeitems, linewidth, profile, and sci_mode to NumPy print options",
}


class _MiscBindings(_Mapping):
    """The published family, including native replacements in this installation."""

    def __iter__(self):
        return iter(_MISC_DEFAULTS)

    def __len__(self):
        return len(_MISC_DEFAULTS)

    def __getitem__(self, name):
        return self.resolve(name, get_install_context(jt, required=False))

    @staticmethod
    def resolve(name, ctx):
        default = _MISC_DEFAULTS[name]
        if ctx is None:
            return default
        return ctx.state.get("published_torch_functions", {}).get(name, default)


_MISC_BINDINGS = _MiscBindings()
for _name, _implementation in _MISC_DEFAULTS.items():
    _level = (
        Fidelity.UNIMPLEMENTED
        if _name == "use_deterministic_algorithms"
        else Fidelity.APPROXIMATE
    )
    register_fidelity(
        "torch." + _name,
        _implementation,
        _level,
        _MISC_DETAILS.get(
            _name, "existing Jittor compatibility behavior; not a claim of complete Torch parity"
        ),
    )
for _storage in _STORAGE_TYPES:
    register_fidelity(
        "torch." + _storage.__name__,
        _storage,
        Fidelity.APPROXIMATE,
        "metadata carrier only; no byte-storage allocation or tensor-storage semantics",
    )
    register_fidelity(
        "torch.storage." + _storage.__name__,
        _storage,
        Fidelity.APPROXIMATE,
        "metadata carrier only; no byte-storage allocation or tensor-storage semantics",
    )
for _name, _implementation in (
    ("manual_seed", manual_seed),
    ("initial_seed", initial_seed),
    ("seed", _torch_seed),
    ("get_rng_state", get_rng_state),
    ("set_rng_state", set_rng_state),
    ("fork_rng", fork_rng),
):
    register_fidelity(
        "torch.random." + _name,
        _implementation,
        Fidelity.APPROXIMATE,
        _MISC_DETAILS.get(
            _name, "existing Jittor compatibility behavior; not a claim of complete Torch parity"
        ),
    )
register_fidelity(
    "torch.Tensor.bincount", bincount, Fidelity.APPROXIMATE, _MISC_DETAILS["bincount"]
)
del _name, _implementation, _level, _storage


class _PrintOptions:
    precision = 4
    threshold = 1000
    edgeitems = 3
    linewidth = 80
    sci_mode = None


def _default_tensor_str(tensor, indent=0):
    return str(tensor)


def install_misc(ctx):
    """Bind stable misc objects and initialize their per-installation state."""
    modules = ctx.registry.module_map
    owner = ctx.jittor_module
    var_type = ctx.state["Var"]
    ctx.state.setdefault("core_misc", {"dtype": getattr(owner, "float32", "float32")})
    ctx.state.setdefault("core_misc_native_random", getattr(owner, "random", None))
    storage = modules.get("torch.storage")
    if storage is None:
        storage = modules["torch.storage"] = _types_misc.ModuleType("torch.storage")
    for storage_type in _STORAGE_TYPES:
        setattr(storage, storage_type.__name__, storage_type)
        setattr(owner, storage_type.__name__, storage_type)
    owner.storage = storage
    random = modules.get("torch.random")
    if not isinstance(random, _RandomModule):
        random = modules["torch.random"] = _RandomModule("torch.random")
    for name in ("manual_seed", "initial_seed", "get_rng_state",
                 "set_rng_state", "fork_rng", "default_generator"):
        setattr(random, name, _MISC_DEFAULTS[name])
    random.seed = _torch_seed
    owner.random = random
    for name in _MISC_BINDINGS:
        setattr(owner, name, _MISC_BINDINGS.resolve(name, ctx))
    var_type.bincount = bincount
    owner.Tensor.bincount = bincount
    for name, implementation in (
        ("exp2", exp2),
        ("log10", log10),
        ("sign", sign),
        ("trunc", trunc),
    ):
        setattr(owner, name, implementation)
        setattr(var_type, name, implementation)
    var_type.frac = frac
    tensor_str = modules.get("torch._tensor_str")
    if tensor_str is None:
        tensor_str = modules["torch._tensor_str"] = _types_misc.ModuleType("torch._tensor_str")
        tensor_str.PRINT_OPTS = _PrintOptions()
        tensor_str._tensor_str = _default_tensor_str
    owner._tensor_str = tensor_str
