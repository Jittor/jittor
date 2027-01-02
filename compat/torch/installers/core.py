"""Family-owned Torch compatibility installer.

This module contains source moved from the former monolithic installer without
changing the compatibility semantics.
"""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name, var_dtype_name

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
from ..dtype_metadata import _torch_scalar_type_name
from ..types import (
    _argument_type_name, _dtype_arg, _dtype_to_str,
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
from .._tf_fast import maybe_dispatch_unary_tf

_BACKEND_UNARY_EXT = backend_op("unary_ext")


def _sign_raw(input):
    from jittor._runtime.dispatch import try_dispatch
    fast = try_dispatch("math.sign", input)
    if fast is not None:
        return fast
    return (input > 0).cast(input.dtype) - (input < 0).cast(input.dtype)


def _trunc_raw(input):
    from jittor._runtime.dispatch import try_dispatch
    fast = try_dispatch("math.trunc", input)
    if fast is not None:
        return fast
    return jt.ternary(input >= 0, jt.floor(input), jt.ceil(input))


def _zero_grad_like(grad_out):
    from jittor._core.var import device_scope_like
    with device_scope_like(grad_out, prefer_reference=True):
        out = jt.zeros(tuple(grad_out.shape), dtype=grad_out.dtype)
    out.stop_grad()
    if getattr(grad_out, "_is_meta", False):
        out._is_meta = True
    return out


class _Sign(jt.Function):
    """Differentiable sign preserving ``SignBackward0`` with zero gradient."""

    def execute(self, x):
        with jt.no_grad():
            res = _sign_raw(x)
        out = res.detach()
        out.start_grad()
        return out

    def grad(self, grad_out):
        return _zero_grad_like(grad_out)


class _Trunc(jt.Function):
    """Differentiable trunc preserving ``TruncBackward0`` with zero gradient."""

    def execute(self, x):
        with jt.no_grad():
            res = _trunc_raw(x)
        out = res.detach()
        out.start_grad()
        return out

    def grad(self, grad_out):
        return _zero_grad_like(grad_out)


def _sign_impl(input):
    res = _BACKEND_UNARY_EXT(input, 22, 0.0, 0.0, 0)
    if res is not None:
        if not jt.flags.no_grad and isinstance(res, jt.Var) and res.requires_grad:
            res.__dict__["_torch_released_grad_fn_name"] = (int(res.id), "unary.sign")
        return res
    if not jt.flags.no_grad and isinstance(input, jt.Var) and input.requires_grad:
        from ..frontend import tensor_frontend
        from ..tensor_state import compatibility_owner
        with tensor_frontend(compatibility_owner(jt).Var, like=input, default_placement=False):
            out = _Sign()(input)
        out.__dict__["_torch_released_grad_fn_name"] = (int(out.id), "fn:_Sign")
        return out
    return _sign_raw(input)


def _trunc_impl(input):
    res = _BACKEND_UNARY_EXT(input, 21, 0.0, 0.0, 0)
    if res is not None:
        if not jt.flags.no_grad and isinstance(res, jt.Var) and res.requires_grad:
            res.__dict__["_torch_released_grad_fn_name"] = (int(res.id), "unary.trunc")
        return res
    if not jt.flags.no_grad and isinstance(input, jt.Var) and input.requires_grad:
        from ..frontend import tensor_frontend
        from ..tensor_state import compatibility_owner
        with tensor_frontend(compatibility_owner(jt).Var, like=input, default_placement=False):
            out = _Trunc()(input)
        out.__dict__["_torch_released_grad_fn_name"] = (int(out.id), "fn:_Trunc")
        return out
    return _trunc_raw(input)


def sign(input):
    """Return -1/0/+1 elementwise, in the input's own dtype.

    Casting each comparison back to ``input.dtype`` is what keeps
    ``torch.sign(int_tensor)`` integral, the way Torch does it. The float-valued
    ``(x > 0) * 1.0 - (x < 0) * 1.0`` form this replaced returned float32 for
    every input, so the module-level function and ``Tensor.sign`` -- which came
    from a second copy in installers/tensor.py -- disagreed on integer tensors.
    """
    handled, res = maybe_dispatch_unary_tf(sign, input, op_name="sign")
    if handled:
        return res
    return _sign_impl(input)


def trunc(input):
    """Round toward zero elementwise."""
    handled, res = maybe_dispatch_unary_tf(trunc, input, op_name="trunc")
    if handled:
        return res
    return _trunc_impl(input)


from .compat_final_batch45 import frac, frac_, frac_inplace, gradient, tensor_frac, tensor_frac_


def exp2(input):
    """Return ``2 ** input`` elementwise."""
    handled, res = maybe_dispatch_unary_tf(exp2, input, op_name="exp2")
    if handled:
        return res
    res = _BACKEND_UNARY_EXT(input, 4, 0.0, 0.0, 0)
    if res is not None:
        return res
    return jt.exp(input * _LN2)


def log10(input):
    """Return the base-10 logarithm elementwise."""
    handled, res = maybe_dispatch_unary_tf(log10, input, op_name="log10")
    if handled:
        return res
    return jt.log(input) * _INV_LN10


for _unary_api, _unary_impl in (
    ("torch.sign", sign), ("torch.trunc", trunc),
    ("torch.frac", frac), ("torch.frac_", frac_),
    ("torch.Tensor.frac", tensor_frac), ("torch.Tensor.frac_", tensor_frac_),
    ("torch.gradient", gradient),
    ("torch.exp2", exp2), ("torch.log10", log10),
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


_STORAGE_ITEMSIZE = {
    "bool": 1, "uint8": 1, "int8": 1,
    "int16": 2, "uint16": 2, "float16": 2, "bfloat16": 2,
    "int32": 4, "uint32": 4, "float32": 4,
    "int64": 8, "uint64": 8, "float64": 8, "complex64": 8,
    "complex128": 16,
}


def _storage_root_var(v):
    cur = v
    seen = set()
    while isinstance(cur, jt.Var) and id(cur) not in seen:
        seen.add(id(cur))
        phys_fn = getattr(cur, "_storage_view_is_physical", None)
        if callable(phys_fn) and not bool(phys_fn()):
            break
        base_fn = getattr(cur, "_storage_view_base_object", None) or getattr(cur, "_view_base_object", None)
        base = base_fn() if callable(base_fn) else None
        if base is None or base is cur:
            break
        cur = base
    return cur


def _storage_flat_var(v):
    cur = _storage_root_var(v)
    flat_fn = getattr(cur, "_storage_flat_view", None)
    if callable(flat_fn):
        from ..frontend import tensor_frontend
        with tensor_frontend(type(cur), like=cur):
            return flat_fn()
    return cur


def _storage_argument_name(value):
    if isinstance(value, (TypedStorage, UntypedStorage)):
        return "torch.storage." + type(value).__name__
    return _argument_type_name(value)


def _check_storage_source(source):
    if not isinstance(source, (TypedStorage, UntypedStorage)):
        raise TypeError("copy_(): argument 'src' (position 1) must be torch.Storage, "
                        f"not {_argument_type_name(source)}")


class UntypedStorage:
    def __init__(self, *args, _var=None, device=None, **kwargs):
        self.args = args
        self.kwargs = kwargs
        ctx = _misc_context()
        target = ctx.target_namespace
        if _var is not None:
            self._var = _var
        elif len(args) == 0:
            self._var = target.empty((0,), dtype=target.uint8, device=device or "cpu")
        elif len(args) == 1 and isinstance(args[0], int) and not isinstance(args[0], bool):
            self._var = target.zeros((int(args[0]),), dtype=target.uint8, device=device or "cpu")
        elif len(args) == 1:
            seq = list(args[0])
            self._var = target.tensor(seq, dtype=target.uint8, device=device or "cpu")
        else:
            self._var = target.empty((0,), dtype=target.uint8, device=device or "cpu")

    def _root_var(self):
        return _storage_root_var(self._var)

    def _flat_var(self):
        return _storage_flat_var(self._var)

    def _byte_view(self):
        ctx = _misc_context()
        target = ctx.target_namespace
        nb = self.nbytes()
        if nb == 0:
            return target.empty((0,), dtype=target.uint8, device=self.device)
        flat = self._flat_var()
        dt_name = _dtype_to_str(flat.dtype)
        if dt_name == "uint8" and int(flat.numel()) >= nb:
            view = flat
            if hasattr(self, "_slice_offset"):
                view = view.as_strided((int(self._slice_length),),
                                       (int(self._slice_step),), int(self._slice_offset))
            return view
        from ..frontend import tensor_frontend
        with tensor_frontend(target.Tensor, like=flat):
            # Complex storage must expose real/imaginary lanes before the
            # reinterpret kernel can legally produce raw bytes.
            dt_name = _dtype_to_str(flat.dtype)
            if dt_name == "complex64":
                flat = jt.reinterpret_view(flat, (int(flat.numel()), 2), "float32")
            elif dt_name == "complex128":
                flat = jt.reinterpret_view(flat, (int(flat.numel()), 2), "float64")
            view = jt.reinterpret_view(flat, (nb,), "uint8")
            if hasattr(self, "_slice_offset"):
                view = view.as_strided((int(self._slice_length),),
                                       (int(self._slice_step),), int(self._slice_offset))
            return view

    def nbytes(self):
        if getattr(self._var, "_is_meta", False):
            return int(self._var.numel()) * _STORAGE_ITEMSIZE.get(_dtype_to_str(self._var.dtype), 1)
        if hasattr(self, "_slice_length"):
            return int(self._slice_length)
        return int(self._var._physical_storage_nbytes())

    def size(self):
        return self.nbytes()

    def __len__(self):
        return self.nbytes()

    def element_size(self):
        return 1

    def data_ptr(self):
        if getattr(self._var, "_is_meta", False) or self.nbytes() == 0:
            return 0
        jt.graph_replay_barrier("UntypedStorage.data_ptr exposes storage to an external consumer")
        root = self._root_var()
        dsize = _STORAGE_ITEMSIZE.get(_dtype_to_str(root.dtype), 4)
        pointer = int(root._storage_address) - int(root._storage_offset()) * dsize
        if hasattr(self, "_slice_offset"):
            pointer += int(self._slice_offset)
        return pointer

    @property
    def device(self):
        return self._var.device

    def untyped(self):
        return self

    def _typed_storage(self):
        return TypedStorage(wrap_storage=self)

    def tolist(self):
        bv = self._byte_view()
        if int(bv.numel()) == 0:
            return []
        return [int(x) for x in bv._jt_host_numpy().reshape(-1).tolist()]

    def __getitem__(self, idx):
        bv = self._byte_view()
        if isinstance(idx, slice):
            start, stop, step = idx.indices(int(bv.numel()))
            length = max(0, (stop - start + (step - 1)) // step) if step > 0 else 0
            out = UntypedStorage(_var=self._var)
            out._slice_offset = int(getattr(self, "_slice_offset", 0)) + start * int(getattr(self, "_slice_step", 1))
            out._slice_step = int(getattr(self, "_slice_step", 1)) * step
            out._slice_length = length
            return out
        res = bv[idx]
        if isinstance(idx, int) and not isinstance(idx, bool):
            return int(res.item())
        return UntypedStorage(_var=res)

    def __setitem__(self, idx, value):
        if not isinstance(value, int):
            raise RuntimeError("can only set storage content with a int types, "
                               f"but got {_storage_argument_name(value)} instead")
        self._byte_view()[idx] = value

    def fill_(self, value):
        bv = self._byte_view()
        if int(bv.numel()) > 0:
            bv.fill_(int(value) & 0xFF)
        return self

    def copy_(self, source, non_blocking=False):
        del non_blocking
        _check_storage_source(source)
        src_bv = source._byte_view() if isinstance(source, UntypedStorage) else source.untyped()._byte_view()
        self._byte_view().copy_(src_bv)
        return self

    def clone(self):
        return UntypedStorage(_var=self._byte_view().clone())

    def resize_(self, size):
        ctx = _misc_context()
        target = ctx.target_namespace
        new_n = int(size)
        if new_n < 0:
            raise RuntimeError("[enforce fail at alloc_cpu.cpp:98] ((ptrdiff_t)nbytes) >= 0. "
                               "alloc_cpu() seems to have been called with negative number: "
                               f"{new_n % (1 << 64)}")
        old_bv = self._byte_view()
        new_bv = target.zeros((new_n,), dtype=target.uint8, device=self.device)
        keep = min(int(old_bv.numel()), new_n)
        if keep > 0:
            new_bv[:keep].copy_(old_bv[:keep])
        self._var = new_bv
        return self

    def is_shared(self):
        if getattr(self, "_file_shared", False):
            return True
        return bool(self._root_var().is_shared())

    def share_memory_(self):
        self._root_var().share_memory_()
        return self

    def is_pinned(self):
        return bool(self._root_var().is_pinned())

    def cpu(self):
        if str(self.device) == "cpu":
            return self
        return UntypedStorage(_var=self._byte_view().cpu())

    def cuda(self, device=None, non_blocking=False):
        return UntypedStorage(_var=self._byte_view().cuda(device=device, non_blocking=non_blocking))

    def to(self, *args, **kwargs):
        return UntypedStorage(_var=self._byte_view().to(*args, **kwargs))

    @classmethod
    def from_buffer(cls, buffer, byte_order="native", count=-1, offset=0, *, dtype=None):
        import numpy as _np
        ctx = _misc_context()
        target = ctx.target_namespace
        if dtype is None:
            raise RuntimeError("argument 'dtype' cannot be None")
        if byte_order not in ("native", "little", "big"):
            raise ValueError(
                "invalid byte_order %r (expected 'big', 'little', or 'native')" % byte_order
            )
        dt_str = _dtype_to_str(dtype)
        itemsize = _STORAGE_ITEMSIZE.get(dt_str, 1)
        byte_cnt = -1 if int(count) < 0 else int(count) * itemsize
        raw = _np.frombuffer(buffer, dtype=_np.uint8, count=byte_cnt, offset=int(offset)).copy()
        if byte_order not in ("native", "little" if _np.little_endian else "big") and itemsize > 1:
            raw = raw.reshape(-1, itemsize)[:, ::-1].reshape(-1).copy()
        t = target.tensor(raw, dtype=target.uint8)
        return cls(_var=t)

    @classmethod
    def from_file(cls, filename, shared=False, nbytes=0):
        import os as _os
        import numpy as _np
        ctx = _misc_context()
        target = ctx.target_namespace
        path = _os.fspath(filename)
        nb = int(nbytes)
        if nb < 0:
            raise RuntimeError("from_file: size must be non-negative")
        if nb == 0:
            value = cls(_var=target.empty((0,), dtype=target.uint8, device="cpu"))
            value.filename = path if shared else None
            value._file_shared = bool(shared)
            return value
        flags = _os.O_RDWR | _os.O_CREAT if shared else _os.O_RDONLY
        mode = "r+" if shared else "c"
        try:
            with _os.fdopen(_os.open(path, flags, 0o666), "r+b" if shared else "rb") as fh:
                file_bytes = _os.fstat(fh.fileno()).st_size
                if file_bytes < nb:
                    if not shared:
                        raise RuntimeError(
                            "file %s size %d is smaller than the required mapping size %d"
                            % (path, file_bytes, nb)
                        )
                    fh.truncate(nb)
                mapped = _np.memmap(fh, dtype=_np.uint8, mode=mode, shape=(nb,))
        except OSError as exc:
            raise RuntimeError("unable to map file %s: %s" % (path, exc)) from exc
        value = cls(_var=target.from_numpy(_np.asarray(mapped)))
        value.filename = path if shared else None
        value._file_shared = bool(shared)
        value._file_memmap = mapped
        return value


class TypedStorage:
    def __init__(
        self, *args, wrap_storage=None, dtype=None, device=None, _internal=False, _var=None, **kwargs
    ):
        del _internal
        ctx = _misc_context()
        target = ctx.target_namespace
        if _var is not None:
            self._untyped_storage = UntypedStorage(_var=_var)
            self.dtype = _var.dtype if dtype is None else dtype
        elif wrap_storage is not None:
            self._untyped_storage = wrap_storage if isinstance(wrap_storage, UntypedStorage) else UntypedStorage(_var=getattr(wrap_storage, "_var", None))
            self.dtype = dtype if dtype is not None else getattr(target, "float32")
        else:
            self.dtype = dtype if dtype is not None else getattr(target, "float32")
            if len(args) == 0:
                t = target.empty((0,), dtype=self.dtype, device=device or "cpu")
            elif len(args) == 1 and isinstance(args[0], int) and not isinstance(args[0], bool):
                t = target.zeros((int(args[0]),), dtype=self.dtype, device=device or "cpu")
            elif len(args) == 1 and isinstance(args[0], UntypedStorage):
                self._untyped_storage = args[0]
                self.args = args
                self.kwargs = kwargs
                return
            elif len(args) == 1:
                t = target.tensor(list(args[0]), dtype=self.dtype, device=device or "cpu")
            else:
                t = target.empty((0,), dtype=self.dtype, device=device or "cpu")
            self._untyped_storage = UntypedStorage(_var=t)
        self.args = args
        self.kwargs = kwargs

    @property
    def device(self):
        return self._untyped_storage.device

    @property
    def filename(self):
        return getattr(self._untyped_storage, "filename", None)

    @filename.setter
    def filename(self, value):
        self._untyped_storage.filename = value

    def untyped(self):
        return self._untyped_storage

    def _untyped(self):
        return self._untyped_storage

    def element_size(self):
        return _STORAGE_ITEMSIZE.get(_dtype_to_str(self.dtype), 4)

    def nbytes(self):
        return self._untyped_storage.nbytes()

    def size(self):
        return self.nbytes() // self.element_size()

    def __len__(self):
        return self.size()

    def data_ptr(self):
        return self._untyped_storage.data_ptr()

    def _typed_view(self):
        ctx = _misc_context()
        target = ctx.target_namespace
        cnt = self.size()
        if cnt == 0:
            return target.empty((0,), dtype=self.dtype, device=self.device)
        flat = self._untyped_storage._flat_var()
        dt_str = _dtype_to_str(self.dtype)
        if _dtype_to_str(flat.dtype) == dt_str and int(flat.numel()) == cnt:
            return flat
        bv = self._untyped_storage._byte_view()
        used_bytes = cnt * self.element_size()
        if int(bv.numel()) != used_bytes:
            bv = bv[:used_bytes]
        from ..frontend import tensor_frontend
        with tensor_frontend(target.Tensor, like=bv):
            return jt.reinterpret_view(bv, (cnt,), dt_str)

    def tolist(self):
        tv = self._typed_view()
        if int(tv.numel()) == 0:
            return []
        return tv._jt_host_numpy().reshape(-1).tolist()

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            raise RuntimeError("slices are only supported in UntypedStorage.__getitem__")
        tv = self._typed_view()
        res = tv[idx]
        if isinstance(idx, int) and not isinstance(idx, bool):
            return res.item()
        return TypedStorage(_var=res.clone(), dtype=self.dtype)

    def __setitem__(self, idx, value):
        if isinstance(value, (TypedStorage, UntypedStorage)):
            raise RuntimeError(f"cannot set item with value type <class '{_storage_argument_name(value)}'>")
        self._typed_view()[idx] = value

    def fill_(self, value):
        tv = self._typed_view()
        if int(tv.numel()) > 0:
            tv.fill_(value)
        return self

    def copy_(self, source, non_blocking=False):
        del non_blocking
        _check_storage_source(source)
        src_tv = source._typed_view() if isinstance(source, TypedStorage) else TypedStorage(wrap_storage=source, dtype=self.dtype)._typed_view()
        self._typed_view().copy_(src_tv)
        return self

    def resize_(self, size):
        self._untyped_storage.resize_(int(size) * self.element_size())
        return self

    def clone(self):
        return TypedStorage(wrap_storage=self._untyped_storage.clone(), dtype=self.dtype)

    def is_shared(self):
        return self._untyped_storage.is_shared()

    def share_memory_(self):
        self._untyped_storage.share_memory_()
        return self

    def is_pinned(self):
        return self._untyped_storage.is_pinned()

    def cpu(self):
        return TypedStorage(wrap_storage=self._untyped_storage.cpu(), dtype=self.dtype)

    def cuda(self, device=None, non_blocking=False):
        return TypedStorage(wrap_storage=self._untyped_storage.cuda(device=device, non_blocking=non_blocking), dtype=self.dtype)

    def to(self, *args, **kwargs):
        return TypedStorage(wrap_storage=self._untyped_storage.to(*args, **kwargs), dtype=self.dtype)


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
    if out is not None and not (isinstance(input, jt.Var) and isinstance(other, jt.Var)):
        raise TypeError("where() with out= requires condition, input and other tensors")
    if input is None and other is None:
        if isinstance(condition, jt.Var) and condition.placement_backend in (1, 2) and condition._is_view():
            from jittor._runtime.host_cache import try_host_where
            from .tensor.method_api import _internal_numpy_export_scope
            with _internal_numpy_export_scope():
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
    result = _torch_where_select(condition, input, other)
    if out is not None:
        return _write_tensor_out(out, result, "where", (condition, input, other), exact_dtype=True)
    return result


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
        # Derive the identity from the frontend tensor even in no-grad mode.
        # A raw jt.zeros leaks jittor_core.Var through the Torch shim.
        zero_tail = data[:0].sum(dim=0).cast(data.dtype)
        if not need_grad:
            zero_tail = zero_tail.stop_grad()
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


_FINFO_DEFAULT = object()
_COMPLEX_COMPONENT = {"complex32": "float16", "complex64": "float32", "complex128": "float64"}


class finfo:
    def __init__(self, dt=_FINFO_DEFAULT):
        # A range query computes nothing: resolve the name without demanding
        # compute support, or the float8/float4 entries in _FINFO_SPECIAL are
        # unreachable and `torch.finfo(torch.float8_e4m3fn)` raises.
        if dt is _FINFO_DEFAULT:
            dt = get_default_dtype()
        ds = _dtype_arg(dt, "finfo", "type", 1, require_compute=False)
        ds = _COMPLEX_COMPONENT.get(ds, ds)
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
        if ds not in ("float16", "float32", "float64"):
            raise TypeError(
                "torch.finfo() requires a floating point input type. Use torch.iinfo to handle 'torch.finfo'"
            )
        self.min, self.max, self.eps, self.tiny, self.resolution, self.bits = _numpy_finfo_fields(ds)
        self.smallest_normal = self.tiny
        self.dtype = ds


class iinfo:
    def __init__(self, dt):
        # Same as finfo: an integer range query computes nothing.
        ds = _dtype_arg(dt, "iinfo", "type", 1, require_compute=False)
        if ds == "bool":
            raise TypeError("torch.bool is not supported by torch.iinfo")
        if ds not in dtype._supported or not ds.startswith(("int", "uint")):
            raise TypeError(
                "torch.iinfo() requires an integer input type. Use torch.finfo to handle 'torch.iinfo'"
            )
        info = _np.iinfo(_np.dtype(ds))
        self.min = int(info.min)
        self.max = int(info.max)
        self.bits = info.bits


_WIDE_UNSIGNED_DTYPES = frozenset(("uint16", "uint32", "uint64"))


def _has_wide_unsigned_operand(left, right):
    # Some method forms dispatch straight to native operators, bypassing
    # the Torch binary operators and their ResultTypeState rules.
    return (isinstance(right, jt.Var) and isinstance(left, jt.Var)
            and (var_dtype_name(left) in _WIDE_UNSIGNED_DTYPES
                 or var_dtype_name(right) in _WIDE_UNSIGNED_DTYPES))


def _promote_pair(a, b):
    if a == b:
        return a
    ia, ib = (_PROMO_IDX.get(a), _PROMO_IDX.get(b))
    if ia is not None and ib is not None:
        return _PROMO_ROWS[a][ib]
    # Wide unsigned types are outside the ordinary integer lattice. Only
    # their own dtype (above) and real floating types admit pair promotion.
    if a in _WIDE_UNSIGNED_DTYPES or b in _WIDE_UNSIGNED_DTYPES:
        other = b if a in _WIDE_UNSIGNED_DTYPES else a
        if other in ("float16", "bfloat16", "float32", "float64"):
            return other
        raise RuntimeError(
            "Promotion for uint16, uint32, uint64 types is not supported, "
            f"attempted to promote {_torch_scalar_type_name(a)} and {_torch_scalar_type_name(b)}"
        )
    if a.startswith("complex") or b.startswith("complex"):
        wide = "complex128" if "128" in a or "128" in b or "float64" in (a, b) else "complex64"
        return wide
    return a if ib is None else b


def promote_types(t1, t2):
    ctx = _misc_context()
    _DTYPE_OBJS = ctx.state["dtypes"]
    result = _promote_pair(
        _dtype_arg(t1, "promote_types", "type1", 1),
        _dtype_arg(t2, "promote_types", "type2", 2),
    )
    return _DTYPE_OBJS.get(result, result)


def _category(name):
    if name == "bool":
        return 0
    if name.startswith(("int", "uint")):
        return 1
    if name.startswith("complex"):
        return 3
    return 2


def _combine_tiers(strong, weak):
    if _category(weak) <= _category(strong):
        return strong
    # A weaker complex scalar determines the result directly for integers.
    # Same-tier complex/unsigned pairs still go through _promote_pair.
    if weak.startswith("complex") and strong in _WIDE_UNSIGNED_DTYPES:
        return weak
    return _promote_pair(strong, weak)


def _result_type_many(*operands):
    """Torch c10 ResultTypeState across 1+ tensors/scalars; returns dtype name string."""
    tiers = [None, None, None]
    for op in operands:
        name, tier = _result_type_info(op, operands)
        tiers[tier] = name if tiers[tier] is None else _promote_pair(tiers[tier], name)
    res = None
    for name in tiers:
        if name is None:
            continue
        if res is None:
            res = name
        else:
            res = _combine_tiers(res, name)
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
    operands = (a, b)
    (na, la), (nb, lb) = _result_type_info(a, operands), _result_type_info(b, operands)
    if la > lb:
        res = _combine_tiers(nb, na)
    elif lb > la:
        res = _combine_tiers(na, nb)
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
    return _can_cast_names(
        _dtype_arg(from_dtype, "can_cast", "from_", 1),
        _dtype_arg(to_dtype, "can_cast", "to", 2),
    )


def _can_cast_names(f, t):
    source, target = _category(f), _category(t)
    if source == 3 and target != 3:
        return False
    if source == 2 and target == 1:
        return False
    return not (source != 0 and target == 0)


def _storage_root_tensor(tensor):
    cur = tensor
    seen = set()
    while cur is not None:
        cid = id(cur)
        if cid in seen:
            break
        seen.add(cid)
        base_fn = getattr(cur, "_storage_view_base_object", None) or getattr(cur, "_view_base_object", None)
        nxt = base_fn() if callable(base_fn) else None
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return cur


def _max_shifted_sum_with_cap(shifted, cap):
    """Exact max of ``sum u_i * r_i`` over ``|u_i| <= s_i - 1`` with ``sum u_i <= cap``.

    Returns ``None`` if the linear constraint is infeasible.
    """
    low_sum = -sum(s - 1 for _, s in shifted)
    if cap < low_sum:
        return None
    budget = cap - low_sum
    total = -sum((s - 1) * r for r, s in shifted)
    for r, s in sorted(shifted, key=lambda item: item[0], reverse=True):
        if budget <= 0:
            break
        delta = min(budget, 2 * (s - 1))
        total += delta * r
        budget -= delta
    return total


def _group_offsets_if_no_overlap(group):
    """Return the set of distinct offsets of ``group``, or ``None`` if it overlaps."""
    offsets = {0}
    for st, s in group:
        next_offsets = set()
        for base in offsets:
            for i in range(s):
                val = base + i * st
                if val in next_offsets:
                    return None
                next_offsets.add(val)
        offsets = next_offsets
    return offsets


def _modinv(a, m):
    """Return modular multiplicative inverse of ``a`` modulo ``m`` (Python 3.7+)."""
    t, new_t = 0, 1
    r, new_r = m, a % m
    while new_r:
        q = r // new_r
        t, new_t = new_t, t - q * new_t
        r, new_r = new_r, r - q * new_r
    return t % m


def _mitm_half_sums(group):
    """Return non-negative half of reachable signed sums of ``group``, or ``None`` if it overlaps."""
    half = {0}
    for idx, (st, s) in enumerate(group):
        if idx > 0:
            for c in range(1, s):
                if (c * st) in half:
                    return None
        nxt = {c * st for c in range(s)}
        for v in half:
            if v == 0:
                continue
            for c in range(-(s - 1), s):
                val = v + c * st
                nxt.add(-val if val < 0 else val)
        half = nxt
    return half


def _mitm_group_work(group):
    """Exact upper bound on inner-loop iterations and final half-set size for ``group``."""
    prod = 1
    half = 1
    work = 0
    for idx, (_, s) in enumerate(group):
        w = 2 * s - 1
        pre_check = (s - 1) if idx > 0 else 0
        work += pre_check + s + (half - 1) * w
        prod *= w
        half = (prod + 1) // 2
    return work, half


def _best_mitm_partition(active, limit, max_imbalance=None):
    """Partition ``active`` into two groups minimizing exact MITM ``total_work``."""
    items = sorted(active, key=lambda item: item[1])
    n = len(items)
    weights = [2 * s - 1 for _, s in items]
    total_prod = 1
    for w in weights:
        total_prod *= w
    if total_prod > 4 * limit * limit:
        return None

    # Seed with balanced descending greedy split so even large n has a tight upper bound.
    desc = list(range(n - 1, -1, -1))
    g_mask = 0
    gl = gr = 1
    for i in desc:
        if gl <= gr:
            gl *= weights[i]
            g_mask |= 1 << i
        else:
            gr *= weights[i]
    g_left = [items[i] for i in range(n) if (g_mask >> i) & 1]
    g_right = [items[i] for i in range(n) if not ((g_mask >> i) & 1)]
    g_wl, g_hl = _mitm_group_work(g_left)
    g_wr, g_hr = _mitm_group_work(g_right)
    g_tot = g_wl + g_wr + (g_hl if g_hl <= g_hr else g_hr)
    g_ok = g_tot <= limit
    if g_ok and max_imbalance is not None:
        lo_h, hi_h = (g_hl, g_hr) if g_hl <= g_hr else (g_hr, g_hl)
        if hi_h > lo_h * max_imbalance:
            g_ok = False
    best = [g_tot if g_ok else limit + 1, g_mask if g_ok else None]
    steps = [4096]

    # Fix items[0] (smallest dimension) in left by symmetry so incremental ascending
    # order matches exact _mitm_group_work (smaller sizes built first).
    s0 = items[0][1]
    w0 = weights[0]
    h0 = (w0 + 1) // 2

    def dfs(idx, prod_l, half_l, work_l, cnt_l, prod_r, half_r, work_r, cnt_r, mask):
        if steps[0] <= 0 or work_l + work_r >= best[0]:
            return
        steps[0] -= 1
        if idx == n:
            if max_imbalance is not None:
                lo_h, hi_h = (half_l, half_r) if half_l <= half_r else (half_r, half_l)
                if hi_h > lo_h * max_imbalance:
                    return
            tot = work_l + work_r + (half_l if half_l <= half_r else half_r)
            if tot < best[0]:
                best[0] = tot
                best[1] = mask
            return
        s = items[idx][1]
        w = weights[idx]
        nl_work = work_l + ((s - 1) if cnt_l > 0 else 0) + s + (half_l - 1) * w
        nl_prod = prod_l * w
        nl_half = (nl_prod + 1) // 2
        nr_work = work_r + ((s - 1) if cnt_r > 0 else 0) + s + (half_r - 1) * w
        nr_prod = prod_r * w
        nr_half = (nr_prod + 1) // 2
        if prod_l <= prod_r:
            dfs(idx + 1, nl_prod, nl_half, nl_work, cnt_l + 1,
                prod_r, half_r, work_r, cnt_r, mask | (1 << idx))
            dfs(idx + 1, prod_l, half_l, work_l, cnt_l,
                nr_prod, nr_half, nr_work, cnt_r + 1, mask)
        else:
            dfs(idx + 1, prod_l, half_l, work_l, cnt_l,
                nr_prod, nr_half, nr_work, cnt_r + 1, mask)
            dfs(idx + 1, nl_prod, nl_half, nl_work, cnt_l + 1,
                prod_r, half_r, work_r, cnt_r, mask | (1 << idx))

    dfs(1, w0, h0, s0, 1, 1, 1, 0, 0, 1)
    if best[1] is None:
        return None
    mask = best[1]
    left = [items[i] for i in range(n) if (mask >> i) & 1]
    right = [items[i] for i in range(n) if not ((mask >> i) & 1)]
    return left, right, best[0]


def _meet_in_the_middle_overlap(active, budget, max_work=150000, max_imbalance=None):
    """Exact meet-in-the-middle overlap check when balanced half-products fit budget."""
    if len(active) < 3:
        return None
    limit = budget[0] if budget[0] < max_work else max_work
    if limit <= 0:
        return None
    part = _best_mitm_partition(active, limit, max_imbalance=max_imbalance)
    if part is None:
        return None
    left, right, total_work = part
    if total_work > limit:
        return None
    budget[0] -= total_work
    sums_l = _mitm_half_sums(left)
    if sums_l is None:
        return True
    sums_r = _mitm_half_sums(right)
    if sums_r is None:
        return True
    if len(sums_l) <= len(sums_r):
        sums_l.discard(0)
        return not sums_l.isdisjoint(sums_r)
    sums_r.discard(0)
    return not sums_r.isdisjoint(sums_l)


def _solve_shifted_overlap(shifted, st_p, s_p, lo_shift, budget):
    """Exact overlap check in shifted coordinates around pivot ``(st_p, s_p)``.

    For ``lo_shift=True`` (``st_i = st_p + r_i``), a non-zero collision with
    ``S = sum c_i >= 0`` satisfies ``sum u_j * r_j = S * st_p`` and
    ``-(s_p - 1) - S <= sum u_j <= (s_p - 1) - S``.
    For ``lo_shift=False`` (``st_i = st_p - r_i``), it satisfies
    ``sum u_j * r_j = S * st_p`` and ``S - (s_p - 1) <= sum u_j <= S + (s_p - 1)``.

    Returns ``True`` (proven overlap), ``False`` (proven disjoint), or ``None``
    when undecided (too many ``S`` steps or search budget exhausted).
    """
    import math as _math

    m = len(shifted)
    if m < 2:
        return None
    max_u = [s - 1 for _, s in shifted]
    prefix_u_max = [0] * m
    prefix_r_max = [0] * m
    prefix_r_gcd = [0] * m
    acc_u = 0
    acc_r = 0
    acc_g = 0
    for i, (r, s) in enumerate(shifted):
        mu = s - 1
        acc_u += mu
        acc_r += mu * r
        acc_g = _math.gcd(acc_g, r)
        prefix_u_max[i] = acc_u
        prefix_r_max[i] = acc_r
        prefix_r_gcd[i] = acc_g

    g_all = prefix_r_gcd[-1]
    s_min = g_all // _math.gcd(st_p, g_all)
    init_hi = (s_p - 1) - s_min if lo_shift else s_min + (s_p - 1)
    init_max = _max_shifted_sum_with_cap(shifted, init_hi)

    mod_step = [1] * m
    mod_inv = [0] * m
    for i in range(1, m):
        g_p = prefix_r_gcd[i - 1]
        g_c = prefix_r_gcd[i]
        mod = g_p // g_c
        mod_step[i] = mod
        if mod > 1:
            mod_inv[i] = _modinv(shifted[i][0] // g_c, mod)

    memo = {}

    def can_repr(idx, target, rem_lo, rem_hi):
        if budget[0] <= 0:
            return None
        budget[0] -= 1
        p_u = prefix_u_max[idx]
        if rem_lo < -p_u:
            rem_lo = -p_u
        if rem_hi > p_u:
            rem_hi = p_u
        if rem_lo > rem_hi:
            return False
        if abs(target) > prefix_r_max[idx] or (target % prefix_r_gcd[idx]) != 0:
            return False
        if idx == 0:
            u0 = target // shifted[0][0]
            return -max_u[0] <= u0 <= max_u[0] and rem_lo <= u0 <= rem_hi
        if rem_hi < p_u:
            cap_hi = _max_shifted_sum_with_cap(shifted[:idx + 1], rem_hi)
            if cap_hi is None or target > cap_hi:
                return False
        if rem_lo > -p_u:
            cap_lo = _max_shifted_sum_with_cap(shifted[:idx + 1], -rem_lo)
            if cap_lo is None or -target > cap_lo:
                return False
        key = (idx, target, rem_lo, rem_hi)
        if key in memo:
            return memo[key]
        r = shifted[idx][0]
        mc = max_u[idx]
        prev_r = prefix_r_max[idx - 1]
        prev_u = prefix_u_max[idx - 1]
        lo = -mc
        u_lo = rem_lo - prev_u
        if u_lo > lo:
            lo = u_lo
        t_lo = (target - prev_r + r - 1) // r
        if t_lo > lo:
            lo = t_lo
        hi = mc
        u_hi = rem_hi + prev_u
        if u_hi < hi:
            hi = u_hi
        t_hi = (target + prev_r) // r
        if t_hi < hi:
            hi = t_hi
        if lo > hi:
            memo[key] = False
            return False
        mod = mod_step[idx]
        if mod > 1:
            u0 = ((target // prefix_r_gcd[idx]) * mod_inv[idx]) % mod
            lo += (u0 - lo) % mod
            if lo > hi:
                memo[key] = False
                return False
        for u in range(lo, hi + 1, mod):
            res = can_repr(idx - 1, target - u * r, rem_lo - u, rem_hi - u)
            if res is True:
                memo[key] = True
                return True
            if res is None:
                return None
        memo[key] = False
        return False

    # Phase 1: check S > 0 (multiples of s_min).
    if init_max is not None and init_max >= s_min * st_p:
        max_steps = (init_max if lo_shift else prefix_r_max[-1]) // (s_min * st_p)
        if max_steps > 256:
            return None
        S = s_min
        while True:
            if lo_shift:
                lo_sum = -(s_p - 1) - S
                hi_sum = (s_p - 1) - S
            else:
                lo_sum = S - (s_p - 1)
                hi_sum = S + (s_p - 1)
                if lo_sum > prefix_u_max[-1]:
                    break
            cap_max = _max_shifted_sum_with_cap(shifted, hi_sum)
            if cap_max is None or cap_max < S * st_p:
                break
            res = can_repr(m - 1, S * st_p, lo_sum, hi_sum)
            if res is True:
                return True
            if res is None:
                return None
            S += s_min

    # Phase 2: S = 0 (sum u_j * r_j = 0 with |sum u_j| <= s_p - 1).
    sub = _exact_active_overlap_status(shifted, budget)
    if sub is False:
        return False
    # Analytic O(1) check for k == 1: u_0 * r_0 + u_1 * r_1 = 0 with u_1 > 0
    # has minimal positive solution u_1 = r_0 // g, u_0 = -(r_1 // g).
    r0, r1 = shifted[0][0], shifted[1][0]
    g01 = _math.gcd(r0, r1)
    a01, b01 = r0 // g01, r1 // g01
    if a01 <= max_u[1] and b01 <= max_u[0] and (b01 - a01) <= s_p - 1:
        return True
    for k in range(2, m):
        r_k = shifted[k][0]
        p_max = prefix_r_max[k - 1]
        q_lim = min(max_u[k], p_max // r_k)
        if q_lim <= 0:
            continue
        step_k = prefix_r_gcd[k - 1] // prefix_r_gcd[k]
        if step_k > q_lim:
            continue
        for uk in range(step_k, q_lim + 1, step_k):
            res = can_repr(k - 1, -uk * r_k, -(s_p - 1) - uk, (s_p - 1) - uk)
            if res is True:
                return True
            if res is None:
                return None
    return False


def _exact_active_overlap_status(active, node_budget=250000):
    """Exact bounded Diophantine solver for internal overlap of sorted positive ``(stride, size)`` dims.

    Returns ``True`` (proven overlap), ``False`` (proven disjoint), or ``None``
    if the search budget is exhausted.
    """
    import math as _math

    budget = node_budget if isinstance(node_budget, list) else [node_budget]
    n = len(active)
    if n <= 1:
        return False
    for i in range(n - 1):
        if active[i][0] == active[i + 1][0]:
            return True
    for i in range(n):
        sti, si = active[i]
        for j in range(i + 1, n):
            stj, sj = active[j]
            g = _math.gcd(sti, stj)
            if (stj // g) < si and (sti // g) < sj:
                return True
    if n == 2:
        return False

    prefix_max = [0] * n
    prefix_gcd = [0] * n
    prefix_numel = [1] * (n + 1)
    max_c = [s - 1 for _, s in active]
    acc_max = 0
    acc_gcd = 0
    for i, (st, s) in enumerate(active):
        acc_max += (s - 1) * st
        acc_gcd = _math.gcd(acc_gcd, st)
        prefix_max[i] = acc_max
        prefix_gcd[i] = acc_gcd
        prefix_numel[i + 1] = prefix_numel[i] * s

    # O(D) right-to-left peel: if gcd(strides[k:]) > max_offset(active[:k]),
    # prefix and suffix cannot collide.
    g_suf = 0
    for k in range(n - 1, 0, -1):
        g_suf = _math.gcd(g_suf, active[k][0])
        if g_suf > prefix_max[k - 1]:
            left = _exact_active_overlap_status(active[:k], budget)
            if left is True:
                return True
            right = _exact_active_overlap_status(active[k:], budget)
            if right is True:
                return True
            if left is False and right is False:
                return False
            return None

    # Small-prefix modular split: if P = active[:k] has <= 4096 elements and all
    # offsets of P are distinct modulo G = gcd(strides(S)), no non-zero
    # difference of P is divisible by G, so P and S cannot collide.
    g_suf = 0
    for k in range(n - 1, 0, -1):
        g_suf = _math.gcd(g_suf, active[k][0])
        if prefix_numel[k] <= 4096 and prefix_numel[k] <= g_suf:
            p_work = sum(prefix_numel[1:k + 1]) + prefix_numel[k]
            if p_work > budget[0]:
                continue
            budget[0] -= p_work
            p_offsets = _group_offsets_if_no_overlap(active[:k])
            if p_offsets is None:
                return True
            if len({off % g_suf for off in p_offsets}) == len(p_offsets):
                return _exact_active_overlap_status(active[k:], budget)

    # Fast exact meet-in-the-middle for balanced small/medium half-products
    # (e.g. arbitrary 8-D/9-D stride layouts) before trying shifted reductions.
    mitm = _meet_in_the_middle_overlap(active, budget, max_work=90000, max_imbalance=16)
    if mitm is not None:
        return mitm

    # Shifted-stride common-base reduction around st_0 and st_{n-1}.
    st0, s0 = active[0]
    shifted_lo = [(st - st0, s) for st, s in active[1:]]
    sub_budget = min(budget[0] // 3, 50000)
    if sub_budget > 0:
        lo_budget = [sub_budget]
        res_lo = _solve_shifted_overlap(shifted_lo, st0, s0, True, lo_budget)
        budget[0] -= sub_budget - lo_budget[0]
        if res_lo is not None:
            return res_lo
    stn, sn = active[-1]
    shifted_hi = [(stn - st, s) for st, s in reversed(active[:-1])]
    sub_budget = min(budget[0] // 2, 50000)
    if sub_budget > 0:
        hi_budget = [sub_budget]
        res_hi = _solve_shifted_overlap(shifted_hi, stn, sn, False, hi_budget)
        budget[0] -= sub_budget - hi_budget[0]
        if res_hi is not None:
            return res_hi

    # Wider exact meet-in-the-middle for non-shifted medium stride layouts.
    mitm = _meet_in_the_middle_overlap(active, budget, max_work=150000)
    if mitm is not None:
        return mitm

    mod_step = [1] * n
    mod_inv = [0] * n
    for i in range(1, n):
        g_p = prefix_gcd[i - 1]
        g_c = prefix_gcd[i]
        mod = g_p // g_c
        mod_step[i] = mod
        if mod > 1:
            mod_inv[i] = _modinv(active[i][0] // g_c, mod)

    for m in range(2, n):
        st_m = active[m][0]
        p_max = prefix_max[m - 1]
        q_lim = min(max_c[m], p_max // st_m)
        if q_lim <= 0:
            continue
        step_m = prefix_gcd[m - 1] // prefix_gcd[m]
        if step_m > q_lim:
            continue

        memo = {}

        def can_repr(idx, target):
            if budget[0] <= 0:
                return None
            budget[0] -= 1
            if target < 0:
                target = -target
            if target == 0:
                return True
            if target > prefix_max[idx] or (target % prefix_gcd[idx]) != 0:
                return False
            if idx == 0:
                return True
            key = (idx, target)
            if key in memo:
                return memo[key]
            st = active[idx][0]
            mc = max_c[idx]
            prev_m = prefix_max[idx - 1]
            lo = -mc
            t_lo = (target - prev_m + st - 1) // st
            if t_lo > lo:
                lo = t_lo
            hi = mc
            t_hi = (target + prev_m) // st
            if t_hi < hi:
                hi = t_hi
            if lo > hi:
                memo[key] = False
                return False
            mod = mod_step[idx]
            if mod > 1:
                c0 = ((target // prefix_gcd[idx]) * mod_inv[idx]) % mod
                lo += (c0 - lo) % mod
                if lo > hi:
                    memo[key] = False
                    return False
            for c in range(lo, hi + 1, mod):
                res = can_repr(idx - 1, target - c * st)
                if res is True:
                    memo[key] = True
                    return True
                if res is None:
                    return None
            memo[key] = False
            return False

        for cm in range(step_m, q_lim + 1, step_m):
            res = can_repr(m - 1, cm * st_m)
            if res is True:
                return True
            if res is None:
                return None
    return False


def _active_has_internal_overlap(active):
    """Exact/conservative internal-overlap check on sorted positive ``(stride, size)`` dims."""
    res = _exact_active_overlap_status(active)
    return True if res is None else res


def _has_internal_overlap(shape, strides):
    if not shape:
        return False
    numel = 1
    for s in shape:
        numel *= s
    if numel <= 1:
        return False
    active = []
    for s, st in zip(shape, strides):
        if s > 1:
            if st == 0:
                return True
            active.append((abs(st), s))
    if len(active) <= 1:
        return False
    active.sort(key=lambda item: item[0])
    return _active_has_internal_overlap(active)


def _byte_bounds(base_byte, shape, strides, elem_size):
    lo = base_byte
    hi = base_byte
    for s, st in zip(shape, strides):
        if s > 1:
            delta = (s - 1) * st * elem_size
            if delta >= 0:
                hi += delta
            else:
                lo += delta
    return lo, hi + elem_size


def _strided_spans_proven_disjoint(d_base, d_shape, d_strides, d_elem,
                                   s_base, s_shape, s_strides, s_elem):
    """Return True when modular stride partitioning proves two views are disjoint."""
    import math as _math

    d_terms = [(abs(st) * d_elem, st * d_elem, s) for s, st in zip(d_shape, d_strides) if s > 1 and st != 0]
    s_terms = [(abs(st) * s_elem, st * s_elem, s) for s, st in zip(s_shape, s_strides) if s > 1 and st != 0]
    all_abs = sorted({t[0] for t in d_terms} | {t[0] for t in s_terms})
    # Test every outer stride threshold: dims with |byte_stride| >= threshold
    # shift offsets by multiples of their GCD G, while inner dims (< threshold)
    # span a contiguous interval. If the two inner intervals never intersect
    # modulo G, the two views cannot share any byte.
    for threshold in all_abs:
        g = 0
        for ab, _, _ in d_terms:
            if ab >= threshold:
                g = _math.gcd(g, ab)
        for ab, _, _ in s_terms:
            if ab >= threshold:
                g = _math.gcd(g, ab)
        if g <= 0:
            continue
        d_lo = d_hi = d_base
        for ab, bst, s in d_terms:
            if ab < threshold:
                delta = (s - 1) * bst
                if delta >= 0:
                    d_hi += delta
                else:
                    d_lo += delta
        d_hi += d_elem
        s_lo = s_hi = s_base
        for ab, bst, s in s_terms:
            if ab < threshold:
                delta = (s - 1) * bst
                if delta >= 0:
                    s_hi += delta
                else:
                    s_lo += delta
        s_hi += s_elem
        d_w = d_hi - d_lo
        s_w = s_hi - s_lo
        if d_w + s_w <= g:
            r = (d_lo - s_lo) % g
            if r >= s_w and (r + d_w) <= g:
                return True
    return False


def _egcd(a, b):
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    return old_r, old_s, old_t


def _1d_linear_disjoint(d0, sd, nd, d_elem, s0, ss, ns, s_elem):
    """Exact disjointness check for two 1-D positive-stride byte arithmetic progressions."""
    g, x0, y0 = _egcd(sd, ss)
    # Byte intervals [d0 + i*sd, d0 + i*sd + d_elem) and [s0 + j*ss, s0 + j*ss + s_elem)
    # overlap iff d0 + i*sd < s0 + j*ss + s_elem and s0 + j*ss < d0 + i*sd + d_elem,
    # i.e. s0 - d0 - d_elem < i*sd - j*ss < s0 - d0 + s_elem.
    lo_rhs = s0 - d0 - d_elem + 1
    hi_rhs = s0 - d0 + s_elem - 1
    first_rhs = ((lo_rhs + g - 1) // g) * g
    if first_rhs > hi_rhs:
        return True
    step_i = ss // g
    step_j = sd // g
    for rhs in range(first_rhs, hi_rhs + 1, g):
        k = rhs // g
        i0 = x0 * k
        j0 = -y0 * k
        t_lo_i = (-i0 + step_i - 1) // step_i
        t_hi_i = (nd - 1 - i0) // step_i
        t_lo_j = (-j0 + step_j - 1) // step_j
        t_hi_j = (ns - 1 - j0) // step_j
        if max(t_lo_i, t_lo_j) <= min(t_hi_i, t_hi_j):
            return False
    return True


def _collect_clipped_byte_offsets(base, active, elem, clip_lo, clip_hi, limit):
    """Enumerate byte start offsets intersecting ``[clip_lo, clip_hi)``, or ``None`` if > limit."""
    min_start = clip_lo - elem + 1
    max_start = clip_hi - 1
    if not active:
        return [base] if min_start <= base <= max_start else []
    n = len(active)
    suffix_span = [0] * (n + 1)
    for k in range(n - 1, -1, -1):
        suffix_span[k] = suffix_span[k + 1] + (active[k][1] - 1) * active[k][0]
    out = []

    def dfs(idx, cur):
        if cur > max_start or cur + suffix_span[idx] < min_start:
            return True
        if idx == n:
            if len(out) >= limit:
                return False
            out.append(cur)
            return True
        st, sz = active[idx]
        rem = suffix_span[idx + 1]
        i_lo = max(0, (min_start - cur - rem + st - 1) // st)
        i_hi = min(sz - 1, (max_start - cur) // st)
        for i in range(i_lo, i_hi + 1):
            if not dfs(idx + 1, cur + i * st):
                return False
        return True

    return out if dfs(0, base) else None


def _strided_spans_proven_disjoint_exact(d_base, d_shape, d_strides, d_elem,
                                         s_base, s_shape, s_strides, s_elem,
                                         d_lo, d_hi, s_lo, s_hi):
    """Exact disjointness for 1-D views (O(log stride)) and bounded multi-D views."""
    d0 = d_base
    d_act = []
    for s, st in zip(d_shape, d_strides):
        if s > 1 and st != 0:
            bst = st * d_elem
            if bst < 0:
                d0 += (s - 1) * bst
                bst = -bst
            d_act.append((bst, s))
    s0 = s_base
    s_act = []
    for s, st in zip(s_shape, s_strides):
        if s > 1 and st != 0:
            bst = st * s_elem
            if bst < 0:
                s0 += (s - 1) * bst
                bst = -bst
            s_act.append((bst, s))

    if len(d_act) <= 1 and len(s_act) <= 1:
        if not d_act and not s_act:
            return (d0 + d_elem <= s0) or (s0 + s_elem <= d0)
        if not d_act:
            ss, ns = s_act[0]
            j_lo = max(0, (d0 - s_elem - s0) // ss + 1)
            j_hi = min(ns - 1, (d0 + d_elem - 1 - s0) // ss)
            return j_lo > j_hi
        if not s_act:
            sd, nd = d_act[0]
            i_lo = max(0, (s0 - d_elem - d0) // sd + 1)
            i_hi = min(nd - 1, (s0 + s_elem - 1 - d0) // sd)
            return i_lo > i_hi
        return _1d_linear_disjoint(
            d0, d_act[0][0], d_act[0][1], d_elem,
            s0, s_act[0][0], s_act[0][1], s_elem,
        )

    clip_lo = max(d_lo, s_lo)
    clip_hi = min(d_hi, s_hi)
    d_act.sort(key=lambda item: item[0], reverse=True)
    s_act.sort(key=lambda item: item[0], reverse=True)
    d_offs = _collect_clipped_byte_offsets(d0, d_act, d_elem, clip_lo, clip_hi, 16384)
    if d_offs is None:
        return False
    if not d_offs:
        return True
    s_offs = _collect_clipped_byte_offsets(s0, s_act, s_elem, clip_lo, clip_hi, 16384)
    if s_offs is None:
        return False
    if not s_offs:
        return True
    if d_elem == s_elem and ((d0 - s0) % d_elem) == 0 and all(
        (bst % d_elem) == 0 for bst, _ in d_act
    ) and all((bst % s_elem) == 0 for bst, _ in s_act):
        return set(d_offs).isdisjoint(s_offs)
    d_offs.sort()
    s_offs.sort()
    i = j = 0
    nd, ns = len(d_offs), len(s_offs)
    while i < nd and j < ns:
        da = d_offs[i]
        sa = s_offs[j]
        if da + d_elem <= sa:
            i += 1
        elif sa + s_elem <= da:
            j += 1
        else:
            return False
    return True


def _check_elementwise_overlap(dst, src, op_name, *, dense_only=False):
    """Reject internal destination overlap and partial input/output overlap."""
    ctx = _misc_context()
    jt = ctx.native_backend
    if not isinstance(dst, jt.Var) or getattr(dst, "_is_meta", False):
        return
    dst_shape = tuple(int(s) for s in dst.shape)
    dst_numel = 1
    for s in dst_shape:
        dst_numel *= s
    strides_fn = getattr(dst, "stride", None)
    if callable(strides_fn):
        dst_strides = tuple(int(s) for s in strides_fn())
    else:
        strides_fn = getattr(dst, "_storage_strides", None)
        dst_strides = tuple(int(s) for s in strides_fn()) if callable(strides_fn) else None
    if dst_strides is not None and len(dst_strides) == len(dst_shape):
        if _has_internal_overlap(dst_shape, dst_strides):
            raise RuntimeError(
                (f"{op_name}(): " if op_name else "")
                + "unsupported operation: more than one element of the "
                "written-to tensor refers to a single memory location. "
                "Please clone() the tensor before performing the operation."
            )
    if not isinstance(src, jt.Var) or dst_numel == 0:
        return
    src_shape = tuple(int(s) for s in src.shape)
    src_numel = 1
    for s in src_shape:
        src_numel *= s
    if src_numel == 0:
        return
    src_strides_fn = getattr(src, "stride", None)
    if callable(src_strides_fn):
        src_strides = tuple(int(s) for s in src_strides_fn())
    else:
        src_strides_fn = getattr(src, "_storage_strides", None)
        src_strides = tuple(int(s) for s in src_strides_fn()) if callable(src_strides_fn) else None
    if (dst_strides is None or src_strides is None
            or len(dst_strides) != len(dst_shape) or len(src_strides) != len(src_shape)):
        return
    if dense_only:
        # TensorIterator treats partial overlap as unknown for non-dense
        # views. The internal destination overlap check still applies.
        from .factories import _is_non_overlapping_and_dense
        if not (_is_non_overlapping_and_dense(dst_shape, dst_strides)
                and _is_non_overlapping_and_dense(src_shape, src_strides)):
            return
    dst_elem = int(dst.element_size())
    src_elem = int(src.element_size())
    dst_root = _storage_root_tensor(dst)
    src_root = _storage_root_tensor(src)
    same_root = dst_root is src_root
    if same_root:
        dst_off_fn = getattr(dst, "_storage_offset", None)
        src_off_fn = getattr(src, "_storage_offset", None)
        if not (callable(dst_off_fn) and callable(src_off_fn)):
            return
        d_base = int(dst_off_fn()) * dst_elem
        s_base = int(src_off_fn()) * src_elem
    else:
        if getattr(src, "_is_meta", False):
            return
        d_ptr = getattr(dst, "_mem_ptr_now", 0) or 0
        s_ptr = getattr(src, "_mem_ptr_now", 0) or 0
        if not d_ptr or not s_ptr:
            return
        d_base = int(d_ptr)
        s_base = int(s_ptr)
    d_lo, d_hi = _byte_bounds(d_base, dst_shape, dst_strides, dst_elem)
    s_lo, s_hi = _byte_bounds(s_base, src_shape, src_strides, src_elem)
    if d_lo < s_hi and s_lo < d_hi:
        if _strided_spans_proven_disjoint(
            d_base, dst_shape, dst_strides, dst_elem,
            s_base, src_shape, src_strides, src_elem,
        ) or _strided_spans_proven_disjoint_exact(
            d_base, dst_shape, dst_strides, dst_elem,
            s_base, src_shape, src_strides, src_elem,
            d_lo, d_hi, s_lo, s_hi,
        ):
            return
        exact_alias = (
            dst_elem == src_elem
            and d_base == s_base
            and dst_shape == src_shape
            and tuple(st for s, st in zip(dst_shape, dst_strides) if s > 1)
            == tuple(st for s, st in zip(src_shape, src_strides) if s > 1)
        )
        if not exact_alias:
            raise RuntimeError(
                (f"{op_name}(): " if op_name else "")
                + "unsupported operation: some elements of the input tensor "
                "and the written-to tensor refer to a single memory location. "
                "Please clone() the tensor before performing the operation."
            )


def _check_out_autograd(op_name, out, inputs=(), result=None):
    """Validate ``out`` type and enforce PyTorch's ``out=`` autograd rejection."""
    ctx = _misc_context()
    jt = ctx.native_backend
    if not isinstance(out, jt.Var):
        raise TypeError(f"{op_name}(): argument 'out' must be Tensor, not {type(out).__name__}")
    if not jt.flags.no_grad and any(
        bool(getattr(t, "requires_grad", False))
        for t in (out, result, *inputs)
        if t is not None
    ):
        raise RuntimeError(
            f"{op_name}(): functions with out=... arguments don't support "
            "automatic differentiation, but one of the arguments requires grad."
        )


def _is_trainable_leaf_or_leaf_view(tensor):
    """Return True when ``tensor`` is a trainable leaf or a view of one."""
    if not bool(getattr(tensor, "requires_grad", False)):
        return False
    if bool(getattr(tensor, "is_leaf", True)):
        return True
    view_leaf_fn = getattr(tensor, "_view_base_is_trainable_leaf", None)
    return bool(callable(view_leaf_fn) and view_leaf_fn())


def _check_out_tuple_autograd(op_name, outs, inputs=(), results=(), *, expected_len=None):
    """Validate tuple ``out`` container/elements and enforce autograd rejection."""
    ctx = _misc_context()
    jt = ctx.native_backend
    if not isinstance(outs, (tuple, list)):
        raise TypeError(
            f"{op_name}(): argument 'out' must be tuple of Tensors, not {type(outs).__name__}"
        )
    if expected_len is not None and len(outs) != expected_len:
        raise TypeError(
            f"{op_name}(): expected tuple of {expected_len} elements but got {len(outs)}"
        )
    for idx, item in enumerate(outs):
        if not isinstance(item, jt.Var):
            raise TypeError(
                f"{op_name}(): expected Tensor as element {idx} in argument 'out', "
                f"but got {type(item).__name__}"
            )
    if not jt.flags.no_grad and any(
        bool(getattr(t, "requires_grad", False))
        for t in (*outs, *results, *inputs)
        if t is not None
    ):
        raise RuntimeError(
            f"{op_name}(): functions with out=... arguments don't support "
            "automatic differentiation, but one of the arguments requires grad."
        )


def _out_without_derivative(torch_mod, name, result, inputs):
    class UnsupportedDerivative(torch_mod.autograd.Function):
        @staticmethod
        def forward(ctx, value, *sources):
            return value

        @staticmethod
        def backward(ctx, grad):
            raise RuntimeError(f"derivative for aten::{name} is not implemented")

    return UnsupportedDerivative.apply(result, *inputs)


def _write_deferred_grad_out(
    name, out, compute_fn, inputs=(), *, exact_dtype=True, warn_resize=True
):
    """Write ``out=`` for ATen fallback ops (softmax, log_softmax, conj_physical)."""
    ctx = _misc_context()
    jt = ctx.native_backend
    torch_mod = ctx.target_namespace
    if not isinstance(out, jt.Var):
        raise TypeError(
            f"{name}(): argument 'out' must be Tensor, not {type(out).__name__}"
        )
    grad_enabled = not jt.flags.no_grad
    if grad_enabled and _is_trainable_leaf_or_leaf_view(out):
        raise RuntimeError(
            f"aten::{name}(): functions with out=... arguments don't support "
            "automatic differentiation, but one of the arguments requires grad."
        )
    with jt.no_grad():
        result = compute_fn()
    res_dev = getattr(result, "device", None)
    out_dev = getattr(out, "device", None)
    if res_dev is not None and out_dev is not None and out_dev != res_dev:
        raise RuntimeError(
            f"Expected all tensors to be on the same device, but got {res_dev} and {out_dev}"
        )
    if exact_dtype and _jittor_dtype_name(result.dtype) != _jittor_dtype_name(out.dtype):
        raise RuntimeError(
            f"Expected out tensor to have dtype {result.dtype}, but got {out.dtype} instead"
        )
    if not can_cast(result.dtype, out.dtype):
        raise RuntimeError(
            f"result type {result.dtype} can't be cast to the desired output type {out.dtype}"
        )
    wrapped = None
    if grad_enabled:
        sources = [
            t for t in inputs
            if isinstance(t, jt.Var) and bool(getattr(t, "requires_grad", False))
        ]
        if bool(getattr(out, "requires_grad", False)) and not any(t is out for t in sources):
            sources.append(out)
        if sources:
            wrapped = _out_without_derivative(torch_mod, name, result, sources)
    old_shape = tuple(int(d) for d in out.shape)
    req_shape = tuple(int(d) for d in result.shape)
    is_meta = bool(getattr(out, "_is_meta", False))
    if old_shape != req_shape:
        if warn_resize and out.numel() > 0:
            import warnings
            warnings.warn(
                f"An output with one or more elements was resized since it had shape "
                f"{list(old_shape)}, which does not match the required output shape "
                f"{list(req_shape)}. This behavior is deprecated, and in a future "
                f"PyTorch release outputs will not be resized unless they have zero elements.",
                UserWarning,
                stacklevel=3,
            )
        if is_meta:
            out.assign(result.cast(out.dtype) if result.dtype != out.dtype else result)
            if wrapped is not None:
                out.copy_(wrapped)
            return out
        out.resize_(req_shape)
    out.copy_(wrapped if wrapped is not None else result)
    return out


def _write_tensor_out(out, result, op_name, inputs=(), *, exact_dtype=False, check_dense_overlap=False):
    """Validate and write a tensor result into an ``out=`` buffer with Torch rules."""
    _check_out_autograd(op_name, out, inputs=inputs, result=result)
    if check_dense_overlap:
        for src in inputs:
            _check_elementwise_overlap(out, src, None, dense_only=True)
    check_inplace = getattr(out, "_check_inplace_autograd", None)
    if callable(check_inplace):
        check_inplace()
    res_dev = getattr(result, "device", None)
    out_dev = getattr(out, "device", None)
    if res_dev is not None and out_dev is not None and out_dev != res_dev:
        raise RuntimeError(
            f"{op_name}(): expected out on device {res_dev}, got {out_dev}"
        )
    if exact_dtype and _jittor_dtype_name(result.dtype) != _jittor_dtype_name(out.dtype):
        raise RuntimeError(f"{op_name}(): expected out dtype {result.dtype}, got {out.dtype}")
    if not can_cast(result.dtype, out.dtype):
        raise RuntimeError(
            f"result type {result.dtype} can't be cast to the desired output type {out.dtype}"
        )
    if tuple(out.shape) != tuple(result.shape):
        if getattr(out, "_is_meta", False):
            out.assign(result.cast(out.dtype) if result.dtype != out.dtype else result)
            return out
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
    prefix = str(spelling).split(":", 1)[0]
    if prefix in ("cpu", "meta"):
        return g.device(spelling)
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
    if name == "meta":
        return g.device("meta")
    raise NotImplementedError(
        "torch.get_device_module(%r): unsupported device type %r" % (device, name))


def as_strided(input, size, stride, storage_offset=None):
    """Return a shared storage view, defaulting to the input storage offset."""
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
    from ..types import device as _torch_device
    parsed = _torch_device(device)
    name, index = parsed.type, parsed.index
    if name in ("cpu", "meta"):
        _set_install_flag(ctx, "use_cuda", 0)
        _restore_default_device_index(ctx)
        _record_default_device(str(parsed))
        return None
    if name in ("cuda", "npu"):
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
        "torch.set_default_device(%r)" % (str(parsed),),
        "silently keep the previous default device",
        "Only 'cpu', 'cuda', and 'meta' defaults are supported.",
    )


def set_printoptions(
    precision=None,
    threshold=None,
    edgeitems=None,
    linewidth=None,
    profile=None,
    sci_mode=None,
):
    ctx = _misc_context()
    tensor_str_mod = ctx.registry.module_map.get("torch._tensor_str")
    opts = getattr(tensor_str_mod, "PRINT_OPTS", None)
    if profile == "default":
        opts_prec, opts_thresh, opts_edge, opts_lw = 4, 1000, 3, 80
    elif profile == "short":
        opts_prec, opts_thresh, opts_edge, opts_lw = 2, 1000, 2, 80
    elif profile == "full":
        opts_prec, opts_thresh, opts_edge, opts_lw = 4, float("inf"), 3, 80
    else:
        opts_prec = opts_thresh = opts_edge = opts_lw = None

    if opts is not None:
        if profile in ("default", "short", "full"):
            opts.precision = opts_prec
            opts.threshold = opts_thresh
            opts.edgeitems = opts_edge
            opts.linewidth = opts_lw
            opts.sci_mode = None
        if precision is not None:
            opts.precision = precision
        if threshold is not None:
            opts.threshold = threshold
        if edgeitems is not None:
            opts.edgeitems = edgeitems
        if linewidth is not None:
            opts.linewidth = linewidth
        opts.sci_mode = None if sci_mode is None else bool(sci_mode)



def _result_type_info(x, operands):
    # (dtype name, tier): 0 a tensor with dimensions,
    # 1 a 0-dim tensor, 2 a Python scalar. See `result_type`.
    # Any Var, not only the frontend's Tensor type: the binary operators pass
    # native Vars through here too, and one that fell to the fallback below
    # lost its dtype.
    if isinstance(x, jt.Var):
        return (_dtype_to_str(x.dtype), 1 if len(x.shape) == 0 else 0)
    if isinstance(x, _np.generic) and x.dtype.kind in "biufc":
        x = x.item()
    if isinstance(x, bool):
        return ("bool", 2)
    if isinstance(x, int):
        return ("int64", 2)
    if isinstance(x, float):
        return (_dtype_to_str(get_default_dtype()) or "float32", 2)
    if isinstance(x, complex):
        return ("complex64", 2)
    names = ", ".join(_argument_type_name(op) for op in operands)
    raise TypeError(
        f"result_type() received an invalid combination of arguments - got ({names}), "
        "but expected one of:\n"
        " * (Tensor tensor, Tensor other)\n * (Number scalar, Tensor tensor)\n"
        " * (Tensor tensor, Number other)\n * (Number scalar1, Number scalar2)"
    )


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
    return jt.core._torch_grad_enabled()


def is_inference_mode_enabled():
    fn = getattr(jt.core, "_is_inference_mode_enabled", None)
    if fn is not None:
        return bool(fn())
    return False


def _set_no_grad_flag(disabled):
    if is_inference_mode_enabled():
        jt.core._set_inference_grad_enabled(not disabled)
    else:
        jt.flags.no_grad = 1 if disabled else 0


class set_grad_enabled:
    """Context manager, bare toggle, and decorator matching ``torch.set_grad_enabled``."""

    __module__ = "torch.autograd.grad_mode"

    def __init__(self, mode):
        if type(mode) is not bool:
            raise TypeError(
                "set_grad_enabled(): argument 'enabled' (position 1) must be bool, "
                f"not {type(mode).__name__}"
            )
        self.prev = is_grad_enabled()
        self.mode = mode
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
        return set_grad_enabled(self.mode)

    def __repr__(self):
        return f"set_grad_enabled(mode={self.mode})"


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


class _LegacyTypedStorageMeta(type):
    @property
    def dtype(cls):
        ctx = _misc_context()
        return getattr(ctx.target_namespace, cls._dtype_name)

    def __instancecheck__(cls, instance):
        if type.__instancecheck__(cls, instance):
            return True
        return isinstance(instance, TypedStorage) and _dtype_to_str(instance.dtype) == cls._dtype_name


class _LegacyTypedStorageBase(TypedStorage, metaclass=_LegacyTypedStorageMeta):
    _dtype_name = "float32"

    def __new__(cls, *args, **kwargs):
        if cls is _LegacyTypedStorageBase:
            return super().__new__(cls)
        kwargs.setdefault("dtype", cls.dtype)
        return TypedStorage(*args, **kwargs)

    @classmethod
    def from_buffer(cls, buffer, byte_order="native", count=-1, offset=0):
        u = UntypedStorage.from_buffer(
            buffer, byte_order=byte_order, count=count, offset=offset, dtype=cls.dtype
        )
        return TypedStorage(wrap_storage=u, dtype=cls.dtype)

    @classmethod
    def from_file(cls, filename, shared=False, size=0):
        itemsize = _STORAGE_ITEMSIZE.get(cls._dtype_name, 4)
        u = UntypedStorage.from_file(filename, shared=shared, nbytes=int(size) * itemsize)
        return TypedStorage(wrap_storage=u, dtype=cls.dtype)


class DoubleStorage(_LegacyTypedStorageBase):
    _dtype_name = "float64"


class FloatStorage(_LegacyTypedStorageBase):
    _dtype_name = "float32"


class HalfStorage(_LegacyTypedStorageBase):
    _dtype_name = "float16"


class BFloat16Storage(_LegacyTypedStorageBase):
    _dtype_name = "bfloat16"


class LongStorage(_LegacyTypedStorageBase):
    _dtype_name = "int64"


class IntStorage(_LegacyTypedStorageBase):
    _dtype_name = "int32"


class ShortStorage(_LegacyTypedStorageBase):
    _dtype_name = "int16"


class CharStorage(_LegacyTypedStorageBase):
    _dtype_name = "int8"


class ByteStorage(_LegacyTypedStorageBase):
    _dtype_name = "uint8"


class BoolStorage(_LegacyTypedStorageBase):
    _dtype_name = "bool"


class ComplexFloatStorage(_LegacyTypedStorageBase):
    _dtype_name = "complex64"


class ComplexDoubleStorage(_LegacyTypedStorageBase):
    _dtype_name = "complex128"


_DTYPE_TO_STORAGE_CLS = {
    "float64": DoubleStorage,
    "float32": FloatStorage,
    "float16": HalfStorage,
    "bfloat16": BFloat16Storage,
    "int64": LongStorage,
    "int32": IntStorage,
    "int16": ShortStorage,
    "int8": CharStorage,
    "uint8": ByteStorage,
    "bool": BoolStorage,
    "complex64": ComplexFloatStorage,
    "complex128": ComplexDoubleStorage,
}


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
    ComplexFloatStorage,
    ComplexDoubleStorage,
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


_MISC_BINDINGS = {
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
for _name, _implementation in _MISC_BINDINGS.items():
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
    from .tensor.printing import format_torch_tensor
    return format_torch_tensor(tensor, indent=indent)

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
        setattr(random, name, _MISC_BINDINGS[name])
    random.seed = _torch_seed
    owner.random = random
    for name, implementation in _MISC_BINDINGS.items():
        setattr(owner, name, implementation)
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
    owner.frac = frac
    owner.frac_ = frac_
    var_type.frac = tensor_frac
    var_type.frac_ = tensor_frac_
    owner.gradient = gradient
    tensor_str = modules.get("torch._tensor_str")
    if tensor_str is None:
        tensor_str = modules["torch._tensor_str"] = _types_misc.ModuleType("torch._tensor_str")
        tensor_str.PRINT_OPTS = _PrintOptions()
        tensor_str._tensor_str = _default_tensor_str
    owner._tensor_str = tensor_str
