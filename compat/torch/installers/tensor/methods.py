"""Torch tensor methods ownership."""
import weakref
from ...fidelity import Fidelity, register_api_bindings, register_fidelity
from ...frontend import tensor_frontend
from ....transaction import set_attr
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from . import interleaved_rope
from .method_api import (
    _CAST_APIS, _UNARY_INPLACE_APIS,
    _api_fill,
    _api_masked_fill,
    _api_fill_diagonal,
    _api_zero,
    _api_add,
    _api_sub,
    _api_mul,
    _api_lerp,
    _api_lerp_,
    _api_addcmul_,
    _api_addcdiv_,
    _api_bitwise_and_,
    _api_bitwise_or_,
    _api_bitwise_xor_,
    _api_bitwise_left_shift_,
    _api_bitwise_right_shift_,
    _api_cumsum_,
    _api_div,
    _api_pow_,
    _api_clamp_min,
    _api_clamp_max,
    _api_clamp_min_,
    _api_clamp_max_,
    _api_clamp,
    _api_clamp_alias,
    _api_torch_clamp_,
    _api_tril_,
    _api_triu_,
    _torch_eq,
    _api_ne,
    _api_ne_alias,
    _api_nonzero,
    _api_exponential,
    _api_bernoulli,
    _api_bernoulli_out,
    _api_to_dense,
    _api_to_sparse,
    _api_to_sparse_csr,
    _api_is_inference,
    _api_array_wrap,
    _api_reversed,
    _api_normal,
    _api_random,
    _api_uniform,
    _api_tolist,
    _api_contiguous,
    _api_argwhere,
    _api_argwhere_alias,
    _api_hash,
    _api_nelement,
    _api_ndimension,
    _api_bool,
    _api_array,
    _api_is_floating_point,
    _api_is_complex,
    _api_is_signed,
    _api_storage,
    _api_untyped_storage,
    _api_storage_type,
    _api_resize_as_,
    _api_data_ptr,
    _api_format,
    _api_int,
    _api_float,
    _api_complex,
    _api_copy,
    _api_deepcopy,
    _api_dlpack,
    _api_dlpack_device,
    _internal_host_numpy,
    _api_share_memory,
    _api_is_shared,
    _api_is_contiguous,
    _api_is_leaf,
    _api_version,
    _api_is_sparse,
    _api_layout,
    _api_is_quantized,
    _api_retains_grad,
    _api_is_cpu,
    _api_is_mps,
    _api_is_xpu,
    _api_is_meta,
    _api_get_device,
    _api_storage_offset,
    _api_reduce_ex,
    _api_reduce,
    _api_is_nested,

    _BINARY_APIS,
    _DTYPE_BYTES,
    _DTYPE_TO_TYPENAME,
    _FP_DTYPES,
    _Storage,
    _T,
    _TYPENAME_TO_DTYPE,
    _TorchGradFn,
    _add,
    _sub,
    _addmm_method,
    _as_strided,
    _is_pinned,
    _pin_memory,
    _set_,
    _record_stream,
    _assign_data_owner,
    _attach_expand_grad_fn,
    _backward,
    _baddbmm,
    _baddbmm_,
    _cast_if_needed,
    _clamp,
    _complex_scalar_var,
    _copy_,
    _optimizer_update,
    _data_delete,
    _data_get,
    _data_owner_uses_device,
    _data_set,
    _device,
    _dtype_get,
    _element_size,
    _fill_opt_grads,
    _grad_fn,
    _grad_get,
    _grad_set,
    _invert,
    _ip,
    _is_basic_data_index,
    _is_basic_index,
    _is_cuda,
    _mH,
    _mT,
    _api_gt_,
    _api_lt_,
    _api_ge_,
    _api_le_,
    _api_eq_,
    _api_ne_,
    _api_bitwise_not_,
    _api_logical_and_,
    _api_logical_or_,
    _api_logical_xor_,
    _api_logical_not_,
    _api_true_divide_,
    _api_log1p_,
    _narrow,
    _new,
    _new_empty,
    _new_finish,
    _new_full,
    _new_ones,
    _new_tensor,
    _new_zeros,
    _nonzero,
    _norm_size,
    _numpy_data_value,
    _optimizer_maybe_has_fsdp_params,
    _register_leaf,
    _register_post_accumulate_grad_hook,
    _resolve_size,
    _restore_trainable_state,
    _retain_grad,
    _rg_get,
    _rg_set,
    _scalar_dtype_name,
    _set_data_owner,
    _squeeze,
    _unsqueeze,
    _stride,
    _repeat,
    _tile,
    _to,
    _type_as,
    _torch_contains,
    _torch_getitem,
    _torch_ne,
    _torch_setitem,
    _torch_where,
    _truediv_target,
    _var_cpu,
    _var_cuda,
    _var_detach,
    _var_detach_inplace,
    _var_get_device,
    _var_norm,
    _var_numpy,
    _var_item,
    _var_type,
    _write_data_owner_numpy,
    requires_grad_,
)
from ...context import get_install_context
from types import MappingProxyType

def _type_attribute(Var, name):
    # A frontend subclass inherits C descriptors and numeric slots; reading
    # only its own __dict__ silently misses the native implementation.
    for base in Var.__mro__:
        if name in vars(base):
            return vars(base)[name]
    return None


def _bind_native_fast_paths(jt):
    """Hand the native fast paths what they ask Python about.

    `src/bindings/pyjt/py_compat_fast.h`: whether a step is being captured,
    and -- through the kernel registry the native selector keeps -- whether
    a backend registered its own kernel for an op they build.
    """
    from jittor._runtime import dispatch
    from jittor._runtime.step_capture import tracing
    from jittor.ops import concatenation, indexing
    if dispatch._NATIVE_SELECT is None:
        dispatch._bind_native_select()
    selector_state = None
    getitem_selector_state = None
    if dispatch._NATIVE_SELECT is jt.core._kernel_select:
        selector_state = (
            vars(concatenation), dispatch.select_kernel, vars(dispatch),
            dispatch._NATIVE_DISPATCH_CONTEXT, dispatch._NATIVE_SELECT,
        )
        getitem_selector_state = (
            vars(indexing), indexing.try_dispatch, vars(dispatch), dispatch.select_kernel,
            dispatch._NATIVE_DISPATCH_CONTEXT, dispatch._NATIVE_SELECT,
        )
    jt.core._compat_fast_bind(tracing, concatenation._concat_after_kernel,
                             selector_state, getitem_selector_state)


def _bind_rocm_join_builder(jt, Var):
    """Freeze the ordinary ROCm concat owners only at frontend installation."""
    if not getattr(jt.compiler, 'has_rocm', False):
        return
    from jittor._runtime import dispatch, step_capture
    from jittor.ops import concatenation as native
    from jittor.backends.rocm import kernels
    from jittor.backends.rocm.kernels import concatenation as provider
    import inspect

    bind = jt.core._rocm_join_bind
    key = ('tensor.concat', 'rocm')
    wildcard = ('tensor.concat', '*')
    entries = dispatch._kernels.get(key, ())
    # User code may have re-registered the very same functions before this
    # frontend was installed. Their dtype/mode restrictions are still part of
    # selection, not implied by the callable identities alone.
    expected_dtypes = frozenset(('bool', 'int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32',
                                 'int64', 'uint64', 'float16', 'bfloat16', 'float32', 'float64'))
    if (len(entries) != 1 or entries[0].implementation is not kernels._concat
            or entries[0].supports is not kernels._supports_concat
            or entries[0].dtypes != expected_dtypes or entries[0].runtime_modes is not None
            or provider.DTYPES != expected_dtypes or provider._MAX_INPUTS != 32
            or provider._MAX_NUMEL != (1 << 31) - 1
            or provider._CL_MIN_ELEMENTS != (1 << 18) or dispatch._kernels.get(wildcard)):
        bind(None)
        return
    checks = [(dispatch._kernels, key, entries),
              (dispatch._kernels, wildcard, None)]
    owners = (
        (dispatch, ('_kernels', '_candidates', 'select_kernel', 'dispatch_context', '_NATIVE_SELECT')),
        (step_capture, ('tracing',)),
        (kernels, ('_concat', '_supports_concat')),
        (provider, ('concat', 'supported', '_geometry', '_copy', '_source', '_JOIN_HEADER',
                    '_output_requires_grad', '_stop_grad_outputs', 'dtype_name', 'DTYPES',
                    '_MAX_INPUTS', '_MAX_NUMEL', '_MEAN_MIN_ELEMENTS',
                    '_CL_MIN_ELEMENTS', '_dense_channels_last')),
        (native, ('_concat_after_kernel', '_concat_bounded', '_concat_direct', '_empty_where_the_inputs_are',
                  '_allocate_where_the_inputs_are')),
        (jt, ('code', 'empty', 'current_device')),
        (jt.core, ('dispatch_context', '_current_tensor_placement')),
    )
    checks.extend((vars(module), name, getattr(module, name))
                  for module, names in owners for name in names)
    attrs = ('dtype', 'shape', 'ndim', 'numel', '_storage_is_contiguous', 'placement_backend',
             'device_id', '_jittor_torch_force_cpu', '_has_view_provenance', '_autograd_version',
             '_storage_offset', '_storage_strides',
             'setitem', 'stop_grad', '__getattribute__', '__torch_function__')
    types = tuple((kind, tuple((name, inspect.getattr_static(kind, name, None)) for name in attrs))
                  for kind in dict.fromkeys((jt.Var, Var)))
    bind((tuple(checks), types, provider._source, provider._JOIN_HEADER,
          provider._MEAN_MIN_ELEMENTS, vars(native)))


def _install_chunk_adapter(Var, jt):
    """Use the native split-view dispatcher without changing Var.chunk."""
    native = jt.Var.chunk
    if Var is jt.Var or Var.chunk is not native:
        return
    make_chunk = getattr(jt.core, "_make_fast_chunk", None)
    # The dispatcher checks wrapper state, indexing hooks and capture mode.
    # On a miss, retain method slicing (including subclass __getitem__).
    dispatch = make_chunk(native, Var, None) if make_chunk is not None else native

    def chunk(x, chunks, dim=0):
        if type(chunks) is int and chunks <= 0:
            raise RuntimeError(f"chunk expects `chunks` to be greater than 0, got: {chunks}")
        if not x.ndim:
            raise RuntimeError("chunk expects at least a 1-dimensional tensor")
        # Other backends may attach fusion metadata in the original method.
        if type(x) is not Var or x.placement_backend not in (0, 1):
            return native(x, chunks, dim)
        parts = dispatch(x, chunks, dim)
        # The C++ function produces a tuple. Tensor.chunk historically returns a list.
        return tuple(parts) if type(parts) is tuple else parts

    Var.chunk = chunk


def _install_split_adapter(Var, jt):
    """Route Tensor.split through the native shared-storage split dispatcher."""
    native = jt.Var.split
    if Var is jt.Var or Var.split is not native:
        return
    make_split = getattr(jt.core, "_make_fast_split", None)
    dispatch = make_split(native, Var, None) if make_split is not None else native

    def split(self, split_size_or_sections=None, dim=0, **kwargs):
        if "split_size" in kwargs:
            if split_size_or_sections is not None:
                raise TypeError("split() got multiple values for argument 'split_size'")
            split_size_or_sections = kwargs.pop("split_size")
        if kwargs:
            raise TypeError(f"split() got unexpected keyword arguments: {', '.join(sorted(kwargs))}")
        if split_size_or_sections is None:
            raise TypeError("split() missing required argument: 'split_size'")
        if type(self) is not Var or self.placement_backend not in (0, 1):
            return native(self, split_size_or_sections, dim)
        return dispatch(self, split_size_or_sections, dim)

    Var.split = split


def _expand_one_element_spec(self, shape):
    """Compute ``(resolved_shape, strides)`` for widening a 1-element tensor, or None."""
    if getattr(self, "_torch_wrapper_meta", None) is not None or hasattr(self, "_nesting_depth"):
        return None
    if not hasattr(self, "stride") or not hasattr(self, "storage_offset"):
        return None
    src_shape = tuple(int(d) for d in self.shape)
    src_numel = 1
    for d in src_shape:
        src_numel *= d
    if src_numel != 1 or len(shape) < len(src_shape):
        return None
    pad = len(shape) - len(src_shape)
    resolved = []
    for i, dim in enumerate(shape):
        d = int(dim)
        if i < pad:
            if d < 0:
                return None
            resolved.append(d)
        else:
            sd = src_shape[i - pad]
            if d == -1:
                d = sd
            elif d != sd and sd != 1:
                return None
            if d < 0:
                return None
            resolved.append(d)
    tgt_numel = 1
    for d in resolved:
        tgt_numel *= d
    if tgt_numel <= 1:
        return None
    src_strides = tuple(int(s) for s in self.stride())
    if len(src_strides) != len(src_shape) or any(st < 0 for st in src_strides):
        return None
    ndim = len(resolved)
    strides = [0] * ndim
    for i in range(ndim - 1, -1, -1):
        td = resolved[i]
        if i >= pad:
            sd = src_shape[i - pad]
            st = src_strides[i - pad]
            strides[i] = 0 if (sd == 1 and td != 1) else st
        elif td == 1:
            strides[i] = resolved[i + 1] * strides[i + 1] if i + 1 < ndim else 1
        else:
            strides[i] = 0
    return resolved, strides


_META_EXPAND_FN_CACHE = weakref.WeakKeyDictionary()


def _make_meta_expand_view(jt, x, resolved, strides, off, tensor_type=None):
    native_off = int(x._storage_offset()) if hasattr(x, "_storage_offset") else 0
    target_type = type(x) if tensor_type is None else tensor_type
    with tensor_frontend(target_type, device="meta"):
        if off != native_off:
            backing = jt.core.meta_empty([off + 1], x.dtype, [])
            return jt.core.meta_strided_view(backing, resolved, strides, off)
        return jt.core.meta_strided_view(x, resolved, strides, 0)


def _meta_expand_fn_class(jt):
    base = jt.Function
    ref = _META_EXPAND_FN_CACHE.get(base)
    cls = None if ref is None else ref()
    if cls is None:
        class _MetaExpandOneElement(base):
            """Differentiable meta 1-element expand backed by native ``meta_strided_view``."""

            def execute(self, x, resolved, strides, off, jt_mod, tensor_type=None):
                self.src_shape = tuple(int(d) for d in x.shape)
                self.src_dtype = x.dtype
                view = _make_meta_expand_view(
                    jt_mod, x, resolved, strides, off, tensor_type
                )
                view.start_grad()
                return view

            def grad(self, grad_output):
                out = grad_output.sum().reshape(self.src_shape)
                return out.cast(self.src_dtype) if out.dtype != self.src_dtype else out

        _META_EXPAND_FN_CACHE[base] = weakref.ref(_MetaExpandOneElement)
        cls = _MetaExpandOneElement
    return cls


def _expand_one_element_view(jt, self, shape, native_call, meta_expand_fn=None, tensor_type=None):
    """Represent a widened 1-element Torch expand as a persistent 0-stride view."""
    spec = _expand_one_element_spec(self, shape)
    if spec is None:
        return _attach_expand_grad_fn(self, native_call())
    resolved, strides = spec
    off = int(self.storage_offset())
    if getattr(self, "_is_meta", False):
        meta_view = getattr(jt.core, "meta_strided_view", None)
        if callable(meta_view):
            if getattr(self, "requires_grad", False) and not jt.flags.no_grad:
                fn_cls = _meta_expand_fn_class(jt) if meta_expand_fn is None else meta_expand_fn
                res = fn_cls.apply(self, resolved, strides, off, jt, tensor_type)
            else:
                res = _make_meta_expand_view(jt, self, resolved, strides, off, tensor_type)
            if hasattr(res, "_set_storage_view_of"):
                res._set_storage_view_of(self, True)
            return res
        res = native_call()
        res._jittor_torch_meta_layout = (tuple(strides), off)
        return _attach_expand_grad_fn(self, res)
    if hasattr(self, "as_strided") and hasattr(self, "_physical_storage_numel"):
        phys_n = int(self._physical_storage_numel())
        if 0 <= off < phys_n:
            return self.as_strided(resolved, strides, off)
    return _attach_expand_grad_fn(self, native_call())


def _install_expand_shape_adapter(Var, jt):
    """Accept scalar tensor dimensions in ``Tensor.expand`` shape arguments.

    PyTorch permits a 0-D tensor (and SymInt-like scalar) as a dimension. A
    Jittor ``broadcast`` call receives a Python shape vector and therefore
    needs those values materialized as integers. Shape conversion is metadata
    handling; the expanded tensor remains a native view on its original
    device.
    """
    native = getattr(Var, "expand", None)
    if native is None or getattr(native, "_torch_shape_adapter", False):
        return
    meta_expand_fn = _meta_expand_fn_class(jt)

    def expand(self, *shape):
        if len(shape) == 1:
            head = shape[0]
            # A size can arrive as ``torch.Size`` (a tuple subclass), as a
            # plain sequence, or as Jittor's own ``Var.shape`` value -- a
            # NanoVector that is sequence-like but is neither a tuple nor an
            # int, so the old tuple/list test left it wrapped and ``int()``
            # then failed on the vector itself. Scalar dimensions (including
            # 0-D Vars, which expose ``dtype``) still pass through unchanged.
            if isinstance(head, (tuple, list)) or (
                not isinstance(head, (int, float, bool))
                and hasattr(head, "__len__")
                and not hasattr(head, "dtype")
            ):
                shape = tuple(head)
        normalized = tuple(int(value) for value in shape)
        return _expand_one_element_view(
            jt, self, normalized, lambda: native(self, *normalized), meta_expand_fn, Var
        )

    expand._torch_shape_adapter = True
    Var.expand = expand


def _install_expand_as_grad_adapter(Var, jt):
    """Give ``Tensor.expand_as`` torch's view identity when it is a no-op.

    ``Var.expand_as`` is the native ``broadcast_var``; a target shape equal to
    the source forwards the source itself. torch returns a non-leaf view, and
    DeepSpeed's ZeRO hook registration reads ``grad_fn.next_functions`` from
    it. Widen the Python surface here; the native var is untouched.
    """
    native = getattr(Var, "expand_as", None)
    if native is None or getattr(native, "_torch_expand_grad_adapter", False):
        return
    meta_expand_fn = _meta_expand_fn_class(jt)

    def expand_as(self, other):
        if not isinstance(other, Var):
            raise TypeError(
                f"expand_as(): argument 'other' (position 1) must be Tensor, not {type(other).__name__}"
            )
        other_shape = tuple(int(d) for d in other.shape)
        return _expand_one_element_view(
            jt, self, other_shape, lambda: native(self, other), meta_expand_fn, Var
        )

    expand_as._torch_expand_grad_adapter = True
    Var.expand_as = expand_as


def _bind_native_binary(jt, natives, mark_cpu_like):
    """Hand `_fast_binary` the native operators the frontend replaces.

    `natives` are the Var's own operators, captured before the frontend
    installs its promoting ones over them; see `method_api._FAST_BINARY`.
    """
    from . import method_api
    bind = getattr(jt.core, "_compat_fast_bind_binary", None)
    if bind is None:
        return
    # ACL keeps a Python float divisor in the tensor's dtype (see
    # `_true_division`); everywhere else the native path widens it the same way.
    bind(tuple(natives[name] for name in method_api._FAST_BINARY_OPERATORS), mark_cpu_like,
         not bool(getattr(jt.compiler, "has_acl", 0)))
    method_api._FAST_BINARY = jt.core._fast_binary


def _api_iter(self):
    if not self.ndim:
        raise TypeError("iteration over a 0-d tensor")
    if (self.ndim == 1 and self.placement_backend == 0
            and _jittor_dtype_name(self.dtype) == "bool"):
        from . import jt
        from .shape_api import _torch_unbind
        ctx = get_install_context(jt)
        unbind_fn = getattr(self.unbind, "__func__", None)
        default_unbind = ctx.state.get("default_tensor_unbind")
        if (type(self) is ctx.target_namespace.Tensor
                and getattr(self.unbind, "__self__", None) is self
                and (unbind_fn is _torch_unbind
                     or (default_unbind is not None and unbind_fn is default_unbind))):
            # Preserve scalar views and short-circuiting without keeping an
            # entire tuple of views alive. Bind to the original storage even
            # if the caller later rebinds the source tensor.
            view = self[:]
            return map(view.__getitem__, range(int(view.shape[0])))
    elems = self.unbind(0)
    if self.placement_backend in (1, 2):
        from jittor._runtime.host_cache import tag_iter_elements
        elems = tag_iter_elements(self, elems)
    return iter(elems)


def _install_data_getter_fastpath(target, tensor_type):
    backend = get_install_context(target).native_backend
    factory = getattr(backend.core, "_make_plain_data_metadata", None)
    if tensor_type is backend.Var or factory is None:
        return
    descriptor = vars(tensor_type).get("data")
    if not isinstance(descriptor, property) or descriptor.fget is not _data_get:
        return
    types = (tensor_type,)
    parameter = getattr(getattr(target, "nn", None), "Parameter", None)
    if isinstance(parameter, type) and issubclass(parameter, tensor_type):
        types += (parameter,)
    # The native lookup reads this exact builtin without invoking a metaclass
    # or a user descriptor. Its tuple context remains visible to cyclic GC.
    tensor_type._torch_plain_data_metadata = factory(types)


def _install_tensor_methods(g, Var, _DTYPE_OBJS=None):
    # Var.dtype natively returns jittor's NanoString, which is unhashable and
    # not == to torch dtype objects. Return the canonical immutable frontend
    # dtype so `t.dtype in {torch.float16, ...}` and dictionary keys work.
    from importlib import import_module as _import_module
    _owner = _import_module(__package__)
    _bind_native_fast_paths(_owner.jt)
    _NativeVar = _owner.jt.Var
    _install_chunk_adapter(Var, _owner.jt)
    _install_split_adapter(Var, _owner.jt)
    _install_expand_shape_adapter(Var, _owner.jt)
    _install_expand_as_grad_adapter(Var, _owner.jt)
    register_api_bindings(Var, 'torch.Tensor', ('chunk',), Fidelity.APPROXIMATE,
        'Shared-storage chunk views with the historical Jittor list return type')
    Var.__iter__ = _api_iter
    _native_operators = {name: getattr(Var, name, None)
                         for name in (*_BINARY_APIS, '__ne__')}
    _bind_native_binary(_owner.jt, _native_operators, _owner._mark_cpu_like)

    if _jittor_dtype_name(_DTYPE_OBJS) is not None and not getattr(Var, "_dtype_wrapped", False):
        try:
            _native_desc = _type_attribute(Var, "dtype")  # C getset_descriptor
            if _native_desc is not None:
                # What `_dtype_get` needs, kept on the type it serves: the
                # native descriptor and this installation's dtype objects.
                Var._frontend_native_dtype = _native_desc
                Var._frontend_dtype_objects = _DTYPE_OBJS
                # `_dtype_get`, natively: every operator reads it.
                Var.dtype = property(_owner.jt.core._frontend_dtype)
                Var._dtype_wrapped = True
        except _owner.EXPECTED as exc:
            _owner.swallowed("torch/installers/tensor.py _install_tensor_methods: _native_desc = Var.__dict__.get('dtype') # C getset_des...", exc)

    if not hasattr(Var, "_vj_native_data_descriptor"):
        native_data_descriptor = _type_attribute(Var, "data")
        if native_data_descriptor is not None:
            Var._vj_native_data_descriptor = native_data_descriptor
    _native_data_descriptor = getattr(Var, "_vj_native_data_descriptor", None)

    # torch parity for `x[bool_mask] = value` when the mask has lower rank than
    # `x` and `value` carries redundant leading size-1 batch axes. Torch assigns
    # a RHS shaped like (1, N, C) into the selected region shaped (N, C); jittor's
    # native setitem rejects the extra leading axis. This path is used by
    # TRELLIS/o_voxel texture baking (`attrs[mask] = grid_sample_3d(...)`).
    _orig_setitem = Var.__setitem__
    if not getattr(_orig_setitem, "_torch_mask_bcast", False):
        _torch_setitem._torch_mask_bcast = True
        Var.__setitem__ = _torch_setitem

    Var._optimizer_update = _optimizer_update

    # in-place tensor ops torch code uses heavily (jittor exposes assign()).
    # _ip() preserves grad-tracking: jittor's assign() adopts the source's
    # stop_grad flag, which would freeze a trainable parameter.
    if not hasattr(Var, "copy_"):
        Var.copy_ = _copy_

    # Keep legacy allocations on the Torch frontend, including their views.
    Var.new = _new

    # torch's new_*(size, *, dtype=, device=, requires_grad=) factory methods.
    # jittor's native new_ones/new_zeros only take a size, so override to accept
    # torch kwargs (dtype defaults to self's dtype, like torch).
    Var.new_ones = _new_ones
    Var.new_zeros = _new_zeros
    Var.new_full = _new_full
    Var.new_empty = _new_empty
    Var.new_tensor = _new_tensor
    # Override the native methods even when they already exist. Transformers
    # initializes parameters through ``param.data.normal_()/zero_()/fill_()``
    # inside @torch.no_grad(); Jittor's native bound initializers adopt the
    # constant source's stop-grad flag and permanently freeze the parameter.
    Var.fill_ = _api_fill
    Var.masked_fill_ = _api_masked_fill
    Var.fill_diagonal_ = _api_fill_diagonal
    Var.zero_ = _api_zero
    Var.add = _add
    Var.add_ = _api_add
    Var.sub = _sub
    Var.subtract = _sub
    Var.sub_ = _api_sub
    Var.mul_ = _api_mul
    Var.multiply_ = _api_mul
    Var.div_ = _api_div
    Var.pow_ = _api_pow_
    # Native augmented assignment preserves a formerly frozen destination's
    # stop-grad policy. Torch instead connects it to a differentiable RHS,
    # just as add_/sub_/mul_/div_ already do through the shared _ip owner.
    Var.__iadd__ = _api_add
    Var.lerp = _api_lerp
    Var.lerp_ = _api_lerp_
    Var.addcmul_ = _api_addcmul_
    Var.addcdiv_ = _api_addcdiv_
    Var.__isub__ = _api_sub
    Var.__imul__ = _api_mul
    Var.__itruediv__ = _api_div
    Var.__ipow__ = _api_pow_
    # in-place unary math ops (recurrent_gemma uses x.log_(); common torch idioms)
    for name, implementation in _UNARY_INPLACE_APIS.items():
        if name in ("abs_", "deg2rad_", "erf_", "erfinv_", "rad2deg_", "reciprocal_", "rsqrt_", "hardsigmoid_", "hardswish_", "log2_", "sqrt_", "sigmoid_") or not hasattr(Var, name):
            setattr(Var, name, implementation)
    Var.tril_ = _api_tril_
    Var.triu_ = _api_triu_
    # torch.clamp(input, min=None, max=None) and Tensor.clamp(min=, max=)
    # accept min/max as keyword args, either of which may be None. jittor's
    # native clamp only takes them positionally and rejects the keywords (it
    # also exposes `low`/`high` names, not `min`/`max`). Wrap both the
    # top-level op and the method so torch's keyword form works, while plain
    # positional calls (jittor's own usage) pass straight through unchanged.
    _native_clamp = _owner.jt.clamp
    g.clamp = _clamp
    g.clip = _clamp                      # torch.clip is an alias of torch.clamp
    # torch.clamp_min / clamp_max free functions (3DGS gm:159 clamps distCUDA2)
    g.clamp_min = _api_clamp_min
    g.clamp_max = _api_clamp_max
    Var.clamp = _api_clamp
    Var.clip = Var.clamp
    Var.clamp_ = _api_clamp_alias
    g.clamp_ = _api_torch_clamp_
    Var.clip_ = Var.clamp_
    Var.clamp_min_ = _api_clamp_min_
    Var.clamp_max_ = _api_clamp_max_
    Var.gt_ = _api_gt_
    Var.lt_ = _api_lt_
    Var.ge_ = _api_ge_
    Var.le_ = _api_le_
    Var.eq_ = _api_eq_
    Var.ne_ = _api_ne_
    Var.bitwise_not_ = _api_bitwise_not_
    Var.logical_and_ = _api_logical_and_
    Var.logical_or_ = _api_logical_or_
    Var.logical_xor_ = _api_logical_xor_
    Var.logical_not_ = _api_logical_not_
    register_api_bindings(
        Var, "torch.Tensor", ("bitwise_not_", "logical_and_", "logical_or_", "logical_xor_", "logical_not_"),
        Fidelity.APPROXIMATE, "In-place logical and bitwise writes use the native tensor operators.")
    Var.true_divide_ = _api_true_divide_
    Var.log1p_ = _api_log1p_


    g.eq = _torch_eq
    Var.eq = _torch_eq
    g.ne = _torch_ne
    g.not_equal = _torch_ne
    Var.ne = _api_ne
    Var.__ne__ = _api_ne_alias

    # torch's Tensor.nonzero(as_tuple=False) returns an (N, ndim) index matrix;
    # nonzero(as_tuple=True) instead returns a tuple of ndim 1-D index Vars (one
    # per dimension) -- transformers/diffusers use the tuple form for advanced
    # indexing. jittor's nonzero only returns the matrix and rejects as_tuple.
    _native_nonzero = get_install_context(g).state["core_native_api"]["nonzero"]
    Var.nonzero = _nonzero
    g.nonzero = _api_nonzero
    # torch-compat: torch.argwhere(input) / Tensor.argwhere() -> the indices of the
    # nonzero elements as an (N, ndim) matrix (identical to nonzero(as_tuple=False)).
    if not hasattr(g, "argwhere"):
        g.argwhere = _api_argwhere
    if not hasattr(Var, "argwhere"):
        Var.argwhere = _api_argwhere_alias
    Var.exponential_ = _api_exponential
    Var.bernoulli_ = _api_bernoulli
    Var.bernoulli = _api_bernoulli_out
    Var.to_dense = _api_to_dense
    Var.to_sparse = _api_to_sparse
    Var.to_sparse_coo = _api_to_sparse
    Var.to_sparse_csr = _api_to_sparse_csr
    register_api_bindings(
        Var, "torch.Tensor", ("to_sparse", "to_sparse_coo", "to_sparse_csr"),
        Fidelity.APPROXIMATE, "Convert strided tensors to sparse COO/CSR wrappers.",
    )
    Var.is_inference = _api_is_inference
    Var.__array_wrap__ = _api_array_wrap
    Var.__reversed__ = _api_reversed
    Var.normal_ = _api_normal
    Var.random_ = _api_random
    Var.uniform_ = _api_uniform

    # torch tensors are hashable by identity (they define __eq__ elementwise but
    # keep an id-based __hash__). jittor's Var defines __eq__ and so becomes
    # unhashable, breaking `var in set_of_vars` / dict keys in peft. Restore an
    # identity hash. Membership tests use hash first, then `is`, so this matches
    # torch semantics without invoking elementwise __eq__.
    if Var.__hash__ is None:
        Var.__hash__ = _api_hash

    # element_size / nelement (torch byte-accounting helpers)
    if not hasattr(Var, "element_size"):
        Var.element_size = _element_size
    if not hasattr(Var, "nelement"):
        Var.nelement = _api_nelement
    if not hasattr(Var, "ndimension"):
        Var.ndimension = _api_ndimension
    Var.__bool__ = _api_bool
    _native_array = Var.__array__
    Var.__array__ = _api_array

    # torch dtype predicates on the tensor itself. transformers computes
    # model.dtype via `next(p.dtype for p in params if p.is_floating_point())`,
    # so save_pretrained needs these.
    if not hasattr(Var, "is_floating_point"):
        Var.is_floating_point = _api_is_floating_point
    if not hasattr(Var, "is_complex"):
        Var.is_complex = _api_is_complex
    if not hasattr(Var, "is_signed"):
        Var.is_signed = _api_is_signed

    # torch storage introspection: peft/safetensors call tensor.storage()
    # .data_ptr() / .untyped_storage().nbytes() to detect shared/tied weights.
    # Expose the native allocation address so detached aliases and offset
    # views retain their shared storage identity.
    Var.storage = _api_storage
    Var.untyped_storage = _api_untyped_storage
    Var.storage_type = _api_storage_type
    Var.resize_as_ = _api_resize_as_
    register_api_bindings(
        Var, "torch.Tensor", ("storage_type", "resize_as_"),
        Fidelity.APPROXIMATE, "Typed storage class query and template-shaped in-place resize.",
    )
    Var.record_stream = _record_stream
    register_fidelity(
        "torch.Tensor.record_stream", _record_stream, Fidelity.APPROXIMATE,
        "Synchronizes native work before storage can be reused; logical CUDA "
        "streams have no independent allocator lifetime.")
    if not hasattr(Var, "data_ptr"):
        # Tensor.data_ptr is the first element address, not Python object
        # identity. The native accessor synchronizes without migrating it.
        Var.data_ptr = _api_data_ptr
    # Query the physical layout, including stride-zero expanded storage.
    if not hasattr(Var, "is_contiguous"):
        Var.is_contiguous = _api_is_contiguous

    _native_add = g.add
    g.add = _add
    g.sub = _sub
    g.subtract = _sub

    g.cumsum = _owner.cumsum
    Var.cumsum = _owner.cumsum
    Var.cumsum_ = _api_cumsum_
    # cumprod has the same ACL fragility; keep the presence guard.
    if _owner._NATIVE_CUMPROD is not None:
        g.cumprod = _owner.cumprod
        Var.cumprod = _owner.cumprod

    # bitwise/logical operators torch supports on tensors
    if not hasattr(Var, "__invert__"):
        Var.__invert__ = _invert

    Var.device = property(_device)

    # torch's Tensor.get_device(): the device index, -1 for a CPU tensor.
    Var.get_device = _var_get_device

    Var.__contains__ = _torch_contains
    _orig_getitem = getattr(Var, "__getitem__", None)
    if _orig_getitem is not None and not getattr(_orig_getitem, "_torch_cpu_residency", False):

        _torch_getitem._torch_cpu_residency = True
        Var.__getitem__ = _torch_getitem


    # torch's Tensor.data returns a detached *tensor* (and is assignable:
    # `param.data = new_tensor`). jittor's native Var.data returns a numpy
    # ndarray, breaking `param.data.to(...)`. Override to torch semantics.
    if not getattr(Var, "_data_wrapped", False):
        Var.data = property(_data_get, _data_set, _data_delete)
        Var._data_wrapped = True
    _install_data_getter_fastpath(g, Var)

    # jittor's native Var.__reduce__ is `(Var, (self.data,))`, which assumes
    # .data is a numpy ndarray. The shim above redefines .data to return a Var,
    # so the stock reduce recurses forever (pickle re-reduces the Var arg). Make
    # Vars picklable by serializing through numpy + dtype (needed for Ray to
    # ship token tensors to reward actors, torch.multiprocessing, etc.).
    Var._jt_host_numpy = _internal_host_numpy
    if not getattr(Var, "_reduce_wrapped", False):
        if Var is not _NativeVar:
            from .printing import format_torch_tensor
            Var.__reduce__ = lambda self: _api_reduce_ex(self, 2)
            Var.__reduce_ex__ = _api_reduce_ex
            Var.__repr__ = format_torch_tensor
            Var.__str__ = format_torch_tensor
            Var.__format__ = _api_format
            Var.__int__ = _api_int
            Var.__float__ = _api_float
            Var.__complex__ = _api_complex
            Var.__array_priority__ = 1000
            Var.__copy__ = _api_copy
            Var.__deepcopy__ = _api_deepcopy
            Var.__dlpack__ = _api_dlpack
            Var.__dlpack_device__ = _api_dlpack_device
        else:
            Var.__reduce__ = _api_reduce
        Var._reduce_wrapped = True

    # Leaf registry for the no-optimizer backward() path (below): torch's
    # loss.backward() accumulates grads into the .grad of every leaf that
    # requires grad, but jittor has no graph-walk to recover those leaves. So
    # track Vars whose grad was explicitly enabled through the torch-facing
    # API (requires_grad=True / requires_grad_()). The identity index weakly
    # references independent Tensor holders; native leaf identity decides
    # whether a registered holder participates. Legacy Vars keep their pruning.

    # Override requires_grad with a Python property even though jittor exposes a
    # native getset descriptor: the native setter maps directly to start_grad/
    # stop_grad (identical semantics), but we additionally register the Var as a
    # leaf so the no-optimizer loss.backward() path (below) can find it. This is
    # behavior-preserving for the getter/setter; it only adds leaf bookkeeping.
    if not isinstance(_type_attribute(Var, "requires_grad"), property):
        _native_requires_grad = _type_attribute(Var, "requires_grad")
        set_attr(Var, "_frontend_native_requires_grad", _native_requires_grad)
        Var.requires_grad = property(_rg_get, _rg_set)

    Var.requires_grad_ = requires_grad_

    # ------------------------------------------------------------------
    # torch-style autograd bridge: loss.backward() / param.grad
    # ------------------------------------------------------------------
    # jittor has no tensor-level backward(); gradients flow through
    # `optimizer.backward(loss)` then `optimizer.step()`. torch/accelerate
    # instead call `loss.backward()`, read/modify `param.grad` (grad clipping),
    # then call `optimizer.step()` with no loss. We bridge the two:
    #   * loss.backward(): route to the active optimizer's backward(loss),
    #     which fills pg["grads"]; then expose those grad Vars on each param.
    #   * param.grad: getter returns the optimizer-held grad Var (so in-place
    #     clipping mutates the very Var that step() consumes); setter stores it.


    Var.backward = _backward

    from .subclass_support import _NamedTensorProperty
    Var.grad = _NamedTensorProperty(_grad_get, _grad_set, name="grad")
    Var._grad = _NamedTensorProperty(_grad_get, _grad_set, name="_grad")

    # The core query is the source of truth for torch's backward-graph view.
    # Keep the compatibility spelling on Var so it follows the graph instead
    # of silently calling every intermediate a leaf.
    Var.is_leaf = property(_api_is_leaf)
    Var._version = property(_api_version)
    register_api_bindings(Var, 'torch.Tensor', ('_version',), Fidelity.EXACT,
                          'Read the native shared logical-write counter without a Python cache.')
    Var.is_sparse = property(_api_is_sparse)
    Var.layout = property(_api_layout)
    Var.is_quantized = property(_api_is_quantized)
    register_api_bindings(Var, 'torch.Tensor', ('is_quantized',), Fidelity.EXACT,
                          'Native Var has no quantized tensor storage.')
    register_api_bindings(Var, 'torch.Tensor', ('is_sparse',), Fidelity.EXACT,
                          'Native Var has dense storage; sparse construction is unsupported.')
    register_api_bindings(Var, 'torch.Tensor', ('layout',), Fidelity.APPROXIMATE,
                          'Native Var reports the frontend strided layout for dense storage and views.')
    # torch's nested-tensor flag; jittor has no nested tensors -> always False.
    if not hasattr(Var, "is_nested"):
        Var.is_nested = property(_api_is_nested)
    # torch exposes an opaque node object here.  The shim cannot expose a
    # torch autograd Node, but the core supplies a stable node id and a
    # diagnostic name.  Equality/hash use the node id so repeated reads on
    # tensors from the same producing op have the expected identity semantics.


    Var.grad_fn = property(_grad_fn)
    # torch's retain_grad() marks a NON-leaf tensor so its .grad is populated
    # after backward (normally only leaves keep .grad). Registration follows
    # the holder's lifetime, including repeated or interleaved backward graphs.
    Var.retain_grad = _retain_grad
    Var.register_post_accumulate_grad_hook = _register_post_accumulate_grad_hook
    register_api_bindings(Var, 'torch.Tensor', ('register_hook',), Fidelity.APPROXIMATE,
                          'Native complete-gradient hooks preserve leaf identity and propagate '
                          'replacement gradients. Worker graph IDs and private Node APIs are unavailable.')
    register_api_bindings(Var, 'torch.Tensor', ('register_post_accumulate_grad_hook',),
                          Fidelity.APPROXIMATE,
                          'Observers run after existing leaf/optimizer accumulation and before '
                          'final callbacks. Native graph scheduling does not reproduce PyTorch '
                          'interleaving between different leaves.')
    Var.retains_grad = property(_api_retains_grad)

    Var.to = _to
    Var.type_as = _type_as

    # Jittor stores torch 0-D scalars as one-element Vars. Preserve a lightweight
    # provenance marker through the copy-like methods used before host export,
    # then expose the scalar shape only at the Python/NumPy boundary.
    _native_detach = Var.detach
    Var.detach = _var_detach
    Var.detach_ = _var_detach_inplace
    register_api_bindings(Var, 'torch.Tensor', ('detach_',), Fidelity.APPROXIMATE,
                          'Native leaf policy or storage-sharing detached rebinding preserves '
                          'reverse-mode history for earlier consumers. Views are rejected; '
                          'forward-mode AD is unsupported.')

    _native_numpy = Var.numpy
    Var.numpy = _var_numpy
    Var.item = _var_item
    Var.tolist = _api_tolist

    # torch's Tensor.cpu()/.cuda() MIGRATE the tensor's residency (native exts
    # check tensor.is_cpu()). jittor's base Var.cpu just clones (stays on GPU)
    # and Var.cuda only flips the global flag, so override both to actually move
    # the data: .cpu() rebuilds the Var under the host allocator, .cuda() under
    # the device allocator. Var.location()/jtorch's C++ is_cpu() then agree.
    Var.cpu = _var_cpu
    Var.cuda = _var_cuda

    # ---- integer/float dtype cast methods (torch parity) ----
    # jittor aliases Var.long = Var.int32 and Var.int = Var.int32, so BOTH
    # .long() and (from a non-int32 input) the torch dtype is wrong: torch's
    # .long() is int64, .int() is int32. It also lacks .short()/.byte()/.char().
    # Pin every cast method to torch's EXACT dtype. (.bool()/.half()/.double()/
    # .float()/.float32()/.int64()/... were already correct, but reassigning
    # them through .cast is behavior-identical and keeps the mapping in one place.)
    _CAST_METHOD_DTYPE = {
        "byte": "uint8", "char": "int8", "short": "int16", "int": "int32",
        "long": "int64", "half": "float16", "float": "float32",
        "double": "float64", "bfloat16": "bfloat16", "bool": "bool",
    }

    for name, implementation in _CAST_APIS.items():
        setattr(Var, name, implementation)

    Var.flatten = interleaved_rope.flatten

    # torch's Tensor.type(): with a dtype/typed-tensor-name it casts; with no
    # argument it returns the torch type-NAME string ('torch.FloatTensor' ...).
    Var.type = _var_type

    # ---- torch-parity binary-op type promotion ----
    # jittor's native arithmetic operators keep the LEFT/narrower operand's dtype
    # for mixed-dtype Var op Var (int32+int64 -> int32, float32+float64 -> float32,
    # float16+int64 -> float32, uint8+int8 -> int8), silently losing range/precision
    # vs torch. torch instead promotes BOTH operands to result_type, then computes.
    # Wrap the affected operators to do exactly that: when the other operand is a Var
    # of a DIFFERENT dtype, cast both to the promoted dtype and call the original
    # native op (now same-dtype -> jittor returns the promoted dtype). All other
    # paths -- matching dtypes, or a Python scalar (jittor already matches torch:
    # int scalar keeps the int dtype, float scalar lifts int->float32) -- pass
    # straight through to the native op, so nothing else changes.
    # True division ('/') has its OWN rule (always float) and is wrapped separately
    # just below; the operators wrapped here follow the plain promotion lattice.
    # jittor's native binary ops ALSO corrupt unsigned dtypes even when both
    # operands match (uint8+uint8 -> int8, uint16+uint16 -> int16) -- a C++
    # binary_dtype_infer quirk we cannot touch. So the wrapper post-corrects the
    # native result to the torch-expected dtype whenever they differ, which both
    # restores unsigned results and double-guards the mixed-dtype promotion.

    # (opname, reflected?) -- reflected ops receive the *other* operand as the left
    # value, but promotion is symmetric so the same body is correct.

    # True division ('/') is the documented special case: torch ALWAYS yields a
    # float. The result dtype is result_type(a, b) when that is already floating
    # (so float16/int64 -> float16, float32/float64 -> float64), otherwise the
    # default float dtype (so every integral pair, incl. int64/int32 and int8/int8,
    # -> float32). jittor instead follows numpy's "int -> float of matching width"
    # (int64/int32 -> float64, int8/int8 -> float16, float16/int64 -> float64),
    # which loses torch parity. Cast operands to the torch target float, then div.

    # Preserve identity for dense storage; actual transpose/broadcast views
    # materialize through the native contiguous op and retain their gradient.
    from . import method_api
    from jittor.ops.tensor_protocol import contiguous as native_contiguous
    method_api._FAST_CONTIGUOUS = getattr(_owner.jt.core, "_fast_contiguous", None)
    method_api._NATIVE_CONTIGUOUS = native_contiguous
    Var.contiguous = _api_contiguous
    # torch's Tensor.is_cuda / .is_cpu report the tensor's ACTUAL residency.
    # A Var built/migrated to host (torch.zeros(device='cpu'), .cpu()) is on the
    # CPU even under global use_cuda=1, so read Var.location() rather than the
    # global flag (matches jtorch's C++ is_cuda()/is_cpu()). When CUDA is off
    # everything is host-resident.
    Var.is_cuda = property(_is_cuda)
    Var.is_cpu = property(_api_is_cpu)
    Var.is_mps = property(_api_is_mps)
    Var.is_xpu = property(_api_is_xpu)
    Var.is_meta = property(_api_is_meta)
    # torch's Tensor.get_device(): CUDA device index, or -1 for CPU tensors.
    # 3DGS's fallback ssim (utils/loss_utils.py) does window.cuda(img.get_device()).
    if not hasattr(Var, "get_device"):
        Var.get_device = _api_get_device

    # torch's Tensor.narrow(dim, start, length): a view of `length` elements
    # starting at `start` along `dim` (jittor has no narrow; use a slice).
    if not hasattr(Var, "narrow"):
        Var.narrow = _narrow

    # Tensor strides come from the native storage descriptor, not shape math.
    if not hasattr(Var, "stride"):
        Var.stride = _stride
    if not hasattr(Var, "storage_offset"):
        Var.storage_offset = _api_storage_offset
    # as_strided over a contiguous buffer == gather at linear offsets
    #   out[i0,i1,...] = flat[storage_offset + sum_d i_d * stride[d]]
    # Built with broadcast arange grids; routed through jittor advanced-indexing so
    # the backward is the correct scatter-add (overlapping windows read shared inputs).
    if not hasattr(Var, "as_strided"):
        Var.as_strided = _as_strided
    # `set_` re-points a tensor at another's storage; the shim has no byte
    # storage, so it materializes the source's elements (see _set_).
    if not hasattr(Var, "set_"):
        Var.set_ = _set_
    if not hasattr(Var, "is_pinned"):
        Var.is_pinned = _is_pinned
    if not hasattr(Var, "pin_memory"):
        Var.pin_memory = _pin_memory
    if not hasattr(Var, "share_memory_"):
        Var.share_memory_ = _api_share_memory
    if not hasattr(Var, "is_shared"):
        Var.is_shared = _api_is_shared
    # These two used to contradict each other -- `pin_memory()` returned
    # `self` (a device tensor, on an accelerator) while `is_pinned()` was a
    # bare `return False` -- so state the one restriction that is left.
    register_fidelity(
        "torch.Tensor.pin_memory", _pin_memory, Fidelity.APPROXIMATE,
        "Allocates page-locked host storage on CUDA for asynchronous "
        "non_blocking H2D transfers (with host-resident copy fallback on "
        "CPU-only builds); a tensor already on an accelerator is copied to "
        "pinned host storage rather than refused.")
    register_fidelity(
        "torch.Tensor.is_pinned", _is_pinned, Fidelity.APPROXIMATE,
        "On CUDA builds, checks physical page-locked host storage residency "
        "(preserved across zero-copy views); on CPU-only builds, tracks "
        "tensors produced by pin_memory().")

    # torch's Tensor.where(condition, other): elements of *self* where condition is
    # True, else from `other`. jittor's native Var.where treats *self* as the condition
    # (ternary(self, a, b)) -- the opposite role -- so `t.where(cond, other)` silently
    # returned `cond` cast to t's dtype (breaks e.g. longformer's _mask_invalid_locations
    # edge masking). Add the torch 2-arg method semantics while preserving jittor's
    # native 0/1-arg form (nonzero indices), used by contrib.py. No jittor-core caller
    # uses the 2-arg method form, so this only fixes, never regresses.
    if not getattr(Var.where, "_torch_where_compat", False):
        _jt_var_where = Var.where
        _torch_where._torch_where_compat = True
        Var.where = _torch_where

    # torch's Tensor.tile(*dims): like numpy.tile -- when fewer dims than the
    # tensor rank are given, dims are left-padded with 1. jittor's repeat
    # already implements exactly this padding, so route tile through it.
    if not hasattr(Var, "tile"):
        Var.tile = _tile
    Var.repeat = _repeat

    # torch's Tensor.squeeze(dim=None): differs from jittor's in two ways --
    #   * squeeze(dim) where that dim's size != 1 is a NO-OP in torch, but
    #     jittor asserts (AssertionError). Models call x.squeeze(d) defensively.
    #   * torch 2.0+ accepts a tuple/list of dims (squeeze((0,2))); jittor's
    #     native squeeze only takes a single int (raises TypeError on a tuple).
    # Wrap to match torch while delegating the actual op to jittor's squeeze.
    _native_squeeze = Var.squeeze
    Var.squeeze = _squeeze
    if Var is not _NativeVar:
        Var.unsqueeze = _unsqueeze

    # torch's Tensor.baddbmm(batch1, batch2, *, beta=1, alpha=1):
    #   out = beta * self + alpha * (batch1 @ batch2)   (batched matmul)
    # jittor exposes a module-level baddbmm but no Var method (bloom calls
    # the method form). Mirror torch's keyword-only beta/alpha here.
    if not hasattr(Var, "baddbmm"):
        Var.baddbmm = _baddbmm
    if not hasattr(Var, "baddbmm_"):
        Var.baddbmm_ = _baddbmm_
    if not hasattr(Var, "bitwise_and_"):
        Var.bitwise_and_ = _api_bitwise_and_
    if not hasattr(Var, "bitwise_or_"):
        Var.bitwise_or_ = _api_bitwise_or_
    if not hasattr(Var, "bitwise_xor_"):
        Var.bitwise_xor_ = _api_bitwise_xor_
    if not hasattr(Var, "bitwise_left_shift_"):
        Var.bitwise_left_shift_ = _api_bitwise_left_shift_
    if not hasattr(Var, "bitwise_right_shift_"):
        Var.bitwise_right_shift_ = _api_bitwise_right_shift_
    # torch's Tensor.addmm(mat1, mat2, *, beta=1, alpha=1):
    #   out = beta * self + alpha * (mat1 @ mat2)   (2-D matmul)
    if not hasattr(Var, "addmm"):
        Var.addmm = _addmm_method

    # torch's Tensor.T: reverse ALL dims (a deprecated-but-ubiquitous alias for
    # x.permute(reversed(range(ndim)))); a no-op for ndim < 2. jittor lacks it.
    if not isinstance(getattr(Var, "T", None), property):
        Var.T = property(_T)
    # torch's Tensor.mT: swap the last two dims (batched matrix transpose);
    # requires ndim >= 2. Used by modern attention code (q.mT @ k etc.).
    if not isinstance(getattr(Var, "mT", None), property):
        Var.mT = property(_mT)
    if not isinstance(getattr(Var, "mH", None), property):
        Var.mH = property(_mH)

    # torch's Tensor.norm(p='fro', dim=None, keepdim=False, dtype=None):
    # default (dim=None) reduces over ALL dims to a 0-dim scalar -- but jittor's
    # native Var.norm defaults to dim=-1 (per-row). Override to torch semantics
    # while STAYING compatible with jittor's internal positional convention
    #   jt.norm(x, p=2, dim=-1, keepdims=False, eps=1e-30, keepdim=False)
    # which callers like misc.normalize use as input.norm(p, dim, True, eps).
    # The collision is the 4th positional: torch=dtype, jittor=eps. Disambiguate
    # by type (a number -> jittor eps; a dtype/str/None -> torch dtype). When dim
    # is given explicitly (the only way internal callers reach here) behavior is
    # identical to before; only the dim=None default changes to a full reduce.
    _norm_via = _owner._torch_norm_impl
    _native_norm = Var.norm  # jittor's native Var.norm (eps-floored, dim=-1)
    Var.norm = _var_norm

    _context = get_install_context(g)
    _context.state["tensor_native_api"] = MappingProxyType({
        'operators': MappingProxyType(_native_operators),
        '_DTYPE_OBJS': locals().get('_DTYPE_OBJS'),
        '_jt_var_where': locals().get('_jt_var_where'),
        '_native_add': locals().get('_native_add'),
        '_native_clamp': locals().get('_native_clamp'),
        '_native_data_descriptor': locals().get('_native_data_descriptor'),
        '_native_desc': locals().get('_native_desc'),
        '_native_detach': locals().get('_native_detach'),
        '_native_nonzero': locals().get('_native_nonzero'),
        '_native_norm': locals().get('_native_norm'),
        '_native_numpy': locals().get('_native_numpy'),
        '_native_array': locals().get('_native_array'),
        '_native_requires_grad': locals().get('_native_requires_grad'),
        '_native_inplace_version': _type_attribute(Var, 'inplace_version'),
        '_native_squeeze': locals().get('_native_squeeze'),
        '_norm_via': locals().get('_norm_via'),
        '_orig_getitem': locals().get('_orig_getitem'),
        '_orig_setitem': locals().get('_orig_setitem'),
        '_native_functional_setitem': _type_attribute(Var, 'setitem'),
    })

    for name, implementation in _BINARY_APIS.items():
        if _native_operators[name] is not None:
            setattr(Var, name, implementation)

    # These native white-listed ops widen half results by design. Keep that
    # native policy separate from Torch's public Tensor/function boundaries.
    from ..numerical.elementwise import exp, pow
    from ...native_api import tensor_unique as _torch_unique
    g.exp = Var.exp = exp
    g.pow = Var.pow = pow
    Var.unique = _torch_unique
    register_api_bindings(g, 'torch', ('exp', 'pow', 'sub', 'subtract'), Fidelity.APPROXIMATE,
        'Native math with Torch low-precision result dtypes outside explicit autocast; existing device and numerical limitations remain')
    register_api_bindings(Var, 'torch.Tensor', ('exp', 'pow', 'unique'), Fidelity.APPROXIMATE,
        'Shares the public function implementation and preserves native explicit autocast policy')

    register_api_bindings(Var, 'torch.Tensor',
        ('T', '__array__', '__bool__', '__iadd__', '__isub__', '__imul__', '__itruediv__', '__deepcopy__', '__getitem__', '__hash__', '__invert__', '__ne__', '__reduce__', '__reduce_ex__', '__setitem__', 'add_', 'addcdiv_', 'addcmul_', 'addmm', 'argwhere', 'as_strided', 'backward', 'baddbmm', 'baddbmm_', 'bitwise_and_', 'bitwise_left_shift_', 'bitwise_or_', 'bitwise_right_shift_', 'bitwise_xor_', 'clamp', 'clamp_', 'clip', 'clip_', 'contiguous', 'copy_', 'cpu', 'cuda', 'cumprod', 'cumsum', 'data', 'data_ptr', 'detach', 'device', 'div_', 'dtype', 'element_size', 'exponential_', 'fill_', 'fill_diagonal_', 'get_device', 'grad', 'grad_fn', 'is_complex', 'is_contiguous', 'is_cpu', 'is_cuda', 'is_floating_point', 'is_leaf', 'is_meta', 'is_mps', 'is_nested', 'is_pinned', 'is_shared', 'is_signed', 'is_xpu', 'item', 'lerp', 'lerp_', 'mT', 'mul_', 'multiply_', 'narrow', 'ndimension', 'ne', 'nelement', 'new', 'new_empty', 'new_full', 'new_ones', 'new_tensor', 'new_zeros', 'nonzero', 'norm', 'normal_', 'numpy', 'pin_memory', 'random_', 'repeat', 'requires_grad', 'requires_grad_', 'retain_grad', 'retains_grad', 'set_', 'share_memory_', 'squeeze', 'storage', 'storage_offset', 'stride', 'sub', 'sub_', 'subtract', 'tile', 'to', 'tolist', 'tril_', 'triu_', 'type', 'type_as', 'uniform_', 'untyped_storage', 'where', 'zero_') + tuple(_BINARY_APIS.keys() | _CAST_APIS.keys() | _UNARY_INPLACE_APIS.keys()),
        Fidelity.APPROXIMATE, 'Tensor operations share the native Var/Op graph and explicit frontend state; unsupported layouts, device capabilities, and retained compatibility approximations remain restricted')
    register_api_bindings(Var, 'torch.Tensor', ('bernoulli_',), Fidelity.APPROXIMATE,
        'Device RNG sampling with scalar or broadcast floating probabilities, generator ownership, dtype and shared in-place write semantics; native streams do not match PyTorch sample sequences')
    _bind_rocm_join_builder(_owner.jt, Var)
    from jittor._runtime.dispatch import _bind_native_clamp, _bind_native_scatter
    _bind_native_scatter(Var)
    _bind_native_clamp(Var)
