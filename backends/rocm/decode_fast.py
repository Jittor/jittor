"""On-demand HIP launchers for ordinary eager decode, never for graph recording."""
from functools import lru_cache
from pathlib import Path

import jittor as jt
from jittor._runtime import dispatch, step_capture
from .kernels import concatenation as _concatenation, single_query_attention


@lru_cache(maxsize=1)
def load():
    compiler = jt.compiler
    if not compiler.has_rocm or not compiler.build_is_allowed():
        return None
    root = Path(__file__).resolve().parent / 'runtime' / 'fast_ops'
    config = compiler.build_config
    # decode.h is a pyjt registration header, not a registered graph op. Its
    # host bindings are included in the generated registration translation unit.
    module = compiler.compile_custom_ops(
        [str(root / file) for file in ('decode.h', 'decode.cu')],
        extra_flags=config.backend_link_flags,
        cuda_flags=config.kernel_compile_flags,
        gen_name_='rocm_decode_launchers',
        return_module=True,
    )
    jt.core._bind_rocm_decode_rms(module.rms_launcher())
    return module


def eager_enabled():
    return (jt.flags.no_grad and jt.flags.use_cuda and not jt.flags.keep_graph
            and not jt.flags.amp_reg and not step_capture.tracing()
            and not jt.core.graph_capture_active())


_SELECT = dispatch.select_kernel
_TRY = dispatch.try_dispatch
_CONTEXT = dispatch.dispatch_context
_SINGLE_QUERY = single_query_attention.inference
_SINGLE_QUERY_SUPPORTS = single_query_attention.supported
_CONCAT_GEOMETRY = _concatenation._geometry
_CONCAT_CHANNEL_JOIN = _concatenation._channel_join
_CONCAT_CL_MIN = _concatenation._CL_MIN_ELEMENTS
_VAR_NUMEL = jt.Var.numel
_PENDING = single_query_attention.pending_decode
_GEOMETRY = single_query_attention._geometry
_LAUNCH = single_query_attention._launch
_SOURCE = single_query_attention._source
_PREPARED = single_query_attention._prepared
_HEADER = single_query_attention._CODE_HEADER
_ARCH = single_query_attention._device_arch
_PENDING_TYPES = None
_PENDING_NAMES = ('shape', 'ndim', 'dtype', '_storage_strides', '_storage_is_contiguous',
                  'contiguous', '_producer_name', '__getattribute__', '__torch_function__',
                  'stop_grad', 'is_finished')
_COMPILE_CODE = jt.compile_code
_STOP_GRAD = single_query_attention._stop_grad_outputs


def bind_pending_types(tensor_type):
    import inspect
    global _PENDING_TYPES
    _PENDING_TYPES = tuple((t, tuple((name, inspect.getattr_static(t, name, None))
                                     for name in _PENDING_NAMES))
                           for t in dict.fromkeys((jt.Var, tensor_type)))


def _pending_stock():
    return (_PENDING_TYPES is not None
            and single_query_attention.pending_decode is _PENDING
            and single_query_attention._geometry is _GEOMETRY
            and single_query_attention._launch is _LAUNCH
            and single_query_attention._source is _SOURCE
            and single_query_attention._prepared is _PREPARED
            and single_query_attention._CODE_HEADER == _HEADER
            and single_query_attention._device_arch is _ARCH
            and single_query_attention._stop_grad_outputs is _STOP_GRAD
            and single_query_attention.SPLIT_MIN_LENGTH == 128
            and jt.compile_code is _COMPILE_CODE
            and jt.code is jt._native_code)


@lru_cache(maxsize=1)
def _stock_attention(generation):
    # A direct answer also skips the fused and math selection later in the
    # Torch wrapper. Do not preempt a user's registered attention provider.
    for op, names in (
        ('nn.fused_attention', ('_triton_causal', '_single_query_attention_inference')),
        ('nn.fused_attention_gqa', ('_triton_causal_gqa', '_single_query_attention_gqa')),
        ('nn.math_attention.inference', ('_sdpa_math_inference',)),
    ):
        entries = dispatch._candidates(op, 'rocm')
        if tuple(getattr(e.implementation, '__name__', None) for e in entries) != names:
            return False
        if any(e.implementation.__module__ != 'jittor.backends.rocm.kernels'
               or e.runtime_modes is not None for e in entries):
            return False
    return not dispatch._candidates('nn.scaled_dot_product_attention', 'rocm')


def _stock_dispatch():
    return (dispatch.select_kernel is _SELECT and dispatch.try_dispatch is _TRY
            and dispatch.dispatch_context is _CONTEXT)


@lru_cache(maxsize=1)
def _stock_concat(generation):
    from . import kernels
    entries = dispatch._candidates('tensor.concat', 'rocm')
    return (len(entries) == 1 and entries[0].implementation is kernels._concat
            and entries[0].supports is kernels._supports_concat
            and entries[0].dtypes == kernels._CONCAT_DTYPES
            and entries[0].runtime_modes is None)


def cat2(tensors, dim):
    # The common pending case should not pay dispatch/capture checks or load
    # the extension. The native entry repeats the readiness check under its
    # executor guard before consuming any device pointers.
    a, b = tensors
    if (not isinstance(a, jt.Var) or not isinstance(b, jt.Var)
            or not a.is_finished or not b.is_finished or not eager_enabled()
            or jt.code is not jt._native_code
            or _concatenation._geometry is not _CONCAT_GEOMETRY
            or _concatenation._channel_join is not _CONCAT_CHANNEL_JOIN
            or _concatenation._CL_MIN_ELEMENTS != _CONCAT_CL_MIN
            or getattr(type(a), 'numel', None) is not _VAR_NUMEL
            or getattr(type(b), 'numel', None) is not _VAR_NUMEL
            or not _stock_dispatch() or not _stock_concat(dispatch.generation)):
        return None
    module = load()
    return module.cat2(tensors, dim) if module is not None else None


def sdpa_decode(q, k, v, mask, causal, scale, gqa, length):
    if (not eager_enabled() or not _stock_dispatch()
            or not _stock_attention(dispatch.generation)
            or single_query_attention.inference is not _SINGLE_QUERY
            or single_query_attention.supported is not _SINGLE_QUERY_SUPPORTS):
        return None
    # Don't construct an eager graph boundary just to materialize pending
    # projections and cache writes. Large pending rows can still skip the
    # shape-keyed Torch route cache: the stock prepared kernel is length-agnostic.
    if q.is_finished:
        module = load()
        if module is not None:
            out = module.sdpa_decode(q, k, v, mask, causal, scale, gqa)
            if out is not None:
                return out
    if length >= single_query_attention.SPLIT_MIN_LENGTH and mask is None and not causal:
        if _pending_stock():
            module = load()
            if module is not None:
                out = module.pending_sdpa(q, k, v, scale, gqa, _SOURCE, _PENDING_TYPES)
                if out is not None:
                    return out
        return single_query_attention.pending_decode(q, k, v, scale=scale, enable_gqa=gqa)
    return None
