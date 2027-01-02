"""Family-owned Torch compatibility installer.
This module contains source moved from the former monolithic installer without
changing the compatibility semantics.
"""
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
import jittor as jt
from jittor import nn

import numpy as np

from builtins import all as _py_all, any as _py_any

from collections import namedtuple as _namedtuple

from ...functional import _diff, _isin, _repeat_interleave, _trapz

from ...amp import autocast as _autocast

from ...nested import _NestedTensor, _NestedTensorBase

from ...types import _dtype_to_str

from ...fidelity import Fidelity, register_fidelity, register_api_bindings


from ....diagnostics import EXPECTED, swallowed

from .batching import vmap
from .associative_scan import associative_scan
from ..autograd_func_batch44 import higher_order_scan

register_fidelity(
    "torch.vmap", vmap, Fidelity.APPROXIMATE,
    "runs loop/broadcast batching over the shared native graph; randomness "
    "and advanced batching arguments retain existing compatibility limitations",
)

#: ``torch.autocast`` is owned by :mod:`jittor.compat.torch.grad`, which also
#: registers its fidelity; this installer only binds the name. Registering it a
#: second time here overwrote the owner's record with a vaguer one.
autocast = _autocast

_native_all = jt.all

_native_any = jt.any

#: Captured before ``install`` because the adapted ``div`` is published *over*
#: the native name -- an adapted function that reached for ``jt.div`` after the
#: install would call itself.
_native_div = jt.div

from .reductions import _reduce_alias

from .reductions import all

from .reductions import any

for _reduce_name, _reduce_impl in (("all", all), ("any", any)):
    register_fidelity(
        "torch." + _reduce_name,
        _reduce_impl,
        Fidelity.APPROXIMATE,
        "matches Torch boolean reduction values and keepdims/axis shape for "
        "CPU tensors; device, dtype, named-dimension, and out semantics are "
        "not implemented",
    )

del _reduce_name, _reduce_impl

_COMPLEX_FIDELITY_DETAIL = (
    "matches Torch complex construction and real/imag round-trips for CPU "
    "real tensors; device, layout, out, and complex128 semantics are not "
    "implemented by the Jittor complex owner"
)

from .complex import complex

from .complex import view_as_complex

from .complex import view_as_real

for _complex_name, _complex_impl in (
    ("complex", complex),
    ("view_as_complex", view_as_complex),
    ("view_as_real", view_as_real),
):
    register_fidelity(
        "torch." + _complex_name,
        _complex_impl,
        Fidelity.APPROXIMATE,
        _COMPLEX_FIDELITY_DETAIL,
    )

del _complex_name, _complex_impl

from .complex import _is_complex_value

from .complex import is_complex

from .complex import real

from .complex import imag

from .complex import (
    _tensor_real_get,
    _tensor_real_set,
    _tensor_imag_get,
    _tensor_imag_set,
    _tensor_conj,
    _tensor_is_conj,
    _tensor_is_neg,
    conj,
    is_conj,
    is_neg,
    resolve_conj,
    resolve_neg,
)

from .complex import angle

_native_abs = jt.abs

from .complex import abs

for _accessor_name, _accessor_impl in (
    ("is_complex", is_complex), ("real", real), ("imag", imag),
    ("conj", conj), ("angle", angle), ("abs", abs),
):
    register_fidelity(
        "torch." + _accessor_name,
        _accessor_impl,
        Fidelity.APPROXIMATE,
        "matches Torch complex accessor values for CPU tensors; device, "
        "layout, out, and complex128 semantics are not implemented",
    )

del _accessor_name, _accessor_impl

from .complex import polar

register_fidelity(
    "torch.polar",
    polar,
    Fidelity.APPROXIMATE,
    "matches Torch magnitude/phase values for CPU real tensors; device, "
    "layout, out, and dtype keyword semantics are not implemented",
)

from .linalg import eye

_PAIRWISE_DISTANCE_FIDELITY_DETAIL = (
    "matches Torch p-norm distance values and keepdim shape through Jittor's "
    "native nn implementation but omits device, layout, and dtype keyword semantics"
)

from .linalg import pairwise_distance

register_fidelity(
    "torch.pairwise_distance",
    pairwise_distance,
    Fidelity.APPROXIMATE,
    _PAIRWISE_DISTANCE_FIDELITY_DETAIL,
)

_COSINE_SIMILARITY_FIDELITY_DETAIL = (
    "matches Torch cosine similarity values, dim reduction shape, and the eps "
    "denominator floor through Jittor's native nn implementation but omits "
    "device, layout, and dtype keyword semantics"
)

from .linalg import cosine_similarity

register_fidelity(
    "torch.cosine_similarity",
    cosine_similarity,
    Fidelity.APPROXIMATE,
    _COSINE_SIMILARITY_FIDELITY_DETAIL,
)

_SVD_FIDELITY_DETAIL = (
    "matches Torch real-matrix decomposition values through Jittor's native "
    "linalg.svd but omits some/compute_uv/driver, device, and dtype keyword semantics"
)

from .linalg import svd

register_fidelity(
    "torch.svd",
    svd,
    Fidelity.APPROXIMATE,
    _SVD_FIDELITY_DETAIL,
)

_SVD_LOWRANK_FIDELITY_DETAIL = (
    "matches Torch low-rank decomposition outputs through Jittor's native SVD "
    "for supported real matrices but omits niter, device, and dtype semantics"
)

from .linalg import svd_lowrank

register_fidelity(
    "torch.svd_lowrank",
    svd_lowrank,
    Fidelity.APPROXIMATE,
    _SVD_LOWRANK_FIDELITY_DETAIL,
)

_PCA_LOWRANK_FIDELITY_DETAIL = (
    "matches Torch centered low-rank decomposition through the compatibility "
    "SVD owner for supported real matrices but omits niter, device, and dtype semantics"
)

from .linalg import pca_lowrank

register_fidelity(
    "torch.pca_lowrank",
    pca_lowrank,
    Fidelity.APPROXIMATE,
    _PCA_LOWRANK_FIDELITY_DETAIL,
)

from .sparse import _SparseCOO, _SparseCSR

from .sparse import sparse_coo_tensor, sparse_csr_tensor, sparse_mm

_SPARSE_COO_TENSOR_FIDELITY_DETAIL = (
    "keeps scalar 2-D COO sparse storage on the selected device, with a "
    "dense-backed compatibility path for other layouts"
)

register_fidelity(
    "torch.sparse_coo_tensor",
    sparse_coo_tensor,
    Fidelity.APPROXIMATE,
    _SPARSE_COO_TENSOR_FIDELITY_DETAIL,
)

_RANDINT_LIKE_FIDELITY_DETAIL = (
    "matches Torch integer bounds, shape, dtype, device inheritance, the "
    "device= override and requires_grad; the generator= keyword is ignored"
)

from .factories import randint_like

register_fidelity(
    "torch.randint_like",
    randint_like,
    Fidelity.APPROXIMATE,
    _RANDINT_LIKE_FIDELITY_DETAIL,
)

_DET_FIDELITY_DETAIL = (
    "matches Torch determinant values through Jittor's native linalg owner for "
    "supported square real tensors but omits device, layout, and dtype semantics"
)

from .linalg import det

register_fidelity(
    "torch.det",
    det,
    Fidelity.APPROXIMATE,
    _DET_FIDELITY_DETAIL,
)

_INVERSE_FIDELITY_DETAIL = (
    "matches Torch matrix inverse values through Jittor's native linalg owner for "
    "supported square real tensors but omits device, layout, and dtype semantics"
)

from .linalg import inverse

register_fidelity(
    "torch.inverse",
    inverse,
    Fidelity.APPROXIMATE,
    _INVERSE_FIDELITY_DETAIL,
)

_TAKE_ALONG_DIM_FIDELITY_DETAIL = (
    "matches Torch gather values and broadcasted index shape for supported "
    "integer indices but omits out, device, layout, and dtype keyword semantics"
)

from .indexing import take_along_dim

register_fidelity(
    "torch.take_along_dim",
    take_along_dim,
    Fidelity.APPROXIMATE,
    _TAKE_ALONG_DIM_FIDELITY_DETAIL,
)

_LOG1P_FIDELITY_DETAIL = (
    "matches Torch elementwise log1p values for supported real tensors but "
    "omits device, layout, and dtype keyword semantics"
)

from .elementwise import log1p

register_fidelity(
    "torch.log1p",
    log1p,
    Fidelity.APPROXIMATE,
    _LOG1P_FIDELITY_DETAIL,
)

_RECIPROCAL_FIDELITY_DETAIL = (
    "matches Torch elementwise reciprocal values for supported real tensors but "
    "omits device, layout, and dtype keyword semantics"
)

from .elementwise import reciprocal

from .elementwise import remainder

register_fidelity(
    "torch.remainder",
    remainder,
    Fidelity.APPROXIMATE,
    "matches Torch floored-remainder values (sign of the divisor) for supported "
    "real tensors but omits out, device, layout, and dtype keyword semantics; "
    "Tensor.remainder is the same operation"
)

register_fidelity(
    "torch.reciprocal",
    reciprocal,
    Fidelity.APPROXIMATE,
    _RECIPROCAL_FIDELITY_DETAIL,
)

_DIV_FIDELITY_DETAIL = (
    "matches Torch integer and float division values through Jittor's native "
    "div/floor_divide, including rounding_mode='trunc' and 'floor' and tensor "
    "out= buffers, with limited device and layout support"
)

from .elementwise import div, divide

from .elementwise import _tensor_div

register_fidelity(
    "torch.div",
    div,
    Fidelity.APPROXIMATE,
    _DIV_FIDELITY_DETAIL,
)

register_fidelity(
    "torch.divide",
    divide,
    Fidelity.APPROXIMATE,
    _DIV_FIDELITY_DETAIL,
)

_LERP_FIDELITY_DETAIL = (
    "matches Torch linear interpolation values for supported real tensors but "
    "omits device, layout, and dtype keyword semantics"
)

from .elementwise import lerp

register_fidelity(
    "torch.lerp",
    lerp,
    Fidelity.APPROXIMATE,
    _LERP_FIDELITY_DETAIL,
)

_SOFTMAX_FIDELITY_DETAIL = (
    "matches Torch softmax values along an explicit dimension through Jittor's "
    "native nn owner and honours the dtype keyword by casting the input first, "
    "which is what Torch's dtype does; device and layout keyword semantics are "
    "not implemented"
)

from .elementwise import softmax

register_fidelity(
    "torch.softmax",
    softmax,
    Fidelity.APPROXIMATE,
    _SOFTMAX_FIDELITY_DETAIL,
)

_LOG_SOFTMAX_FIDELITY_DETAIL = (
    "matches Torch log-softmax values along an explicit dimension through "
    "Jittor's native nn owner and honours the dtype keyword by casting the "
    "input first, which is what Torch's dtype does; device and layout keyword "
    "semantics are not implemented"
)

from .elementwise import log_softmax

register_fidelity(
    "torch.log_softmax",
    log_softmax,
    Fidelity.APPROXIMATE,
    _LOG_SOFTMAX_FIDELITY_DETAIL,
)

_RELU_FIDELITY_DETAIL = (
    "matches Torch elementwise ReLU values through Jittor's native nn owner but "
    "omits inplace, device, layout, and dtype keyword semantics"
)

from .elementwise import relu

register_fidelity(
    "torch.relu",
    relu,
    Fidelity.APPROXIMATE,
    _RELU_FIDELITY_DETAIL,
)

_SHAPE_AS_TENSOR_FIDELITY_DETAIL = (
    "matches Torch int64 shape materialization for supported tensors but omits "
    "device, layout, and dynamic-shape keyword semantics"
)

from .elementwise import _shape_as_tensor

register_fidelity(
    "torch._shape_as_tensor",
    _shape_as_tensor,
    Fidelity.APPROXIMATE,
    _SHAPE_AS_TENSOR_FIDELITY_DETAIL,
)

_NATIVE_OWNER_FIDELITY_DETAIL = (
    "re-exports Jittor's native implementation, whose signature and values "
    "already match Torch for supported real tensors; device, layout, and dtype "
    "keyword semantics are not implemented, and out is not accepted"
)

def outer(input, vec2, *, out=None):
    """Torch outer product with eager rank and dtype validation."""
    if input.ndim != 1:
        raise RuntimeError(f"outer: Expected 1-D argument self, but got {input.ndim}-D")
    if vec2.ndim != 1:
        raise RuntimeError(f"outer: Expected 1-D argument vec2, but got {vec2.ndim}-D")
    if input.dtype != vec2.dtype:
        raise RuntimeError("outer: expected both vectors to have the same dtype")
    result = jt.outer(input, vec2)
    if out is not None:
        if tuple(out.shape) != tuple(result.shape):
            raise RuntimeError("outer: out tensor has incompatible shape")
        return out.copy_(result)
    return result

register_fidelity(
    "torch.outer",
    outer,
    Fidelity.APPROXIMATE,
    _NATIVE_OWNER_FIDELITY_DETAIL,
)

_NATIVE_ISIN = jt.isin

_ISIN_FIDELITY_DETAIL = (
    "re-exports Jittor's native isin implementation for supported tensors but "
    "omits device, layout, and dtype keyword semantics"
)

from .elementwise import isin

register_fidelity(
    "torch.isin",
    isin,
    Fidelity.APPROXIMATE,
    _ISIN_FIDELITY_DETAIL,
)

from .linalg import (
    einsum as _fast_einsum,
    tensordot as _fast_tensordot,
    _EINSUM_FALLBACK,
    _TENSORDOT_FALLBACK,
)
_TENSORDOT_FALLBACK[0] = jt.tensordot
tensordot = _fast_tensordot

register_fidelity(
    "torch.tensordot",
    tensordot,
    Fidelity.APPROXIMATE,
    "Torch frontend contraction with a native Jittor path for general axes. "
    "Keeps the result on the operand device and supports out= subject to "
    "dtype, device and autograd checks. Sparse layouts are unsupported.",
)
register_fidelity(
    "torch.einsum",
    _fast_einsum,
    Fidelity.APPROXIMATE,
    _NATIVE_OWNER_FIDELITY_DETAIL,
)

repeat_interleave = jt.repeat_interleave

register_fidelity(
    "torch.repeat_interleave",
    repeat_interleave,
    Fidelity.APPROXIMATE,
    _NATIVE_OWNER_FIDELITY_DETAIL,
)

_NAN_TO_NUM_INPLACE_FIDELITY_DETAIL = (
    "matches Torch in-place NaN/Inf replacement and return identity for supported "
    "real tensors but omits device, layout, dtype, and narrow custom-bound semantics"
)

from .elementwise import nan_to_num_

register_fidelity(
    "torch.nan_to_num_",
    nan_to_num_,
    Fidelity.APPROXIMATE,
    _NAN_TO_NUM_INPLACE_FIDELITY_DETAIL,
)

_STACKING_FIDELITY_DETAIL = (
    "matches Torch values and shapes for tensor inputs but omits Torch "
    "device, dtype, layout, pin-memory, and out keyword semantics"
)

from .shape import _vstack_impl

from .shape import vstack

from .shape import row_stack

from .shape import hstack

from .shape import dstack

from .shape import column_stack

for _stacking_name in ("vstack", "row_stack", "hstack", "dstack", "column_stack"):
    register_fidelity(
        "torch." + _stacking_name,
        globals()[_stacking_name],
        Fidelity.APPROXIMATE,
        _STACKING_FIDELITY_DETAIL,
    )

del _stacking_name

_MOVEDIM_FIDELITY_DETAIL = (
    "matches Torch axis permutation for valid tensor inputs but omits Torch "
    "layout, device, out, and named-dimension semantics"
)

from .shape import _movedim_impl

from .shape import movedim

from .shape import moveaxis

for _movedim_name in ("movedim", "moveaxis"):
    register_fidelity(
        "torch." + _movedim_name,
        globals()[_movedim_name],
        Fidelity.APPROXIMATE,
        _MOVEDIM_FIDELITY_DETAIL,
    )

del _movedim_name

_SHAPE_HELPER_FIDELITY_DETAIL = (
    "matches Torch values and shapes for valid tensor inputs but omits Torch "
    "device, layout, named-dimension, and out keyword semantics"
)

from .shape import _unflatten_impl

from .shape import unflatten

from .shape import _swapaxes_impl

from .shape import swapaxes

from .shape import swapdims

from .shape import _ravel_impl

from .shape import ravel

for _shape_helper_name in ("unflatten", "swapaxes", "swapdims", "ravel"):
    register_fidelity(
        "torch." + _shape_helper_name,
        globals()[_shape_helper_name],
        Fidelity.APPROXIMATE,
        _SHAPE_HELPER_FIDELITY_DETAIL,
    )

del _shape_helper_name

_ELEMENTWISE_FIDELITY_DETAIL = (
    "matches Torch values for supported real tensor inputs but omits Torch "
    "device, layout, and out keyword semantics"
)

from .elementwise import _copysign_impl

from .elementwise import copysign

from .elementwise import _xlogy_impl

from .elementwise import xlogy

from .elementwise import _heaviside_impl

from .elementwise import heaviside

from .elementwise import _signbit_impl

from .elementwise import signbit

for _elementwise_name in ("copysign", "xlogy", "heaviside", "signbit"):
    register_fidelity(
        "torch." + _elementwise_name,
        globals()[_elementwise_name],
        Fidelity.APPROXIMATE,
        _ELEMENTWISE_FIDELITY_DETAIL,
    )

del _elementwise_name

_FLOAT_POWER_FIDELITY_DETAIL = (
    "computes supported real inputs in float64 like Torch float_power but "
    "omits device, layout, and out keyword semantics"
)

from .elementwise import _float_power_impl

from .elementwise import float_power

register_fidelity(
    "torch.float_power",
    float_power,
    Fidelity.APPROXIMATE,
    _FLOAT_POWER_FIDELITY_DETAIL,
)

_MATRIX_FIDELITY_DETAIL = (
    "matches Torch values for supported real tensor inputs but omits Torch "
    "offset, dimension, device, layout, and out keyword semantics"
)

from .linalg import _trace_impl

from .linalg import trace

from .linalg import _diag_embed_impl

from .linalg import diag_embed

from .linalg import _diagflat_impl

from .linalg import diagflat

for _matrix_name in ("trace", "diag_embed", "diagflat"):
    register_fidelity(
        "torch." + _matrix_name,
        globals()[_matrix_name],
        Fidelity.APPROXIMATE,
        _MATRIX_FIDELITY_DETAIL,
    )

del _matrix_name

_CLOSE_FIDELITY_DETAIL = (
    "matches Torch finite-value comparisons and equal_nan on CPU-backed "
    "tensors but omits device, layout, and out keyword semantics"
)

from .elementwise import _isclose_impl

from .elementwise import isclose

from .elementwise import _allclose_impl

from .elementwise import allclose

for _close_name in ("isclose", "allclose"):
    register_fidelity(
        "torch." + _close_name,
        globals()[_close_name],
        Fidelity.APPROXIMATE,
        _CLOSE_FIDELITY_DETAIL,
    )

del _close_name

_PAIRWISE_SEARCH_FIDELITY_DETAIL = (
    "matches Torch values for supported tensor inputs but omits compute-mode, "
    "device, layout, and out keyword semantics"
)

from .distance import _cdist_impl

from .distance import cdist

from .distance import _bucketize_impl

from .distance import bucketize

for _pairwise_search_name in ("cdist", "bucketize"):
    register_fidelity(
        "torch." + _pairwise_search_name,
        globals()[_pairwise_search_name],
        Fidelity.APPROXIMATE,
        _PAIRWISE_SEARCH_FIDELITY_DETAIL,
    )

del _pairwise_search_name

_NAN_REDUCTION_FIDELITY_DETAIL = (
    "matches Torch NaN-ignoring reductions and NaN counts for supported real "
    "tensor inputs but omits device, layout, and out keyword semantics"
)

from .reductions import _nansum_impl

from .reductions import nansum

from .reductions import _nanmean_impl

from .reductions import nanmean

for _nan_reduction_name in ("nansum", "nanmean"):
    register_fidelity(
        "torch." + _nan_reduction_name,
        globals()[_nan_reduction_name],
        Fidelity.APPROXIMATE,
        _NAN_REDUCTION_FIDELITY_DETAIL,
    )

del _nan_reduction_name

_QUANTILE_FIDELITY_DETAIL = (
    "uses a NumPy CPU fallback for supported real tensors; dtype is returned "
    "as float32 and device, layout, interpolation, and out semantics are not "
    "implemented"
)

from .reductions import _quantile_impl

from .reductions import quantile

register_fidelity(
    "torch.quantile",
    quantile,
    Fidelity.APPROXIMATE,
    _QUANTILE_FIDELITY_DETAIL,
)

_NANQUANTILE_FIDELITY_DETAIL = (
    "uses a NumPy CPU fallback for supported real tensors; dtype is returned "
    "as float32 and device, layout, interpolation, and out semantics are not "
    "implemented"
)

from .reductions import _nanquantile_impl

from .reductions import nanquantile

register_fidelity(
    "torch.nanquantile",
    nanquantile,
    Fidelity.APPROXIMATE,
    _NANQUANTILE_FIDELITY_DETAIL,
)

_STD_MEAN_FIDELITY_DETAIL = (
    "matches the current Jittor mean/std values for supported real tensors; "
    "correction is ignored and dim std does not preserve keepdim, while "
    "device, layout, and out semantics are omitted"
)

from .reductions import _std_mean_impl

from .reductions import std_mean

from .reductions import _var_mean_impl

from .reductions import var_mean

for _std_mean_name in ("std_mean", "var_mean"):
    register_fidelity(
        "torch." + _std_mean_name,
        globals()[_std_mean_name],
        Fidelity.APPROXIMATE,
        _STD_MEAN_FIDELITY_DETAIL,
    )

del _std_mean_name

_AminMax = _namedtuple("aminmax", ["min", "max"])

_AMINMAX_FIDELITY_DETAIL = (
    "matches Torch min/max values for supported real tensor inputs but omits "
    "device, layout, and out keyword semantics"
)

from .reductions import _aminmax_impl

from .reductions import aminmax

register_fidelity(
    "torch.aminmax",
    aminmax,
    Fidelity.APPROXIMATE,
    _AMINMAX_FIDELITY_DETAIL,
)

_PDIST_FIDELITY_DETAIL = (
    "matches Torch pairwise distances for supported real tensor inputs but "
    "omits device, layout, and out keyword semantics"
)

from .distance import _pdist_impl

from .distance import pdist

register_fidelity(
    "torch.pdist",
    pdist,
    Fidelity.APPROXIMATE,
    _PDIST_FIDELITY_DETAIL,
)

from .distance import _dist_impl

from .distance import dist

register_fidelity(
    "torch.dist",
    dist,
    Fidelity.APPROXIMATE,
    "computes the scalar p-norm of (input - other) over Jittor ops with broadcasting",
)

_LOGCUMSUMEXP_FIDELITY_DETAIL = (
    "matches Torch cumulative log-sum-exp values for supported real tensors "
    "but omits device, layout, and out keyword semantics"
)

from .reductions import _logcumsumexp_impl

from .reductions import logcumsumexp

register_fidelity(
    "torch.logcumsumexp",
    logcumsumexp,
    Fidelity.APPROXIMATE,
    _LOGCUMSUMEXP_FIDELITY_DETAIL,
)

_MV_FIDELITY_DETAIL = (
    "matches Torch matrix-vector values, shape checks, and out identity for "
    "supported real tensors but omits device, layout, and dtype keyword semantics"
)

from .linalg import _mv_impl

from .linalg import mv

register_fidelity(
    "torch.mv",
    mv,
    Fidelity.APPROXIMATE,
    _MV_FIDELITY_DETAIL,
)

_ADDMM_FIDELITY_DETAIL = (
    "matches Torch alpha/beta matrix addition for supported real tensors but "
    "omits device, layout, dtype, and out keyword semantics"
)

from .linalg import _addmm_impl

from .linalg import addmm

register_fidelity(
    "torch.addmm",
    addmm,
    Fidelity.APPROXIMATE,
    _ADDMM_FIDELITY_DETAIL,
)

_MM_FIDELITY_DETAIL = (
    "matches Torch 2-D matrix multiplication values for supported real tensors "
    "but omits out, device, layout, and dtype keyword semantics"
)

from .linalg import _mm_impl

from .linalg import mm

register_fidelity(
    "torch.mm",
    mm,
    Fidelity.APPROXIMATE,
    _MM_FIDELITY_DETAIL,
)

_TRAPZ_FIDELITY_DETAIL = (
    "matches Torch composite trapezoidal integration values and out identity "
    "for supported real tensors but omits device, layout, and dtype keyword semantics"
)

from .integration import trapz

from .integration import trapezoid

register_fidelity(
    "torch.trapz",
    trapz,
    Fidelity.APPROXIMATE,
    _TRAPZ_FIDELITY_DETAIL,
)

register_fidelity(
    "torch.trapezoid",
    trapezoid,
    Fidelity.APPROXIMATE,
    _TRAPZ_FIDELITY_DETAIL,
)

_MASKED_SELECT_FIDELITY_DETAIL = (
    "matches Torch boolean selection values and flattened shape for supported "
    "real tensors but omits out, device, layout, and dtype keyword semantics; "
    "the same object is bound as the Tensor method, which therefore also "
    "accepts the out keyword that Torch's method rejects"
)

from .indexing import _masked_select_impl

from .indexing import masked_select

register_fidelity(
    "torch.masked_select",
    masked_select,
    Fidelity.APPROXIMATE,
    _MASKED_SELECT_FIDELITY_DETAIL,
)

_MASKED_FILL_FIDELITY_DETAIL = (
    "publishes Jittor's own masked_fill (`jt.ternary(mask, value, x)`) under "
    "Torch's functional spelling; values, the broadcasting mask and the output "
    "dtype match, device and layout semantics are omitted"
)

from .indexing import masked_fill

register_fidelity(
    "torch.masked_fill",
    masked_fill,
    Fidelity.APPROXIMATE,
    _MASKED_FILL_FIDELITY_DETAIL,
)

_NARROW_FIDELITY_DETAIL = (
    "matches Torch contiguous slice values and shape for supported real tensors "
    "but omits device, layout, and dtype keyword semantics"
)

from .shape import _narrow_impl

from .shape import narrow

register_fidelity(
    "torch.narrow",
    narrow,
    Fidelity.APPROXIMATE,
    _NARROW_FIDELITY_DETAIL,
)

_TILE_FIDELITY_DETAIL = (
    "matches Torch repetition values and shape for supported real tensors but "
    "omits device, layout, and dtype keyword semantics"
)

from .shape import _tile_impl

from .shape import tile

register_fidelity(
    "torch.tile",
    tile,
    Fidelity.APPROXIMATE,
    _TILE_FIDELITY_DETAIL,
)

_DIFF_FIDELITY_DETAIL = (
    "matches Torch finite differences and prepend/append concatenation for "
    "supported real tensors but omits device, layout, and dtype keyword semantics"
)

from .elementwise import _diff_impl

from .elementwise import diff

register_fidelity(
    "torch.diff",
    diff,
    Fidelity.APPROXIMATE,
    _DIFF_FIDELITY_DETAIL,
)

_SQUARE_FIDELITY_DETAIL = (
    "matches Torch elementwise square values for supported real tensors but "
    "omits device, layout, and dtype keyword semantics"
)

from .elementwise import square

register_fidelity(
    "torch.square",
    square,
    Fidelity.APPROXIMATE,
    _SQUARE_FIDELITY_DETAIL,
)

_SPLIT_WITH_SIZES_FIDELITY_DETAIL = (
    "matches Torch split sizes and values for supported real tensors but omits "
    "device, layout, and dtype keyword semantics"
)

from .indexing import split_with_sizes

register_fidelity(
    "torch.split_with_sizes",
    split_with_sizes,
    Fidelity.APPROXIMATE,
    _SPLIT_WITH_SIZES_FIDELITY_DETAIL,
)

from .indexing import equal

register_fidelity(
    "torch.equal",
    equal,
    Fidelity.APPROXIMATE,
    "matches Torch Python-bool shape/value equality for CPU tensors; device, "
    "layout, and named-dimension semantics are not implemented",
)

from .indexing import tensor_split

register_fidelity(
    "torch.tensor_split",
    tensor_split,
    Fidelity.APPROXIMATE,
    "matches Torch split shapes and values for CPU tensors; device, layout, "
    "named-dimension, and out semantics are not implemented",
)

from .indexing import take

register_fidelity(
    "torch.take",
    take,
    Fidelity.APPROXIMATE,
    "matches Torch flattened indexing values for CPU tensors; device, layout, "
    "dtype, and out semantics are not implemented",
)

from .indexing import index_copy

register_fidelity(
    "torch.index_copy",
    index_copy,
    Fidelity.APPROXIMATE,
    "matches Torch non-inplace index-copy values for CPU tensors; device, "
    "layout, dtype, and out semantics are not implemented",
)

from .indexing import index_copy_

register_fidelity(
    "torch.index_copy_",
    index_copy_,
    Fidelity.APPROXIMATE,
    "matches Torch in-place indexed assignment for CPU tensors; device, "
    "layout, dtype, and out semantics are not implemented",
)

from .indexing import index_put

register_fidelity(
    "torch.index_put",
    index_put,
    Fidelity.APPROXIMATE,
    "matches Torch non-inplace indexed assignment for CPU tensors; duplicate "
    "multi-dimensional accumulation, device, layout, and out semantics are "
    "not implemented",
)

from .indexing import index_put_

register_fidelity(
    "torch.index_put_",
    index_put_,
    Fidelity.APPROXIMATE,
    "matches Torch in-place indexed assignment and duplicate accumulation for "
    "CPU tensors; device, layout, dtype, and out semantics are not implemented",
)

from .linalg import kron

register_fidelity(
    "torch.kron",
    kron,
    Fidelity.APPROXIMATE,
    "matches Torch Kronecker shape and values for CPU tensors; device, "
    "layout, dtype, and out semantics are not implemented",
)

from .linalg import vander

register_fidelity(
    "torch.vander",
    vander,
    Fidelity.APPROXIMATE,
    "matches Torch column order, dtype, and gradients for 1-D CPU tensors; "
    "device and layout semantics are not implemented",
)

from .reductions import logsumexp

register_fidelity(
    "torch.logsumexp",
    logsumexp,
    Fidelity.APPROXIMATE,
    "matches Torch reduction values and keepdim shape for CPU tensors; device, "
    "dtype, named-dimension, and out semantics are not implemented",
)

from .signal import hann_window

register_fidelity(
    "torch.hann_window",
    hann_window,
    Fidelity.APPROXIMATE,
    "matches Torch periodic and symmetric CPU window values; device, dtype, "
    "layout, and requires_grad semantics are not implemented",
)

from .signal import kaiser_window

register_fidelity(
    "torch.kaiser_window",
    kaiser_window,
    Fidelity.APPROXIMATE,
    "matches Torch periodic and symmetric CPU window values; device, dtype, "
    "layout, and requires_grad semantics are not implemented",
)

from .signal import istft, stft

register_fidelity(
    "torch.stft",
    stft,
    Fidelity.APPROXIMATE,
    "native STFT on the input's device with waveform/window gradients and "
    "complex64 or real/imag output; CPU and CUDA verified; float16, bfloat16 "
    "and float64 inputs are transformed in float32 and return complex64",
)
register_fidelity(
    "torch.istft",
    istft,
    Fidelity.APPROXIMATE,
    "native ISTFT on the input's device with overlap-add window normalization; "
    "CPU and CUDA verified; float16, bfloat16 and float64 inputs are "
    "transformed in float32",
)

def _bind_missing(target, name, implementation):
    if not hasattr(target, name):
        setattr(target, name, implementation)


def _tensor_abs(value):
    # Native module-level C functions do not implement Python's descriptor
    # binding protocol; a Tensor method must supply its argument explicitly.
    from .batch43 import validate_bool_abs; return validate_bool_abs(value, _native_abs)


def _sparse_sum(x, dim=None, dtype=None):
    if isinstance(x, _SparseCOO):
        return x.sum(dim=dim, dtype=dtype)
    layout_name = "SparseCsr" if isinstance(x, _SparseCSR) else "Strided"
    if dim is None:
        raise RuntimeError(
            f"coalesce expected sparse coordinate tensor layout but got {layout_name}"
        )
    raise NotImplementedError(
        f"Could not run 'aten::_indices' with arguments from the '{layout_name + 'CPU' if layout_name == 'SparseCsr' else 'CPU'}' backend."
    )


def _vdet(self):
    from .linalg import det
    return det(self)


def _vinv(self):
    import jittor.linalg as _la; return _la.inv(self)


def _has_compatible_shallow_copy_type(a, b):
    from ...wrapper_subclass import dispatch_torch_function
    from ...tensor_state import compatibility_owner
    target = compatibility_owner(jt)
    handled, res = dispatch_torch_function(
        target._has_compatible_shallow_copy_type, (a, b), {}
    )
    if handled:
        return res
    try:
        return (a.dtype == b.dtype
                and a.device == b.device
                and getattr(a, "layout", None) == getattr(b, "layout", None))
    except (AttributeError, TypeError) as exc:
        swallowed("torch._has_compatible_shallow_copy_type: compare tensor metadata", exc)
        return False


def _int_mm(mat1, mat2, *, out=None):
    """Exact 2-D integer matrix multiplication (int8/uint8 -> int32)."""
    if out is None:
        fast = getattr(jt.core, "_rocm_int_mm", None)
        if fast is not None:
            result = fast(mat1, mat2)
            if result is not None:
                return result
    if mat1.ndim != 2 or mat2.ndim != 2:
        raise RuntimeError("_int_mm expects 2D matrices, got %dD and %dD" % (mat1.ndim, mat2.ndim))
    if int(mat1.shape[1]) != int(mat2.shape[0]):
        raise RuntimeError(
            "_int_mm shape mismatch: %s vs %s" % (tuple(mat1.shape), tuple(mat2.shape))
        )
    if out is not None and (_jittor_dtype_name(out.dtype) != "int32"
                            or out.device != mat1.device
                            or tuple(out.shape) != (int(mat1.shape[0]), int(mat2.shape[1]))):
        raise RuntimeError("_int_mm out must have the result shape, int32 dtype and input device")
    dt1, dt2 = _jittor_dtype_name(mat1.dtype), _jittor_dtype_name(mat2.dtype)
    if dt1 not in ("int8", "uint8") or dt2 not in ("int8", "uint8") or dt1 != dt2:
        raise RuntimeError("_int_mm requires matching int8 inputs")
    m, k, n = int(mat1.shape[0]), int(mat1.shape[1]), int(mat2.shape[1])
    from ...context import get_install_context
    from ...frontend import tensor_frontend
    from jittor._core.var import device_scope_like
    from jittor._runtime.dispatch import dispatch_context, select_kernel
    Var = get_install_context(jt).state["Var"]
    with device_scope_like(mat1, prefer_reference=True), tensor_frontend(Var, like=mat1):
        if m == 0 or k == 0 or n == 0:
            result = jt.zeros((m, n), dtype="int32")
            return result if out is None else out.copy_(result)
        if dt1 == "int8":
            left = mat1 if mat1._storage_is_contiguous() else mat1.contiguous()
            right = mat2 if mat2._storage_is_contiguous() else mat2.contiguous()
            kernel = select_kernel("int8_matmul", left, right, False, False)
            if kernel is not None:
                result = kernel(left, right, False, False)
                return result if out is None else out.copy_(result)
        else:
            a_s8 = (mat1.cast("int16") - 128).cast("int8")
            b_s8 = (mat2.cast("int16") - 128).cast("int8")
            left = a_s8 if a_s8._storage_is_contiguous() else a_s8.contiguous()
            right = b_s8 if b_s8._storage_is_contiguous() else b_s8.contiguous()
            kernel = select_kernel("int8_matmul", left, right, False, False)
            if kernel is not None:
                base = kernel(left, right, False, False)
                row_sum = left.cast("int32").reduce("add", [1], keepdims=True)
                col_sum = right.cast("int32").reduce("add", [0], keepdims=True)
                result = (base + row_sum * 128 + col_sum * 128 + (16384 * k)).cast("int32")
                return result if out is None else out.copy_(result)
        ctx = dispatch_context(mat1, mat2)
        has_fp64 = True
        if ctx.backend == "rocm":
            from jittor._runtime.backend_libraries import get_library
            hipblas_lib = get_library("hipblas")
            has_fp64 = bool(hipblas_lib is not None and hipblas_lib.rocm_volume_has_fp64(ctx.device_id))
        if not has_fp64:
            a_i32 = mat1.cast("int32").broadcast((m, k, n), [2])
            b_i32 = mat2.cast("int32").broadcast((m, k, n), [0])
            result = (a_i32 * b_i32).reduce("add", [1])
            return result if out is None else out.copy_(result)
        # float64 has 53 bits of exact integer significand, guaranteeing bit-exact
        # int32 sums for int8/uint8 inner dimensions up to ~5e11 on both CPU and CUDA.
        result = jt.matmul(mat1.cast("float64"), mat2.cast("float64")).cast("int32")
        return result if out is None else out.copy_(result)


def _out_dtype(first, second, *args, **kwargs):
    """Execute ``out_dtype(op, output_dtype, *args)`` (also accepting legacy ``(dtype, op, *args)``)."""
    if callable(first) and not callable(second):
        op, out_dt = first, second
    else:
        out_dt, op = first, second
    op_name = getattr(op, "_name", getattr(op, "__name__", ""))
    dt_str = _dtype_to_str(out_dt)
    if (op_name in ("mm", "mm.default", "matmul", "matmul.default")
            and dt_str in ("int32", "int64")
            and len(args) >= 2
            and isinstance(args[0], jt.Var) and isinstance(args[1], jt.Var)):
        a, b = args[0], args[1]
        if a.ndim == 2 and b.ndim == 2:
            a_dt = _jittor_dtype_name(a.dtype)
            b_dt = _jittor_dtype_name(b.dtype)
            if dt_str == "int32" and a_dt in ("int8", "uint8") and a_dt == b_dt and a.device == b.device:
                return _int_mm(a, b)
            if a_dt in ("int8", "uint8", "int16", "int32") and b_dt in ("int8", "uint8", "int16", "int32"):
                from jittor._runtime.dispatch import dispatch_context
                ctx = dispatch_context(a, b)
                has_fp64 = True
                if ctx.backend == "rocm":
                    from jittor._runtime.backend_libraries import get_library
                    hipblas_lib = get_library("hipblas")
                    has_fp64 = bool(hipblas_lib is not None and hipblas_lib.rocm_volume_has_fp64(ctx.device_id))
                if not has_fp64 and int(a.shape[1]) == int(b.shape[0]):
                    from ...context import get_install_context
                    from ...frontend import tensor_frontend
                    from jittor._core.var import device_scope_like
                    m, k, n = int(a.shape[0]), int(a.shape[1]), int(b.shape[1])
                    Var = get_install_context(jt).state["Var"]
                    with device_scope_like(a, prefer_reference=True), tensor_frontend(Var, like=a):
                        if m == 0 or k == 0 or n == 0:
                            return jt.zeros((m, n), dtype=dt_str)
                        return (a.cast(dt_str).broadcast((m, k, n), [2])
                                * b.cast(dt_str).broadcast((m, k, n), [0])).reduce("add", [1])
                return jt.matmul(a.cast("float64"), b.cast("float64")).cast(dt_str)
    result = op(*args, **kwargs)
    try:
        return result.to(out_dt)
    except AttributeError:
        return result

def _triton_ops_meta_get_meta(opname, key, version=None, exact=False,
                              device_name=None):
    return None

def _triton_ops_meta_update(opname, key, version, config, speedup=None,
                            timing=None):
    return None

def _triton_ops_meta_minimize(opname, key, version, configs, input, out,
                              index, dense, *, force=False, verbose=False):
    raise NotImplementedError(
        "torch.sparse._triton_ops_meta.minimize: Triton BSR kernel "
        "autotuning is not part of jittor-compat")

class _SemiStructuredSparseTensorUnavailable:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "torch.sparse.SparseSemiStructuredTensor: semi-structured "
            "sparse tensors are not implemented in jittor-compat")

    @classmethod
    def from_dense(cls, *args, **kwargs):
        raise NotImplementedError(
            "torch.sparse.SparseSemiStructuredTensor.from_dense: "
            "semi-structured sparse tensors are not implemented in "
            "jittor-compat")

def install(ctx):
    from .shape import fliplr
    ctx.jittor_module.fliplr = fliplr
    register_api_bindings(ctx.jittor_module, "torch", ("fliplr",),
                          Fidelity.APPROXIMATE,
                          "Dense tensor column reversal using native flip; sparse layouts are unsupported")
    from .shape import triu_indices, tril_indices
    ctx.jittor_module.triu_indices = triu_indices
    ctx.jittor_module.tril_indices = tril_indices
    register_api_bindings(ctx.jittor_module, "torch", ("triu_indices", "tril_indices"),
                          Fidelity.APPROXIMATE,
                          "Dense integer triangular coordinates; sparse layouts are unsupported")
    _modules = ctx.registry.module_map
    g = ctx.jittor_module
    Var = ctx.state["Var"]
    _DTYPE_OBJS = ctx.state["dtypes"]
    # complex-dtype API (#3): jittor represents complex via nn.ComplexNumber (real/imag
    # pair); wire the torch entry points onto it. torch.complex(re,im), view_as_complex
    # (last dim of 2 -> complex), view_as_real (complex -> last dim of 2), polar, real/
    # imag/conj/is_complex. The arithmetic (* / + matmul exp conj) is on ComplexNumber.
    _CN = jt.nn.ComplexNumber
    # A complex value is either the legacy ComplexNumber (still produced by torch.complex and
    # consumed by torch.fft.* -- migrated in P3) OR the native complex64 dtype (Phase 6). The
    # accessors below handle both; Var.real/imag/angle are patched in jittor.nn. We force-set
    # (not _alias) the accessors because _alias skips names that already exist as native ops --
    # that is why torch.conj(ComplexNumber) used to fall through to the native conj op and crash.
    _bind_missing(g, "complex", complex)  # native complex64
    _bind_missing(g, "view_as_complex", view_as_complex)   # -> native complex64
    _bind_missing(g, "view_as_real", view_as_real)         # polymorphic
    g.is_complex = is_complex
    g.real = real
    g.imag = imag
    _bind_missing(g, "polar", polar)                                        # -> native complex64
    g.conj = conj
    g.is_conj = is_conj
    g.is_neg = is_neg
    g.resolve_conj = resolve_conj
    g.resolve_neg = resolve_neg
    g.angle = angle
    Var.real = property(_tensor_real_get, _tensor_real_set)
    Var.imag = property(_tensor_imag_get, _tensor_imag_set)
    Var.conj = _tensor_conj
    Var.is_conj = _tensor_is_conj
    Var.is_neg = _tensor_is_neg
    Var.resolve_conj = resolve_conj
    Var.resolve_neg = resolve_neg
    register_fidelity(
        "torch.is_conj", is_conj, Fidelity.EXACT,
        "Reports native conjugated-view bit on complex tensors and batched views.",
    )
    register_fidelity(
        "torch.is_neg", is_neg, Fidelity.APPROXIMATE,
        "Reports native negative-view bit on conjugated imaginary views.",
    )
    register_fidelity(
        "torch.resolve_conj", resolve_conj, Fidelity.EXACT,
        "Materializes conjugated views into fresh storage and clears the conjugate bit; returns input unchanged otherwise.",
    )
    register_fidelity(
        "torch.resolve_neg", resolve_neg, Fidelity.APPROXIMATE,
        "Materializes negated views into fresh storage and clears the negative bit; returns input unchanged otherwise.",
    )
    register_fidelity(
        "torch.Tensor.resolve_conj", resolve_conj, Fidelity.EXACT,
        "Materializes conjugated views into fresh storage and clears the conjugate bit; returns self unchanged otherwise.",
    )
    register_fidelity(
        "torch.Tensor.resolve_neg", resolve_neg, Fidelity.APPROXIMATE,
        "Materializes negated views into fresh storage and clears the negative bit; returns self unchanged otherwise.",
    )
    register_fidelity(
        "torch.Tensor.is_conj", _tensor_is_conj, Fidelity.EXACT,
        "Reports native conjugated-view parity backed by VarViewStep::Conj.",
    )
    register_fidelity(
        "torch.Tensor.is_neg", _tensor_is_neg, Fidelity.APPROXIMATE,
        "Reports native negative-view parity for conjugated imaginary component views.",
    )
    # torch.abs of a complex tensor is its magnitude; jittor's abs only takes real Vars.
    g.abs = abs
    Var.abs = _tensor_abs

    # ``jittor.fft`` is the native owner. Torch mode publishes that same module
    # object under its historical namespace instead of carrying a duplicate DFT.
    from jittor import fft as _fft_ns
    from ...namespace import native_module_facade
    _fft_ns = native_module_facade(_fft_ns, "torch.fft")
    g.fft = _fft_ns
    _modules["torch.fft"] = _fft_ns
    # torch.softmax / log_softmax / relu top-level function forms (convbert calls
    # torch.softmax(x, dim=...)). jittor exposes these via nn, not the top level.
    _bind_missing(g, "softmax", softmax)
    _bind_missing(g, "log_softmax", log_softmax)
    _bind_missing(g, "relu", relu)
    from .elementwise import (
        relu_, selu_, ndtri as _special_ndtri, _standard_gamma, typename,
        sym_int, sym_float, sym_min, sym_max, sym_sqrt, sym_not, sym_ite,
    )
    _bind_missing(g, "relu_", relu_)
    _bind_missing(g, "selu_", selu_)
    _bind_missing(g, "_standard_gamma", _standard_gamma)
    _bind_missing(g, "typename", typename)
    _bind_missing(g, "absolute", getattr(g, "abs"))
    for _sym_name, _sym_fn in (
        ("sym_int", sym_int), ("sym_float", sym_float),
        ("sym_min", sym_min), ("sym_max", sym_max),
        ("sym_sqrt", sym_sqrt), ("sym_not", sym_not), ("sym_ite", sym_ite),
    ):
        _bind_missing(g, _sym_name, _sym_fn)
    # elementwise / functional top-level forms missing from jittor's top level
    # Native log1p owns the computation; Torch owns integer promotion.
    g.log1p = log1p
    _bind_missing(g, "reciprocal", reciprocal)
    _bind_missing(g, "lerp", lerp)
    # torch.div/divide take a `rounding_mode`, which the native op does not, so
    # these are force-set rather than `_bind_missing`-ed -- jittor's own `div`
    # and `divide` are already on the module and would keep the name. Longformer
    # is where this surfaced: `torch.div(seq_len, window_overlap,
    # rounding_mode="trunc")` raised "Wrong inputs arguments" out of jt.div, so
    # the model could not complete a forward pass at all.
    _orig_div = getattr(g, "div", None)
    _orig_divide = getattr(g, "divide", None)
    if callable(_orig_div):
        g.div = div
    if callable(_orig_divide):
        g.divide = divide
    from .elementwise import (
        true_divide, erfc, erfcx, log_ndtr, round as _torch_round,
        _tensor_round, isreal, conj_physical, fmax, fmin,
    )
    g.true_divide = true_divide
    g.round = _torch_round
    Var.round = _tensor_round
    _bind_missing(g, "isreal", isreal)
    Var.isreal = isreal
    _bind_missing(g, "conj_physical", conj_physical)
    Var.conj_physical = conj_physical
    _bind_missing(g, "fmax", fmax)
    Var.fmax = fmax
    _bind_missing(g, "fmin", fmin)
    Var.fmin = fmin
    register_fidelity(
        "torch.fmax", fmax, Fidelity.APPROXIMATE,
        "NaN-ignoring elementwise maximum matching PyTorch semantics with broadcasting and out=.",
    )
    register_fidelity(
        "torch.fmin", fmin, Fidelity.APPROXIMATE,
        "NaN-ignoring elementwise minimum matching PyTorch semantics with broadcasting and out=.",
    )
    # The method spellings take the same `rounding_mode` in torch, and jittor's
    # are auto-generated from the op name, so they need the adapter too.
    Var.div = _tensor_div
    Var.divide = _tensor_div
    Var.true_divide = true_divide
    _bind_missing(g, "isclose", isclose)
    _bind_missing(g, "allclose", allclose)
    Var.allclose = allclose
    _bind_missing(g, "erfc", erfc)
    g.searchsorted = _compat_searchsorted
    _bind_missing(g, "dropout", _top_level_dropout)
    if not hasattr(Var, "lgamma"):
        Var.lgamma = _tensor_lgamma
    _bind_missing(g, "cosine_similarity", cosine_similarity)
    _bind_missing(g, "pairwise_distance", pairwise_distance)
    # torch.take_along_dim(input, indices, dim): like gather, but torch BROADCASTS
    # indices against input on every dim except `dim` first. transformers' beam search
    # _gather_beams passes indices of shape (batch, k, 1) to gather full sequences of
    # shape (batch, beams, seq_len) along dim=1 -> expects (batch, k, seq_len). A plain
    # jt.gather returns the index's shape (batch, k, 1), collapsing seq_len -> beam
    # search crashed on the next `seq[:, :, cur_len] = ...` setitem. Broadcast first.
    _bind_missing(g, "take_along_dim", take_along_dim)
    _orig_all = getattr(g, "all", None)
    _orig_any = getattr(g, "any", None)
    if callable(_orig_all):
        g.all = all
    if callable(_orig_any):
        g.any = any
    _bind_missing(g, "movedim", movedim)
    _bind_missing(g, "moveaxis", moveaxis)
    # Var.movedim/moveaxis (the functions exist but weren't bound as methods), plus
    # index_put_/index_put (scatter-style assignment), tensor_split (uneven split), take.
    Var.movedim = _movedim_impl
    Var.moveaxis = _movedim_impl
    Var.index_put_ = index_put_
    Var.index_put = index_put
    # index_copy_(dim, index, source): self[..,index[i],..] = source[i,..] along dim
    # (overwrite, NOT accumulate -- cf. index_add).
    Var.index_copy_ = index_copy_
    Var.index_copy = index_copy
    g.index_copy = index_copy
    g.index_copy_ = index_copy_
    g.index_put = index_put
    g.index_put_ = index_put_
    Var.tensor_split = tensor_split
    g.tensor_split = tensor_split
    Var.take = take
    g.take = take
    _bind_missing(g, "eye", eye)
    register_fidelity(
        "torch.eye", eye, Fidelity.APPROXIMATE,
        "Values, dtype, device, out and requires_grad are supported; layout "
        "and pin_memory arguments are not implemented.")
    # torch.narrow(input, dim, start, length) / torch.tile(input, dims) --
    # function forms mirroring the Var methods (added in _install_tensor_methods).
    _bind_missing(g, "narrow", narrow)
    _bind_missing(g, "tile", tile)
    # torch.equal returns a Python bool (True iff same shape & all elements
    # equal). jittor's native `equal` is elementwise, so force-override.
    g.equal = equal
    Var.equal = equal
    _bind_missing(g, "diff", diff)
    _bind_missing(g, "trapz", trapz)
    _bind_missing(g, "trapezoid", trapezoid)
    _bind_missing(g, "remainder", remainder)
    g.repeat_interleave = repeat_interleave
    _bind_missing(g, "autocast", autocast)
    # Real loop-based torch.vmap. The old no-op stub (`lambda fn,*a,**k: fn`)
    # ignored in_dims/out_dims, so transformers' vmap-based causal-mask builder
    # (taken when a model passes and_mask/or_mask -- e.g. falcon) collapsed to a
    # single direct call and produced a wrong all-True (seq,) mask instead of the
    # (b,1,q,kv) causal triangle -> bidirectional attention -> ~79% forward error.
    # Batching is owned by the module-level implementation in batching.py.

    g.vmap = vmap
    g.outer = outer
    g.isin = isin
    # Pairwise distances and sorted-boundary insertion indices.
    _bind_missing(g, "cdist", cdist)
    _bind_missing(g, "bucketize", bucketize)
    # trace / diag_embed / diagflat / kron / logcumsumexp / tensordot / pdist.
    _bind_missing(g, "trace", trace); Var.trace = _trace_impl
    _bind_missing(g, "diag_embed", diag_embed); Var.diag_embed = _diag_embed_impl
    _bind_missing(g, "diagflat", diagflat)
    g.kron = kron; Var.kron = kron
    _bind_missing(g, "vander", vander)
    _bind_missing(g, "logcumsumexp", logcumsumexp); Var.logcumsumexp = _logcumsumexp_impl
    g.tensordot = tensordot
    _orig_einsum = getattr(g, "einsum", None)
    if _orig_einsum is not None and _orig_einsum is not _fast_einsum:
        _EINSUM_FALLBACK[0] = _orig_einsum
    g.einsum = _fast_einsum
    _bind_missing(g, "pdist", pdist); Var.pdist = _pdist_impl
    _bind_missing(g, "dist", dist); Var.dist = _dist_impl
    # shape ops: unflatten / swapaxes / swapdims / ravel + numpy-style stacking helpers.
    _bind_missing(g, "unflatten", unflatten); Var.unflatten = _unflatten_impl
    _bind_missing(g, "swapaxes", swapaxes); _bind_missing(g, "swapdims", swapdims)
    Var.swapaxes = _swapaxes_impl; Var.swapdims = _swapaxes_impl
    _bind_missing(g, "ravel", ravel); Var.ravel = _ravel_impl
    _bind_missing(g, "vstack", vstack)
    _bind_missing(g, "row_stack", row_stack)
    _bind_missing(g, "hstack", hstack)
    _bind_missing(g, "dstack", dstack)
    _bind_missing(g, "column_stack", column_stack)
    from .shape import (
        atleast_1d, atleast_2d, atleast_3d,
        broadcast_tensors, fliplr, flipud, roll, rot90, tensor_flip,
    )
    Var.flip = tensor_flip
    Var.roll = roll
    g.atleast_1d = atleast_1d
    g.atleast_2d = atleast_2d
    g.atleast_3d = atleast_3d
    _bind_missing(g, "broadcast_tensors", broadcast_tensors)
    _bind_missing(g, "flipud", flipud)
    _bind_missing(g, "rot90", rot90)
    _bind_missing(Var, "fliplr", fliplr)
    _bind_missing(Var, "flipud", flipud)
    _bind_missing(Var, "rot90", rot90)
    register_api_bindings(
        g, "torch", ("atleast_1d", "atleast_2d", "atleast_3d", "broadcast_tensors", "flipud", "rot90"),
        Fidelity.APPROXIMATE,
        "Native tensor view/flip/transpose shape operations on CPU and CUDA.",
    )
    # element-wise ops: copysign / xlogy / heaviside / float_power / signbit.
    _bind_missing(g, "copysign", copysign); Var.copysign = _copysign_impl
    _bind_missing(g, "xlogy", xlogy); Var.xlogy = _xlogy_impl
    _bind_missing(g, "heaviside", heaviside); Var.heaviside = _heaviside_impl
    _bind_missing(g, "float_power", float_power); Var.float_power = _float_power_impl
    _bind_missing(g, "signbit", signbit); Var.signbit = _signbit_impl
    # reductions: logsumexp (attention/MoE/loss/beam), nansum/nanmean, std_mean/var_mean,
    # aminmax, quantile. NaN handling uses nan_to_num plus an explicit isnan mask.
    g.logsumexp = logsumexp; Var.logsumexp = logsumexp
    _bind_missing(g, "nansum", nansum); Var.nansum = _nansum_impl
    _bind_missing(g, "nanmean", nanmean); Var.nanmean = _nanmean_impl
    _bind_missing(g, "std_mean", std_mean)
    _bind_missing(g, "var_mean", var_mean)
    _bind_missing(g, "aminmax", aminmax); Var.aminmax = _aminmax_impl
    _bind_missing(g, "quantile", quantile)
    _bind_missing(g, "nanquantile", nanquantile)
    # Keep the Tensor methods on the same numerical owners as the top-level
    # functions.  The owners intentionally use the documented CPU NumPy
    # fallback, so method and function forms share the same fidelity limits.
    Var.quantile = quantile
    Var.nanquantile = nanquantile
    _bind_missing(g, "square", square)
    _bind_missing(g, "addmm", addmm)

    # ---- torch.* ops used by mmdetection (additive aliases) ----
    _bind_missing(g, "mm", mm)
    _bind_missing(g, "mv", mv)
    _bind_missing(g, "masked_select", masked_select)
    # Force-override, not `_bind_missing`: `jt.masked_fill` already exists, so the
    # helper skips the name and it never reaches the sealed facade -- which is
    # how `torch.masked_fill` raised AttributeError while `jt.masked_fill` worked.
    g.masked_fill = Var.masked_fill = masked_fill
    _bind_missing(g, "split_with_sizes", split_with_sizes)
    _bind_missing(Var, "split_with_sizes", split_with_sizes)
    _bind_missing(g, "_shape_as_tensor", _shape_as_tensor)
    _bind_missing(g, "nan_to_num_", nan_to_num_)
    # torch.randint_like(input, low, high=None, *, dtype=...): jittor's native lacks
    # the dtype kwarg (DINO's denoising uses it). Force-override with torch semantics.
    g.randint_like = randint_like

    _bind_missing(g, "sparse_coo_tensor", sparse_coo_tensor)
    _bind_missing(g, "sparse_csr_tensor", sparse_csr_tensor)
    register_fidelity(
        "torch.sparse_csr_tensor", sparse_csr_tensor, Fidelity.APPROXIMATE,
        "CSR sparse tensor wrapper exposing crow_indices/col_indices/values/to_dense.",
    )

    # torch._has_compatible_shallow_copy_type: autograd and wrapper-subclass
    # code asks whether two tensors can be copied without changing meaning.
    _bind_missing(g, "_has_compatible_shallow_copy_type",
                  _has_compatible_shallow_copy_type)
    _bind_missing(g, "_int_mm", _int_mm)
    register_fidelity(
        "torch._int_mm", _int_mm, Fidelity.APPROXIMATE,
        "Exact int32 2-D integer matrix multiplication via float64 GEMM on CPU and CUDA; "
        "does not invoke hardware INT8 tensor cores directly.",
    )

    # torch._higher_order_ops.out_dtype(dtype, op, *args): eager semantics are
    # "run the op, deliver the result in dtype". torchao names it at module
    # scope.
    _hops = ctx.registry.ensure("torch._higher_order_ops", package=True)
    # `from torch._higher_order_ops.out_dtype import out_dtype` names the
    # submodule; the function lives inside it, as it does upstream.
    _out_dtype_module = ctx.registry.ensure("torch._higher_order_ops.out_dtype")
    _out_dtype_module.out_dtype = _out_dtype
    _hops.out_dtype = _out_dtype

    from .scan_batching import bind_tensor_arithmetic
    bind_tensor_arithmetic(ctx)
    _scan_module = ctx.registry.ensure("torch._higher_order_ops.associative_scan")
    _scan_module.associative_scan = associative_scan
    _hops.associative_scan = associative_scan
    _hops.scan = higher_order_scan

    import jittor.sparse as _jt_sparse
    from ...namespace import native_module_facade
    sparse_namespace = ctx.registry.get("torch.sparse")
    if sparse_namespace is None:
        sparse_namespace = native_module_facade(_jt_sparse, "torch.sparse")
    ctx.registry.publish("torch.sparse", sparse_namespace)
    g.sparse = sparse_namespace
    from .sparse import (
        SparseDoubleTensor,
        SparseFloatTensor,
        SparseHalfTensor,
        check_sparse_tensor_invariants,
        sparse_addmm,
        sparse_sampled_addmm,
        sparse_softmax,
    )
    sparse_namespace.mm = sparse_mm
    sparse_namespace.addmm = sparse_addmm
    sparse_namespace.sampled_addmm = sparse_sampled_addmm
    sparse_namespace.softmax = sparse_softmax
    sparse_namespace.HalfTensor = SparseHalfTensor
    sparse_namespace.FloatTensor = SparseFloatTensor
    sparse_namespace.DoubleTensor = SparseDoubleTensor
    sparse_namespace.check_sparse_tensor_invariants = check_sparse_tensor_invariants
    if not hasattr(sparse_namespace, "sum"):
        sparse_namespace.sum = _sparse_sum
    # torch.sparse._triton_ops_meta: Triton BSR autotuning metadata. This layer
    # runs no Triton BSR kernels, so the module exports the names torchao
    # imports at module scope (`get_meta`, `minimize`, `update`) with no-tuning
    # behaviour: there is never a tuned entry, storing one is a no-op, and
    # asking to autotune says so. Without the module, `import torchao` fails
    # and takes lm-eval, peft and transformers model loading with it.
    _triton_ops_meta = ctx.registry.ensure("torch.sparse._triton_ops_meta")

    _triton_ops_meta.get_meta = _triton_ops_meta_get_meta
    _triton_ops_meta.update = _triton_ops_meta_update
    _triton_ops_meta.minimize = _triton_ops_meta_minimize
    _triton_ops_meta.__all__ = ("get_meta", "minimize", "update")

    # torch.sparse.SparseSemiStructuredTensor*: declared, not implemented.
    # torchao names these classes in module-scope tables; the names have to
    # exist for the import, and every construction raises, so nothing can
    # silently treat a dense tensor as semi-structured.
    sparse_namespace.SparseSemiStructuredTensor = _SemiStructuredSparseTensorUnavailable
    sparse_namespace.SparseSemiStructuredTensorCUSPARSELT = _SemiStructuredSparseTensorUnavailable
    sparse_namespace.SparseSemiStructuredTensorCUTLASS = _SemiStructuredSparseTensorUnavailable

    # det/inverse/logdet on (batched) square matrices (mmrotate GWD/KLD/KFIoU Gaussian losses)
    from .linalg import logdet
    if not hasattr(Var, "det"):       Var.det = _vdet
    if not hasattr(Var, "inverse"):   Var.inverse = _vinv
    if not hasattr(Var, "logdet"):    Var.logdet = logdet
    g.det = det
    g.inverse = inverse
    g.logdet = logdet
    register_fidelity(
        "torch.logdet", logdet, Fidelity.APPROXIMATE,
        "Backed by native slogdet with PyTorch sign handling (>0 -> logabsdet, 0 -> -inf, <0 -> nan).",
    )
    from .elementwise import i0, sqrt, tensor_sqrt
    g.sqrt = sqrt
    Var.sqrt = tensor_sqrt
    g.i0 = i0
    register_api_bindings(
        g, "torch", ("sqrt", "i0"), Fidelity.APPROXIMATE,
        "Native elementwise ops with PyTorch integer promotion and out= support.",
    )

    # ---- linalg (peft / lora init need svd_lowrank, svd) ----
    _bind_missing(g, "svd", svd)
    _bind_missing(g, "svd_lowrank", svd_lowrank)
    _bind_missing(g, "pca_lowrank", pca_lowrank)
    register_api_bindings(Var, "torch.Tensor", (
        "abs", "movedim", "moveaxis", "index_put", "index_copy",
        "tensor_split", "take", "equal", "quantile", "nanquantile",
        "det", "inverse",
    ), Fidelity.APPROXIMATE,
        "Shares the numerical module's implementation; existing dtype, layout and fallback limitations remain")
    register_api_bindings(sparse_namespace, "torch.sparse", ("sum",),
        Fidelity.APPROXIMATE, "Existing dense-backed sparse reduction fallback")
    register_api_bindings(sparse_namespace, "torch.sparse", ("mm", "addmm", "sampled_addmm", "softmax"),
        Fidelity.APPROXIMATE, "Sparse COO/CSR matrix multiplication, sampled addmm, and sparse softmax")
    register_api_bindings(sparse_namespace, "torch.sparse", ("check_sparse_tensor_invariants",),
        Fidelity.APPROXIMATE, "Process-global sparse COO/CSR invariant toggle and bounds validation")

def install_parity(ctx):
    g = ctx.jittor_module
    registry = ctx.registry
    import jittor.linalg as linalg
    from ...namespace import native_module_facade
    linalg = native_module_facade(linalg, "torch.linalg")
    # torch's solve takes `left=`/`out=`; the native one is the left solve.
    from .linalg import solve, solve_triangular
    linalg.solve = solve
    linalg.solve_triangular = solve_triangular
    register_fidelity(
        "torch.linalg.solve_triangular", solve_triangular, Fidelity.APPROXIMATE,
        "Native triangular solve via jt.linalg.solve_triangular supporting upper, "
        "left, unitriangular, broadcast batches, and out.",
    )
    # torch.linalg.eig answers a real input with native complex tensors of the
    # matching precision; the native eig hands back legacy complex64 pairs.
    from .linalg import eig
    linalg.eig = eig
    from .linalg import (
        cholesky, cholesky_ex, cholesky_inverse, cholesky_solve, cov, det, dsmm, ger,
        lstsq, pinv, pinverse, slogdet, spmm, vecdot,
        eigh, eigvalsh, qr, cross,
        dot, inner, neg, bitwise_left_shift, bitwise_right_shift,
        _convert_weight_to_int4pack_for_cpu, _weight_int4pack_mm_for_cpu, _grouped_mm,
        _weight_int8pack_mm, lu_factor, lu_factor_ex, lu_solve,
    )
    from ..cuda.bindings import _LinAlgError
    linalg.LinAlgError = getattr(getattr(g, "_C", None), "_LinAlgError", _LinAlgError)
    linalg.cholesky = cholesky
    linalg.cholesky_ex = cholesky_ex
    linalg.lu_factor = lu_factor
    linalg.lu_factor_ex = lu_factor_ex
    linalg.lu_solve = lu_solve
    linalg.det = det
    linalg.slogdet = slogdet
    linalg.eigh = eigh
    linalg.eigvalsh = eigvalsh
    linalg.qr = qr
    linalg.cross = cross
    linalg.vecdot = vecdot
    linalg.lstsq = lstsq
    linalg.pinv = pinv
    register_fidelity("torch.linalg.pinv", pinv, Fidelity.APPROXIMATE,
                      "SVD/eigh-backed pseudoinverse with atol, rtol/rcond, hermitian, and out=.")
    register_fidelity("torch.linalg.cholesky", cholesky, Fidelity.APPROXIMATE,
                      "Backed by native jt.linalg.cholesky with upper= and out=.")
    register_fidelity("torch.linalg.lstsq", lstsq, Fidelity.APPROXIMATE,
                      "SVD-based minimum-norm least-squares solver returning (solution, residuals, rank, singular_values).")
    register_fidelity("torch.linalg.vecdot", vecdot, Fidelity.APPROXIMATE,
                      "Conjugate-first vector dot product along dim with broadcasting and out=.")
    register_fidelity("torch.linalg.cholesky_ex", cholesky_ex, Fidelity.APPROXIMATE,
                      "Backed by native jt.linalg.cholesky returning (L, info) with upper/check_errors/out.")
    register_fidelity("torch.linalg.qr", qr, Fidelity.APPROXIMATE,
                      "Native reduced, complete, and R-only QR with named factors.")
    register_fidelity("torch.linalg.lu_factor", lu_factor, Fidelity.APPROXIMATE,
                      "Batched partial-pivoting LU factorization with 1-based LAPACK pivots.")
    register_fidelity("torch.linalg.lu_factor_ex", lu_factor_ex, Fidelity.APPROXIMATE,
                      "Batched partial-pivoting LU factorization returning (LU, pivots, info).")
    register_fidelity("torch.linalg.lu_solve", lu_solve, Fidelity.APPROXIMATE,
                      "Batched linear solver from lu_factor outputs supporting left= and adjoint=.")
    register_fidelity("torch.linalg.cross", cross, Fidelity.APPROXIMATE,
                      "3-element vector cross product backed by native jt.cross.")
    for _pub_name, _pub_fn in (
        ("dot", dot),
        ("inner", inner),
        ("neg", neg),
        ("bitwise_left_shift", bitwise_left_shift),
        ("bitwise_right_shift", bitwise_right_shift),
        ("cholesky_solve", cholesky_solve),
        ("cholesky_inverse", cholesky_inverse),
        ("pinverse", pinverse),
        ("cov", cov),
        ("spmm", spmm),
        ("dsmm", dsmm),
        ("ger", ger),
        ("_convert_weight_to_int4pack_for_cpu", _convert_weight_to_int4pack_for_cpu),
        ("_weight_int4pack_mm_for_cpu", _weight_int4pack_mm_for_cpu),
        ("_weight_int8pack_mm", _weight_int8pack_mm),
        ("_grouped_mm", _grouped_mm),
    ):
        _bind_missing(g, _pub_name, _pub_fn)
        register_fidelity(
            "torch." + _pub_name, _pub_fn, Fidelity.APPROXIMATE,
            "Native-backed Torch operator with frontend result types.",
        )
    Var = ctx.state["Var"]
    if not hasattr(Var, "cholesky_solve"):
        Var.cholesky_solve = cholesky_solve
    if not hasattr(Var, "cholesky_inverse"):
        Var.cholesky_inverse = cholesky_inverse
    if not hasattr(Var, "pinverse"):
        Var.pinverse = pinverse
    if not hasattr(Var, "cov"):
        Var.cov = cov
    if not hasattr(Var, "dot"):
        Var.dot = dot
    from ..nn.functional import _selu
    _bind_missing(g, "selu", _selu)
    registry.publish("torch.linalg", linalg)
    g.linalg = linalg

    special = registry.ensure("torch.special")
    from . import elementwise
    for name in ("erf", "erfinv", "expm1", "log1p", "sinc"):
        setattr(special, name, _special_unary(name, getattr(g, name)))
    for name in ("erfc", "erfcx", "i0", "log_ndtr", "ndtri"):
        setattr(special, name, _special_unary(name, getattr(elementwise, name)))
    special.expit = _special_unary("expit", g.sigmoid)
    special.entr = _special_unary("entr", _special_entr)
    special.logit = _special_unary("logit", elementwise.logit)
    special.logsumexp = _special_logsumexp
    _bind_missing(g, "logit", elementwise.logit)
    _bind_missing(g, "erfc", elementwise.erfc)
    g.special = special

    from .quasirandom import SobolEngine
    quasirandom_mod = registry.ensure("torch.quasirandom")
    quasirandom_mod.SobolEngine = SobolEngine
    quasirandom_mod.__all__ = ("SobolEngine",)
    g.quasirandom = quasirandom_mod

    # torch.return_types: expose named-tuple return types matching PyTorch
    from collections import namedtuple as _namedtuple
    from ..tensor import _TopK, _Sort, _Median
    from .linalg import _QRFactors, _SlogdetResult, _LstsqResult, _get_cholesky_ex_result
    return_types_mod = registry.ensure("torch.return_types")
    for _rt_name, _rt_cls in (
        ("max", _namedtuple("max", ["values", "indices"])),
        ("min", _namedtuple("min", ["values", "indices"])),
        ("topk", _TopK),
        ("sort", _Sort),
        ("median", _Median),
        ("mode", _namedtuple("mode", ["values", "indices"])),
        ("kthvalue", _namedtuple("kthvalue", ["values", "indices"])),
        ("kthvalue_out", _namedtuple("kthvalue_out", ["values", "indices"])),
        ("cummax", _namedtuple("cummax", ["values", "indices"])),
        ("cummin", _namedtuple("cummin", ["values", "indices"])),
        ("aminmax", _namedtuple("aminmax", ["min", "max"])),
        ("slogdet", _SlogdetResult),
        ("linalg_slogdet", _SlogdetResult),
        ("qr", _QRFactors),
        ("linalg_qr", _QRFactors),
        ("linalg_lstsq", _LstsqResult),
        ("linalg_cholesky_ex", _get_cholesky_ex_result()),
        ("svd", _namedtuple("svd", ["U", "S", "V"])),
        ("linalg_svd", _namedtuple("linalg_svd", ["U", "S", "Vh"])),
        ("eigh", _namedtuple("eigh", ["eigenvalues", "eigenvectors"])),
        ("linalg_eigh", _namedtuple("linalg_eigh", ["eigenvalues", "eigenvectors"])),
        ("frexp", _namedtuple("frexp", ["mantissa", "exponent"])),
    ):
        setattr(return_types_mod, _rt_name, _rt_cls)
    for name, fields in (
        ("slogdet", _SlogdetResult._fields),
        ("qr", _QRFactors._fields),
        ("lstsq", _LstsqResult._fields),
        ("svd", ("U", "S", "Vh")),
        ("eig", ("eigenvalues", "eigenvectors")),
    ):
        typename = f"linalg_{name}_out"
        setattr(return_types_mod, typename, _namedtuple(typename, fields, module="torch.return_types"))
    g.return_types = return_types_mod

    # torch.functional: re-export standard functional tensor ops from torch.
    functional_mod = registry.ensure("torch.functional")
    for name in (
        "atleast_1d", "atleast_2d", "atleast_3d", "block_diag",
        "broadcast_tensors", "cartesian_prod", "cdist", "chain_matmul",
        "einsum", "istft", "meshgrid", "norm", "pca_lowrank", "split",
        "stft", "svd_lowrank", "tensordot", "unique", "unique_consecutive",
    ):
        value = getattr(g, name, None)
        if value is not None:
            setattr(functional_mod, name, value)
    if hasattr(g, "nn") and hasattr(g.nn, "functional"):
        functional_mod.F = g.nn.functional
    g.functional = functional_mod


def _special_result(name, input, result, out):
    from ..core import _write_tensor_out

    # Native constants in composite kernels can carry a gradient edge.
    if not input.requires_grad and result.requires_grad:
        result = result.detach()
    if out is None:
        return result
    old = tuple(out.shape) if isinstance(out, jt.Var) and out.numel() else None
    _write_tensor_out(out, result, "special_" + name, inputs=(input,))
    if old is not None and old != tuple(result.shape):
        import warnings
        warnings.warn(
            f"An output with one or more elements was resized since it had shape {list(old)}, "
            f"which does not match the required output shape {list(result.shape)}.",
            UserWarning, stacklevel=4)
    return out


def _special_unary(name, operation):
    """Apply torch.special's contracts without changing the top-level alias."""
    from jittor._core.dtypes import dtype_name
    from ...dtype_metadata import _torch_scalar_type_name
    from ..core import get_default_dtype

    def apply(input, out, *args):
        if not isinstance(input, jt.Var):
            raise TypeError(
                f"special_{name}(): argument 'input' (position 1) must be Tensor, "
                f"not {type(input).__name__}"
            )
        dtype = dtype_name(input.dtype)
        if dtype.startswith(("int", "uint")) or dtype == "bool":
            dtype = dtype_name(get_default_dtype())
        half = dtype in ("float16", "bfloat16")
        if ((dtype.startswith("complex") and name not in ("expit", "expm1", "log1p", "sinc"))
                or (half and name in ("erfcx", "log_ndtr", "ndtri"))):
            backend = input.device.type
            vml = "_vml" if backend == "cpu" and name in ("erf", "erfinv", "erfc", "i0") else ""
            raise NotImplementedError(
                f'"{name}{vml}_{backend}" not implemented for ' + repr(_torch_scalar_type_name(dtype))
            )
        compute = "float32" if half else dtype
        x = input if dtype_name(input.dtype) == compute else input.cast(compute)
        if dtype.startswith("complex") and name == "expit":
            result = 1 / (1 + jt.exp(-x))
        elif dtype.startswith("complex") and name == "expm1":
            # exp(a) cos(b) - 1 without cancellation for small a and b.
            a, b = x.real, x.imag
            real = operation(a) * jt.cos(b) - 2 * jt.sin(b * 0.5).square()
            imag = jt.exp(a) * jt.sin(b)
            result = jt.nn.view_as_complex(jt.stack([real, imag], dim=-1))
        else:
            result = operation(x, *args)
        if dtype_name(result.dtype) != dtype:
            result = result.cast(dtype)
        return _special_result(name, input, result, out)

    if name == "logit":
        def special(input, eps=None, *, out=None):
            return apply(input, out, eps)
    else:
        def special(input, *, out=None):
            return apply(input, out)

    special.__name__ = "special_" + name
    return special


def _special_entr(x):
    """-x*log(x) for x > 0, 0 at 0, -inf for x < 0 (NaN stays NaN)."""
    safe = jt.where(x > 0, x, jt.ones_like(x))
    value = -x * jt.log(safe)
    value = jt.where(x == 0, jt.zeros_like(x), value)
    return jt.where(x < 0, jt.full_like(x, float("-inf")), value)


def _special_logsumexp(input, dim, keepdim=False, *, out=None):
    """torch.special.logsumexp: delegates to torch.logsumexp with optional out=."""
    import jittor as jt
    from ...context import get_install_context
    target = get_install_context(jt).target_namespace
    result = target.logsumexp(input, dim=dim, keepdim=keepdim)
    return _special_result("logsumexp", input, result, out)


def _compat_searchsorted(sorted_sequence=None, values=None, *, out_int32=False,
                         right=False, side=None, out=None, sorter=None, **kwargs):
    """``torch.searchsorted`` accepting ``sorted_sequence`` and ``values``/``input`` keywords."""
    import jittor as jt
    from jittor.ops.search import searchsorted as _native_searchsorted
    from .distance import _promote_search_operands
    if sorted_sequence is None:
        sorted_sequence = kwargs.pop("sorted", None)
    if values is None:
        values = kwargs.pop("input", None)
    if kwargs:
        bad = next(iter(kwargs))
        raise TypeError(f"searchsorted() got an unexpected keyword argument {bad!r}")
    if sorted_sequence is None or values is None:
        raise TypeError("searchsorted() requires sorted_sequence and values/input")
    sorted_sequence, values = _promote_search_operands(sorted_sequence, values)
    return _native_searchsorted(
        sorted_sequence, values, right=right, out_int32=out_int32,
        side=side, sorter=sorter, out=out,
    )


def _top_level_dropout(input, p, train):
    """``torch.dropout(input, p, train)`` delegating to ``F.dropout``."""
    import jittor as jt
    from ...context import get_install_context
    F = get_install_context(jt).target_namespace.nn.functional
    return F.dropout(input, p=p, training=bool(train))


def _tensor_lgamma(self):
    """``Tensor.lgamma()`` delegating to ``torch.lgamma``."""
    import jittor as jt
    from ...context import get_install_context
    return get_install_context(jt).target_namespace.lgamma(self)


def install_signal(ctx):
    """Window and short-time Fourier transform.

    Whisper-style mel feature extraction (Qwen2-Audio/Omni and any other audio
    front-end) calls these two directly. NumPy carries the arithmetic: the inputs
    are single waveforms, so the transform is not on a throughput path, and an
    exact match with torch's definition matters more than speed here.
    """
    g = ctx.jittor_module
    if not hasattr(g, "hann_window"):
        g.hann_window = hann_window
    if not hasattr(g, "kaiser_window"):
        g.kaiser_window = kaiser_window
    if not hasattr(g, "stft"):
        g.stft = stft
    if not hasattr(g, "istft"):
        g.istft = istft
