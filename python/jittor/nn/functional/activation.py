"""Functional activation implementations exposed through :mod:`jittor.nn`."""

import math

import numpy as np

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
from jittor._runtime import dispatch as _jt_dispatch
from jittor._runtime.dispatch import _is_registered, backend_op, dispatch_context, try_dispatch
from jittor.nn.functional._layout import channels_last_source

from ... import _arg_policy


_BACKEND_UNARY_EXT = backend_op("unary_ext")
_BACKEND_PRELU = backend_op("prelu")
_BACKEND_SILU = backend_op("silu")
_silu_module = None


_INPLACE_CONSEQUENCE = (
    "the input var is left untouched and a new one is returned, so none of the "
    "memory the flag asks for is saved"
)



#: Offers to take a residual add into the pass as well: var id -> (build,
#: whether the add's operands are in storage order). The add is a new Var
#: whose operands come back as new Python objects, so the offer cannot live on
#: the offering object alone; an entry lives exactly as long as that object
#: does (`_OfferLease`), since it holds what its pass reads.
_RESIDUAL_OFFERS = {}


class _OfferLease:
    """Removes residual offers when the object they were made on goes."""
    __slots__ = ("keys",)

    def __init__(self, keys):
        self.keys = keys

    def __del__(self):
        for key in self.keys:
            _RESIDUAL_OFFERS.pop(key, None)


def offer_activation(y, build, residual=None, storage=None):
    """Say that ``build(act)`` computes ``act(y)`` in the pass that makes ``y``.

    The offer describes the Var ``y`` holds now. An in-place op rebinds the
    same Python object to a new Var -- ``out = bn(out); out += identity;
    relu(out)``, every torchvision bottleneck -- and an offer read through the
    object afterwards applied the activation to the normalization alone,
    dropping the residual.

    ``residual(act, r)``, when given, computes ``act(y + r)`` in that pass: an
    activation of ``y`` plus a residual found through the add's operands,
    however the add was spelled. With ``storage`` -- the dense tensor ``y``
    is a channels-last view of -- the offer is found through it as well: an
    add of channels-last operands runs on their storage
    (`propagate_storage_layout`), and ``residual(act, r, True)`` then gets
    ``r`` in that storage order too.
    """
    y.__dict__["_fuse_activation"] = (y.id, build)
    if residual is not None:
        keys = [y.id]
        _RESIDUAL_OFFERS[y.id] = (residual, False)
        if storage is not None:
            _RESIDUAL_OFFERS[storage.id] = (residual, True)
            keys.append(storage.id)
        y.__dict__["_residual_offer"] = _OfferLease(keys)


def _fused_activation(x, act, *, inplace=False):
    """``act(x)`` from the pass that makes ``x``, if that pass offered it."""
    entry = getattr(x, "__dict__", {}).get("_fuse_activation")
    if entry is not None and entry[0] == x.id and not x.is_finished:
        fused = entry[1](act)
        if fused is not None:
            _RESIDUAL_OFFERS.pop(entry[0], None)
            return fused
    # ROCm's native Linear shortcut returns an ordinary lazy tensor without
    # Python attributes. Its provider defers the single-consumer check until
    # execution planning, when subsequent residual uses are visible.
    if (not inplace and _is_registered("linear_activation")
            and jt.flags.no_grad and not jt.flags.amp_reg and isinstance(x, jt.Var) and not x.is_finished):
        fused = try_dispatch("linear_activation", x, act)
        if fused is not None:
            return fused
    if (not inplace and _TRY_CUDA_LINEAR_EPILOGUE is not None
            and not _RESIDUAL_OFFERS
            and act in ("relu", "gelu_tanh")
            and jt.flags.no_grad and not jt.flags.amp_reg and jt.flags.keep_graph == 0
            and isinstance(x, jt.Var) and not x.is_finished):
        fused = _TRY_CUDA_LINEAR_EPILOGUE(x, act)
        if fused is not None:
            return fused
    if not _RESIDUAL_OFFERS or x.is_finished:
        return None
    add, storage = x, False
    if x._producer_op() == "transpose" and channels_last_source(x) is not None:
        # An add kept channels-last hands out the NCHW view of a result it
        # computed on its operands' storage.
        sources = x._inputs()
        if not sources:
            return None
        add, storage = sources[0], True
    if add._producer_op() != "binary.add":
        return None
    # Both operands from one call. `add._input(0)` and then `add._input(1)`
    # are two graph entries, and leaving the first may run the auto-flushed
    # batch the add is in: a ResNet training step at batch 64 lost its add
    # between the two reads and raised. The operands are the first two
    # inputs; an in-place `out += identity` adds a dependency edge after them.
    operands = add._inputs()
    if len(operands) < 2:
        return None
    a, b = operands[0], operands[1]
    for y, r in ((a, b), (b, a)):
        offer = _RESIDUAL_OFFERS.get(y.id)
        if offer is None or offer[1] != storage:
            continue
        fused = offer[0](act, r, True) if storage else offer[0](act, r)
        if fused is not None:
            _RESIDUAL_OFFERS.pop(y.id, None)
            return fused
    return None


_CUDA_EAGER_UNARY = getattr(jt.core, "_cuda_eager_unary", None)
_TRY_CUDA_LINEAR_EPILOGUE = getattr(jt.core, "_try_cuda_linear_epilogue_consumer", None)
_ORIG_TRY_DISPATCH = try_dispatch


def relu(x, inplace=False):
    r''' Applies the element-wise function:

    .. math::
        \text{ReLU}(x) = \max(0,x)

    :param x: the input var
    :type x: jt.Var

    :param inplace: can optionally do the operation in-place (accepted for
        torch compatibility; Jittor computes a new var). Default: ``False``
    :type inplace: bool

    Example:
        >>> a = jt.randn(3)
        >>> a
        jt.Var([-0.38380373 1.1338731   6.128115  ], dtype=float32)
        >>> nn.relu(a)
        jt.Var([0.        1.1338731 6.128115 ], dtype=float32)
    '''
    is_inplace = bool(inplace)
    if is_inplace:
        _arg_policy.ignored("jittor.nn.relu", "inplace", inplace,
                            _INPLACE_CONSEQUENCE)
    inplace = is_inplace
    # A producer (linear, batch norm, etc.) that can fuse ReLU into its own pass
    # advertises an activation offer on its unexecuted output.
    fused = _fused_activation(x, "relu", inplace=inplace)
    if fused is not None:
        return fused
    if _CUDA_EAGER_UNARY is not None:
        eager = _CUDA_EAGER_UNARY(x, 16)
        if eager is not None:
            return eager
    fast = try_dispatch("nn.relu", x, inplace=inplace)
    if fast is not None:
        return fast
    # One elementwise operator: it fuses into whatever produced `x` (a batch
    # norm, a residual add) and differentiates from its own output, so neither
    # the input nor a sign mask is kept for the backward. See `UnaryOp::grad`.
    return jt.unary(x, "relu")


def leaky_relu(x, scale=0.01, inplace=False, *, negative_slope=None):
    # torch spells the slope `negative_slope` (+ an `inplace` flag); accept both.
    if negative_slope is not None:
        scale = negative_slope
    r''' Applies the element-wise function:

    .. math::
        \text{LeakyRELU}(x) =
        \begin{cases}
        x, & \text{ if } x \geq 0 \\
        \text{scale} \times x, & \text{ otherwise }
        \end{cases}

    :param x: the input var
    :type x: jt.Var

    :param scale: the :math:`\scale` value for the leaky relu formulation. Default: 0.01
    :param scale: float, optional

    Example:
        >>> a = jt.randn(3)
        >>> a
        jt.Var([-0.38380373 1.1338731   6.128115  ], dtype=float32)
        >>> nn.leaky_relu(a)
        jt.Var([-3.8380371e-03  1.1338731e+00  6.1281152e+00], dtype=float32)
    '''
    if inplace:
        _arg_policy.ignored("jittor.nn.leaky_relu", "inplace", inplace,
                            _INPLACE_CONSEQUENCE)
    fast = try_dispatch("nn.leaky_relu", x, scale=scale, inplace=inplace)
    if fast is not None:
        return fast
    res = _BACKEND_UNARY_EXT(x, 39, float(scale), 0.0, 0)
    if res is not None:
        return res
    return jt.ternary(x>0, x, x*scale)


def relu6(x):
    r''' Applies the element-wise function:

    .. math::
        \text{ReLU6}(x) = \min(\max(0,x), 6)

    :param x: the input var
    :type x: jt.Var

    Example:
        >>> a = jt.randn(3)
        >>> a
        jt.Var([-0.38380373 1.1338731   6.128115  ], dtype=float32)
        >>> nn.relu6(a)
        jt.Var([0.        1.1338731 6.       ], dtype=float32)
    '''
    res = _BACKEND_UNARY_EXT(x, 30, 0.0, 6.0, 0)
    if res is not None:
        return res
    return jt.ternary(x <= 0.0, 0.0, jt.ternary(x >= 6.0, 6.0, x))


def elu(x: jt.Var, alpha: float = 1.0) -> jt.Var:
    r''' Applies the element-wise function:

    .. math::
        \text{ELU}(x) = \begin{cases}
        x, & \text{ if } x > 0\\
        \alpha * (\exp(x) - 1), & \text{ if } x \leq 0
        \end{cases}

    :param x: the input var
    :type x: jt.Var

    :param alpha: the :math:`\alpha` value for the ELU formulation. Default: 1.0
    :param alpha: float, optional

    Example:
        >>> a = jt.randn(3)
        >>> a
        jt.Var([-0.38380373 -1.1338731   2.128115  ], dtype=float32)
        >>> nn.elu(a)
        jt.Var([-0.31873488 -0.6782155   2.128115  ], dtype=float32)
    '''
    res = _BACKEND_UNARY_EXT(x, 31, float(alpha), 0.0, 0)
    if res is not None:
        return res
    from jittor.backends.cuda.kernels.math import pointwise_cuda as _pw_cuda  # noqa: F401
    fast = try_dispatch("nn.elu", x, alpha=alpha)
    if fast is not None:
        return fast
    le_zero = x <= 0
    negative_x = jt.ternary(le_zero, x, 0.0)
    return jt.ternary(le_zero, alpha * jt.expm1(negative_x), x)


def sign(x: jt.Var) -> jt.Var:
    ''' returns the signs of elements of x

    :param x: the input Var
    :type x: jt.Var

    Example:
        >>> a = jt.float32([0.99, 0, -0.99])
        >>> nn.sign(a)
        jt.Var([ 1.  0. -1.], dtype=float32)
    '''
    res = _BACKEND_UNARY_EXT(x, 22, 0.0, 0.0, 0)
    if res is not None:
        return res
    fast = try_dispatch("math.sign", x)
    if fast is not None:
        return fast
    one = jt.ones(x.shape)
    x = jt.ternary(x>0, one, x)
    return jt.ternary(x<0, -one, x)


#: (half, one, 1/sqrt(2)) for the exact GELU, indexed by "is the input
#: float64". Python floats: against a floating tensor they keep its dtype, both
#: natively and under torch_compat, and take the frontend's native binary path.
#: Numpy scalars -- this used to hold them, against a float64 promotion the
#: frontend no longer does -- missed it, and three of a GELU's four operators
#: went through the Python promotion instead: 18.7 us to build one, against
#: 6.4 us for PyTorch to run it. Same bits either way.
_GELU_CONSTANTS = (
    (0.5, 1.0, 0.7071067811865476),
    (0.5, 1.0, 0.7071067811865476),
)


#: `src/bindings/pyjt/py_compat_fast.h`'s `_fast_gelu`.
_FAST_GELU = getattr(jt.core, "_fast_gelu", None)


def gelu(x, approximate='none'):
    r''' Applies the element-wise function:

    .. math::
        \text{GELU}(x) = x * \Phi(x)

    where :math:`\Phi(x)` is the Cumulative Distribution Function for Gaussian Distribution.

    When ``approximate='tanh'``, GELU is estimated with:

    .. math::
        \text{GELU}(x) = 0.5 * x * (1 + \tanh(\sqrt{2/\pi} * (x + 0.044715 * x^3)))

    :param x: the input var
    :type x: jt.Var
    :param approximate: the gelu approximation algorithm to use, either ``'none'``
        (exact, erf-based) or ``'tanh'``. Default: ``'none'``.
    :type approximate: str

    Example:
        >>> a = jt.randn(3)
        >>> a
        jt.Var([-0.38380373 -1.1338731   2.128115  ], dtype=float32)
        >>> nn.gelu(a)
        jt.Var([-0.134547   0.9882567  6.128115 ], dtype=float32)
    '''
    fast = try_dispatch("nn.gelu.training", x, approximate=approximate)
    if fast is not None:
        return fast
    if approximate == 'tanh' and jt.flags.no_grad and not jt.flags.amp_reg:
        fused = _fused_activation(x, "gelu_tanh")
        if fused is not None:
            return fused
    fast = try_dispatch("nn.gelu.inference", x, approximate=approximate)
    if fast is not None:
        return _remember_gelu_operand(x, fast, approximate, materialized=True)
    if approximate == 'none':
        res = _BACKEND_UNARY_EXT(x, 37, 0.0, 0.0, 0)
        if res is not None:
            return res
    if approximate == 'tanh':
        res = _BACKEND_UNARY_EXT(x, 40, 0.0, 0.0, 0)
        if res is not None:
            return _remember_gelu_operand(x, res, approximate, materialized=False)
    if approximate == 'none' and _FAST_GELU is not None:
        # The body below, built natively when the frontend's binary operators
        # are bound and no "nn.gelu" kernel is registered; None otherwise.
        fast = _FAST_GELU(x)
        if fast is not None:
            return fast
    fast = try_dispatch("nn.gelu", x, approximate=approximate)
    if fast is not None:
        return fast
    input_dtype = _jittor_dtype_name(x.dtype)
    low_precision = input_dtype in ('float16', 'bfloat16')
    compute_x = x.float32() if low_precision else x
    if approximate == 'tanh':
        sqrt_2_over_pi = 0.7978845608028654
        cubic = compute_x * compute_x * compute_x
        result = 0.5 * compute_x * (1 + jt.tanh(sqrt_2_over_pi * (compute_x + 0.044715 * cubic)))
    elif approximate == 'none':
        # Keep the exact GELU kernel in the tensor's compute dtype. Dividing a
        # float32 Var by a Python float intentionally uses a float64 intermediate
        # in torch_compat (to match scalar division to the last bit), which made
        # this elementwise hot path execute a double-precision divide per value.
        # PyTorch's GELU kernel uses a typed 1/sqrt(2) constant instead. Low
        # precision inputs compute in fp32 and cast back, matching torch's output
        # dtype while retaining the existing elementwise fusion opportunity.
        # `_jittor_dtype_name` is idempotent, so it ran three times per call --
        # twice on the *string* its own first call returned. The three typed
        # constants were rebuilt per call too; they depend on nothing but the
        # compute dtype, so there are exactly two sets of them.
        half, one, inv_sqrt2 = _GELU_CONSTANTS[input_dtype == 'float64']
        result = half * compute_x * (one + jt.erf(compute_x * inv_sqrt2))
    else:
        raise ValueError(f"approximate argument must be either 'none' or 'tanh', got {approximate}")
    result = result.cast(input_dtype) if low_precision else result
    return _remember_gelu_operand(x, result, approximate, materialized=False)


def _remember_gelu_operand(x, output, approximate, *, materialized):
    if (approximate != "tanh" or not jt.flags.no_grad or jt.flags.amp_reg
            or _jittor_dtype_name(x.dtype) not in ("float16", "bfloat16")):
        return output
    placement = int(x.placement_backend)
    if placement != 1 and (placement >= 0 or dispatch_context(x).backend != "cuda"):
        return output
    dense_gate = materialized
    if not dense_gate and x._storage_is_contiguous() and x.numel() >= 4096:
        from jittor.backends.cuda.kernels.nn.gelu_training_cuda import _has_gelu_input_boundary

        # A GEMM already writes its output to memory. The gated kernel can
        # consume it directly, leaving other pointwise producers to the fuser.
        dense_gate = _has_gelu_input_boundary(x)
    if dense_gate or not x._storage_is_contiguous() or x._is_pending_contiguous():
        output._jt_gelu_operand = (
            x, x._saved_storage_version(), output._saved_storage_version(), dense_gate,
        )
    return output


def sigmoid(x):
    ''' Element-wise sigmoid. Exposed as a function (torch.nn.functional.sigmoid /
    nn.functional.sigmoid) -- jittor only had jt.sigmoid / Var.sigmoid before, so
    `F.sigmoid(x)` (used by qwen2_moe and others) raised AttributeError.'''
    fast = _fused_activation(x, "sigmoid")
    if fast is not None:
        return fast
    return jt.sigmoid(x)


class _FusedSwiGLUGateUp(jt.Function):
    """Fused SwiGLU ``silu(x @ w_gate.T) * (x @ w_up.T)`` for BF16/FP16 training.

    Forward runs a single pointer-batched GEMM (``batch=2``, zero weight copy)
    into interleaved ``[rows, 2 * inter]`` followed by vectorized interleaved SwiGLU.
    Backward produces interleaved ``dGU`` ``[rows, 2 * inter]``, accumulates ``dx`` via
    ``beta=1.0`` (eliminating ``dx_gate + dx_up`` add), and computes ``[dW_gate; dW_up]``
    in a single packed ``2 * inter`` GEMM with zero-copy contiguous slices.
    """

    def execute(self, x, w_gate, w_up):
        from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import (
            _lt_gate_up_fwd_batched_cuda,
            _rows_of,
        )
        from jittor.backends.cuda.kernels.nn.silu_cuda import _swiglu_fwd_interleaved_cuda

        self.x = x
        self.w_gate = w_gate
        self.w_up = w_up
        self.rows = _rows_of(x)
        self.inter = int(w_gate.shape[0])
        self.hidden = int(w_gate.shape[1])
        self.dtype = _jittor_dtype_name(x.dtype)
        self.wants_dx = bool(x.requires_grad)
        self.wants_dwg = bool(w_gate.requires_grad)
        self.wants_dwu = bool(w_up.requires_grad)
        gu = _lt_gate_up_fwd_batched_cuda(x, w_gate, w_up, self.rows, self.hidden, self.inter, self.dtype)
        self.gu = gu
        out_shape = list(x.shape[:-1]) + [self.inter]
        return _swiglu_fwd_interleaved_cuda(gu, out_shape, self.rows, self.inter)

    def grad(self, grad_out):
        if grad_out is None:
            return None, None, None
        from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import (
            _lt_gate_up_dx_interleaved_cuda,
            lt_linear_gemm_cuda,
        )
        from jittor.backends.cuda.kernels.nn.silu_cuda import _swiglu_bwd_interleaved_cuda

        x, wg, wu, gu = self.x, self.w_gate, self.w_up, self.gu
        rows, hidden, inter, dtype = self.rows, self.hidden, self.inter, self.dtype
        if _jittor_dtype_name(grad_out.dtype) != dtype:
            grad_out = grad_out.cast(dtype)
        if not grad_out._storage_is_contiguous():
            grad_out = grad_out.contiguous()
        dgu = _swiglu_bwd_interleaved_cuda(grad_out, gu, rows, inter)
        dx = None
        if self.wants_dx:
            dx = _lt_gate_up_dx_interleaved_cuda(dgu, wg, wu, x.shape, rows, hidden, inter, dtype)
        dwg = None
        dwu = None
        if self.wants_dwg and self.wants_dwu:
            dw_gu = lt_linear_gemm_cuda("dw", x, dgu, rows, hidden, 2 * inter)
            dwg = dw_gu[:inter]
            dwu = dw_gu[inter:]
        elif self.wants_dwg:
            dg = dgu[:, :inter].contiguous()
            dwg = lt_linear_gemm_cuda("dw", x, dg, rows, hidden, inter)
        elif self.wants_dwu:
            du = dgu[:, inter:].contiguous()
            dwu = lt_linear_gemm_cuda("dw", x, du, rows, hidden, inter)
        return dx, dwg, dwu


def lt_swiglu_gate_up_train_cuda(x, w_gate, w_up):
    return _FusedSwiGLUGateUp.apply(x, w_gate, w_up)


def _remember_silu_operand(x, output):
    pb = int(x.placement_backend)
    if pb == 1:
        if jt.flags.no_grad:
            if not x._storage_is_contiguous():
                from jittor._runtime.step_capture import tracing
                if tracing():
                    output._jt_silu_operand = (
                        x, x.var_ptr, x._saved_storage_version(),
                        output.var_ptr, output._saved_storage_version(),
                    )
        elif (not jt.flags.amp_reg
              and _jittor_dtype_name(x.dtype) in ("float16", "bfloat16", "float32")
              and int(x.numel()) >= 65536):
            output._jt_silu_operand = (
                x, x.var_ptr, x._saved_storage_version(),
                output.var_ptr, output._saved_storage_version(),
            )
    elif pb == 2:
        if (not jt.flags.amp_reg
                and _jittor_dtype_name(x.dtype) in ("float16", "bfloat16", "float32")
                and (getattr(x, "_jt_chunk2_pair", None) is not None
                     or not x._storage_is_contiguous())):
            output._jt_silu_operand = (
                x, x.var_ptr, x._saved_storage_version(),
                output.var_ptr, output._saved_storage_version(),
            )
    return output


_FAST_SILU = getattr(jt.core, "_fast_silu", None)


def silu(x, inplace=False):     # inplace: accepted for torch/mmcv compat, ignored
    r''' Applies the element-wise function:

    .. math::
        \text{SILU}(x) = x * Sigmoid(x)

    :param x: the input var
    :type x: jt.Var

    Example:
        >>> a = jt.randn(3)
        >>> a
        jt.Var([-0.38380373 -1.1338731   2.128115  ], dtype=float32)
        >>> nn.silu(a)
        jt.Var([-0.15552104 -0.27603802  1.9016962 ], dtype=float32)
    '''
    is_inplace = bool(inplace)
    if is_inplace:
        _arg_policy.ignored("jittor.nn.silu", "inplace", inplace,
                            _INPLACE_CONSEQUENCE)
    inplace = is_inplace
    # A normalization that can apply the activation in its own last pass
    # (group norm, see `group_norm_cuda.py`) says so on its unexecuted output.
    fused = _fused_activation(x, "silu", inplace=inplace)
    if fused is not None:
        return fused
    dtype_name = _jittor_dtype_name(x.dtype)
    cse_cap = None
    cse_key = None
    if not inplace and jt.flags.no_grad and not jt.flags.amp_reg and isinstance(x, jt.Var):
        from jittor._runtime import step_capture
        if step_capture.tracing():
            cse_cap = step_capture._ACTIVE
            if cse_cap is not None and x.numel() <= 65536:
                cse_key = ("silu", x.var_ptr, tuple(x._saved_storage_version()), dtype_name)
                entry = cse_cap.pure_unary.get(cse_key)
                if entry is not None:
                    _, cached, cached_ver = entry
                    if tuple(cached._saved_storage_version()) == cached_ver:
                        return cached
                if len(cse_cap.pure_unary) >= 64:
                    cse_key = None
    # Register lazily, then retain the shared dispatch entry for every backend.
    global _silu_module
    if _silu_module is None:
        from jittor.backends.cuda.kernels.nn import silu_cuda as _silu_module
    provider = _silu_module._silu_no_grad_cuda
    _canonical_silu = getattr(provider, "__wrapped__", provider)
    _silu_entries = _jt_dispatch._kernels.get(("nn.silu", "cuda"))
    _silu_overridden = bool(_silu_entries and not (
        len(_silu_entries) == 1
        and getattr(_silu_entries[0], "implementation", None) is _canonical_silu
    ))
    if (not _silu_overridden and not jt.flags.amp_reg
            and isinstance(x, jt.Var) and x._storage_is_contiguous()
            and dtype_name in ("float32", "float16", "bfloat16")):
        fast_silu = _BACKEND_SILU(x)
        if fast_silu is not None:
            if not fast_silu.is_finished:
                if jt.flags.no_grad and x.placement_backend == 1:
                    fast_silu._jt_silu_operand = (
                        x, x.var_ptr, x._saved_storage_version(),
                        fast_silu.var_ptr, fast_silu._saved_storage_version(),
                    )
                elif not inplace:
                    fast_silu = _remember_silu_operand(x, fast_silu)
            if cse_key is not None:
                cse_cap.pure_unary[cse_key] = (x, fast_silu, tuple(fast_silu._saved_storage_version()))
            return fast_silu
    fast = try_dispatch("nn.silu", x, inplace=inplace)
    if fast is None:
        # The inference-opmath provider is the default after any user-supplied
        # SiLU implementation and the normalization-fusion contract above.
        fast = try_dispatch("nn.silu.inference", x)
    if fast is not None:
        result = fast if inplace else _remember_silu_operand(x, fast)
        if cse_key is not None:
            cse_cap.pure_unary[cse_key] = (x, result, tuple(result._saved_storage_version()))
        return result
    if dtype_name in ("float16", "bfloat16"):
        # SiLU rounds once at its public boundary. A narrow sigmoid followed
        # by a narrow multiply adds a rounding step absent from the opmath
        # implementation. Keep native AD connected through the widening cast.
        dtype = x.dtype
        if jt.flags.amp_reg:
            with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
                wide = x.float32()
                result = (wide * wide.sigmoid()).cast(dtype)
        elif jt.flags.no_grad or x.is_stop_grad():
            # Match fast_silu's exact `xf / (1.0f + expf(-xf))` formula so
            # vertically fused half-precision inference is bit-exact across
            # all 65,536 FP16/BF16 bit patterns.
            wide = x.float32()
            result = (wide / ((-wide).exp() + 1.0)).cast(dtype)
        else:
            wide = x.float32()
            result = (wide * wide.sigmoid()).cast(dtype)
        result = result if inplace else _remember_silu_operand(x, result)
        if cse_key is not None:
            cse_cap.pure_unary[cse_key] = (x, result, tuple(result._saved_storage_version()))
        return result
    if _FAST_SILU is not None:
        fast = _FAST_SILU(x)
        if fast is not None:
            result = fast if inplace else _remember_silu_operand(x, fast)
            if cse_key is not None:
                cse_cap.pure_unary[cse_key] = (x, result, tuple(result._saved_storage_version()))
            return result
    result = x * x.sigmoid()
    if cse_key is not None:
        cse_cap.pure_unary[cse_key] = (x, result, tuple(result._saved_storage_version()))
    return result


def prelu(x, weight):
    ''' Applies the element-wise PReLU function (functional form):

    .. math::
        \\text{PReLU}(x) = \\max(0, x) + weight * \\min(0, x)

    :param x: the input var
    :type x: jt.Var
    :param weight: the (learnable) slope, either a scalar or a 1-D var with one
        value per input channel (broadcast over dim 1).
    :type weight: jt.Var or float
    '''
    if (isinstance(weight, jt.Var) and weight.ndim <= 1
            and (weight.numel() == 1 or (x.ndim >= 2 and weight.numel() == x.size(1)))):
        res = _BACKEND_PRELU(x, weight)
        if res is not None:
            return res
        fast = try_dispatch("nn.prelu", x, weight)
        if fast is not None:
            return fast
    if isinstance(weight, jt.Var) and weight.numel() != 1:
        if x.ndim == 0:
            raise ValueError(
                f"prelu: weight with {weight.numel()} parameters cannot be applied to a 0-D input"
            )
        ch_dim = 0 if x.ndim == 1 else 1
        if weight.numel() != x.size(ch_dim):
            raise jt.JittorShapeError(
                f"prelu: weight has {weight.numel()} parameters, but expected 1 or {x.size(ch_dim)} "
                f"to match input shape {list(x.shape)}"
            )
        dims = [i for i in range(x.ndim) if i != ch_dim]
        w = weight.broadcast(x, dims) if dims else weight
    else:
        w = weight
    return jt.ternary(x > 0, x, w * x)


def _hard_activation_gate(x):
    # The saturated branches include both endpoints. Clamp's gradient at
    # equality would incorrectly propagate through x + 3 at -3 and 3.
    if not jt.flags.no_grad and x.requires_grad:
        return jt.ternary(x <= -3, 0., jt.ternary(x >= 3, 6., x + 3.))
    return jt.clamp(x + 3.0, min_v=0.0, max_v=6.0)


def _hard_activation_low_precision(x, swish):
    with jt.flag_scope(amp_reg=jt.amp_flags.disabled):
        wide = x.float32()
        clipped = _hard_activation_gate(wide)
        result = (wide * clipped if swish else clipped) * (1.0 / 6.0)
        return result.cast(x.dtype)


def hardswish(x):
    ''' Applies the element-wise Hardswish function:

    .. math::
        \\text{Hardswish}(x) = \\begin{cases}
        0, & x \\le -3 \\\\
        x, & x \\ge +3 \\\\
        x \\cdot (x + 3) / 6, & \\text{otherwise}
        \\end{cases}
    '''
    fused = _fused_activation(x, "hardswish")
    if fused is not None:
        return fused
    res = _BACKEND_UNARY_EXT(x, 28, 0.0, 0.0, 0)
    if res is not None:
        return res
    fast = try_dispatch("nn.hardswish", x)
    if fast is not None:
        return fast
    if _jittor_dtype_name(x.dtype) in ("float16", "bfloat16"):
        return _hard_activation_low_precision(x, swish=True)
    return x * _hard_activation_gate(x) / 6


def hardsigmoid(x):
    ''' Applies the element-wise Hardsigmoid function:

    .. math::
        \\text{Hardsigmoid}(x) = \\begin{cases}
        0, & x \\le -3 \\\\
        1, & x \\ge +3 \\\\
        x / 6 + 1/2, & \\text{otherwise}
        \\end{cases}
    '''
    res = _BACKEND_UNARY_EXT(x, 29, 0.0, 0.0, 0)
    if res is not None:
        return res
    fast = try_dispatch("nn.hardsigmoid", x)
    if fast is not None:
        return fast
    if _jittor_dtype_name(x.dtype) in ("float16", "bfloat16"):
        return _hard_activation_low_precision(x, swish=False)
    # Match fast_unary_ext's `(x + 3.0f) * (1.0f / 6.0f)` order to avoid
    # catastrophic cancellation near x = -3 (e.g. nextafter(-3, 0)).
    return _hard_activation_gate(x) * (1.0 / 6.0)


def rrelu(x, lower=1./8, upper=1./3, training=False):
    ''' Applies the randomized leaky rectified linear unit function,
    element-wise, as described in `Empirical Evaluation of Rectified
    Activations in Convolutional Network`.

    During training the negative slope ``a`` is sampled uniformly from
    ``[lower, upper]``; during evaluation the fixed slope
    ``(lower + upper) / 2`` is used (matching torch).

    :param x: the input var
    :param lower: lower bound of the uniform slope. Default: 1/8
    :param upper: upper bound of the uniform slope. Default: 1/3
    :param training: whether to sample the slope (train) or use its mean (eval).
    '''
    if not math.isfinite(lower):
        raise RuntimeError(f"rrelu: lower bound must be finite, got {lower}")
    if not math.isfinite(upper):
        raise RuntimeError(f"rrelu: upper bound must be finite, got {upper}")
    if lower > upper:
        raise RuntimeError("Lower bound should be less than or equal to the upper bound")
    if training:
        a = jt.random(x.shape, x.dtype) * (upper - lower) + lower
    else:
        a = (lower + upper) / 2
    return jt.ternary(x > 0, x, a * x)


def get_init_var_rand(shape, dtype):
    return jt.array(np.random.normal(0.0, 1.0, shape).astype(np.float32))


def softplus(x, beta=1.0, threshold=20.0):
    dtype = _jittor_dtype_name(x.dtype)
    if dtype not in ("float16", "bfloat16", "float32", "float64"):
        raise TypeError("softplus requires a real floating input")
    res = _BACKEND_UNARY_EXT(x, 34, float(beta), float(threshold), 0)
    if res is not None:
        return res
    from jittor.backends.cuda.kernels.math import pointwise_cuda as _pw_cuda  # noqa: F401
    fast = try_dispatch("nn.softplus", x, beta=beta, threshold=threshold)
    if fast is not None:
        return fast
    # ATen uses float opmath for Half/BFloat16; acceptance requires
    # independent backend regression, not this decomposition alone.
    work = x.float32() if dtype in ("float16", "bfloat16") else x
    scaled = beta * work
    above = scaled > threshold
    # Guard exp even in an eagerly materialized unselected branch.
    # A strict select preserves the input derivative at exact T.
    safe_scaled = jt.ternary(above, threshold, scaled)
    nonlinear = jt.log1p(safe_scaled.exp()) / beta
    output = jt.ternary(above, work, nonlinear)
    return output.cast(dtype) if dtype in ("float16", "bfloat16") else output


def hardtanh(x, min_val=-1, max_val=1):
    if min_val > max_val:
        raise ValueError("min_val cannot be greater than max_val")
    return jt.clamp(x, min_v=min_val, max_v=max_val)


def mish(x, inplace=False):
    if inplace:
        _arg_policy.ignored("jittor.nn.mish", "inplace", inplace,
                            _INPLACE_CONSEQUENCE)
    res = _BACKEND_UNARY_EXT(x, 35, 0.0, 0.0, 0)
    if res is not None:
        return res
    from jittor.backends.cuda.kernels.math import pointwise_cuda as _pw_cuda  # noqa: F401
    fast = try_dispatch("nn.mish", x)
    if fast is not None:
        return fast
    return x * jt.tanh(jt.nn.softplus(x))
