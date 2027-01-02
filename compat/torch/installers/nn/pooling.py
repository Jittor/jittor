"""Value-only Torch MaxPool2d. Kernels select Torch's tied maximum."""
import jittor as jt
from jittor._core.var import device_scope_like
from jittor._runtime.dispatch import backend_op, try_dispatch
from jittor.nn.functional.pooling import _state as _pool_state
from jittor.nn.functional.pooling.average import _pool_output_size
from jittor.nn.functional.pooling.entrypoints import (
    _no_dilation,
    max_pool2d as _native_max_pool2d,
)
from .functional import _norm_pool_tuple
from ..._dispatch_mode import _active_threads, any_torch_dispatch_mode_on_stack

_BACKEND_MAX_POOL = backend_op("max_pool")


def _fast_pair(value, name):
    if type(value) is int:
        return (value, value)
    if (type(value) is tuple and len(value) == 2
            and type(value[0]) is int and type(value[1]) is int):
        return value
    return _norm_pool_tuple(value, 2, name)


def _try_direct_max_pool2d(x4, ks, steps, pd, ceil, indices):
    if not _pool_state.pool_use_code_op:
        return None
    k0, k1 = ks
    s0, s1 = steps
    p0, p1 = pd
    if k0 <= 0 or k1 <= 0 or s0 <= 0 or s1 <= 0 or p0 < 0 or p1 < 0 or p0 * 2 > k0 or p1 * 2 > k1:
        return None
    _, c, H, W = x4.shape
    if c == 0:
        raise RuntimeError(f"max_pool2d: Expected non-zero channel dimension, got {list(x4.shape)}")
    if not indices and (not x4._storage_is_contiguous() or c == 1 or (H == 1 and W == 1)):
        return None
    if H + 2 * p0 < k0 or W + 2 * p1 < k1:
        return None
    h = _pool_output_size(H, k0, s0, p0, ceil)
    w = _pool_output_size(W, k1, s1, p1, ceil)
    if h <= 0 or w <= 0 or (h - 1) * s0 >= H + p0 or (w - 1) * s1 >= W + p1:
        return None
    return _BACKEND_MAX_POOL(x4, ks, steps, pd, (h, w), indices, False, not indices)


def max_pool2d(input=None, kernel_size=None, stride=None, padding=0, dilation=1,
               ceil_mode=False, return_indices=False, *, x=None):
    if input is None:
        input = x
    if _active_threads and any_torch_dispatch_mode_on_stack():
        from ..._aten_nn_kernels import build_max_pool2d_args, dispatch_nn_aten
        args = build_max_pool2d_args(input, kernel_size, stride, padding, dilation, ceil_mode)
        handled, result = dispatch_nn_aten("max_pool2d_with_indices", args)
        if handled:
            if return_indices:
                return result
            return result[0] if isinstance(result, (tuple, list)) else result
    ks = _fast_pair(kernel_size, "kernel_size")
    st = _fast_pair(stride, "stride") if stride is not None else None
    pd = _fast_pair(padding, "padding")
    if dilation == 1 or dilation is None:
        dl = 1
        no_dil = True
    else:
        dl = _fast_pair(dilation, "dilation")
        no_dil = _no_dilation(dl)
    ceil = bool(ceil_mode)
    indices = bool(return_indices)
    in_ndim = input.ndim
    unbatched = (in_ndim == 3)
    if (in_ndim == 4 or unbatched) and no_dil:
        x4 = input.unsqueeze(0) if unbatched else input
        steps = ks if st is None else st
        out = _try_direct_max_pool2d(x4, ks, steps, pd, ceil, indices)
        if out is not None:
            if unbatched:
                if indices:
                    return out[0].squeeze(0), out[1].squeeze(0)
                return out.squeeze(0)
            return out
    with device_scope_like(input):
        x4 = input.unsqueeze(0) if unbatched else input
        out = None
        if not indices and no_dil:
            steps = ks if st is None else st
            out = try_dispatch('nn.max_pool2d.torch_values', x4, ks, steps, pd, ceil)
        if out is None:
            out = _native_max_pool2d(
                x4, ks, stride=st, padding=pd, dilation=dl,
                return_indices=indices, ceil_mode=ceil,
            )
        if unbatched:
            if indices:
                return out[0].squeeze(0), out[1].squeeze(0)
            return out.squeeze(0)
        return out


def _pool_execute(self, x):
    if self.op == 'maximum':
        ks = _fast_pair(self.kernel_size, "kernel_size")
        st = ks if self.stride is None else _fast_pair(self.stride, "stride")
        pd = _fast_pair(self.padding, "padding")
        ceil = bool(self.ceil_mode)
        for item in ks:
            if item <= 0:
                raise RuntimeError(f"kernel_size must be greater than zero, but got {item}")
        for item in st:
            if item <= 0:
                raise RuntimeError(f"stride must be greater than zero, but got {item}")
        indices = bool(self.return_indices)
        in_ndim = x.ndim
        unbatched = (in_ndim == 3)
        if in_ndim == 4 or unbatched:
            x4 = x.unsqueeze(0) if unbatched else x
            result = _try_direct_max_pool2d(x4, ks, st, pd, ceil, indices)
            if result is not None:
                if unbatched:
                    if indices:
                        return result[0].squeeze(0), result[1].squeeze(0)
                    return result.squeeze(0)
                return result
        if not indices:
            with device_scope_like(x):
                x4 = x.unsqueeze(0) if unbatched else x
                result = try_dispatch('nn.max_pool2d.torch_values', x4, ks, st, pd, ceil)
                if result is not None:
                    return result.squeeze(0) if unbatched else result
    with device_scope_like(x):
        return jt.nn.Pool.execute(self, x)


def _max_pool2d_execute(self, x):
    ks = _fast_pair(self.kernel_size, "kernel_size")
    st = ks if self.stride is None else _fast_pair(self.stride, "stride")
    pd = _fast_pair(self.padding, "padding")
    if self.dilation is None or self.dilation == 1 or self.dilation == (1, 1):
        no_dil = True
        dl = (1, 1)
    else:
        dl = _fast_pair(self.dilation, "dilation")
        no_dil = _no_dilation(dl)
    layer = self.__dict__.get("_layer")
    if not no_dil or layer is None:
        return max_pool2d(x, ks, st, pd, dl, self.ceil_mode, self.return_indices)
    layer.kernel_size = ks
    layer.stride = st
    layer.padding = pd
    layer.ceil_mode = bool(self.ceil_mode)
    layer.return_indices = bool(self.return_indices)
    return layer(x)


def install(nn, functional):
    # Torch MaxPool2d owns an adapted Pool child. Preserve its hooks and its
    # regular module call when adapting the value selection for Torch.
    functional.max_pool2d = max_pool2d
    nn.Pool.execute = _pool_execute
    nn.MaxPool2d.execute = _max_pool2d_execute
