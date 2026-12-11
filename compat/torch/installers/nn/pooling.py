"""Value-only Torch MaxPool2d. Kernels select Torch's tied maximum."""
import jittor as jt
from jittor._core.var import device_scope_like
from jittor._runtime.dispatch import try_dispatch
from jittor.nn.functional.pooling.entrypoints import (
    _no_dilation,
    max_pool2d as _native_max_pool2d,
)
from .functional import _norm_pool_tuple


def max_pool2d(input=None, kernel_size=None, stride=None, padding=0, dilation=1,
               ceil_mode=False, return_indices=False, *, x=None):
    if input is None:
        input = x
    ks = _norm_pool_tuple(kernel_size, 2, "kernel_size")
    st = _norm_pool_tuple(stride, 2, "stride") if stride is not None else None
    pd = _norm_pool_tuple(padding, 2, "padding")
    dl = _norm_pool_tuple(dilation, 2, "dilation") if dilation is not None else 1
    ceil = bool(ceil_mode)
    indices = bool(return_indices)
    unbatched = (input.ndim == 3)
    with device_scope_like(input):
        x4 = input.unsqueeze(0) if unbatched else input
        out = None
        if not indices and _no_dilation(dl):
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
    with device_scope_like(x):
        if self.op == 'maximum':
            ks = _norm_pool_tuple(self.kernel_size, 2, "kernel_size")
            st = ks if self.stride is None else _norm_pool_tuple(self.stride, 2, "stride")
            pd = _norm_pool_tuple(self.padding, 2, "padding")
            ceil = bool(self.ceil_mode)
            for item in ks:
                if item <= 0:
                    raise RuntimeError(f"kernel_size must be greater than zero, but got {item}")
            for item in st:
                if item <= 0:
                    raise RuntimeError(f"stride must be greater than zero, but got {item}")
            if not self.return_indices:
                unbatched = (x.ndim == 3)
                x4 = x.unsqueeze(0) if unbatched else x
                result = try_dispatch('nn.max_pool2d.torch_values', x4, ks, st, pd, ceil)
                if result is not None:
                    return result.squeeze(0) if unbatched else result
        return jt.nn.Pool.execute(self, x)


def _max_pool2d_execute(self, x):
    ks = _norm_pool_tuple(self.kernel_size, 2, "kernel_size")
    st = ks if self.stride is None else _norm_pool_tuple(self.stride, 2, "stride")
    pd = _norm_pool_tuple(self.padding, 2, "padding")
    dl = _norm_pool_tuple(self.dilation, 2, "dilation") if self.dilation is not None else (1, 1)
    if not _no_dilation(dl):
        return max_pool2d(x, ks, st, pd, dl, self.ceil_mode, self.return_indices)
    layer = self._layer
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
