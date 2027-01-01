"""Public pooling functions with shared parameter normalization."""

import jittor as jt

from .core_2d import _pool2d, _pool2d_parameters
from .core_3d import _pool3d, _pool3d_parameters

def _no_dilation(dilation):
    # torch's default dilation=1 (or (1,1)) means *no* dilation, which jittor's
    # Pool expresses as None. Normalize int/tuple/list all-ones -> None.
    if dilation is None or dilation == 1: return True
    if isinstance(dilation, (tuple, list)): return all(d == 1 for d in dilation)
    return False

def _dilated_max_pool2d(x, kernel_size, stride, padding, dilation, return_indices, ceil_mode):
    N, C, H, W = (int(v) for v in x.shape)
    import math
    oh = (H + 2*padding[0] - dilation[0]*(kernel_size[0]-1) - 1 + (stride[0]-1 if ceil_mode else 0)) // stride[0] + 1
    ow = (W + 2*padding[1] - dilation[1]*(kernel_size[1]-1) - 1 + (stride[1]-1 if ceil_mode else 0)) // stride[1] + 1
    # Build windows using the dilated source coordinates.
    windows = x.reindex([N,C,oh,ow,kernel_size[0],kernel_size[1]], ["i0","i1", f"i2*{stride[0]}- {padding[0]} + i4*{dilation[0]}", f"i3*{stride[1]}- {padding[1]} + i5*{dilation[1]}"], overflow_value=float("-inf"))
    flat = windows.reshape((N,C,oh,ow,kernel_size[0]*kernel_size[1]))
    idx = flat.argmax(-1)
    values = flat.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    if not return_indices:
        return values
    row = idx // kernel_size[1]
    col = idx % kernel_size[1]
    return values, ((row * dilation[0] + jt.index((N,C,oh,ow), 2) * stride[0] - padding[0]) * W + (col * dilation[1] + jt.index((N,C,oh,ow), 3) * stride[1] - padding[1])).int64()

def _dilated_max_pool3d(x, kernel_size, stride, padding, dilation, return_indices, ceil_mode):
    N,C,D,H,W = (int(v) for v in x.shape)
    od = (D + 2*padding[0] - dilation[0]*(kernel_size[0]-1) - 1 + (stride[0]-1 if ceil_mode else 0)) // stride[0] + 1
    oh = (H + 2*padding[1] - dilation[1]*(kernel_size[1]-1) - 1 + (stride[1]-1 if ceil_mode else 0)) // stride[1] + 1
    ow = (W + 2*padding[2] - dilation[2]*(kernel_size[2]-1) - 1 + (stride[2]-1 if ceil_mode else 0)) // stride[2] + 1
    windows = x.reindex([N,C,od,oh,ow,kernel_size[0],kernel_size[1],kernel_size[2]], ["i0","i1", f"i2*{stride[0]}-{padding[0]}+i5*{dilation[0]}", f"i3*{stride[1]}-{padding[1]}+i6*{dilation[1]}", f"i4*{stride[2]}-{padding[2]}+i7*{dilation[2]}"], overflow_value=float("-inf"))
    flat = windows.reshape((N,C,od,oh,ow,kernel_size[0]*kernel_size[1]*kernel_size[2]))
    idx = flat.argmax(-1)
    values = flat.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    if not return_indices:
        return values
    plane = kernel_size[1]*kernel_size[2]
    a = idx // plane; rem = idx % plane; b = rem // kernel_size[2]; c = rem % kernel_size[2]
    ii = jt.index((N,C,od,oh,ow), 2); jj = jt.index((N,C,od,oh,ow), 3); kk = jt.index((N,C,od,oh,ow), 4)
    return values, (((a*dilation[0]+ii*stride[0]-padding[0])*H + b*dilation[1]+jj*stride[1]-padding[1])*W + c*dilation[2]+kk*stride[2]-padding[2]).int64()

def _dilated_max_pool1d(x, kernel_size, stride, padding, dilation, return_indices, ceil_mode):
    N, C, L = (int(v) for v in x.shape)
    out = (L + 2 * padding - dilation * (kernel_size - 1) - 1 + (stride - 1 if ceil_mode else 0)) // stride + 1
    if ceil_mode and (out - 1) * stride >= L + padding:
        out -= 1
    windows = x.reindex([N, C, out, kernel_size],
                        ["i0", "i1", f"i2*{stride}-{padding}+i3*{dilation}"],
                        overflow_value=float("-inf"))
    flat = windows.reshape((N, C, out, kernel_size))
    idx = flat.argmax(-1)
    values = flat.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    if not return_indices:
        return values
    positions = jt.index((N, C, out), 2)
    return values, (positions * stride - padding + idx * dilation).int64()

def pool(x, kernel_size, op, padding=0, stride=None):
    return _pool2d(x, **_pool2d_parameters(kernel_size, stride, padding, op=op))

def pool3d(x, kernel_size, op, padding=0, stride=None):
    return _pool3d(x, **_pool3d_parameters(kernel_size, stride, padding, op=op))

def argmax_pool(x, size, stride, padding=0):
    if stride <= 0:
        raise RuntimeError("stride must be > 0, but got {}".format(stride))
    return pool(x, size, "maximum", padding, stride)

def max_pool2d(x=None, kernel_size=None, stride=None, padding=0, dilation=None,
               return_indices=None, ceil_mode=False, input=None):
    if x is None:
        x = input
    if not _no_dilation(dilation):
        dl = tuple(dilation) if isinstance(dilation, (tuple, list)) else (dilation, dilation)
        ks = tuple(kernel_size) if isinstance(kernel_size, (tuple, list)) else (kernel_size, kernel_size)
        st = tuple(stride) if isinstance(stride, (tuple, list)) else ((stride, stride) if stride is not None else ks)
        pd = tuple(padding) if isinstance(padding, (tuple, list)) else (padding, padding)
        return _dilated_max_pool2d(x, ks, st, pd, dl, bool(return_indices), bool(ceil_mode))
    dilation = None
    return _pool2d(x, **_pool2d_parameters(
        kernel_size, stride, padding, dilation, return_indices, ceil_mode,
        op="maximum",
    ))

def max_pool3d(x, kernel_size, stride=None, padding=0, dilation=None,
               return_indices=None, ceil_mode=False):
    if not _no_dilation(dilation):
        dl = tuple(dilation) if isinstance(dilation, (tuple, list)) else (dilation, dilation, dilation)
        ks = tuple(kernel_size) if isinstance(kernel_size, (tuple, list)) else (kernel_size, kernel_size, kernel_size)
        st = tuple(stride) if isinstance(stride, (tuple, list)) else ((stride, stride, stride) if stride is not None else ks)
        pd = tuple(padding) if isinstance(padding, (tuple, list)) else (padding, padding, padding)
        return _dilated_max_pool3d(x, ks, st, pd, dl, bool(return_indices), bool(ceil_mode))
    dilation = None
    return _pool3d(x, **_pool3d_parameters(
        kernel_size, stride, padding, dilation, return_indices, ceil_mode,
        op="maximum",
    ))

pool2d = pool
