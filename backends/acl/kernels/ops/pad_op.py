"""Native ACL spatial padding (reflect, replicate, circular) with autograd."""
import jittor as jt
from ._code import acl_emit, acl_program

_MODE_MAP = {"reflect": 0, "replicate": 1, "circular": 2}
_PAD_FWD_PROGRAMS = {}
_PAD_BWD_PROGRAMS = {}


def _pad_fwd_program(padding, mode_id, dims):
    key = (tuple(padding), int(mode_id), int(dims))
    prog = _PAD_FWD_PROGRAMS.get(key)
    if prog is None:
        prog = acl_program(
            "SpatialPad", 1, 1,
            attributes={"padding": list(padding), "mode": int(mode_id), "dims": int(dims)},
        )
        if len(_PAD_FWD_PROGRAMS) >= 128:
            _PAD_FWD_PROGRAMS.clear()
        _PAD_FWD_PROGRAMS[key] = prog
    return prog


def _pad_bwd_program(padding, mode_id, dims):
    key = (tuple(padding), int(mode_id), int(dims))
    prog = _PAD_BWD_PROGRAMS.get(key)
    if prog is None:
        prog = acl_program(
            "SpatialPadBackward", 2, 1,
            attributes={"padding": list(padding), "mode": int(mode_id), "dims": int(dims)},
        )
        if len(_PAD_BWD_PROGRAMS) >= 128:
            _PAD_BWD_PROGRAMS.clear()
        _PAD_BWD_PROGRAMS[key] = prog
    return prog


class SpatialPadACL(jt.Function):
    def execute(self, x, padding, mode):
        mode_id = _MODE_MAP[mode]
        dims = len(padding) // 2
        self._x = x
        self._padding = tuple(int(v) for v in padding)
        self._mode_id = mode_id
        self._dims = dims
        out_shape = list(int(s) for s in x.shape)
        for i in range(dims):
            axis = x.ndim - 1 - i
            out_shape[axis] += self._padding[2 * i] + self._padding[2 * i + 1]
        prog = _pad_fwd_program(self._padding, mode_id, dims)
        return acl_emit(prog, [x.contiguous()], [x.dtype], [tuple(out_shape)])[0]

    def grad(self, grad_out):
        x = self._x
        mode_id, dims, padding = self._mode_id, self._dims, self._padding
        if mode_id in (0, 1) and dims == 2:
            # CANN provides 1D and 3D backward for reflect/replicate; run 2D
            # backward via 3D backward with unit depth and zero depth padding.
            pad3 = padding + (0, 0)
            squeeze_batch = x.ndim == 3
            x_5d = x.unsqueeze(0).unsqueeze(2) if squeeze_batch else x.unsqueeze(2)
            g_5d = grad_out.unsqueeze(0).unsqueeze(2) if squeeze_batch else grad_out.unsqueeze(2)
            prog = _pad_bwd_program(pad3, mode_id, 3)
            dx_5d = acl_emit(prog, [g_5d.contiguous(), x_5d.contiguous()], [x.dtype], [x_5d.shape])[0]
            return dx_5d.squeeze(2).squeeze(0) if squeeze_batch else dx_5d.squeeze(2)
        prog = _pad_bwd_program(padding, mode_id, dims)
        return acl_emit(prog, [grad_out.contiguous(), x.contiguous()], [x.dtype], [x.shape])[0]
