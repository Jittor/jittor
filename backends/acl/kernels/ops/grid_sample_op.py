"""ACL 2D grid sampling (Ascend310P & Ascend910B) with forward and backward."""
import jittor as jt
from ._code import acl_code, acl_emit, acl_program, canonical_dtype_name

_INTERP_MAP = {"bilinear": 0, "nearest": 1}
_PAD_MAP = {"zeros": 0, "border": 1, "reflection": 2}
_GS_FWD_PROGRAMS = {}
_GS_BWD_PROGRAMS = {}


def _gs_fwd_program(interp_mode, pad_mode, align_corners):
    key = (interp_mode, pad_mode, bool(align_corners))
    prog = _GS_FWD_PROGRAMS.get(key)
    if prog is None:
        prog = acl_program(
            "GridSampler2D", 2, 1,
            attributes={
                "interpolationMode": int(interp_mode),
                "paddingMode": int(pad_mode),
                "alignCorners": bool(align_corners),
            },
        )
        _GS_FWD_PROGRAMS[key] = prog
    return prog


def _gs_bwd_program(interp_mode, pad_mode, align_corners):
    key = (interp_mode, pad_mode, bool(align_corners))
    prog = _GS_BWD_PROGRAMS.get(key)
    if prog is None:
        prog = acl_program(
            "GridSampler2DBackward", 3, 2,
            attributes={
                "interpolationMode": int(interp_mode),
                "paddingMode": int(pad_mode),
                "alignCorners": bool(align_corners),
            },
        )
        _GS_BWD_PROGRAMS[key] = prog
    return prog


class _GridSampler2DGradFn(jt.Function):
    def execute(self, input, grid, interp_mode, pad_mode, align_corners):
        self._input = input
        self._grid = grid
        self._cfg = (int(interp_mode), int(pad_mode), bool(align_corners))
        output_shape = (input.shape[0], input.shape[1], grid.shape[1], grid.shape[2])
        prog = _gs_fwd_program(*self._cfg)
        return acl_emit(prog, [input.contiguous(), grid.contiguous()], [input.dtype], [output_shape])[0]

    def grad(self, grad_out):
        inp, grid = self._input, self._grid
        prog = _gs_bwd_program(*self._cfg)
        dx, dg = acl_emit(
            prog,
            [grad_out.contiguous(), inp.contiguous(), grid.contiguous()],
            [inp.dtype, grid.dtype],
            [inp.shape, grid.shape],
        )
        return dx, dg


class GridSampler2DACL:
    def __call__(self, input, grid, mode="bilinear", padding_mode="zeros", align_corners=False):
        dtype = canonical_dtype_name(input.dtype)
        if dtype not in ("float16", "bfloat16", "float32") or canonical_dtype_name(grid.dtype) != dtype:
            raise TypeError("ACL grid sampling requires matching float16, bfloat16, or float32 tensors")
        if (input.ndim != 4 or grid.ndim != 4 or input.shape[0] != grid.shape[0]
                or grid.shape[-1] != 2
                or any(int(size) <= 0 for size in tuple(input.shape) + tuple(grid.shape))):
            raise ValueError("ACL grid sampling requires nonempty NCHW input and matching NHW2 grid")
        if mode not in _INTERP_MAP or padding_mode not in _PAD_MAP:
            raise ValueError(f"Unsupported ACL grid_sample mode={mode!r} padding_mode={padding_mode!r}")

        cast_bf16 = dtype == "bfloat16"
        x_in = input.cast("float32") if cast_bf16 else input
        g_in = grid.cast("float32") if cast_bf16 else grid
        interp_id = _INTERP_MAP[mode]
        pad_id = _PAD_MAP[padding_mode]
        ac = bool(align_corners)

        if getattr(jt.flags, "no_grad", 0):
            output_shape = (x_in.shape[0], x_in.shape[1], g_in.shape[1], g_in.shape[2])
            if interp_id == 0 and pad_id == 0 and not ac:
                out = acl_code("GridSampler2D", [x_in, g_in],
                               output_shapes=[output_shape], output_dtypes=[x_in.dtype])[0]
            else:
                out = acl_emit(_gs_fwd_program(interp_id, pad_id, ac),
                               [x_in.contiguous(), g_in.contiguous()],
                               [x_in.dtype], [output_shape])[0]
        else:
            out = _GridSampler2DGradFn.apply(x_in, g_in, interp_id, pad_id, ac)
        return out.cast("bfloat16") if cast_bf16 else out
