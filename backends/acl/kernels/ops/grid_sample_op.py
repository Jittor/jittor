"""CANN bilinear grid sampling with zero padding and half-pixel coordinates."""
import jittor as jt

from ._code import acl_code, canonical_dtype_name


def _sample(x, grid):
    return acl_code("GridSampler2D", [x, grid], output_dtypes=[x.dtype],
                    output_shapes=[(*x.shape[:2], *grid.shape[1:3])])[0]


class _GridSample(jt.Function):
    def execute(self, x, grid):
        self.x, self.grid = x, grid
        return _sample(x, grid)

    def grad(self, dout):
        return _GridGradient()(dout, self.x, self.grid)


class _GridGradient(jt.Function):
    def execute(self, dout, x, grid):
        self.dout, self.x, self.grid = dout, x, grid
        return acl_code("GridSampler2DBackward", [dout, x, grid],
                        output_shapes=[x.shape, grid.shape], output_dtypes=[x.dtype, grid.dtype])

    def grad(self, ux, ug):
        dout, x, grid = self.dout, self.x, self.grid
        ddout = dx = dg = None
        if ux is not None:
            ddout = _GridSample()(ux, grid)
            dg = _GridGradient()(dout, ux, grid)[1]
        if ug is None:
            return ddout, dx, dg

        # Differentiate each corner's bilinear weight in the direction ug.
        # Integer neighbours stay fixed within a cell, including the one-sided
        # derivative selected by floor at a cell boundary.
        n, c, h, w = x.shape
        px = ((grid[..., 0] + 1) * w - 1) * .5
        py = ((grid[..., 1] + 1) * h - 1) * .5
        ix, iy = px.floor().int32(), py.floor().int32()
        fx, fy = px - ix, py - iy
        vx, vy = ug[..., 0] * (w * .5), ug[..., 1] * (h * .5)
        image = x.reshape(n, c, h * w)
        dx_flat = jt.zeros_like(image)
        cross = 0
        for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            xx, yy = ix + ox, iy + oy
            valid = ((xx >= 0) & (xx < w) & (yy >= 0) & (yy < h))
            index = (yy.clamp(0, h - 1) * w + xx.clamp(0, w - 1))
            index = index.reshape(n, 1, -1).broadcast((n, c, index.numel() // n))
            pixels = image.gather(2, index).reshape(dout.shape)
            sx, sy = 2 * ox - 1, 2 * oy - 1
            ax, ay = (fx if ox else 1 - fx), (fy if oy else 1 - fy)
            dw = ((sx * ay * vx + sy * ax * vy) * valid).unsqueeze(1)
            term = pixels * dw
            ddout = term if ddout is None else ddout + term
            dx_flat = dx_flat.scatter(2, index, (dout * dw).reshape(index.shape), reduce="add")
            cross = cross + (pixels * dout).sum(1) * valid * (sx * sy)
        dgrid = jt.stack((cross * vy * (w * .5), cross * vx * (h * .5)), dim=-1)
        return ddout, dx_flat.reshape(x.shape), dgrid if dg is None else dg + dgrid


class GridSampler2DACL:
    def __call__(self, input, grid, with_grad=False):
        if not with_grad and not jt.flags.no_grad:
            raise RuntimeError("ACL grid sampling currently requires no_grad")
        dtype = canonical_dtype_name(input.dtype)
        if dtype not in ("float16", "float32") or canonical_dtype_name(grid.dtype) != dtype:
            raise TypeError("ACL grid sampling requires matching float16 or float32 tensors")
        if (input.ndim != 4 or grid.ndim != 4 or input.shape[0] != grid.shape[0]
                or grid.shape[-1] != 2 or min((*input.shape, *grid.shape)) <= 0):
            raise ValueError("ACL grid sampling requires nonempty NCHW input and matching NHW2 grid")
        return _GridSample()(input, grid) if with_grad else _sample(input, grid)
