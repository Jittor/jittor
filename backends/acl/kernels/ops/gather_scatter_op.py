import jittor as jt
from ._code import acl_code, acl_emit, acl_program


_INDEX_COPY_PROGRAMS = {}
_INDEX_SELECT_PROGRAMS = {}
_GATHER_INFER_PROGRAMS = {}
_SCATTER_INFER_PROGRAMS = {}

_INDEX_SELECT_BACKWARD_PROGRAMS = {}


class IndexSelectACL(jt.Function):
    """Each selection and its additive adjoint remain differentiable."""

    @staticmethod
    def _emit(input, dim, index):
        program = _INDEX_SELECT_PROGRAMS.get(dim)
        if program is None:
            program = acl_program("IndexSelect", 2, 1, attributes={"dim": dim})
            _INDEX_SELECT_PROGRAMS[dim] = program
        shape = list(input.shape)
        shape[dim] = int(index.shape[0])
        return acl_emit(program, [input, index], [input.dtype], [shape])[0]

    def __call__(self, input, dim, index, need_grad=None):
        if need_grad is False or jt.flags.no_grad or input.is_stop_grad():
            return self._emit(input, int(dim), index)
        return super().__call__(input, int(dim), index)

    def execute(self, input, dim, index):
        self.shape = tuple(input.shape)
        self.dim = dim
        self.index = index
        return self._emit(input, dim, index)

    def grad(self, grad_output):
        grad = _IndexSelectBackwardACL()(grad_output, self.dim, self.index, self.shape)
        return grad, None, None


class _IndexSelectBackwardACL(jt.Function):
    """The two-input IndexAdd runner clears its own destination on device."""

    def execute(self, source, dim, index, shape):
        self.dim = dim
        self.index = index
        program = _INDEX_SELECT_BACKWARD_PROGRAMS.get(dim)
        if program is None:
            program = acl_program("IndexSelectBackward", 2, 1, attributes={"dim": dim})
            _INDEX_SELECT_BACKWARD_PROGRAMS[dim] = program
        return acl_emit(program, [source.contiguous(), index], [source.dtype], [shape])[0]

    def grad(self, grad_output):
        # Repeated coordinates accumulate on the way in. Each occurrence
        # reads the gradient at its own coordinate on the way back.
        selected = IndexSelectACL()(grad_output.contiguous(), self.dim, self.index)
        return selected, None, None, None


class IndexCopyACL:
    """Out-of-place single-axis assignment for the no-grad setitem path."""

    def __call__(self, input, dim, index, source):
        dim = int(dim)
        program = _INDEX_COPY_PROGRAMS.get(dim)
        if program is None:
            program = acl_program("IndexCopy", 3, 1, attributes={"dim": dim})
            _INDEX_COPY_PROGRAMS[dim] = program
        return acl_emit(
            program, [input, index, source], [input.dtype], [input.shape],
        )[0]


class GatherACL(jt.Function):
    @staticmethod
    def _fast_infer(input, dim, index):
        dim = int(dim)
        program = _GATHER_INFER_PROGRAMS.get(dim)
        if program is None:
            program = acl_program("Gather", 2, 1, attributes={"dim": dim})
            _GATHER_INFER_PROGRAMS[dim] = program
        return acl_emit(program, [input, index], [input.dtype], [index.shape])[0]

    def execute(self, input, dim, index):
        self.dim = dim
        self.index = index
        self.input_shape = tuple(input.shape)
        return acl_code(
            "Gather", [input, index], output_dtypes=[input.dtype],
            output_shapes=[index.shape], attributes={"dim": dim},
        )[0]

    def grad(self, grad_output):
        tmp = jt.zeros(self.input_shape, dtype=grad_output.dtype)
        return acl_code(
            "Scatter", [tmp, self.index, grad_output], output_dtypes=[grad_output.dtype],
            output_shapes=[tmp.shape], attributes={"axis": self.dim, "reduction": 1},
        )[0]


class ScatterACL(jt.Function):
    @staticmethod
    def _fast_infer(input, dim, index, src, reduce="void"):
        dim = int(dim)
        red = 1 if reduce == "add" else 2 if reduce == "mul" else 0
        key = (dim, red)
        program = _SCATTER_INFER_PROGRAMS.get(key)
        if program is None:
            program = acl_program(
                "Scatter", 3, 1, attributes={"axis": dim, "reduction": red}
            )
            _SCATTER_INFER_PROGRAMS[key] = program
        return acl_emit(program, [input, index, src], [input.dtype], [input.shape])[0]

    def execute(self, input, dim, index, src, reduce="void"):
        self.dim = dim
        self.index = index._alias() if reduce == "mul" else index
        self.reduce = reduce
        if reduce == "mul":
            self.base, self.source = input._alias(), src._alias()
        return acl_code(
            "Scatter", [input, index, src], output_dtypes=[input.dtype],
            output_shapes=[input.shape],
            attributes={"axis": dim, "reduction": 1 if reduce == "add" else 2 if reduce == "mul" else 0},
        )[0]

    def _multiply_grad(self, grad_output):
        from jittor._core.dtypes import dtype_name
        from jittor._core.var import device_scope_like

        with device_scope_like(grad_output, prefer_reference=True):
            dtype = self.base.dtype
            work = "float32" if dtype_name(dtype) in ("float16", "bfloat16") else dtype
            source = self.source.cast(work)
            weight = grad_output.cast(work)
            # Separate each bucket's zero count from its nonzero product.
            # Dividing by a factor replaced with one is safe even at zero.
            zero = source == 0
            safe = jt.where(zero, 1, source)
            product = jt.scatter(jt.ones(self.base.shape, work), self.dim, self.index,
                                 safe, reduce="multiply")
            zeros = zero.float32()
            count = jt.scatter(jt.zeros(self.base.shape, "float32"), self.dim, self.index,
                               zeros, reduce="add")
            dx = jt.where(count == 0, weight * product, 0)
            # A source contributes only if every *other* factor is nonzero.
            live = jt.gather(count, self.dim, self.index) == zeros
            scaled = self.base.cast(work) * weight * product
            ds = jt.where(live, jt.gather(scaled, self.dim, self.index) / safe, 0)
            return dx.cast(dtype), None, None, ds.cast(self.source.dtype)

    def grad(self, grad_output):
        if self.reduce == "mul":
            return self._multiply_grad(grad_output)
        grad_input = acl_code(
            "Gather", [grad_output, self.index], output_dtypes=[grad_output.dtype],
            output_shapes=[self.index.shape], attributes={"dim": self.dim},
        )[0]
        return grad_output, None, None, grad_input


_INDEX_ADD_PROGRAMS = {}


class IndexAddACL(jt.Function):
    """Native aclnnIndexAdd (3-input IndexSelectBackwardOpRunner) with autograd."""

    @staticmethod
    def _emit(self_t, dim, index, source):
        dim = int(dim)
        program = _INDEX_ADD_PROGRAMS.get(dim)
        if program is None:
            program = acl_program("IndexSelectBackward", 3, 1, attributes={"dim": dim})
            _INDEX_ADD_PROGRAMS[dim] = program
        return acl_emit(
            program, [self_t, index, source], [self_t.dtype], [self_t.shape]
        )[0]

    def execute(self, self_t, dim, index, source):
        self.dim = int(dim)
        self.index = index
        return self._emit(self_t, self.dim, index, source)

    def grad(self, grad_output):
        # d(self) = grad_output, d(dim)=None, d(index)=None, d(source) = index_select(grad_output, dim, index)
        grad_c = grad_output if grad_output._storage_is_contiguous() else grad_output.contiguous()
        grad_source = IndexSelectACL()(grad_c, self.dim, self.index, need_grad=False)
        return grad_output, None, None, grad_source


_FLOAT32_EXACT_INT_LIMIT = 1 << 24


def _slice_along_dim(var, dim, start, stop):
    sel = [slice(None)] * var.ndim
    sel[dim] = slice(start, stop)
    return var[tuple(sel)]


def scatter_reduce_extremum_forward(x, dim, index, src, include_self, is_max):
    from .sort_op import sort_acl_call
    from ..tensor import scatter_acl

    out_n = int(x.shape[dim])
    src_m = int(index.shape[dim])
    # Exact on-device segment extremum:
    # 1) sort src so each bucket's extremum lands last;
    # 2) stable-sort by index so equal indices are contiguous with the extremum at run end;
    # 3) scatter only unique run endpoints into slots [0..N-1], sending non-endpoints to trash slot N.
    with jt.no_grad():
        val1, p1 = sort_acl_call(src, dim, descending=(not is_max), stable=False)
        idx1 = index.gather(dim, p1)
        idx_key = idx1.float32() if out_n <= _FLOAT32_EXACT_INT_LIMIT else idx1
        _, p2 = sort_acl_call(idx_key, dim, descending=False, stable=True)
        idx2 = idx1.gather(dim, p2)
        val2 = val1.gather(dim, p2)

        if src_m == 1:
            safe_idx = idx2
        else:
            cur = _slice_along_dim(idx2, dim, 0, src_m - 1)
            nxt = _slice_along_dim(idx2, dim, 1, src_m)
            tail_shape = list(idx2.shape)
            tail_shape[dim] = 1
            is_last = jt.concat([cur != nxt, jt.ones(tail_shape, "bool")], dim=dim)
            safe_idx = jt.ternary(is_last, idx2, jt.full(idx2.shape, out_n, idx2.dtype))

        pad_shape = list(x.shape)
        pad_shape[dim] = 1
        out_pad = jt.concat([x, jt.zeros(pad_shape, x.dtype)], dim=dim)
        scattered = scatter_acl(out_pad, dim, safe_idx, val2, "void")
        res = _slice_along_dim(scattered, dim, 0, out_n)
        return (jt.maximum(x, res) if is_max else jt.minimum(x, res)) if include_self else res


class ScatterReduceExtremumACL(jt.Function):
    """Exact tie-splitting autograd for ACL scatter_reduce amax/amin.

    Computes the forward extremum directly and routes gradients through boolean
    masks (`jt.ternary`) rather than a `tied_avg - tied_avg.detach()` STE
    surrogate, avoiding both `0 * inf = NaN` on non-tied infinities and
    `inf - inf = NaN` when the winning extremum is +/-inf.
    """

    def execute(self, x, src, dim, index, include_self, is_max):
        self.dim = int(dim)
        self.index = index
        self.include_self = bool(include_self)
        self.x_shape = x.shape
        self.x_dtype = x.dtype
        out = scatter_reduce_extremum_forward(
            x, self.dim, index, src, self.include_self, bool(is_max)
        )
        self.x_need_grad = not x.is_stop_grad()
        self.src_need_grad = not src.is_stop_grad()
        self.x_det = x.detach()
        self.src_det = src.detach()
        self.out_det = out.detach()
        return out

    def grad(self, grad_output):
        from jittor._core.dtypes import dtype_name as _jittor_dtype_name
        from jittor._core.var import device_scope_like
        from ..tensor import scatter_acl

        dim = self.dim
        index = self.index
        out_det = self.out_det
        with device_scope_like(grad_output, prefer_reference=True):
            out_at_idx = out_det.gather(dim, index)
            src_eq_bool = self.src_det == out_at_idx
            zeros_f32 = jt.zeros(self.x_shape, "float32")
            tied_src_cnt = scatter_acl(zeros_f32, dim, index, src_eq_bool.float32(), "add")
            if self.include_self:
                self_eq_bool = self.x_det == out_det
                self_eq_f = self_eq_bool.float32()
            else:
                hit = scatter_acl(
                    zeros_f32, dim, index, jt.ones(index.shape, "float32"), "add"
                ) > 0
                self_eq_bool = jt.logical_not(hit)
                self_eq_f = self_eq_bool.float32()
            total_tied = (self_eq_f + tied_src_cnt).maximum(1.0)
            grad_f32 = (
                grad_output.float32()
                if _jittor_dtype_name(grad_output.dtype) != "float32"
                else grad_output
            )
            scaled_grad = (grad_f32 / total_tied).cast(self.x_dtype)
            grad_x = (
                jt.ternary(self_eq_bool, scaled_grad, jt.zeros(self.x_shape, self.x_dtype))
                if self.x_need_grad else None
            )
            grad_src = (
                jt.ternary(src_eq_bool, scaled_grad.gather(dim, index), jt.zeros(index.shape, self.x_dtype))
                if self.src_need_grad else None
            )
        return grad_x, grad_src, None, None, None, None
