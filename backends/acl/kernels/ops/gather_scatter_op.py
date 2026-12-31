import jittor as jt
from ._code import apply_adjoint, acl_code, acl_emit, acl_program


_INDEX_COPY_PROGRAMS = {}
_INDEX_SELECT_PROGRAMS = {}
_GATHER_INFER_PROGRAMS = {}
_SCATTER_INFER_PROGRAMS = {}

_INDEX_SELECT_GRAD_SRC = (
    "\n// aclop\n"
    "IndexSelectBackwardOpRunner op;\n"
    "op.add(dout, true);\n"
    "op.add(in1, true);\n"
    "op.add(out0, false);\n"
    "op.run();\n"
)


class IndexSelectACL:
    """Native aclnnIndexSelect with aclnnIndexAdd backward."""

    def __call__(self, input, dim, index, need_grad=None):
        dim = int(dim)
        if need_grad is None:
            need_grad = not bool(getattr(jt.flags, 'no_grad', 0))
        no_grad = not bool(need_grad)
        key = (dim, no_grad)
        program = _INDEX_SELECT_PROGRAMS.get(key)
        if program is None:
            if no_grad:
                program = acl_program("IndexSelect", 2, 1, attributes={"dim": dim})
            else:
                program = acl_program(
                    "IndexSelect",
                    2,
                    1,
                    attributes={"dim": dim},
                    extra_data={
                        "multi_grad_read_inputs_mask": 3,
                        "multi_grad_read_outputs_mask": 0,
                    },
                    multi_grad_input_count=1,
                    multi_grad_src=_INDEX_SELECT_GRAD_SRC,
                    multi_grad_attributes={"dim": dim},
                )
            _INDEX_SELECT_PROGRAMS[key] = program
        out_shape = list(input.shape)
        out_shape[dim] = int(index.shape[0])
        return acl_emit(program, [input, index], [input.dtype], [out_shape])[0]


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
        if grad_output is None:
            return None
        if hasattr(grad_output, "new_zeros"):
            base = grad_output.new_zeros(self.input_shape).stop_grad()
        else:
            base = jt.zeros(self.input_shape, dtype=grad_output.dtype)
        if str(grad_output.dtype) == "complex64" and not self.index.numel():
            return base
        return apply_adjoint(ScatterACL(), base, self.dim, self.index, grad_output, "add")


class ScatterACL(jt.Function):
    @staticmethod
    def _fast_infer(input, dim, index, src, reduce="void"):
        dim = int(dim)
        red = 1 if reduce == "add" else 2 if reduce == "mul" else 0
        if red == 1 and str(input.dtype) == "complex64" and input.ndim == 8:
            # Free one axis for the component pair. A shorter leading extent
            # is fine when the inner extent matches the base's row length.
            for k in range(7):
                if dim in (k, k + 1) or input.shape[k + 1] != index.shape[k + 1]:
                    continue

                def collapse(t):
                    shape = list(t.shape)
                    shape[k:k + 2] = [shape[k] * shape[k + 1]]
                    return t.reshape(shape)

                result = ScatterACL._fast_infer(
                    collapse(input), dim - int(dim > k), collapse(index), collapse(src), reduce)
                return result.reshape(input.shape)
            raise NotImplementedError("complex scatter-add needs a coalescible rank-8 axis pair")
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
        self.index = index
        self.reduce = reduce
        self.base_grad = getattr(input, "requires_grad", True)
        self.src_grad = getattr(src, "requires_grad", True)
        if reduce != "void" or jt.flags.no_grad or not (self.base_grad or self.src_grad):
            return self._fast_infer(input, dim, index, src, reduce)

        # Stable grouping identifies the final writer in each bucket. Give
        # earlier updates a disposable destination so backward uses exactly
        # the same winner even when the device schedules writes out of order.
        from jittor._core.var import device_scope_like
        from .sort_op import sort_acl_call

        with device_scope_like(input, prefer_reference=True):
            width = int(input.shape[dim])
            n = int(index.shape[dim])
            if n > 1:
                keys, order = sort_acl_call(index, dim, stable=True)
                tail = list(index.shape)
                tail[dim] = 1
                last = jt.concat([
                    _slice_along_dim(keys, dim, 0, n - 1) != _slice_along_dim(keys, dim, 1, n),
                    jt.ones(tail, "bool"),
                ], dim=dim)
                self.winners = self._fast_infer(jt.zeros(index.shape, "bool"), dim, order, last)
                index = jt.ternary(self.winners, index, jt.full(index.shape, width, index.dtype))
                pad = list(input.shape)
                pad[dim] = 1
                input = jt.concat([input, jt.zeros(pad, input.dtype)], dim=dim)
            if self.base_grad:
                hit = self._fast_infer(jt.zeros(input.shape, "bool"), dim, index,
                                       jt.ones(index.shape, "bool"))
                self.hit = _slice_along_dim(hit, dim, 0, width) if n > 1 else hit
            result = self._fast_infer(input, dim, index, src)
            return _slice_along_dim(result, dim, 0, width) if n > 1 else result

    def grad(self, grad_output):
        if grad_output is None:
            return None, None, None, None
        from .where_op import where_acl_select

        base = grad_output if self.base_grad else None
        if self.base_grad and self.reduce == "void":
            base = where_acl_select(self.hit, 0, grad_output)
        source = None
        if self.src_grad:
            source = apply_adjoint(GatherACL(), grad_output, self.dim, self.index)
            if hasattr(self, "winners"):
                source = where_acl_select(self.winners, source, 0)
        return base, None, None, source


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
        if str(grad_c.dtype) == "complex64":
            # Keep the transpose of index_add on the tape for double backward.
            shape = [1] * grad_c.ndim
            shape[self.dim] = self.index.numel()
            target = list(grad_c.shape)
            target[self.dim] = self.index.numel()
            index = self.index.reshape(shape).broadcast(target)
            grad_source = apply_adjoint(GatherACL(), grad_c, self.dim, index)
        else:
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
