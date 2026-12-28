import jittor as jt

from ._code import acl_code as where_cmd, acl_emit, acl_program

_WHERE_PROGRAM = None


def _where_program():
    global _WHERE_PROGRAM
    if _WHERE_PROGRAM is None:
        _WHERE_PROGRAM = acl_program("Where", 3, 1, attr_code='op.jt_name="where";')
    return _WHERE_PROGRAM


def _prepare_where_args(condition, x, y):
    from jittor._core.var import device_scope_like

    def _to_var(v, ref):
        if isinstance(v, jt.Var):
            return v
        dtype = (
            ref.dtype
            if isinstance(ref, jt.Var)
            else (jt.float32 if isinstance(v, float) else jt.int32)
        )
        with device_scope_like(condition, prefer_reference=True):
            return jt.full(condition.shape, v, dtype=dtype)

    if not isinstance(x, jt.Var) or not isinstance(y, jt.Var):
        x = _to_var(x, y)
        y = _to_var(y, x)

    if x.shape != condition.shape:
        x = x.broadcast(condition.shape)
    if y.shape != condition.shape:
        y = y.broadcast(condition.shape)

    if x.dtype != y.dtype:
        if x.dtype == jt.float32:
            y = y.float32()
        elif y.dtype == jt.float32:
            x = x.float32()
        else:
            x = x.to(y.dtype)
    return condition, x, y


def where_acl_emit(condition, x, y):
    condition, x, y = _prepare_where_args(condition, x, y)
    return acl_emit(_where_program(), [condition, x, y], [x.dtype], [x.shape])[0]


def where_acl_select(condition, x, y):
    fast = getattr(WhereACL, "_acl_fast_emit", None)
    if fast is not None:
        x_stop = (not isinstance(x, jt.Var)) or x.is_stop_grad()
        y_stop = (not isinstance(y, jt.Var)) or y.is_stop_grad()
        if getattr(jt.flags, "no_grad", 0) or (x_stop and y_stop):
            return fast(condition, x, y)
    return WhereACL()(condition, x, y)


class NonzeroACL(jt.Function):
    def __init__(self):
        super(NonzeroACL, self).__init__()

    def execute(self, x):
        attr_code = """
        op.jt_name = "nonzero";
        """
        nonzero_cnt = (x != 0.0).int32().sum().item()
        if nonzero_cnt == 0:
            return jt.empty((0, x.ndim), dtype="int64")

        result = where_cmd(
            "Nonzero",
            [x],
            output_dtypes=["int64"],
            output_shapes=[(nonzero_cnt, x.ndim)],
            attr_code=attr_code,
        )[0]

        return result

    def grad(self, grad_output):
        return grad_output


def _reduce_broadcast_grad(grad, orig_shape, orig_dtype):
    grad_shape = tuple(int(s) for s in grad.shape)
    if grad_shape != orig_shape:
        ndim_diff = len(grad_shape) - len(orig_shape)
        axes = list(range(ndim_diff))
        for i, (g_dim, o_dim) in enumerate(zip(grad_shape[ndim_diff:], orig_shape)):
            if o_dim == 1 and g_dim != 1:
                axes.append(ndim_diff + i)
        if axes:
            grad = grad.sum(dims=axes)
        if tuple(int(s) for s in grad.shape) != orig_shape:
            grad = grad.reshape(orig_shape)
    if grad.dtype != orig_dtype:
        grad = grad.cast(orig_dtype)
    return grad


class WhereACL(jt.Function):
    def __init__(self):
        super(WhereACL, self).__init__()

    def execute(self, condition, x=None, y=None):
        if y is None:
            self.unary = True
            result = NonzeroACL()(condition).t()
            result = [result[i] for i in range(result.size(0))]
            return result
        self.x_needs_grad = isinstance(x, jt.Var) and not x.is_stop_grad()
        self.y_needs_grad = isinstance(y, jt.Var) and not y.is_stop_grad()
        self.x_orig_shape = tuple(int(s) for s in x.shape) if self.x_needs_grad else None
        self.y_orig_shape = tuple(int(s) for s in y.shape) if self.y_needs_grad else None
        self.x_orig_dtype = x.dtype if self.x_needs_grad else None
        self.y_orig_dtype = y.dtype if self.y_needs_grad else None
        condition, x, y = _prepare_where_args(condition, x, y)
        self.condition = condition
        self.x = x
        self.y = y
        return acl_emit(_where_program(), [condition, x, y], [x.dtype], [x.shape])[0]

    def grad(self, grad_output):
        if hasattr(self, "unary") and self.unary:
            return grad_output
        if grad_output is None:
            return None, None, None
        from jittor._core.var import device_scope_like
        with device_scope_like(grad_output, prefer_reference=True):
            tmp = jt.zeros(grad_output.shape, dtype=grad_output.dtype).stop_grad()
            grad_x = None
            if self.x_needs_grad:
                grad_x = where_acl_select(self.condition, grad_output, tmp)
                grad_x = _reduce_broadcast_grad(grad_x, self.x_orig_shape, self.x_orig_dtype)
            grad_y = None
            if self.y_needs_grad:
                grad_y = where_acl_select(self.condition, tmp, grad_output)
                grad_y = _reduce_broadcast_grad(grad_y, self.y_orig_shape, self.y_orig_dtype)
        return None, grad_x, grad_y

WhereACL._acl_fast_emit = staticmethod(where_acl_emit)
