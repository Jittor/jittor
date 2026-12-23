import jittor as jt

from ._code import acl_code as where_cmd, acl_emit, acl_program

_WHERE_PROGRAM = None


def _where_program():
    global _WHERE_PROGRAM
    if _WHERE_PROGRAM is None:
        _WHERE_PROGRAM = acl_program("Where", 3, 1, attr_code='op.jt_name="where";')
    return _WHERE_PROGRAM


def _prepare_where_args(condition, x, y):
    def _to_var(v, ref):
        if isinstance(v, jt.Var):
            return v
        dtype = (
            ref.dtype
            if isinstance(ref, jt.Var)
            else (jt.float32 if isinstance(v, float) else jt.int32)
        )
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


class WhereACL(jt.Function):
    def __init__(self):
        super(WhereACL, self).__init__()

    def execute(self, condition, x=None, y=None):
        if y is None:
            self.unary = True
            result = NonzeroACL()(condition).t()
            result = [result[i] for i in range(result.size(0))]
            return result
        condition, x, y = _prepare_where_args(condition, x, y)
        self.condition = condition
        self.x = x
        self.y = y
        return acl_emit(_where_program(), [condition, x, y], [x.dtype], [x.shape])[0]

    def grad(self, grad_output):
        if hasattr(self, "unary") and self.unary:
            return grad_output
        tmp = jt.zeros(grad_output.shape, dtype=grad_output.dtype)
        prog = _where_program()
        grad_x = acl_emit(prog, [self.condition, grad_output, tmp], [self.x.dtype], [self.x.shape])[0]
        grad_y = acl_emit(prog, [self.condition, tmp, grad_output], [self.y.dtype], [self.y.shape])[0]
        return grad_output, grad_x, grad_y

WhereACL._acl_fast_emit = staticmethod(where_acl_emit)
