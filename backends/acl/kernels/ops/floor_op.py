import jittor as jt


from ._code import acl_code as floor_cmd


class FloorIntACL(jt.Function):
    def __init__(self):
        super(FloorIntACL, self).__init__()

    def execute(self, input):
        self.shape = input.shape
        result = floor_cmd(
            "Floor",
            [input],
            output_dtypes=[input.dtype],
            output_shapes=[input.shape],
            attr_code='op.jt_name="floor";',
        )[0]
        return result

    def grad(self, grad_output):
        return jt.zeros(self.shape, dtype=grad_output.dtype)
