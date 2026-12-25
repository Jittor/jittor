import jittor as jt
from ._code import acl_emit, acl_program
from ._code import check_acl_float_dtype

_SILU_ATTR_CODE = """
        op.jt_name = "silu";
        """

_SILU_GRAD_SRC = '''
// aclop
SiLUBackwardOpRunner op;
op.add(dout, true);
op.add(in0, true);
op.add(out0, false);
op.jt_name = "silubackward";
op.run();
'''

_SWISH_GRAD_SRC = '''
// aclop
SwishBackwardOpRunner op;
op.add(dout, true);
op.add(in0, true);
op.add(out0, false);
op.jt_name = "swishbackward";
op.run();
'''

_SWIGLU_GRAD_SRC = '''
// aclop
SwiGluBackwardOpRunner op;
op.add(dout, true);
op.add(in0, true);
op.add(out0, false);
op.run();
'''

#: These three programs are fixed by their runner alone -- SwiGlu by its axis
#: as well -- so they are assembled once instead of having `acl_code` rebuild
#: the same cache key from the same strings on every activation.
_PROGRAMS = {}


def _program(name, key, **kwargs):
    program = _PROGRAMS.get(key)
    if program is None:
        program = acl_program(name, 1, 1, **kwargs)
        _PROGRAMS[key] = program
    return program


class SiLUACL:

    def __call__(self, x):
        return self.execute(x)

    def execute(self, x):
        check_acl_float_dtype(x, "silu")
        program = _program("SiLU", "silu", attr_code=_SILU_ATTR_CODE,
                           cuda_grad_src=[_SILU_GRAD_SRC])
        return acl_emit(program, [x], [x.dtype], [x.shape])[0]


class SwishACL:

    def __call__(self, x):
        return self.execute(x)

    def execute(self, x):
        program = _program("Swish", "swish", attr_code='op.jt_name = "swish";',
                           cuda_grad_src=[_SWISH_GRAD_SRC])
        return acl_emit(program, [x], [x.dtype], [x.shape])[0]


class SwiGluACL:

    def __call__(self, x, dim=-1):
        return self.execute(x, dim)

    def execute(self, x, dim=-1):
        axis = int(dim) % int(x.ndim)
        output_shape = list(x.shape)
        output_shape[axis] //= 2
        if getattr(jt.flags, "no_grad", 0):
            program = _program("SwiGlu", ("swiglu", axis), attributes={"dim": axis})
        else:
            program = _program(
                "SwiGlu",
                ("swiglu_train", axis),
                attributes={"dim": axis},
                extra_data={
                    "multi_grad_read_inputs_mask": 1,
                    "multi_grad_read_outputs_mask": 0,
                },
                multi_grad_src=_SWIGLU_GRAD_SRC,
                multi_grad_attributes={"dim": axis},
            )
        return acl_emit(program, [x], [x.dtype], [output_shape])[0]
