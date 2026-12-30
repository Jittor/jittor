"""ACL convolution programs specialize on geometry and policy, never on tensors."""
from types import SimpleNamespace

import pytest

from jittor.backends.acl.kernels.ops import conv_op as conv


def test_program_reuse_separates_policy_bias_and_direction():
    normal = conv._conv_program
    forward = conv._conv_transpose_program
    backward = conv._conv_transpose_bwd_program
    one, zero = (1, 1), (0, 0)
    programs = []
    for bias in (False, True):
        for cube in (0, 1):
            args = bias, one, zero, zero, one, 1, cube
            programs.append(normal(bias, one, zero, one, 1, cube))
            for build in (forward, backward):
                program = build(*args)
                assert build(*args) is program
                programs.append(program)
    assert len(set(programs)) == len(programs)
    assert forward(False, one, zero, (1, 0), one, 1, 0) is not programs[1]


@pytest.mark.parametrize("dims", [2, 3])
@pytest.mark.parametrize("with_bias", [False, True])
def test_spatial_normalization_and_fresh_inputs(monkeypatch, dims, with_bias):
    calls = []
    monkeypatch.setattr(conv, "allow_reduced_precision", lambda: False)

    def emit(program, inputs, dtypes, shapes):
        calls.append((program, inputs, dtypes, shapes))
        return [inputs[0]]

    monkeypatch.setattr(conv, "acl_emit", emit)
    weight = SimpleNamespace(shape=(6, 2) + (3,) * dims, ndim=dims + 2)
    bias = object() if with_bias else None
    op = conv.ConvACL()
    for stride in (2, [2] * dims, (2,) * dims):
        x = SimpleNamespace(shape=(1, 4) + (9,) * dims, ndim=dims + 2, dtype="float32")
        assert op(x, weight, bias, stride, padding=1, groups=2) is x
        program, inputs, dtypes, shapes = calls[-1]
        assert inputs[0] is x and inputs[1] is weight
        assert inputs[2:] == ([bias] if with_bias else [])
        assert dtypes == ["float32"] and shapes == [(1, 6) + (5,) * dims]
        assert program is calls[0][0]
    with pytest.raises(ValueError, match="spatial parameters"):
        op(x, weight, bias, (1,) * (dims + 1))


@pytest.mark.parametrize("transpose", [False, True])
def test_dynamic_geometries_do_not_pin_all_programs(transpose):
    factories = ((conv._conv_transpose_program, conv._conv_transpose_bwd_program)
                 if transpose else (conv._conv_program,))
    for build in factories:
        capacity = build.cache_info().maxsize
        assert 0 < capacity < 1024
        for n in range(1, capacity + 3):
            args = [(n, 1), (0, 0)]
            if transpose:
                args.append((0, 0))
            build(False, *args, (1, 1), 1, 0)
        assert build.cache_info().currsize == capacity


def test_encoded_attributes_cache_stays_bounded_across_dynamic_geometries():
    """P2-1: Encoded ACL attribute cache must evict rather than grow unboundedly."""
    from jittor.backends.acl.kernels.ops import _attributes as attr_mod

    assert isinstance(attr_mod.__doc__, str) and attr_mod.__doc__.strip()

    limit = attr_mod._ENCODED_ATTRIBUTES_LIMIT
    assert 0 < limit <= 4096
    for n in range(1, limit + 40):
        conv._conv_program(False, (n, 1), (0, 0), (1, 1), 1, 0)
    assert len(attr_mod._ENCODED_ATTRIBUTES) <= limit
