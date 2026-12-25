"""A forward-declared borrowed argument still needs conversion-owner cleanup."""
import pytest


@pytest.fixture(scope="module")
def holder_probe():
    import jittor as jt
    import jittor_utils
    return jittor_utils.compile_module(r"""
namespace jittor {
struct VarHolder;
// @pyjt(same_holder)
bool same_holder(VarHolder* left, VarHolder* right) {
    return left == right;
}
}
""", jt.compiler.cc_flags)


def test_forward_declared_holder_arguments_compile_and_keep_borrowed_identity(holder_probe):
    import jittor as jt
    left = jt.array([3, 5])
    right = jt.array([7, 11])
    assert holder_probe.same_holder(left, left) is True
    assert holder_probe.same_holder(left, right) is False
    assert holder_probe.same_holder(right, right) is True


def test_temporary_argument_conversion_uses_real_holder_cleanup(holder_probe):
    # Conversion of each sequence creates an independent temporary VarHolder;
    # wrapper return and exception unwinding instantiate the actual destructor.
    assert holder_probe.same_holder([3, 5], [3, 5]) is False
    with pytest.raises(RuntimeError):
        holder_probe.same_holder([3, 5], object())
    assert holder_probe.same_holder([7, 11], [7, 11]) is False
