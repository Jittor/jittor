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


def test_dump_graphs_basicsize_and_repeated_gc_do_not_corrupt_heap():
    import gc
    import jittor as jt

    # DumpGraphs holds 4 std::vectors plus PyObject header plus the 8-byte
    # GET_INITED_FLAG slot required by to_py_object<DumpGraphs>.
    assert jt.core.DumpGraphs.__basicsize__ >= object.__basicsize__ + 4 * 24 + 8

    # Repeatedly allocate and free DumpGraphs across pymalloc pools and GC.
    x = jt.array([1.0, 2.0, 3.0])
    y = x * 2.0 + 1.0
    for _ in range(256):
        g = jt.dump_all_graphs()
        assert isinstance(g, jt.core.DumpGraphs)
        assert isinstance(g.nodes_info, list)
        assert isinstance(g.hold_vars, list)
        del g
    gc.collect()
    assert y.numpy().tolist() == [3.0, 5.0, 7.0]
