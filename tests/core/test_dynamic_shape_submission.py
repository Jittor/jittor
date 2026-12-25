"""Dynamic outputs become concrete after construction, at submission boundaries."""

from _helpers import capability as _test_capability
import numpy as np
import pytest
import jittor as jt
import jittor_utils


@pytest.fixture(scope="module")
def construction_probe():
    return jittor_utils.compile_module(r'''
#include "core/var_holder.h"
#include "ops/op_register.h"
namespace jittor {
DECLARE_FLAG(int, exec_called);
// @pyjt(construct_where)
vector<int64> construct_where(VarHolder* input) {
    auto make_where = op_constructor<vector<VarPtr>, Var*, NanoString>("where");
    int before = exec_called;
    auto outputs = make_where(input->var, ns_int32);
    return {exec_called-before, outputs.at(0)->num};
}
// @pyjt(finished)
bool finished(VarHolder* input) { return input->var->is_finished(); }
// @pyjt(compose_dynamic)
VarHolder* compose_dynamic(VarHolder* input, bool reduce) {
    auto make_where = op_constructor<vector<VarPtr>, Var*, NanoString>("where");
    auto make_binary = op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
    int before = exec_called;
    auto indices = make_where(input->var, ns_int32);
    auto doubled = make_binary(indices.at(0).ptr, indices.at(0).ptr, ns_add);
    if (reduce) {
        auto make_reduce = op_constructor<VarPtr, Var*, NanoString, NanoVector, bool>("reduce");
        doubled = make_reduce(doubled.ptr, ns_add, NanoVector(), false);
    }
    CHECK(exec_called == before);
    return new VarHolder(doubled.ptr);
}
// @pyjt(compose_reverse_slice_getitem)
VarHolder* compose_reverse_slice_getitem(VarHolder* x, VarHolder* mask) {
    auto make_where = op_constructor<vector<VarPtr>, Var*, NanoString>("where");
    auto make_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
    int before = exec_called;
    auto indices = make_where(mask->var, ns_int32);
    CHECK(indices.at(0)->num < 0) << "where output must still be pending before getitem";
    VarSlices vs(2);
    vs.slices[0].slice = Slice{0, 0, -1, 3};
    vs.slices[1].set_var(indices.at(0).ptr);
    auto out = make_getitem(x->var, move(vs));
    CHECK(exec_called == before);
    CHECK(indices.at(0)->num < 0) << "getitem construction must not materialize where";
    CHECK(out->shape.size() == 2 && out->shape[0] == x->var->shape[0] && out->shape[1] < 0);
    return new VarHolder(out.ptr);
}
// @pyjt(compose_reverse_slice_setitem)
VarHolder* compose_reverse_slice_setitem(VarHolder* base, VarHolder* mask, VarHolder* val) {
    auto make_where = op_constructor<vector<VarPtr>, Var*, NanoString>("where");
    auto make_setitem = op_constructor<VarPtr, Var*, VarSlices&&, Var*, NanoString>("setitem");
    int before = exec_called;
    auto indices = make_where(mask->var, ns_int32);
    CHECK(indices.at(0)->num < 0) << "where output must still be pending before setitem";
    VarSlices vs(2);
    vs.slices[0].slice = Slice{0, 0, -1, 3};
    vs.slices[1].set_var(indices.at(0).ptr);
    auto out = make_setitem(base->var, move(vs), val->var, ns_void);
    CHECK(exec_called == before);
    CHECK(indices.at(0)->num < 0) << "setitem construction must not materialize where";
    return new VarHolder(out.ptr);
}
// @pyjt(compose_zero_axis_pending_where)
VarHolder* compose_zero_axis_pending_where(VarHolder* x, VarHolder* mask) {
    auto make_where = op_constructor<vector<VarPtr>, Var*, NanoString>("where");
    auto make_getitem = op_constructor<VarPtr, Var*, VarSlices&&>("getitem");
    int before = exec_called;
    auto indices = make_where(mask->var, ns_int32);
    CHECK(indices.at(0)->num < 0) << "where output must still be pending before getitem";
    VarSlices vs(1);
    vs.slices[0].set_var(indices.at(0).ptr);
    auto out = make_getitem(x->var, move(vs));
    CHECK(exec_called == before);
    CHECK(indices.at(0)->num < 0) << "getitem construction must not materialize where";
    return new VarHolder(out.ptr);
}
}''', jt.compiler.cc_flags)


def test_dynamic_constructor_does_not_execute_graph(construction_probe):
    with jt.flag_scope(use_cuda=0, lazy_execution=1):
        x = jt.array([0, 1, 0, 1])
        x.sync()
        assert construction_probe.construct_where(x) == [0, -4]
        indices, = jt.where(x)
        assert tuple(indices.shape) == (2,)
        np.testing.assert_array_equal(indices.numpy(), [1, 3])
        doubled = construction_probe.compose_dynamic(x, False)
        assert tuple(doubled.shape) == (2,)
        np.testing.assert_array_equal(doubled.numpy(), [2, 6])
        total = construction_probe.compose_dynamic(x, True)
        assert total.item() == 8


def test_reverse_slice_reinference_with_pending_where(construction_probe):
    # Exercises genuine infer_shape() re-entry: where() produces a dynamic (-1,)
    # index Var before crossing the Python boundary, so GetitemOp/SetitemOp run
    # infer_shape() once at construction and a second time once where resolves.
    with jt.flag_scope(use_cuda=0, lazy_execution=1):
        x_np = np.arange(3, dtype=np.float32).reshape(3, 1)
        x = jt.array(x_np)
        mask = jt.array([1])
        x.sync()
        mask.sync()
        out = construction_probe.compose_reverse_slice_getitem(x, mask)
        assert tuple(out.shape) == (3, 1)
        np.testing.assert_array_equal(out.numpy(), x_np[::-1, [0]])

        base = jt.zeros((3, 1), dtype="float32")
        val = jt.array(np.array([[10.0], [20.0], [30.0]], dtype=np.float32))
        base.sync()
        val.sync()
        updated = construction_probe.compose_reverse_slice_setitem(base, mask, val)
        assert tuple(updated.shape) == (3, 1)
        np.testing.assert_array_equal(
            updated.numpy(), np.array([[30.0], [20.0], [10.0]], dtype=np.float32)
        )

        # Pending where targeting a zero-length axis must defer bounds checking:
        # accept an empty resolved index, reject a nonempty resolved index.
        zero_x = jt.zeros((0, 2), dtype="float32")
        false_mask = jt.array([0])
        true_mask = jt.array([1])
        jt.sync([zero_x, false_mask, true_mask])
        empty_sel = construction_probe.compose_zero_axis_pending_where(zero_x, false_mask)
        assert tuple(empty_sel.shape) == (0, 2)
        assert empty_sel.numpy().shape == (0, 2)
        with pytest.raises((IndexError, RuntimeError)):
            bad_sel = construction_probe.compose_zero_axis_pending_where(zero_x, true_mask)
            bad_sel.sync()


def test_item_does_not_submit_sibling_branch(construction_probe):
    with jt.flag_scope(use_cuda=0, lazy_execution=1):
        x = jt.array([1., 2., 3.])
        x.sync()
        sibling = x + 9
        total = (x * 2).sum()
        assert not construction_probe.finished(sibling)
        assert total.item() == 12
        assert not construction_probe.finished(sibling)
        np.testing.assert_array_equal(sibling.numpy(), [10, 11, 12])


def test_fetch_ready_and_backpressure_submit_after_construction():
    with jt.flag_scope(use_cuda=0, lazy_execution=1):
        x = jt.array([3.])
        x.sync()
        seen = []
        jt.fetch(x, lambda values: seen.append(float(values[0])))
        assert seen == [3.]
        for i in range(25):
            jt.fetch(x + i, lambda values: seen.append(float(values[0])))
        jt.sync_all(True)
        assert sorted(seen[1:]) == list(range(3, 28))


@pytest.mark.cuda
def test_cuda_dynamic_counts_and_fetch_readbacks():
    if not _test_capability.check_accelerator('cuda', backend=jt).enabled:
        pytest.skip("CUDA runtime required")
    with jt.flag_scope(use_cuda=1, lazy_execution=1):
        mask = jt.array([0, 1, 0, 1])
        for where in (jt.core.ops.where, jt.compile_extern.cub_ops.cub_where):
            indices, = where(mask)
            assert tuple(indices.shape) == (2,)
            np.testing.assert_array_equal((indices + 1).numpy(), [2, 4])
        values = jt.array([[0., 0.], [1., 1.], [.5, .5]])
        chosen = jt.candidate(values, "@x(j,0)>@x(i,0)")
        np.testing.assert_array_equal(chosen.numpy(), [0, 1])
        seen = []
        jt.fetch(values.sum(), lambda array: seen.append(float(array)))
        jt.sync_all(True)
        assert seen == [3.0]
