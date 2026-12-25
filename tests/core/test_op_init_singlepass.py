"""Regression tests for single-pass Op::init(), zero-bloat inline disabled edges,
cached Op::is_meta(), unresolved-layout tracking, conditional precision scope
restoration, and fast propagate_device()."""

import gc
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _cleanup_graph_state():
    import jittor as jt
    yield
    gc.collect()
    jt.sync_all(True)
    gc.collect()


_STRUCTURAL_PROBE = r"""
#pragma once
#include "core/op.h"
#include "core/var.h"
#include "core/var_holder.h"
#include "core/graph.h"
#include "runtime/float32_precision.h"
#include <stdexcept>
namespace jittor {
// @pyjt(probe_disabled_edge_mode)
int probe_disabled_edge_mode(VarHolder* out) {
    Op* op = out->var->input();
    if (!op) return -1;
    if (op->inline_disabled_edge_delta == 0) return 0; // none
    if (op->inline_disabled_edge_delta == Op::kDisabledEdgeSpilled) return 2; // spilled
    return 1; // inline 1-entry
}
// @pyjt(probe_op_sizeof)
int probe_op_sizeof() { return static_cast<int>(sizeof(Op)); }
// @pyjt(probe_has_active_unresolved_layouts)
bool probe_has_active_unresolved_layouts() {
    return has_active_unresolved_storage_layouts();
}
// @pyjt(probe_precision_restore_on_callback)
bool probe_precision_restore_on_callback(bool throw_in_infer) {
    struct MutatingOp final : Op {
        bool do_throw;
        Var* out;
        explicit MutatingOp(bool t) : do_throw(t) {
            out = create_output({1}, ns_float32);
        }
        const char* name() const override { return "mutating_probe"; }
        void infer_shape() override {
            set_float32_precision_policy({F32_HIGH, F32_MEDIUM});
            if (do_throw) throw std::runtime_error("probe throw");
        }
    };
    const int64 before_ops = Op::number_of_lived_ops.load(std::memory_order_relaxed);
    bool ok = false;
    {
        Float32PrecisionScope outer({F32_HIGHEST, F32_HIGHEST});
        MutatingOp op(throw_in_infer);
        bool threw = false;
        try {
            op.init();
        } catch (const std::runtime_error&) {
            threw = true;
        }
        auto after = current_float32_precision_policy();
        op.outputs_holder.clear();
        ok = (threw == throw_in_infer)
            && (after.matmul == F32_HIGHEST && after.cudnn == F32_HIGHEST);
    }
    const int64 after_ops = Op::number_of_lived_ops.load(std::memory_order_relaxed);
    return ok && (after_ops == before_ops);
}
}
"""


def _probe(jt):
    import jittor_utils
    return jittor_utils.compile_module(_STRUCTURAL_PROBE, jt.compiler.cc_flags)


def test_inline_duplicate_spilled_disabled_edges_and_unrecorded_view():
    """Verify 0, 1 (inline), duplicate-1 (inline), >=2 (spilled), and unrecorded view."""
    import jittor as jt
    from jittor.autograd.policy import EXPLICIT_REQUIRES_GRAD, policy_scope

    probe = _probe(jt)
    with jt.flag_scope(use_cuda=0, lazy_execution=1):
        # 0 disabled inputs -> mode 0 (none)
        a0 = jt.array(np.array([1.0, 2.0], dtype=np.float32))
        b0 = jt.array(np.array([3.0, 4.0], dtype=np.float32))
        y0 = a0 + b0
        assert probe.probe_disabled_edge_mode(y0) == 0

        # 1. Single disabled input -> mode 1 (inline) + thaw after op creation.
        x = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        w = jt.array(np.array([4.0, 5.0, 6.0], dtype=np.float32))
        w.requires_grad = False
        y = x * w
        assert probe.probe_disabled_edge_mode(y) == 1
        w.requires_grad = True
        gx, gw = jt.grad(y.sum(), [x, w])
        np.testing.assert_allclose(gx.numpy(), np.array([4.0, 5.0, 6.0], dtype=np.float32))
        np.testing.assert_allclose(gw.numpy(), np.zeros(3, dtype=np.float32))

        # 2. Duplicate same disabled input (w * w) -> stays mode 1 (inline).
        w_dup = jt.array(np.array([2.0, 3.0], dtype=np.float32))
        x_dup = jt.array(np.array([5.0, 7.0], dtype=np.float32))
        w_dup.requires_grad = False
        sq = w_dup * w_dup
        assert probe.probe_disabled_edge_mode(sq) == 1
        y_dup = sq + x_dup
        w_dup.requires_grad = True
        gx_dup, gw_dup = jt.grad(y_dup.sum(), [x_dup, w_dup])
        np.testing.assert_allclose(gx_dup.numpy(), np.ones(2, dtype=np.float32))
        np.testing.assert_allclose(gw_dup.numpy(), np.zeros(2, dtype=np.float32))

        # 3. Direct single multi-input op (TernaryOp) with 2 distinct disabled inputs -> mode 2 (spilled).
        cond = jt.array(np.array([True, False], dtype=np.bool_))
        w1 = jt.array(np.array([1.0, 2.0], dtype=np.float32))
        w2 = jt.array(np.array([3.0, 4.0], dtype=np.float32))
        w1.requires_grad = False
        w2.requires_grad = False
        tern = jt.ternary(cond, w1, w2)
        assert probe.probe_disabled_edge_mode(tern) == 2
        w1.requires_grad = True
        w2.requires_grad = True
        gw1, gw2 = jt.grad(tern.sum(), [w1, w2])
        np.testing.assert_allclose(gw1.numpy(), np.zeros(2, dtype=np.float32))
        np.testing.assert_allclose(gw2.numpy(), np.zeros(2, dtype=np.float32))

        # 4. Direct single 3-input CodeOp with 2 frozen + 1 trainable input -> mode 2 (spilled).
        f1 = jt.array(np.array([2.0, 3.0], dtype=np.float32))
        f2 = jt.array(np.array([4.0, 5.0], dtype=np.float32))
        tr = jt.array(np.array([6.0, 7.0], dtype=np.float32))
        f1.requires_grad = False
        f2.requires_grad = False
        c_out = jt.code(
            f1.shape, f1.dtype, [f1, f2, tr],
            cpu_src="for (int i=0; i<in0_shape0; ++i) @out(i) = @in0(i) + @in1(i) + @in2(i)*2.0f;",
            cpu_grad_src=[
                "for (int i=0; i<in0_shape0; ++i) @out(i) = @dout(i);",
                "for (int i=0; i<in0_shape0; ++i) @out(i) = @dout(i);",
                "for (int i=0; i<in0_shape0; ++i) @out(i) = @dout(i)*2.0f;",
            ],
        )
        assert probe.probe_disabled_edge_mode(c_out) == 2
        f1.requires_grad = True
        f2.requires_grad = True
        gf1, gf2, gtr = jt.grad(c_out.sum(), [f1, f2, tr])
        np.testing.assert_allclose(gf1.numpy(), np.zeros(2, dtype=np.float32))
        np.testing.assert_allclose(gf2.numpy(), np.zeros(2, dtype=np.float32))
        np.testing.assert_allclose(gtr.numpy(), np.array([2.0, 2.0], dtype=np.float32))

        # 5. Unrecorded-view alias created under no_grad under EXPLICIT_REQUIRES_GRAD:
        #    When source is thawed, alias has no native gradient edge, so its consumer
        #    records the unrecorded-view edge inline (mode 1) and grad_optional returns [None, None].
        with policy_scope(EXPLICIT_REQUIRES_GRAD):
            src = jt.array(np.array([1.0, 2.0], dtype=np.float32))
            src.requires_grad = False
            with jt.no_grad():
                alias = jt.ops.clone(src)._set_view_of(src, Ellipsis, True)
            assert not alias.requires_grad
            src.requires_grad = True
            assert alias.requires_grad and alias.is_backward_leaf
            assert not alias._has_gradient_edge()
            prod = alias * 3.0
            assert probe.probe_disabled_edge_mode(prod) == 1
            loss = prod.sum()
            assert loss.requires_grad
            assert jt.core.grad_optional(loss, [src, alias], True) == [None, None]


def test_precision_scope_restores_on_mutating_and_throwing_callback():
    """ConditionalFloat32PrecisionScope must restore previous policy even if
    entry policy matched and infer_shape mutated it (normal or throwing), and
    must leak zero Op instances."""
    import jittor as jt

    probe = _probe(jt)
    assert probe.probe_precision_restore_on_callback(False)
    assert probe.probe_precision_restore_on_callback(True)


def test_dynamic_unresolved_storage_layout_tracking():
    """Ops downstream of dynamic boolean indexing / view ops (including deferred
    non-contiguous slices with provisional strides) must track active unresolved
    storage layouts and resolve them cleanly across parent-first, direct-child,
    and metadata-accessor observations."""
    import jittor as jt

    probe = _probe(jt)
    with jt.flag_scope(use_cuda=0, lazy_execution=1):
        # 1. Dynamic boolean indexing -> reshape -> transpose -> slice + grad
        x4 = jt.array(np.array([[1.0, -2.0, 3.0, -4.0],
                                [-5.0, 6.0, 7.0, -8.0]], dtype=np.float32))
        pos4 = x4[x4 > 0]
        r4 = pos4.reshape(2, 2)
        t4 = r4.transpose(1, 0)
        s4 = t4[:, 0:1]
        out4 = (s4 * 2.0 + 1.0).sum()
        np.testing.assert_allclose(out4.numpy(), np.array([10.0], dtype=np.float32))

        gx4 = jt.grad((x4[x4 > 0].reshape(2, -1).transpose(1, 0) * 3.0).sum(), x4)
        np.testing.assert_allclose(
            gx4.numpy(),
            np.array([[3.0, 0.0, 3.0, 0.0], [0.0, 3.0, 3.0, 0.0]], dtype=np.float32),
        )

        # 2. Deferred non-contiguous slice after boolean indexing (`x96[m96][0, :, ::2]` -> `y[:, 1:3]`):
        #    Must activate g_unresolved_layout_ops before sync and resolve across all 3 observation modes.
        a96 = np.arange(96, dtype="float32").reshape(4, 3, 8)
        x96 = jt.array(a96)
        m96 = jt.array([True, False, True, False])
        jt.sync([x96, m96])

        # 2a. Parent-first observation (`y.sync()` before `z.numpy()`)
        y_pf = x96[m96][0, :, ::2]
        z_pf = y_pf[:, 1:3]
        assert probe.probe_has_active_unresolved_layouts()
        y_pf.sync()
        np.testing.assert_array_equal(z_pf.numpy(), a96[0, :, 2:6:2])
        del y_pf, z_pf

        # 2b. Direct child observation (`z.numpy()` without syncing `y` first)
        y_dir = x96[m96][0, :, ::2]
        z_dir = y_dir[:, 1:3]
        assert probe.probe_has_active_unresolved_layouts()
        np.testing.assert_array_equal(z_dir.numpy(), a96[0, :, 2:6:2])
        del y_dir, z_dir

        # 2c. Storage metadata accessors (`_storage_strides` / `_storage_offset`) resolve layout
        y_meta = x96[m96][0, :, ::2]
        z_meta = y_meta[:, 1:3]
        assert probe.probe_has_active_unresolved_layouts()
        assert tuple(y_meta._storage_strides()) == (8, 2)
        assert int(y_meta._storage_offset()) == 0
        assert tuple(z_meta._storage_strides()) == (8, 2)
        del y_meta, z_meta, x96, m96
        gc.collect()
        jt.sync_all(True)
        gc.collect()
        assert not probe.probe_has_active_unresolved_layouts()


def test_cached_is_meta_and_mixed_meta_rejection():
    """Cached Op::is_meta() must preserve meta propagation, mixed-device rejection,
    and execution refusal."""
    import jittor as jt

    with jt.flag_scope(use_cuda=0):
        m1 = jt.core.meta_empty([2, 3], "float32")
        m2 = jt.core.meta_empty([2, 3], "float32")
        m_sum = m1 + m2
        assert m_sum._is_meta
        assert list(m_sum.shape) == [2, 3]
        with pytest.raises(RuntimeError, match="meta"):
            m_sum.sync()
        real = jt.ones((2, 3), dtype="float32")
        with pytest.raises(RuntimeError, match="meta"):
            _ = m1 + real


def test_cuda_uniform_and_mixed_placement():
    """Test fast single-pass propagate_device() verifies actual CUDA residency."""
    import jittor as jt

    if not jt.has_cuda:
        pytest.skip("CUDA unavailable")

    with jt.flag_scope(use_cuda=1):
        a = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        b = jt.array(np.array([4.0, 5.0, 6.0], dtype=np.float32))
        ca = a.to("cuda:0")
        cb = b.to("cuda:0")
        cc = ca * cb + 2.5
        cc.sync()
        assert cc.device_id == 0
        assert cc.placement_backend != 0
        assert cc.location() == "device"
        np.testing.assert_allclose(cc.numpy(), np.array([6.5, 12.5, 20.5], dtype=np.float32))

        cpu_t = a.to("cpu")
        with pytest.raises(RuntimeError, match="same backend and device"):
            _ = ca + cpu_t
