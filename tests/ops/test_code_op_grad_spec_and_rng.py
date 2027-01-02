"""Unit and structural tests for CodeGradSpec and explicit CodeOp RNG tracking."""

from pathlib import Path
import numpy as np
import pytest
import jittor as jt
from _helpers.child_process import run_child_script


ROOT = Path(__file__).resolve().parents[2]

ALL_MULTI_GRAD_KEYS = (
    "multi_grad",
    "multi_grad_output",
    "multi_grad_aux_output",
    "multi_grad_aux_only_passthrough_mask",
    "multi_grad_input_count",
    "multi_grad_read_inputs_mask",
    "multi_grad_read_outputs_mask",
    "multi_grad_share_out0_to_in1",
    "multi_grad_normalize_douts",
    "multi_grad_inplace_out0_from_pout",
)


def _no_control_leak_cpp():
    checks = " || ".join(f'data.count("{k}")' for k in ALL_MULTI_GRAD_KEYS)
    return (
        f"if ({checks}) "
        'throw std::runtime_error("multi_grad control key leaked into backward");\n'
    )


def _flush_rng_gen():
    """Synchronize RNG flushed generation to the current enqueued generation."""
    jt.core.rng_state("cpu")


class TestCodeGradSpec:
    def test_selected_output_partial_inputs_and_custom_masks(self):
        with jt.flag_scope(use_cuda=0):
            a = jt.array(np.array([1.0, 2.0, 3.0], dtype="float32")).start_grad()
            b = jt.array(np.array([4.0, 5.0, 6.0], dtype="float32")).start_grad()
            unused = jt.array(np.array([7.0, 8.0, 9.0], dtype="float32")).start_grad()
            out0, out1 = jt.code(
                [a.shape, a.shape],
                [a.dtype, a.dtype],
                [a, b, unused],
                cpu_src="""
                    for (int i = 0; i < in0_shape0; ++i) {
                        @out0(i) = @in0(i) + @in1(i) + @in2(i);
                        @out1(i) = data.at("scale") * @in0(i) * @in1(i);
                    }
                """,
                cpu_grad_src=[
                    _no_control_leak_cpp()
                    + """
                    for (int i = 0; i < dout_shape0; ++i) {
                        @out0(i) = data.at("scale") * @dout(i) * @pin1(i);
                        @out1(i) = @dout(i) * (@pout1(i) / @pin1(i));
                    }
                    """
                ],
                data={
                    "scale": 2.5,
                    "multi_grad": 1,
                    "multi_grad_output": 1,
                    "multi_grad_input_count": 2,
                    "multi_grad_read_inputs_mask": 0b010,
                    "multi_grad_read_outputs_mask": 0b10,
                },
            )
            ga, gb = jt.grad(out1.sum(), [a, b])
            np.testing.assert_allclose(ga.numpy(), 2.5 * b.numpy())
            np.testing.assert_allclose(gb.numpy(), 2.5 * a.numpy())

    def test_aux_output_combined_and_aux_only_passthrough(self):
        fwd_src = """
            for (int i = 0; i < in0_shape0; ++i) {
                @out0(i) = 2.0f * @in0(i) + 3.0f * @in1(i);
                @out1(i) = double(@in0(i) + @in1(i));
            }
        """
        bwd_primary = (
            _no_control_leak_cpp()
            + """
            for (int i = 0; i < dout_shape0; ++i) {
                @out0(i) = 2.0f * @dout(i);
                @out1(i) = 3.0f * @dout(i);
            }
            """
        )
        bwd_combined = (
            _no_control_leak_cpp()
            + """
            for (int i = 0; i < dout_shape0; ++i) {
                @out0(i) = 2.0f * @dout(i) + float(@dout_aux(i));
                @out1(i) = 3.0f * @dout(i) + float(@dout_aux(i));
            }
            """
        )
        common_data = {
            "multi_grad": 1,
            "multi_grad_output": 0,
            "multi_grad_aux_output": 1,
            "multi_grad_aux_only_passthrough_mask": 0b11,
            "multi_grad_input_count": 2,
        }

        with jt.flag_scope(use_cuda=0):
            # 1) Primary-only backward uses grad_src[0].
            a = jt.array(np.array([1.0, 2.0], dtype="float32")).start_grad()
            b = jt.array(np.array([3.0, 4.0], dtype="float32")).start_grad()
            y, s = jt.code(
                [a.shape, a.shape],
                ["float32", "float64"],
                [a, b],
                cpu_src=fwd_src,
                cpu_grad_src=[bwd_primary, bwd_combined],
                data=dict(common_data),
            )
            ga, gb = jt.grad(y.sum(), [a, b])
            np.testing.assert_allclose(ga.numpy(), [2.0, 2.0])
            np.testing.assert_allclose(gb.numpy(), [3.0, 3.0])

            # 2) Combined backward uses grad_src[1] with both @dout and @dout_aux.
            a2 = jt.array(np.array([1.0, 2.0], dtype="float32")).start_grad()
            b2 = jt.array(np.array([3.0, 4.0], dtype="float32")).start_grad()
            y2, s2 = jt.code(
                [a2.shape, a2.shape],
                ["float32", "float64"],
                [a2, b2],
                cpu_src=fwd_src,
                cpu_grad_src=[bwd_primary, bwd_combined],
                data=dict(common_data),
            )
            loss2 = y2.sum() + (s2 * 5.0).sum().float32()
            ga2, gb2 = jt.grad(loss2, [a2, b2])
            np.testing.assert_allclose(ga2.numpy(), [7.0, 7.0])
            np.testing.assert_allclose(gb2.numpy(), [8.0, 8.0])

            # 3) Aux-only backward passes through ds cast from float64 -> float32.
            a3 = jt.array(np.array([1.0, 2.0], dtype="float32")).start_grad()
            b3 = jt.array(np.array([3.0, 4.0], dtype="float32")).start_grad()
            _, s3 = jt.code(
                [a3.shape, a3.shape],
                ["float32", "float64"],
                [a3, b3],
                cpu_src=fwd_src,
                cpu_grad_src=[bwd_primary, bwd_combined],
                data=dict(common_data),
            )
            ga3, gb3 = jt.grad((s3 * jt.array([4.0, 6.0], dtype="float64")).sum(), [a3, b3])
            assert str(ga3.dtype) == "float32"
            assert str(gb3.dtype) == "float32"
            np.testing.assert_allclose(ga3.numpy(), [4.0, 6.0])
            np.testing.assert_allclose(gb3.numpy(), [4.0, 6.0])

    def test_aux_output_without_second_grad_src_raises(self):
        with jt.flag_scope(use_cuda=0):
            a = jt.array(np.array([1.0, 2.0], dtype="float32")).start_grad()
            y, s = jt.code(
                [a.shape, a.shape],
                ["float32", "float32"],
                [a],
                cpu_src="""
                    for (int i = 0; i < in0_shape0; ++i) {
                        @out0(i) = @in0(i);
                        @out1(i) = @in0(i) * 2.0f;
                    }
                """,
                cpu_grad_src=["""
                    for (int i = 0; i < dout_shape0; ++i) @out0(i) = @dout(i);
                """],
                data={"multi_grad": 1, "multi_grad_output": 0, "multi_grad_aux_output": 1},
            )
            with pytest.raises(RuntimeError, match="requires a second grad_src entry"):
                jt.grad((y + s).sum(), a)

    def test_share_out0_to_in1(self):
        with jt.flag_scope(use_cuda=0):
            a = jt.array(np.array([1.0, 2.0], dtype="float32")).start_grad()
            b = jt.array(np.array([3.0, 4.0], dtype="float32")).start_grad()
            w = jt.array(np.array([5.0, 6.0], dtype="float32")).start_grad()
            y = jt.code(
                a.shape,
                a.dtype,
                [a, b, w],
                cpu_src="""
                    for (int i = 0; i < in0_shape0; ++i)
                        @out(i) = (@in0(i) + @in1(i)) * @in2(i);
                """,
                cpu_grad_src=[
                    _no_control_leak_cpp()
                    + """
                    for (int i = 0; i < dout_shape0; ++i) {
                        @out0(i) = @dout(i) * @in2(i);
                        @out1(i) = @dout(i) * (@in0(i) + @in1(i));
                    }
                    """
                ],
                data={
                    "multi_grad": 1,
                    "multi_grad_share_out0_to_in1": 1,
                },
            )
            ga, gb, gw = jt.grad(y.sum(), [a, b, w])
            np.testing.assert_allclose(ga.numpy(), [5.0, 6.0])
            np.testing.assert_allclose(gb.numpy(), [5.0, 6.0])
            np.testing.assert_allclose(gw.numpy(), [4.0, 6.0])

    def test_share_out0_to_in1_rejects_mismatched_inputs(self):
        err_match = (
            "multi_grad_share_out0_to_in1 requires matching inputs\\[0\\] and inputs\\[1\\]"
        )
        with jt.flag_scope(use_cuda=0):
            # 1) Mismatched dtype
            a = jt.array([1.0, 2.0], dtype="float32").start_grad()
            b_f64 = jt.array([3.0, 4.0], dtype="float64").start_grad()
            assert str(a.dtype) == "float32" and str(b_f64.dtype) == "float64"
            y_dt = jt.code(
                a.shape,
                a.dtype,
                [a, b_f64],
                cpu_src="for (int i = 0; i < in0_shape0; ++i) @out(i) = @in0(i);",
                cpu_grad_src=["for (int i = 0; i < dout_shape0; ++i) @out0(i) = @dout(i);"],
                data={"multi_grad": 1, "multi_grad_share_out0_to_in1": 1},
            )
            with pytest.raises(RuntimeError, match=err_match):
                jt.grad(y_dt.sum(), [a, b_f64])

            # 2) Mismatched shape
            b_shape = jt.array([3.0, 4.0, 5.0], dtype="float32").start_grad()
            y_sh = jt.code(
                a.shape,
                a.dtype,
                [a, b_shape],
                cpu_src="for (int i = 0; i < in0_shape0; ++i) @out(i) = @in0(i);",
                cpu_grad_src=["for (int i = 0; i < dout_shape0; ++i) @out0(i) = @dout(i);"],
                data={"multi_grad": 1, "multi_grad_share_out0_to_in1": 1},
            )
            with pytest.raises(RuntimeError, match=err_match):
                jt.grad(y_sh.sum(), [a, b_shape])

            # 3) input_count < 2
            y_cnt = jt.code(
                a.shape,
                a.dtype,
                [a],
                cpu_src="for (int i = 0; i < in0_shape0; ++i) @out(i) = @in0(i);",
                cpu_grad_src=["for (int i = 0; i < dout_shape0; ++i) @out0(i) = @dout(i);"],
                data={"multi_grad": 1, "multi_grad_share_out0_to_in1": 1},
            )
            with pytest.raises(RuntimeError, match=err_match):
                jt.grad(y_cnt.sum(), a)

    def test_normalize_douts_casts_and_makes_contiguous(self):
        class InjectNonContigFloat64Grad(jt.Function):
            def execute(self, y):
                return y

            def grad(self, _g):
                base = jt.array(
                    np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype="float64")
                )
                return base.transpose(1, 0)

        with jt.flag_scope(use_cuda=0):
            x = jt.array(np.ones((2, 3), dtype="float32")).start_grad()
            y = jt.code(
                x.shape,
                "float32",
                [x],
                cpu_src="""
                    for (int i = 0; i < in0->num; ++i) out0_p[i] = in0_p[i] * 2.0f;
                """,
                cpu_grad_src=[
                    _no_control_leak_cpp()
                    + """
                    CHECK(dout->is_contiguous());
                    CHECK(dout->dtype() == ns_float32);
                    for (int i = 0; i < dout->num; ++i) out0_p[i] = dout_p[i] * 2.0f;
                    """
                ],
                data={"multi_grad": 1, "multi_grad_normalize_douts": 1},
            )
            wrapped = InjectNonContigFloat64Grad.apply(y)
            gx = jt.grad(wrapped.sum(), x)
            expected = np.array([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]], dtype="float32") * 2.0
            np.testing.assert_allclose(gx.numpy(), expected)

    def test_all_ten_control_keys_stripped_in_code_and_compile_code(self):
        fwd_src = """
            for (int i = 0; i < in0_shape0; ++i) {
                @out0(i) = data.at("scale") * (@in0(i) + @in1(i));
                @out1(i) = @in0(i) - @in1(i);
            }
        """
        bwd_primary = (
            _no_control_leak_cpp()
            + """
            for (int i = 0; i < dout_shape0; ++i) {
                @out0(i) = data.at("scale") * @dout(i);
            }
            """
        )
        bwd_combined = (
            _no_control_leak_cpp()
            + """
            for (int i = 0; i < dout_shape0; ++i) {
                @out0(i) = data.at("scale") * @dout(i) + @dout_aux(i);
            }
            """
        )
        full_data = {
            "scale": 3.0,
            "multi_grad": 1,
            "multi_grad_output": 0,
            "multi_grad_aux_output": 1,
            "multi_grad_aux_only_passthrough_mask": 0b11,
            "multi_grad_input_count": 2,
            "multi_grad_read_inputs_mask": 0b11,
            "multi_grad_read_outputs_mask": 0b01,
            "multi_grad_share_out0_to_in1": 1,
            "multi_grad_normalize_douts": 1,
            "multi_grad_inplace_out0_from_pout": 0,
        }

        with jt.flag_scope(use_cuda=0):
            # Path 1: jt.code -> CodeOp::grads -> strip_code_grad_control_keys
            a = jt.array(np.array([1.0, 2.0], dtype="float32")).start_grad()
            b = jt.array(np.array([3.0, 4.0], dtype="float32")).start_grad()
            y, _ = jt.code(
                [a.shape, a.shape],
                ["float32", "float32"],
                [a, b],
                cpu_src=fwd_src,
                cpu_grad_src=[bwd_primary, bwd_combined],
                data=dict(full_data),
            )
            ga, gb = jt.grad(y.sum(), [a, b])
            np.testing.assert_allclose(ga.numpy(), [3.0, 3.0])
            np.testing.assert_allclose(gb.numpy(), [3.0, 3.0])

            # Path 2: jt.compile_code(..., multi_grad=True) with per-call data
            handle = jt.compile_code(
                cpu_src=fwd_src,
                cpu_grad_src=[bwd_primary, bwd_combined],
                multi_grad=True,
            )
            a2 = jt.array(np.array([1.0, 2.0], dtype="float32")).start_grad()
            b2 = jt.array(np.array([3.0, 4.0], dtype="float32")).start_grad()
            y2, _ = handle(
                [a2.shape, a2.shape],
                ["float32", "float32"],
                [a2, b2],
                data=dict(full_data),
            )
            ga2, gb2 = jt.grad(y2.sum(), [a2, b2])
            np.testing.assert_allclose(ga2.numpy(), [3.0, 3.0])
            np.testing.assert_allclose(gb2.numpy(), [3.0, 3.0])

            # Path 3: _make_compiled_code with backend="acl" + default_data
            # exercises compiled_code.cc's pre-stripped gcache->multi_grad_data.
            acl_handle = jt.core._make_compiled_code(
                fwd_src,
                "",
                [bwd_primary, bwd_combined],
                "",
                "",
                [],
                [],
                "acl",
                True,
                dict(full_data),
            )
            a3 = jt.array(np.array([1.0, 2.0], dtype="float32")).start_grad()
            b3 = jt.array(np.array([3.0, 4.0], dtype="float32")).start_grad()
            y3, _ = acl_handle([a3.shape, a3.shape], ["float32", "float32"], [a3, b3])
            ga3, gb3 = jt.grad(y3.sum(), [a3, b3])
            np.testing.assert_allclose(ga3.numpy(), [3.0, 3.0])
            np.testing.assert_allclose(gb3.numpy(), [3.0, 3.0])

    @pytest.mark.parametrize(
        "extra_data, pattern",
        [
            ({"multi_grad_output": -1}, "multi_grad_output must be a valid integer output index"),
            ({"multi_grad_output": 2}, "multi_grad_output must be a valid integer output index"),
            ({"multi_grad_output": 0.5}, "multi_grad_output must be a valid integer output index"),
            ({"multi_grad_output": float("nan")}, "multi_grad_output must be a valid integer output index"),
            ({"multi_grad_output": float("inf")}, "multi_grad_output must be a valid integer output index"),
            ({"multi_grad_output": 0, "multi_grad_aux_output": 0}, "multi_grad_aux_output must be a valid distinct integer output index"),
            ({"multi_grad_aux_output": -1}, "multi_grad_aux_output must be a valid distinct integer output index"),
            ({"multi_grad_aux_output": 2}, "multi_grad_aux_output must be a valid distinct integer output index"),
            ({"multi_grad_aux_output": 0.5}, "multi_grad_aux_output must be a valid distinct integer output index"),
            ({"multi_grad_input_count": 0}, "multi_grad_input_count must be an integer within the input list"),
            ({"multi_grad_input_count": -1}, "multi_grad_input_count must be an integer within the input list"),
            ({"multi_grad_input_count": 3}, "multi_grad_input_count must be an integer within the input list"),
            ({"multi_grad_input_count": 1.5}, "multi_grad_input_count must be an integer within the input list"),
            ({"multi_grad_input_count": float("nan")}, "multi_grad_input_count must be an integer within the input list"),
            ({"multi_grad_aux_only_passthrough_mask": -1}, "multi_grad_aux_only_passthrough_mask must be a non-negative integer bitmask"),
            ({"multi_grad_aux_only_passthrough_mask": 0.5}, "multi_grad_aux_only_passthrough_mask must be a non-negative integer bitmask"),
            ({"multi_grad_aux_only_passthrough_mask": float("inf")}, "multi_grad_aux_only_passthrough_mask must be a non-negative integer bitmask"),
            ({"multi_grad_read_inputs_mask": -1}, "multi_grad_read_inputs_mask must be a non-negative integer bitmask"),
            ({"multi_grad_read_inputs_mask": 0.25}, "multi_grad_read_inputs_mask must be a non-negative integer bitmask"),
            ({"multi_grad_read_inputs_mask": float("nan")}, "multi_grad_read_inputs_mask must be a non-negative integer bitmask"),
            ({"multi_grad_read_outputs_mask": -1}, "multi_grad_read_outputs_mask must be a non-negative integer bitmask"),
            ({"multi_grad_read_outputs_mask": 1.5}, "multi_grad_read_outputs_mask must be a non-negative integer bitmask"),
            ({"multi_grad_read_outputs_mask": float("inf")}, "multi_grad_read_outputs_mask must be a non-negative integer bitmask"),
        ],
    )
    def test_invalid_code_grad_spec_rejected(self, extra_data, pattern):
        with jt.flag_scope(use_cuda=0):
            a = jt.array(np.array([1.0, 2.0], dtype="float32")).start_grad()
            b = jt.array(np.array([3.0, 4.0], dtype="float32")).start_grad()
            data = {"multi_grad": 1}
            data.update(extra_data)
            with pytest.raises(RuntimeError, match=pattern):
                jt.code(
                    [a.shape, a.shape],
                    ["float32", "float32"],
                    [a, b],
                    cpu_src="for (int i=0;i<in0_shape0;++i){@out0(i)=@in0(i);@out1(i)=@in1(i);}",
                    cpu_grad_src=["for (int i=0;i<dout_shape0;++i){@out0(i)=@dout(i);@out1(i)=@dout(i);}"],
                    data=data,
                )

    def test_multi_grad_without_grad_src_rejected(self):
        with jt.flag_scope(use_cuda=0):
            a = jt.array(np.array([1.0, 2.0], dtype="float32")).start_grad()
            with pytest.raises(RuntimeError, match="multi-output code gradient requires a gradient source"):
                jt.code(
                    a.shape,
                    a.dtype,
                    [a],
                    cpu_src="for (int i=0;i<in0_shape0;++i) @out(i)=@in0(i);",
                    data={"multi_grad": 1},
                )


class TestExplicitCodeOpRng:
    def test_uses_rng_one_triggers_rng_enqueue_and_flushes_on_rng_state(self):
        with jt.flag_scope(use_cuda=0, lazy_execution=1):
            jt.core.rng_manual_seed("cpu", 12345)
            before = jt.core.rng_state("cpu")
            y = jt.code(
                (1,),
                "float32",
                [],
                cpu_header='#include "runtime/init.h"',
                cpu_src="""
                    auto* eng = jittor::get_random_engine();
                    @out(0) = float((*eng)() & 0xffffu);
                """,
                data={"uses_rng": 1},
            )
            assert not y.is_finished
            # Because uses_rng=1 called note_rng_op_enqueued(), rng_state("cpu")
            # must flush the lazy graph before snapshotting CPU RNG state.
            after = jt.core.rng_state("cpu")
            assert y.is_finished
            assert after != before

    def test_uses_rng_zero_does_not_mark_rng(self):
        with jt.flag_scope(use_cuda=0, lazy_execution=1):
            _flush_rng_gen()
            y = jt.code(
                (4,),
                "float32",
                [],
                cpu_src="for (int i = 0; i < out_shape0; ++i) @out(i) = float(i);",
                data={"uses_rng": 0},
            )
            assert not y.is_finished
            # Fast path in rng_state("cpu") skips sync_all when no RNG op was enqueued.
            jt.core.rng_state("cpu")
            assert not y.is_finished
            np.testing.assert_array_equal(y.numpy(), [0.0, 1.0, 2.0, 3.0])

    def test_compile_code_respects_explicit_uses_rng_flag(self):
        handle = jt.compile_code(
            cpu_src="for (int i = 0; i < out_shape0; ++i) @out(i) = float(i);",
        )
        with jt.flag_scope(use_cuda=0, lazy_execution=1):
            _flush_rng_gen()
            y_no_rng = handle((4,), "float32", [], data={"uses_rng": 0})
            assert not y_no_rng.is_finished
            jt.core.rng_state("cpu")
            assert not y_no_rng.is_finished
            y_no_rng.sync()

            _flush_rng_gen()
            y_rng = handle((4,), "float32", [], data={"uses_rng": 1})
            assert not y_rng.is_finished
            jt.core.rng_state("cpu")
            assert y_rng.is_finished

    def test_explicit_uses_rng_zero_overrides_legacy_markers_without_warning(self, tmp_path):
        script = """
import numpy as np
import jittor as jt

with jt.flag_scope(use_cuda=0, lazy_execution=1):
    jt.core.rng_state("cpu")
    y = jt.code(
        (4,),
        "float32",
        [],
        cpu_src='''
            // Harmless comment mentioning host_engine and curand.
            for (int i = 0; i < out_shape0; ++i) @out(i) = float(i + 1);
        ''',
        cuda_src='''
            // Harmless comment mentioning DropoutOpRunner, MultinomialOpRunner,
            // reserve_acl_random, curand.
        ''',
        data={"uses_rng": 0},
    )
    assert not y.is_finished
    jt.core.rng_state("cpu")
    assert not y.is_finished
    np.testing.assert_array_equal(y.numpy(), [1.0, 2.0, 3.0, 4.0])
"""
        res = run_child_script(
            script,
            env={"JT_USE_CUDA": "0"},
            text=True,
            directory=tmp_path,
            name="rng_explicit_zero",
        )
        assert res.returncode == 0, res.stdout + res.stderr
        assert "legacy RNG marker" not in (res.stdout + res.stderr)

    def test_explicit_uses_rng_one_with_legacy_marker_does_not_warn(self, tmp_path):
        script = """
import jittor as jt

with jt.flag_scope(use_cuda=0, lazy_execution=1):
    jt.core.rng_state("cpu")
    y = jt.code(
        (1,),
        "float32",
        [],
        cpu_src='''
            // Mentions host_engine explicitly opting in via uses_rng=1
            @out(0) = 1.0f;
        ''',
        data={"uses_rng": 1},
    )
    assert not y.is_finished
    jt.core.rng_state("cpu")
    assert y.is_finished
"""
        res = run_child_script(
            script,
            env={"JT_USE_CUDA": "0"},
            text=True,
            directory=tmp_path,
            name="rng_explicit_one",
        )
        assert res.returncode == 0, res.stdout + res.stderr
        assert "legacy RNG marker" not in (res.stdout + res.stderr)

    def test_legacy_rng_markers_fallback_enqueues_rng_and_warns_once(self, tmp_path):
        script = """
import jittor as jt

with jt.flag_scope(use_cuda=0, lazy_execution=1):
    # 1. CPU legacy marker ('host_engine') without uses_rng still marks RNG
    # and emits a one-time deprecation warning even when invoked twice.
    for _ in range(2):
        jt.core.rng_state("cpu")
        y_cpu = jt.code(
            (1,),
            "float32",
            [],
            cpu_src='''
                // Legacy kernel referencing host_engine without uses_rng
                @out(0) = 2.0f;
            ''',
        )
        assert not y_cpu.is_finished
        jt.core.rng_state("cpu")
        assert y_cpu.is_finished

    # 2. CUDA legacy marker ('curand') without uses_rng also preserves legacy
    # RNG enqueue behavior and warns once.
    for _ in range(2):
        jt.core.rng_state("cpu")
        y_cuda_marker = jt.code(
            (1,),
            "float32",
            [],
            cpu_src="@out(0) = 3.0f;",
            cuda_src="// Legacy kernel referencing curand without uses_rng",
        )
        assert not y_cuda_marker.is_finished
        jt.core.rng_state("cpu")
        assert y_cuda_marker.is_finished
"""
        res = run_child_script(
            script,
            env={"JT_USE_CUDA": "0"},
            text=True,
            directory=tmp_path,
            name="rng_legacy_fallback_warn",
        )
        assert res.returncode == 0, res.stdout + res.stderr
        combined = res.stdout + res.stderr
        assert combined.count("legacy RNG marker 'host_engine'") == 1, combined
        assert combined.count("legacy RNG marker 'curand'") == 1, combined
        assert 'data={"uses_rng": 1}' in combined, combined


class TestCodeGradSpecAndRngStructure:
    def test_code_op_uses_code_grad_spec_and_deprecated_rng_fallback(self):
        source = (ROOT / "src/ops/composite/code_op.cc").read_text(encoding="utf-8")
        assert "parse_code_grad_spec(" in source
        assert "strip_code_grad_control_keys(" in source
        assert 'gradient_data.erase("multi_grad' not in source
        assert "detect_legacy_rng_marker(" in source
        assert "warn_legacy_rng_marker_once(" in source
        assert "TODO(next-major)" in source

    def test_compiled_code_uses_shared_control_key_stripper(self):
        source = (ROOT / "src/ops/composite/compiled_code.cc").read_text(encoding="utf-8")
        assert "strip_code_grad_control_keys(" in source
        assert 'mg->erase("multi_grad' not in source

    def test_acl_multinomial_declares_explicit_uses_rng(self, monkeypatch):
        source = (ROOT / "backends/acl/kernels/ops/multinomial_op.py").read_text(encoding="utf-8")
        assert '"uses_rng": 1' in source or "'uses_rng': 1" in source

        from jittor.backends.acl.kernels.ops import multinomial_op

        captured = {}

        def fake_code(*args, **kwargs):
            captured["kwargs"] = kwargs
            return (kwargs["outputs"][0],)

        monkeypatch.setattr(jt, "code", fake_code)
        with jt.flag_scope(use_cuda=0):
            weights = jt.array([0.25, 0.75], dtype="float32")
            multinomial_op.multinomial_acl(weights)
        assert captured["kwargs"]["data"]["uses_rng"] == 1
