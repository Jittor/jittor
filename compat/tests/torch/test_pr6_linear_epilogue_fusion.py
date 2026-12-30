import cProfile
import gc
from _helpers.child_process import run_python_child
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import jittor as jt
from jittor._runtime import dispatch as jt_dispatch
from jittor.backends.cuda.kernels.cublas import lt_linear_cuda as lt


def _require_cuda():
    if not jt.has_cuda or not torch.cuda.is_available():
        pytest.skip("CUDA required")


def _ref_linear_act(x, w, b, act):
    with torch.no_grad():
        ref_lin = lt.lt_linear_cuda(x, w, b)
        if act is None:
            return ref_lin
        return ref_lin._fuse_activation[1](act)


def _profile_code_keys(fn):
    """Run fn under jt.profile_scope and return (out, {code_jit_key: count})."""
    jt.sync_all(True)
    with jt.profile_scope(0, 0) as report:
        out = fn()
        jt.sync_all(True)
    header = [str(col).strip().lower() for col in report[0]] if report else []
    count_idx = header.index("count") if "count" in header else 2
    keys = {}
    for row in report[1:]:
        name = str(row[0]).strip()
        if name.startswith("code"):
            keys[name] = keys.get(name, 0) + int(str(row[count_idx]).strip())
    return out, keys


def test_bootstrap_bf16_functional_linear_before_module():
    """Calling F.linear in BF16 in a fresh process (before any nn.Linear)
    must immediately use build_lt_linear_inference_shared with zero Python
    lt_linear_cuda frames and support planning-time epilogue fusion."""
    _require_cuda()
    code = r"""
import cProfile
import numpy as np
import torch
import torch.nn.functional as F
import jittor as jt
from jittor.backends.cuda.kernels.cublas import lt_linear_cuda as lt

with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
    with torch.no_grad():
        x = torch.randn(32, 512, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) * 0.05
        b = torch.randn(512, device="cuda", dtype=torch.bfloat16) * 0.05
        jt.sync_all(True)
        # Warm once, then verify F.linear hits C++ fast path without any nn.Linear created
        _ = F.linear(x, w, b)
        jt.sync_all(True)
        prof = cProfile.Profile()
        y = prof.runcall(F.linear, x, w, b)
        frames = sum(e.callcount for e in prof.getstats() if e.code is lt.lt_linear_cuda.__code__)
        assert frames == 0, f"expected 0 lt_linear_cuda frames, got {frames}"
        assert "_fuse_activation" not in y.__dict__
        ref = lt.lt_linear_cuda(x, w, b)
        np.testing.assert_array_equal(y.float().cpu().numpy(), ref.float().cpu().numpy())
        # Verify fused F.relu(F.linear(...)) and F.gelu(F.linear(...), approximate="tanh")
        for act, act_fn in (("relu", F.relu), ("gelu_tanh", lambda t: F.gelu(t, approximate="tanh"))):
            got = act_fn(F.linear(x, w, b))
            exp = lt.lt_linear_cuda(x, w, b)._fuse_activation[1](act)
            np.testing.assert_array_equal(got.float().cpu().numpy(), exp.float().cpu().numpy())
"""
    res = run_python_child(["-c", code], text=True, check=False, merge_stderr=True)
    assert res.returncode == 0, f"output:\n{res.stdout}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_no_python_closure_on_normal_inference_linear(dtype):
    _require_cuda()
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        with torch.no_grad():
            layer = nn.Linear(512, 512).to(device="cuda", dtype=dtype).eval()
            x = torch.randn(32, 512, device="cuda", dtype=dtype) * 0.2
            jt.sync_all(True)
            # Warmup
            layer(x).sync()
            F.linear(x, layer.weight, layer.bias).sync()

            y_mod = layer(x)
            y_fn = F.linear(x, layer.weight, layer.bias)
            assert "_fuse_activation" not in y_mod.__dict__
            assert "_fuse_activation" not in y_fn.__dict__
            ref = lt.lt_linear_cuda(x, layer.weight, layer.bias)
            np.testing.assert_array_equal(y_mod.float().cpu().numpy(), ref.float().cpu().numpy())
            np.testing.assert_array_equal(y_fn.float().cpu().numpy(), ref.float().cpu().numpy())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(64, 512), (2, 16, 512)])
def test_planning_time_epilogue_fusion_all_entry_points(dtype, shape):
    _require_cuda()
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        with torch.no_grad():
            layer = nn.Linear(512, 1024).to(device="cuda", dtype=dtype).eval()
            relu_mod = nn.ReLU()
            gelu_mod = nn.GELU(approximate="tanh")
            x = torch.randn(*shape, device="cuda", dtype=dtype) * 0.2
            jt.sync_all(True)

            # Warmup both producers
            layer(x).sync()
            F.linear(x, layer.weight, layer.bias).sync()

            ref_relu = _ref_linear_act(x, layer.weight, layer.bias, "relu").float().cpu().numpy()
            ref_gelu = _ref_linear_act(x, layer.weight, layer.bias, "gelu_tanh").float().cpu().numpy()

            producers = [
                ("nn.Linear", lambda inp: layer(inp)),
                ("F.linear", lambda inp: F.linear(inp, layer.weight, layer.bias)),
            ]
            consumers = [
                ("F.relu", lambda t: F.relu(t), ref_relu),
                ("nn.ReLU", lambda t: relu_mod(t), ref_relu),
                ("jt.nn.relu", lambda t: jt.nn.relu(t), ref_relu),
                ("F.gelu_tanh", lambda t: F.gelu(t, approximate="tanh"), ref_gelu),
                ("nn.GELU_tanh", lambda t: gelu_mod(t), ref_gelu),
                ("jt.nn.gelu_tanh", lambda t: jt.nn.gelu(t, approximate="tanh"), ref_gelu),
            ]
            for prod_name, prod_fn in producers:
                for cons_name, cons_fn, expected in consumers:
                    # Single unaliased temporary intermediate -> fuses into 1 CodeOp at planning time.
                    z = cons_fn(prod_fn(x))
                    assert z._producer_name() == "code", f"{prod_name}+{cons_name} producer={z._producer_name()}"
                    got = z.float().cpu().numpy()
                    np.testing.assert_array_equal(
                        got, expected, err_msg=f"mismatch for {dtype} {shape} {prod_name}+{cons_name}"
                    )

            # Verify exact kernel identity via jt.profile_scope:
            # - Exclusive F.relu(F.linear(...)) / F.gelu(F.linear(...), "tanh") launches
            #   the exact single fused cuBLASLt epilogue JIT key (matching lt_linear_cuda._fuse_activation).
            # - Non-exclusive live-holder F.relu(y) declines fusion and launches the
            #   plain linear JIT key (plus precompiled zero-JIT NativeCudaCode activation).
            F.relu(F.linear(x, layer.weight, layer.bias)).sync()
            F.gelu(F.linear(x, layer.weight, layer.bias), approximate="tanh").sync()
            y_warm = F.linear(x, layer.weight, layer.bias)
            z_warm = F.relu(y_warm)
            z_warm.sync()
            del y_warm, z_warm

            _, plain_keys = _profile_code_keys(lambda: F.linear(x, layer.weight, layer.bias))
            _, ref_relu_keys = _profile_code_keys(
                lambda: _ref_linear_act(x, layer.weight, layer.bias, "relu")
            )
            _, ref_gelu_keys = _profile_code_keys(
                lambda: _ref_linear_act(x, layer.weight, layer.bias, "gelu_tanh")
            )
            _, fused_relu_keys = _profile_code_keys(
                lambda: F.relu(F.linear(x, layer.weight, layer.bias))
            )
            _, fused_gelu_keys = _profile_code_keys(
                lambda: F.gelu(F.linear(x, layer.weight, layer.bias), approximate="tanh")
            )
            live_holder = []

            def run_unfused():
                y = F.linear(x, layer.weight, layer.bias)
                live_holder.append(y)
                return F.relu(y)

            _, unfused_keys = _profile_code_keys(run_unfused)
            assert live_holder[0].is_finished
            live_holder.clear()

            assert len(plain_keys) == 1 and sum(plain_keys.values()) == 1
            assert fused_relu_keys == ref_relu_keys, f"relu did not fuse: {fused_relu_keys} vs {ref_relu_keys}"
            assert fused_gelu_keys == ref_gelu_keys, f"gelu_tanh did not fuse: {fused_gelu_keys} vs {ref_gelu_keys}"
            assert fused_relu_keys != plain_keys
            assert unfused_keys == plain_keys, f"live-holder should stay unfused: {unfused_keys} vs {plain_keys}"
            gc.collect()
            jt.gc()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_delayed_second_consumer_live_holder_and_rebind(dtype):
    _require_cuda()
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        with torch.no_grad():
            layer = nn.Linear(512, 512).to(device="cuda", dtype=dtype).eval()
            x = torch.randn(32, 512, device="cuda", dtype=dtype) * 0.2
            residual = torch.randn(32, 512, device="cuda", dtype=dtype) * 0.1
            jt.sync_all(True)

            ref_lin = lt.lt_linear_cuda(x, layer.weight, layer.bias)
            ref_lin_np = ref_lin.float().cpu().numpy()
            ref_relu_np = np.maximum(ref_lin_np, 0.0)
            ref_gelu_np = F.gelu(torch.tensor(ref_lin_np, device="cuda"), approximate="tanh").cpu().numpy()
            ref_res_np = (ref_lin + residual).float().cpu().numpy()

            # 1. Delayed second consumer (even after `del y`!): must decline fusion
            #    so GEMM runs ONCE and both `z` and `r` observe exact `y`.
            y = F.linear(x, layer.weight, layer.bias)
            z = F.relu(y)
            r = y + residual
            del y
            z.sync()
            r.sync()
            np.testing.assert_allclose(z.float().cpu().numpy(), ref_relu_np, atol=tol, rtol=tol)
            np.testing.assert_allclose(r.float().cpu().numpy(), ref_res_np, atol=tol, rtol=tol)

            # 2. Live Python holder `y` across `z.sync()`: must decline fusion and keep `y` valid.
            y2 = layer(x)
            z2 = F.gelu(y2, approximate="tanh")
            z2.sync()
            assert y2.is_finished
            np.testing.assert_array_equal(y2.float().cpu().numpy(), ref_lin_np)
            np.testing.assert_allclose(z2.float().cpu().numpy(), ref_gelu_np, atol=tol, rtol=tol)

            # 3. Variable rebind (`h = layer(x); h = F.gelu(h, approximate="tanh")`):
            #    old `h` is dropped before sync -> fuses into 1 op!
            h = layer(x)
            h = F.gelu(h, approximate="tanh")
            ref_fused_gelu = _ref_linear_act(x, layer.weight, layer.bias, "gelu_tanh").float().cpu().numpy()
            np.testing.assert_array_equal(h.float().cpu().numpy(), ref_fused_gelu)


def test_operand_mutation_between_linear_and_activation():
    """Mutating x, w, or b in-place after linear+relu construction must NOT
    cause planning-time fusion to silently read the post-mutation buffer."""
    _require_cuda()
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        with torch.no_grad():
            for dtype in (torch.float32, torch.bfloat16):
                x = torch.randn(32, 512, device="cuda", dtype=dtype) * 0.2
                w = torch.randn(512, 512, device="cuda", dtype=dtype) * 0.05
                b = torch.randn(512, device="cuda", dtype=dtype) * 0.05
                jt.sync_all(True)

                expected = _ref_linear_act(x, w, b, "relu").float().cpu().numpy()
                tol = 1e-4 if dtype == torch.float32 else 2e-2

                # Mutate weight after constructing linear -> relu (before sync)
                w1 = w.clone()
                jt.sync_all(True)
                y = F.linear(x, w1, b)
                z = F.relu(y)
                del y
                w1.add_(2.5)
                got_w = z.float().cpu().numpy()
                np.testing.assert_allclose(got_w, expected, atol=tol, rtol=tol)

                # Mutate input x after constructing linear -> relu (before sync)
                x1 = x.clone()
                jt.sync_all(True)
                y = F.linear(x1, w, b)
                z = F.relu(y)
                del y
                x1.add_(2.5)
                got_x = z.float().cpu().numpy()
                np.testing.assert_allclose(got_x, expected, atol=tol, rtol=tol)

                # Mutate bias after constructing linear -> relu (before sync)
                b1 = b.clone()
                jt.sync_all(True)
                y = F.linear(x, w, b1)
                z = F.relu(y)
                del y
                b1.add_(2.5)
                got_b = z.float().cpu().numpy()
                np.testing.assert_allclose(got_b, expected, atol=tol, rtol=tol)


def test_guardrails_grad_erf_gelu_inplace_amp_deterministic_and_overrides():
    _require_cuda()
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        # 1. requires_grad=True: must preserve full autograd forward + backward
        x_g = torch.randn(32, 512, device="cuda", dtype=torch.float32, requires_grad=True)
        w_g = (torch.randn(512, 512, device="cuda", dtype=torch.float32) * 0.05).requires_grad_(True)
        b_g = (torch.randn(512, device="cuda", dtype=torch.float32) * 0.05).requires_grad_(True)
        z_g = F.gelu(F.linear(x_g, w_g, b_g), approximate="tanh")
        assert z_g.requires_grad
        loss = z_g.sum()
        loss.backward()
        assert x_g.grad is not None and w_g.grad is not None and b_g.grad is not None

        # Reference grads via explicit matmul + bias + gelu
        x_r = x_g.detach().clone().requires_grad_(True)
        w_r = w_g.detach().clone().requires_grad_(True)
        b_r = b_g.detach().clone().requires_grad_(True)
        loss_r = F.gelu(torch.matmul(x_r, w_r.t()) + b_r, approximate="tanh").sum()
        loss_r.backward()
        np.testing.assert_allclose(x_g.grad.cpu().numpy(), x_r.grad.cpu().numpy(), atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(w_g.grad.cpu().numpy(), w_r.grad.cpu().numpy(), atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(b_g.grad.cpu().numpy(), b_r.grad.cpu().numpy(), atol=1e-3, rtol=1e-3)

        with torch.no_grad():
            layer = nn.Linear(512, 512).cuda().eval()
            x = torch.randn(32, 512, device="cuda", dtype=torch.float32) * 0.5
            jt.sync_all(True)

            # 2. approximate="none" MUST NOT fuse as tanh
            z_erf = F.gelu(F.linear(x, layer.weight, layer.bias), approximate="none")
            ref_lin = torch.matmul(x, layer.weight.t()) + layer.bias
            ref_erf = 0.5 * ref_lin * (1.0 + torch.erf(ref_lin * (1.0 / np.sqrt(2.0))))
            np.testing.assert_allclose(z_erf.cpu().numpy(), ref_erf.cpu().numpy(), atol=1e-4, rtol=1e-4)

            # 3. inplace=True declines planning-time epilogue fusion cleanly
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                z_ip = F.relu(F.linear(x, layer.weight, layer.bias), inplace=True)
                np.testing.assert_allclose(z_ip.cpu().numpy(), np.maximum(ref_lin.cpu().numpy(), 0.0), atol=1e-4)
                z_ip_mod = nn.ReLU(inplace=True)(layer(x))
                np.testing.assert_allclose(z_ip_mod.cpu().numpy(), np.maximum(ref_lin.cpu().numpy(), 0.0), atol=1e-4)

            # 4. Deterministic mode declines epilogue fusion cleanly
            prev_det = torch.are_deterministic_algorithms_enabled()
            try:
                torch.use_deterministic_algorithms(True)
                z_det = F.relu(F.linear(x, layer.weight, layer.bias))
                np.testing.assert_allclose(z_det.cpu().numpy(), np.maximum(ref_lin.cpu().numpy(), 0.0), atol=1e-4)
            finally:
                torch.use_deterministic_algorithms(prev_det)

            # 5. autocast declines planning-time epilogue fusion cleanly
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z_amp = F.relu(F.linear(x, layer.weight, layer.bias))
                assert z_amp.dtype == torch.bfloat16
                np.testing.assert_allclose(
                    z_amp.float().cpu().numpy(), np.maximum(ref_lin.cpu().numpy(), 0.0), atol=5e-2, rtol=5e-2
                )

            # 6. Dynamic kernel overrides installed AFTER warmup MUST be respected
            F.relu(F.linear(x, layer.weight, layer.bias)).sync()
            F.gelu(F.linear(x, layer.weight, layer.bias), approximate="tanh").sync()
            relu_hits = []
            gelu_hits = []

            def custom_relu(inp, inplace=False):
                relu_hits.append(1)
                return jt.unary(inp, "relu") + 7.0

            def custom_gelu(inp, approximate="none"):
                gelu_hits.append(approximate)
                return inp * 0.0 + 13.0

            with jt_dispatch.override_kernel("nn.relu", "cuda", custom_relu):
                r1 = F.relu(F.linear(x, layer.weight, layer.bias))
                r2 = nn.ReLU()(layer(x))
                r3 = jt.nn.relu(F.linear(x, layer.weight, layer.bias))
                assert len(relu_hits) == 3, f"expected 3 relu override hits, got {len(relu_hits)}"
                np.testing.assert_allclose(r1.cpu().numpy(), np.maximum(ref_lin.cpu().numpy(), 0.0) + 7.0, atol=1e-4)
                np.testing.assert_allclose(r2.cpu().numpy(), np.maximum(ref_lin.cpu().numpy(), 0.0) + 7.0, atol=1e-4)
                np.testing.assert_allclose(r3.cpu().numpy(), np.maximum(ref_lin.cpu().numpy(), 0.0) + 7.0, atol=1e-4)

            with jt_dispatch.override_kernel("nn.gelu.inference", "cuda", custom_gelu):
                g1 = F.gelu(F.linear(x, layer.weight, layer.bias), approximate="tanh")
                g2 = nn.GELU(approximate="tanh")(layer(x))
                g3 = jt.nn.gelu(F.linear(x, layer.weight, layer.bias), approximate="tanh")
                assert len(gelu_hits) == 3, f"expected 3 gelu override hits, got {len(gelu_hits)}"
                np.testing.assert_allclose(g1.cpu().numpy(), 13.0, atol=1e-5)
                np.testing.assert_allclose(g2.cpu().numpy(), 13.0, atol=1e-5)
                np.testing.assert_allclose(g3.cpu().numpy(), 13.0, atol=1e-5)



def test_decorated_gelu_inference_override_not_impersonated():
    """A @functools.wraps-decorated nn.gelu.inference override must never be bypassed."""
    _require_cuda()
    import functools
    from jittor.backends.cuda.kernels.nn import gelu_training_cuda as gtc

    orig_inf = getattr(gtc, "_gelu_inference_cuda", None)
    assert orig_inf is not None, "expected canonical _gelu_inference_cuda export"
    orig_wrapped = getattr(orig_inf, "__wrapped__", orig_inf)

    with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
        x = torch.randn((64, 512), dtype=torch.bfloat16, device="cuda") * 0.2
        layer = nn.Linear(512, 1024).to(device="cuda", dtype=torch.bfloat16).eval()
        jt.sync([x, layer.weight, layer.bias], True)
        # Warm producer so lt_linear_cuda epilogue offer is active
        layer(x).sync()

        hits = []

        @functools.wraps(orig_wrapped)
        def decorated_override(inp, approximate="none"):
            hits.append(approximate)
            return inp * 0.0 + 13.0

        assert decorated_override.__module__ == orig_wrapped.__module__
        assert decorated_override.__name__ == orig_wrapped.__name__
        assert decorated_override.__wrapped__ is orig_wrapped

        with jt_dispatch.override_kernel("nn.gelu.inference", "cuda", decorated_override):
            g1 = F.gelu(F.linear(x, layer.weight, layer.bias), approximate="tanh")
            g2 = nn.GELU(approximate="tanh")(layer(x))
            g3 = jt.nn.gelu(F.linear(x, layer.weight, layer.bias), approximate="tanh")
            assert len(hits) == 3, f"expected 3 decorated gelu override hits, got {len(hits)}"
            np.testing.assert_allclose(g1.float().cpu().numpy(), 13.0, atol=1e-2)
            np.testing.assert_allclose(g2.float().cpu().numpy(), 13.0, atol=1e-2)
            np.testing.assert_allclose(g3.float().cpu().numpy(), 13.0, atol=1e-2)
    gc.collect()


def test_single_op_epilogue_collapse_respects_gopt_disable():
    """gopt_disable=1 must disable single-op epilogue collapse just like build_exec_plan."""
    _require_cuda()
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad():
        x = torch.randn((64, 512), dtype=torch.bfloat16, device="cuda") * 0.2
        layer = nn.Linear(512, 1024).to(device="cuda", dtype=torch.bfloat16).eval()
        relu_m = nn.ReLU()
        jt.sync([x, layer.weight, layer.bias], True)

        # Warm plain linear and fused linear+relu kernels
        layer(x).sync()
        relu_m(layer(x)).sync()

        _, plain_keys = _profile_code_keys(lambda: layer(x))
        _, fused_keys = _profile_code_keys(lambda: relu_m(layer(x)))
        assert len(plain_keys) == 1 and len(fused_keys) == 1
        plain_tok = next(iter(plain_keys))
        fused_tok = next(iter(fused_keys))
        assert plain_tok != fused_tok

        ref = _ref_linear_act(x, layer.weight, layer.bias, "relu").float().cpu().numpy()

        with jt.flag_scope(gopt_disable=1):
            # Non-profiled default weak_sync=True single-op path must stay accurate
            y1 = F.relu(F.linear(x, layer.weight, layer.bias))
            jt.sync([y1], True)
            y2 = relu_m(layer(x))
            jt.sync([y2], True)
            np.testing.assert_allclose(y1.float().cpu().numpy(), ref, atol=5e-2, rtol=2e-2)
            np.testing.assert_allclose(y2.float().cpu().numpy(), ref, atol=5e-2, rtol=2e-2)
            # Profiled check confirms plain linear kernel runs and fused epilogue does not
            _, disabled_keys = _profile_code_keys(lambda: relu_m(layer(x)))
            assert plain_tok in disabled_keys, (
                f"expected plain linear token under gopt_disable=1, got {disabled_keys}"
            )
            assert fused_tok not in disabled_keys, (
                f"fused epilogue token ran despite gopt_disable=1: {disabled_keys}"
            )

        # After restoring gopt_disable=0, epilogue fusion resumes
        _, resumed_keys = _profile_code_keys(lambda: relu_m(layer(x)))
        assert resumed_keys == fused_keys
    gc.collect()
