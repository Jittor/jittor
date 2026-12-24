# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""The cuDNN RNN agrees with jittor's own recurrence, forward and backward.

``nn.RNN`` has two implementations of the same math: on CUDA it flattens its
weights into cuDNN's layout and calls ``cudnn_rnn``; everywhere else it runs
the recurrence out of jittor ops. Same module, same weights, two kernels --
which makes each an independent check on the other.

This exists because the cuDNN half is about to be rewritten onto the v8 RNN
API (8.04), and the coverage it had did not support that:

* ``tests/nn/test_rnn.py`` compares against ``import torch``, and under the
  jt-torch shim that is jittor compared against itself. All 36 of its cases
  skip here for "no torch found" anyway.
* ``tests/nn/test_rnn_recurrence.py`` does pin the recurrence against an
  independent numpy oracle -- but its *gradient* cases run on CPU only
  (it says so: "RNN uses matmul -> float32 on CPU"), so the cuDNN backward,
  which is the half with the reserve space and the weight-space layout, had
  no numeric check at all.

So: forward, both hidden states, the input gradient and every weight gradient,
across the four cell types and the layer/direction shapes that change the
weight-space layout.
"""

from _helpers.runtime_policy import preserve_policy as _test_preserve_policy
from _helpers import capability as _test_capability
import unittest

import numpy as np

import jittor as jt
from jittor import nn


def _params(layer):
    """The module's own weights, in a fixed order."""
    return [(name, p) for name, p in sorted(layer.named_parameters())]


def _run(layer, x_np, h_np, c_np, use_cuda):
    """Forward + backward of `layer` on one backend; returns numpy arrays."""
    with jt.flag_scope(use_cuda=use_cuda):
        x = jt.array(x_np)
        h = jt.array(h_np)
        if c_np is None:
            out, hidden = layer(x, h)
            hiddens = [hidden]
        else:
            c = jt.array(c_np)
            out, (hn, cn) = layer(x, (h, c))
            hiddens = [hn, cn]
        # A fixed, non-uniform cotangent: summing the output would hide any
        # error that cancels across the sequence.
        seed = jt.array(
            np.linspace(-1.0, 1.0, int(np.prod(out.shape)))
            .reshape(out.shape).astype("float32"))
        loss = (out * seed).sum()
        names = [n for n, _ in _params(layer)]
        grads = jt.grad(loss, [x] + [p for _, p in _params(layer)])
        wanted = [out] + hiddens + grads
        got = jt.fetch_sync(list(wanted))
    return names, got


@_test_preserve_policy(jt, 'float32_cudnn_precision')
@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
class TestCudnnRnnMatchesTheRecurrence(unittest.TestCase):
    SEQ, BATCH, INPUT, HIDDEN = 5, 3, 4, 6

    def setUp(self):
        # A parity check at 5e-6 needs true float32 on the cuDNN side: the
        # default lets cuDNN use tf32, as torch's does, which is 1e-4 out.
        from contextlib import ExitStack as _TestPolicyStack
        stack = _TestPolicyStack()
        self.addCleanup(stack.close)
        stack.enter_context(jt.runtime.scope(float32_cudnn_precision="highest"))

    def _check(self, cls, mode, **kw):
        rng = np.random.RandomState(0)
        num_layers = kw.get("num_layers", 1)
        dirs = 2 if kw.get("bidirectional", False) else 1
        layer = cls(self.INPUT, self.HIDDEN, **kw)
        x = rng.randn(self.SEQ, self.BATCH, self.INPUT).astype("float32")
        h = rng.randn(num_layers * dirs, self.BATCH, self.HIDDEN).astype("float32")
        c = (rng.randn(num_layers * dirs, self.BATCH, self.HIDDEN).astype("float32")
             if mode == "lstm" else None)

        names, want = _run(layer, x, h, c, use_cuda=0)
        _, got = _run(layer, x, h, c, use_cuda=1)

        labels = ["output"] + (["h_n", "c_n"] if mode == "lstm" else ["h_n"])
        labels += ["d_input"] + ["d_" + n for n in names]
        self.assertEqual(len(labels), len(want))
        for label, a, b in zip(labels, got, want):
            scale = max(1.0, float(np.abs(b).max()))
            err = float(np.abs(a - b).max()) / scale
            self.assertLess(
                err, 5e-6,
                "%s mismatch %.3g between cuDNN and the recurrence (%s %s)"
                % (label, err, mode, kw))

    def test_rnn_tanh(self):
        self._check(nn.RNN, "rnn", nonlinearity="tanh")

    def test_rnn_relu(self):
        self._check(nn.RNN, "rnn", nonlinearity="relu")

    def test_lstm(self):
        self._check(nn.LSTM, "lstm")

    def test_gru(self):
        self._check(nn.GRU, "gru")

    # ---- the shapes that change the weight-space layout -----------------
    def test_lstm_multilayer(self):
        self._check(nn.LSTM, "lstm", num_layers=2)

    def test_lstm_bidirectional(self):
        self._check(nn.LSTM, "lstm", bidirectional=True)

    def test_gru_multilayer_bidirectional(self):
        self._check(nn.GRU, "gru", num_layers=2, bidirectional=True)

    def test_user_stream_isolated_from_delayed_default_stream(self):
        """cuDNN RNN seq-lengths H2D and dw zero-init must run on the active user stream."""
        from jittor._runtime.backend_libraries import get_library_ops

        device = jt.current_device()
        cudnn_ops = get_library_ops("cudnn")

        def _delay_ptds(clocks):
            jt.code(
                (1,),
                "int32",
                [],
                cuda_header="""
__global__ static void jt_rnn_ptds_delay(int* out, unsigned long long clocks) {
    unsigned long long start = clock64();
    unsigned long long now = start;
    while (now - start < clocks) { now = clock64(); }
    out[0] = static_cast<int>(now - start);
}
""",
                cuda_src="""
    jt_rnn_ptds_delay<<<1, 1, 0, cudaStreamPerThread>>>(
        out0_p, static_cast<unsigned long long>(data["clocks"]));
""",
                data={"clocks": float(int(clocks))},
            ).sync(device_sync=False)

        with jt.flag_scope(use_cuda=1):
            _delay_ptds(1000)
            jt.sync_all(True)

        for cls, mode in ((nn.LSTM, "lstm"), (nn.GRU, "gru")):
            with self.subTest(mode=mode):
                rng = np.random.RandomState(42)
                seq, batch, isize, hidden = 6, 4, 8, 12
                layer = cls(isize, hidden, num_layers=1)
                x_np = rng.randn(seq, batch, isize).astype("float32")
                h_np = rng.randn(1, batch, hidden).astype("float32")
                c_np = rng.randn(1, batch, hidden).astype("float32") if mode == "lstm" else None
                dy_np = rng.randn(seq, batch, hidden).astype("float32")
                dhy_np = rng.randn(1, batch, hidden).astype("float32")
                dcy_np = rng.randn(1, batch, hidden).astype("float32") if mode == "lstm" else None

                def _run_direct_cudnn_ops(x_v, h_v, c_v, w_v, dy_v, dhy_v, dcy_v):
                    if mode == "lstm":
                        y, hy, cy, reserve = cudnn_ops.cudnn_rnn(
                            x_v, h_v, c_v, w_v, "lstm",
                            isize, hidden, 1, 0, 0.0, True, False, True,
                        )
                        dx, dhx, dcx, dw = cudnn_ops.cudnn_rnn_backward_x(
                            x_v, h_v, c_v, y, dy_v, dhy_v, dcy_v, w_v, reserve,
                            "lstm", isize, hidden, 1, 0, 0.0, True, False,
                        )
                        outs = [y, hy, cy, dx, dhx, dcx, dw]
                    else:
                        y, hy, reserve = cudnn_ops.cudnn_rnn(
                            x_v, h_v, w_v, "gru",
                            isize, hidden, 1, 0, 0.0, True, False, True,
                        )
                        dx, dhx, dw = cudnn_ops.cudnn_rnn_backward_x(
                            x_v, h_v, y, dy_v, dhy_v, w_v, reserve,
                            "gru", isize, hidden, 1, 0, 0.0, True, False,
                        )
                        outs = [y, hy, dx, dhx, dw]
                    jt.sync(outs, device_sync=False)
                    return outs

                # Pre-materialize all inputs and compute default-stream reference
                # so the timed user-stream window executes ONLY allowlisted
                # cudnn_rnn + cudnn_rnn_backward_x ops (no fused/reduce PTDS relay).
                with jt.flag_scope(use_cuda=1):
                    x_v = jt.array(x_np)
                    h_v = jt.array(h_np)
                    c_v = jt.array(c_np) if c_np is not None else None
                    w_v = layer._cudnn_flatten_weights(mode).stop_grad()
                    dy_v = jt.array(dy_np)
                    dhy_v = jt.array(dhy_np)
                    dcy_v = jt.array(dcy_np) if dcy_np is not None else None
                    pre_vars = [v for v in (x_v, h_v, c_v, w_v, dy_v, dhy_v, dcy_v) if v is not None]
                    jt.sync(pre_vars, device_sync=True)
                    ref_vars = _run_direct_cudnn_ops(x_v, h_v, c_v, w_v, dy_v, dhy_v, dcy_v)
                    jt.sync_all(True)
                    want = [v.numpy() for v in ref_vars]

                previous = jt.core._cuda_user_stream_get_current(device)
                s = jt.core._cuda_user_stream_create(device)
                try:
                    with jt.flag_scope(use_cuda=1):
                        # Warm up direct cuDNN RNN forward+backward on `s` first.
                        jt.core._cuda_user_stream_set_current(device, s)
                        _ = _run_direct_cudnn_ops(x_v, h_v, c_v, w_v, dy_v, dhy_v, dcy_v)
                        jt.core._cuda_user_stream_synchronize(device, s)
                        jt.core._cuda_user_stream_set_current(device, 0)
                        jt.sync_all(True)

                        # Delay default PTDS stream; verify it is genuinely pending
                        # before launching cuDNN RNN forward+backward on `s`, and
                        # still pending immediately after `s` completes.
                        _delay_ptds(550000000)
                        ptds_pending_before = not jt.core._cuda_user_stream_query(device, 0)
                        jt.core._cuda_user_stream_set_current(device, s)
                        wanted = _run_direct_cudnn_ops(x_v, h_v, c_v, w_v, dy_v, dhy_v, dcy_v)
                        jt.core._cuda_user_stream_synchronize(device, s)
                        ptds_pending_after = not jt.core._cuda_user_stream_query(device, 0)
                        jt.core._cuda_user_stream_set_current(device, previous)
                        jt.sync_all(True)
                        got = [v.numpy() for v in wanted]
                finally:
                    jt.core._cuda_user_stream_set_current(device, previous)
                    jt.sync_all(True)
                    jt.core._cuda_user_stream_destroy(device, s)

                self.assertTrue(
                    ptds_pending_before,
                    "PTDS delay finished before user-stream launch (mode=%s)" % mode)
                self.assertTrue(
                    ptds_pending_after,
                    "PTDS delay drained before user stream finished (mode=%s)" % mode)
                self.assertEqual(len(got), len(want))
                for idx, (a, b) in enumerate(zip(got, want)):
                    scale = max(1.0, float(np.abs(b).max()))
                    err = float(np.abs(a - b).max()) / scale
                    self.assertLess(
                        err, 5e-6,
                        "output/grad #%d diverged on user stream (err=%.3g, mode=%s)"
                        % (idx, err, mode))

    def test_rnn_no_bias(self):
        """Bias off changes which offsets the flat weight uses."""
        self._check(nn.RNN, "rnn", nonlinearity="tanh", bias=False)


@_test_preserve_policy(jt, 'float32_cudnn_precision', 'cuda_allow_cudnn_tf32')
@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No CUDA found")
class TestRnnFollowsTheFloat32Policy(unittest.TestCase):
    """`float32_cudnn_precision` reaches the RNN, and it is measurable.

    The RNN set no math type for float32, so it got cuDNN's default -- which
    on Ampere and later *allows tf32*. An fp32 LSTM ran at tf32 whatever
    ``cuda_allow_cudnn_tf32`` said, and nothing could turn it off.

    Unlike the convolution side, where permitting tensor-op numerics only
    makes those engines eligible and cuDNN may still pick FMA, here the
    permission changes the answer by three orders of magnitude. So this is
    asserted on the numbers rather than on a log line: the tier has to be
    *worse* at ``medium`` than at ``highest``, which is the only way to tell
    "tf32 was allowed" from "tf32 was never asked about".
    """

    def setUp(self):
        from contextlib import ExitStack as _TestPolicyStack
        _test_policy_stack = _TestPolicyStack()
        self.addCleanup(_test_policy_stack.close)
        self._saved = (jt.introspection.policy.runtime.float32_cudnn_precision,
                       jt.introspection.policy.runtime.cuda_allow_cudnn_tf32)
        _test_policy_stack.enter_context(jt.runtime.scope(cuda_allow_cudnn_tf32=0))

    def tearDown(self):
        jt.sync_all()
        pass  # fixture cleanup restores the captured runtime policy

    def _error_against_float64(self, tier):
        from contextlib import ExitStack as _TestPolicyStack
        with _TestPolicyStack() as _test_policy_stack:
            rng = np.random.RandomState(0)
            seq, batch, isize, hidden = 5, 3, 4, 6
            layer = nn.LSTM(isize, hidden)
            x = rng.randn(seq, batch, isize).astype("float32")
            h = rng.randn(1, batch, hidden).astype("float32")
            c = rng.randn(1, batch, hidden).astype("float32")

            # float64 reference, on the CPU recurrence.
            saved = [(n, p.numpy()) for n, p in _params(layer)]
            with jt.flag_scope(use_cuda=0):
                for _, p in _params(layer):
                    p.assign(p.float64())
                xr, hr, cr = (jt.array(v.astype("float64")) for v in (x, h, c))
                out, _ = layer(xr, (hr, cr))
                seed = jt.array(np.linspace(-1.0, 1.0, int(np.prod(out.shape)))
                                .reshape(out.shape).astype("float64"))
                gref = jt.grad((out * seed).sum(),
                               [p for _, p in _params(layer)])
                ref = jt.fetch_sync(list(gref))
            for (name, value), (_, p) in zip(saved, _params(layer)):
                p.assign(jt.array(value))

            _test_policy_stack.enter_context(jt.runtime.scope(float32_cudnn_precision=tier))
            _, got = _run(layer, x, h, c, use_cuda=1)
            # skip output/h_n/c_n/d_input; compare the weight gradients
            got_grads = got[4:]
            return max(float(np.abs(a - b).max()) / max(1.0, float(np.abs(b).max()))
                       for a, b in zip(got_grads, ref))

    def test_highest_is_true_float32_and_medium_is_not(self):
        highest = self._error_against_float64("highest")
        medium = self._error_against_float64("medium")
        # Measured on sm_89 / cuDNN 8.9.7: highest 1.1e-07, medium 2.3e-04.
        self.assertLess(highest, 1e-6,
                        "highest is not true float32: %.3g" % highest)
        self.assertGreater(
            medium, highest * 20,
            "medium (%.3g) is no worse than highest (%.3g): the precision "
            "policy is not reaching the RNN descriptor" % (medium, highest))


if __name__ == "__main__":
    unittest.main()
