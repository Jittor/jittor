"""Regression tests for py_fast_arithmetic_views const_buf UAF and capture scalar folding."""

import unittest

import jittor as jt
import numpy as np
import torch

from _helpers.child_process import run_python_child


_HAS_CUDA = torch.cuda.is_available() and bool(getattr(jt.compiler, "is_cuda", False))


def _graph_contains_var(root, target_ptr):
    seen = set()
    stack = [root]
    while stack:
        cur = stack.pop()
        cid = getattr(cur, "var_ptr", None)
        if cid is None or cid in seen:
            continue
        seen.add(cid)
        if cid == target_ptr:
            return True
        if cur.location() == "none":
            for inp in cur._inputs():
                stack.append(inp)
    return False


class TestFastBinaryUafAndCapture(unittest.TestCase):
    @unittest.skipUnless(_HAS_CUDA, "CUDA required")
    def test_const_buf_fallback_does_not_uaf_in_child(self):
        code = """
import jittor as jt
import torch

with torch.no_grad(), jt.flag_scope(cuda_kernel_math="strict"):
    for i in range(24):
        # Case 1: finished _kept tensor + pending 1-element constant tensor.
        a_kept = torch.tensor([4.0 + i], dtype=torch.float32, device="cuda")
        a_kept.sync()
        a_kept._mark_kept()
        b_pending = torch.full((1,), 1.5, dtype=torch.float32, device="cuda")
        assert b_pending.location() == "none"
        out_kept = a_kept + b_pending
        out_kept_r = b_pending + a_kept
        assert abs(float(out_kept.item()) - (5.5 + i)) < 1e-5, float(out_kept.item())
        assert abs(float(out_kept_r.item()) - (5.5 + i)) < 1e-5, float(out_kept_r.item())
        a_kept._release_kept()

        # Case 2: ambient CPU tensor placement disagrees with CUDA operands.
        a = torch.tensor([3.5 + i], dtype=torch.float32, device="cuda")
        a.sync()
        b = torch.full((1,), 2.25, dtype=torch.float32, device="cuda")
        assert b.location() == "none"
        tok = jt.core._set_tensor_placement(0, 0)
        try:
            out_add = a + b
            out_radd = b + a
            out_sub = a - b
            out_mul = a * b
        finally:
            jt.core._reset_tensor_placement(tok)
        assert abs(float(out_add.item()) - (5.75 + i)) < 1e-5, float(out_add.item())
        assert abs(float(out_radd.item()) - (5.75 + i)) < 1e-5, float(out_radd.item())
        assert abs(float(out_sub.item()) - (1.25 + i)) < 1e-5, float(out_sub.item())
        assert abs(float(out_mul.item()) - ((3.5 + i) * 2.25)) < 1e-4, float(out_mul.item())

    # Case 3: deterministic post-allocation decline. Inside a jt.fetch callback
    # drained by sync_all(True), ExecutorEntryScope is held on the current thread
    # (entry_depth == 1). FastEagerCudaScope re-enters recursively and allocates
    # const_buf, then try_eager_cuda_code declines deterministically via
    # TryExecutorEntryScope (!entry_depth). const_buf is destroyed before
    # make_eager_binary(a, b, op) runs and returns a lazy pending Var.
    a_cb = torch.tensor([6.0], dtype=torch.float32, device="cuda")
    a_cb.sync()
    captured = []
    cb_errors = []

    def _inside_executor(_arr):
        try:
            with torch.no_grad(), jt.flag_scope(cuda_kernel_math="strict"):
                for k in range(8):
                    b_cb = torch.full((1,), 1.25 + 0.5 * k, dtype=torch.float32, device="cuda")
                    assert b_cb.location() == "none"
                    out1 = a_cb + b_cb
                    out2 = b_cb + a_cb
                    # Pending location proves try_eager_cuda_code declined after
                    # const_buf materialization and took the make_eager_binary fallback.
                    assert out1.location() == "none", out1.location()
                    assert out2.location() == "none", out2.location()
                    captured.append((out1, out2, 7.25 + 0.5 * k))
        except Exception as exc:
            cb_errors.append(exc)

    trigger = torch.ones((1,), dtype=torch.float32, device="cuda")
    jt.fetch(trigger, _inside_executor)
    jt.sync_all(True)
    assert not cb_errors, cb_errors
    assert len(captured) == 8, len(captured)
    for out1, out2, expected in captured:
        assert abs(float(out1.item()) - expected) < 1e-4, (float(out1.item()), expected)
        assert abs(float(out2.item()) - expected) < 1e-4, (float(out2.item()), expected)

print("CP1A_OK", flush=True)
"""
        proc = run_python_child(
            ["-c", code],
            timeout=120,
            crash_isolated=True,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"child exited with {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("CP1A_OK", proc.stdout)

    @unittest.skipUnless(_HAS_CUDA, "CUDA required")
    def test_host_const_scalar_fold_skipped_under_keep_graph(self):
        x = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32, device="cuda")
        s = torch.tensor(5.0, dtype=torch.float32, device="cpu")
        x.sync()
        s.sync()
        with torch.no_grad(), jt.flag_scope(keep_graph=2):
            y = jt.core._fast_binary(x, s, 4)  # B_MUL
            self.assertTrue(_graph_contains_var(y, s.var_ptr))
            s.fill_(7.0)
            s.sync()
            got = y.detach().cpu().numpy()
        self.assertEqual([float(v) for v in got], [14.0, 21.0, 28.0])

    @unittest.skipUnless(_HAS_CUDA, "CUDA required")
    def test_host_const_scalar_fold_respects_control_deps_foreign_and_exported(self):
        x = torch.tensor([2.0, 4.0], dtype=torch.float32, device="cuda")

        # 1. Control dependency on pending CPU 0-D scalar must remain reachable in y._inputs().
        dep_var = jt.array([1.0]).float32()
        s_dep = torch.tensor(3.0, dtype=torch.float32, device="cpu")
        s_dep._add_dependency([dep_var])
        with torch.no_grad():
            y_dep = jt.core._fast_binary(x, s_dep, 4)
        self.assertTrue(_graph_contains_var(y_dep, dep_var.var_ptr))
        self.assertEqual([float(v) for v in y_dep.cpu().numpy()], [6.0, 12.0])

        # 2. Writable CPU ForeignAllocator (DLPack) 0-D scalar must not be folded.
        np_s = np.array(5.0, dtype=np.float32)
        s_foreign = jt.from_dlpack(np_s)
        s_foreign_t = torch.as_tensor(s_foreign)
        with torch.no_grad():
            y_foreign = jt.core._fast_binary(x, s_foreign_t, 4)
        self.assertTrue(_graph_contains_var(y_foreign, s_foreign_t.var_ptr))
        np_s[...] = 9.0
        self.assertEqual([float(v) for v in y_foreign.cpu().numpy()], [18.0, 36.0])

        # 3. Exported (externally_visible) finished CPU 0-D scalar must not be folded.
        s_exp = torch.tensor(5.0, dtype=torch.float32, device="cpu")
        s_exp.sync()
        cap = s_exp.__dlpack__()
        with torch.no_grad():
            y_exp = jt.core._fast_binary(x, s_exp, 4)
        self.assertTrue(_graph_contains_var(y_exp, s_exp.var_ptr))
        del cap
        self.assertEqual([float(v) for v in y_exp.cpu().numpy()], [10.0, 20.0])

        # 4. Normal non-capture folding still evaluates accurately.
        s_norm = torch.sqrt(torch.tensor(64.0, dtype=torch.float32, device="cpu") * 3.0)
        with torch.no_grad():
            y_norm = jt.core._fast_binary(x, s_norm, 4)
        self.assertFalse(_graph_contains_var(y_norm, s_norm.var_ptr))
        expected = [2.0 * (192.0 ** 0.5), 4.0 * (192.0 ** 0.5)]
        got = [float(v) for v in y_norm.cpu().numpy()]
        for g, e in zip(got, expected):
            self.assertAlmostEqual(g, e, places=4)


if __name__ == "__main__":
    unittest.main()
