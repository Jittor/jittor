"""Regression tests for PR #18673 P0/P1 fixes.

Covers:
1. Fused Linear+CE never silently disconnects ``logits`` from autograd
   (``jt.grad(loss, logits)``, ``torch.autograd.grad(loss, [x, w, logits])``,
   ``logits.retain_grad()``, post-call hooks) and exposes an explicit opt-in
   ``jittor.kernels.fused_linear_cross_entropy`` API.
2. Accurate ACL detection (no deprecated ``jt.flags.use_acl`` alias leakage
   onto CUDA for FSDP2 policies, staging, or ``jt.diagonal``).
3. Multi-node-safe HCCL rootinfo rendezvous path resolution.
"""

import os
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import pytest
import jittor as jt
import torch
import torch.nn.functional as F


class _DictStore:
    def __init__(self):
        self._data = {}

    def set(self, key, value):
        self._data[key] = value.encode("utf-8") if isinstance(value, str) else value

    def get(self, key):
        return self._data[key]


def _unfused_ce_reference(x_np, w_np, t_np, ignore_index=-100):
    logits = x_np @ w_np.T
    logits_shift = logits - logits.max(axis=1, keepdims=True)
    log_probs = logits_shift - np.log(np.exp(logits_shift).sum(axis=1, keepdims=True))
    probs = np.exp(log_probs)
    valid = (t_np >= 0) & (t_np < w_np.shape[0]) & (t_np != ignore_index)
    denom = float(valid.sum())
    loss = -float(log_probs[np.arange(len(t_np))[valid], t_np[valid]].sum()) / denom
    dlogits = probs.copy()
    dlogits[np.arange(len(t_np))[valid], t_np[valid]] -= 1.0
    dlogits[~valid] = 0.0
    dlogits /= denom
    dx = dlogits @ w_np
    dw = dlogits.T @ x_np
    return loss, dlogits, dx, dw


class TestFusedLinearCEAutogradAndAclGuards(unittest.TestCase):
    def _run_logits_autograd_check(self, device):
        rng = np.random.default_rng(42)
        x_np = rng.standard_normal((16, 32)).astype(np.float32) * 0.2
        w_np = rng.standard_normal((64, 32)).astype(np.float32) * 0.2
        t_np = rng.integers(0, 64, size=(16,), dtype=np.int64)
        t_np[0] = -100
        loss_ref, dlogits_ref, dx_ref, dw_ref = _unfused_ce_reference(x_np, w_np, t_np)

        use_cuda = 1 if device == "cuda" else 0
        with jt.flag_scope(use_cuda=use_cuda):
            # 1) Native Jittor jt.grad(loss, [x, w, logits])
            x_jt = jt.array(x_np); x_jt.start_grad()
            w_jt = jt.array(w_np); w_jt.start_grad()
            t_jt = jt.array(t_np)
            logits_jt = jt.matmul(x_jt, w_jt.transpose(0, 1))
            loss_jt = jt.nn.cross_entropy_loss(logits_jt, t_jt, ignore_index=-100)
            g_logits_only = jt.grad(loss_jt, logits_jt, retain_graph=True)
            gx_jt, gw_jt, gl_jt = jt.grad(loss_jt, [x_jt, w_jt, logits_jt])
            np.testing.assert_allclose(float(loss_jt.numpy()), loss_ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(g_logits_only.numpy(), dlogits_ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(gl_jt.numpy(), dlogits_ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(gx_jt.numpy(), dx_ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(gw_jt.numpy(), dw_ref, rtol=1e-4, atol=1e-4)

            # 2) Torch compat torch.autograd.grad(loss, [x, w, logits])
            x_t = torch.tensor(x_np, device=device, requires_grad=True)
            w_t = torch.tensor(w_np, device=device, requires_grad=True)
            t_t = torch.tensor(t_np, device=device, dtype=torch.long)
            logits_t = F.linear(x_t, w_t)
            loss_t = F.cross_entropy(logits_t, t_t, ignore_index=-100)
            (g_logits_t,) = torch.autograd.grad(loss_t, logits_t, retain_graph=True)
            gx_t, gw_t, gl_t = torch.autograd.grad(loss_t, [x_t, w_t, logits_t])
            np.testing.assert_allclose(float(loss_t.detach().cpu().numpy()), loss_ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(g_logits_t.detach().cpu().numpy(), dlogits_ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(gl_t.detach().cpu().numpy(), dlogits_ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(gx_t.detach().cpu().numpy(), dx_ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(gw_t.detach().cpu().numpy(), dw_ref, rtol=1e-4, atol=1e-4)

            # 3) Post-call retain_grad() and register_hook() on logits
            x_h = torch.tensor(x_np, device=device, requires_grad=True)
            w_h = torch.tensor(w_np, device=device, requires_grad=True)
            logits_h = F.linear(x_h, w_h)
            loss_h = F.cross_entropy(logits_h, t_t, ignore_index=-100)
            hook_seen = []
            logits_h.retain_grad()
            logits_h.register_hook(lambda g: hook_seen.append(g.detach().cpu().numpy().copy()))
            loss_h.backward()
            self.assertIsNotNone(logits_h.grad)
            self.assertEqual(len(hook_seen), 1)
            np.testing.assert_allclose(logits_h.grad.detach().cpu().numpy(), dlogits_ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(hook_seen[0], dlogits_ref, rtol=1e-4, atol=1e-4)

            # 4) Explicit opt-in fused_linear_cross_entropy API
            from jittor.kernels import fused_linear_cross_entropy
            x_opt = jt.array(x_np); x_opt.start_grad()
            w_opt = jt.array(w_np); w_opt.start_grad()
            loss_opt = fused_linear_cross_entropy(
                x_opt, w_opt, t_jt, ignore_index=-100, reduction="mean", chunk_size=8
            )
            gx_opt, gw_opt = jt.grad(loss_opt, [x_opt, w_opt])
            np.testing.assert_allclose(float(loss_opt.numpy()), loss_ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(gx_opt.numpy(), dx_ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(gw_opt.numpy(), dw_ref, rtol=1e-4, atol=1e-4)

    def test_logits_autograd_cpu(self):
        self._run_logits_autograd_check("cpu")

    def test_logits_autograd_cuda(self):
        if not (jt.has_cuda and not getattr(jt.compiler, "has_acl", False)):
            self.skipTest("CUDA backend required")
        self._run_logits_autograd_check("cuda")

    def test_acl_cross_entropy_auto_fusion_requires_explicit_opt_in(self):
        """cross_entropy_loss_acl must not bypass logits unless JT_ACL_FUSED_LINEAR_CE=1."""
        from jittor.backends.acl.kernels import neural as acl_neural
        from jittor.backends.acl.kernels.ops import fused_linear_ce as flce

        # Lazy broadcast Vars occupy O(1) bytes while carrying the (4096, 65536) shape.
        fake_logits = jt.zeros((1, 1), dtype="float32").broadcast((4096, 65536))
        fake_target = jt.zeros((1,), dtype="int64").broadcast((4096,))
        fused_calls = []

        def _fake_fused(*args, **kwargs):
            fused_calls.append((args, kwargs))
            return "FUSED_RESULT"

        def _fake_extract(out):
            return ("h_lin", "w_lin", True)

        class _SentinelStop(RuntimeError):
            pass

        acl_neural._LAZY_OPS.pop(("fused_linear_ce", "fused_chunked_linear_ce"), None)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("JT_ACL_FUSED_LINEAR_CE", None)
            with mock.patch.object(flce, "fused_chunked_linear_ce", side_effect=_fake_fused), (
                mock.patch.object(jt.core, "_try_extract_acl_linear_ce_inputs", _fake_extract, create=True)
            ), mock.patch.object(acl_neural, "CrossEntropyLossACL", side_effect=_SentinelStop), (
                mock.patch.object(jt, "logical_and", side_effect=_SentinelStop)
            ):
                with self.assertRaises(_SentinelStop):
                    acl_neural.cross_entropy_loss_acl(fake_logits, fake_target)
            self.assertEqual(fused_calls, [])

            # Explicit opt-in via JT_ACL_FUSED_LINEAR_CE=1 activates fused path.
            acl_neural._LAZY_OPS.pop(("fused_linear_ce", "fused_chunked_linear_ce"), None)
            os.environ["JT_ACL_FUSED_LINEAR_CE"] = "1"
            with mock.patch.object(flce, "fused_chunked_linear_ce", side_effect=_fake_fused), (
                mock.patch.object(jt.core, "_try_extract_acl_linear_ce_inputs", _fake_extract, create=True)
            ):
                res = acl_neural.cross_entropy_loss_acl(fake_logits, fake_target)
            acl_neural._LAZY_OPS.pop(("fused_linear_ce", "fused_chunked_linear_ce"), None)
            self.assertEqual(res, "FUSED_RESULT")
            self.assertEqual(len(fused_calls), 1)

    def test_cuda_does_not_trigger_acl_fsdp2_or_diagonal_branches(self):
        if not (jt.has_cuda and not getattr(jt.compiler, "has_acl", False)):
            self.skipTest("CUDA backend required")
        from jittor._runtime.dispatch import dispatch_context
        from jittor.compat.fsdp2 import common as fsdp_common, shard as fsdp_shard

        with jt.flag_scope(use_cuda=1):
            # Deprecated jt.flags.use_acl aliases use_cuda, but ACL helpers must remain False on CUDA.
            self.assertFalse(fsdp_common._is_acl_active())
            self.assertFalse(fsdp_common._acl_stage_on_device())
            self.assertFalse(fsdp_shard._acl_stage_on_device())
            self.assertFalse(fsdp_common._fsdp2_flat_enabled(2, 128 * 1024 * 1024))

            # Verify jt.diagonal on CUDA stays on CUDA path (never invokes ACL index_select path)
            arr2 = np.arange(12, dtype=np.float32).reshape(3, 4)
            arr3 = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
            x2 = jt.array(arr2)
            x3 = jt.array(arr3)
            self.assertEqual(dispatch_context(x2).backend, "cuda")
            self.assertEqual(dispatch_context(x3).backend, "cuda")

            with mock.patch.object(jt.Var, "index_select", side_effect=AssertionError("CUDA took ACL diagonal branch")), (
                mock.patch("jittor._runtime.dispatch.dispatch_context", side_effect=AssertionError("CUDA diagonal called dispatch_context"))
            ):
                np.testing.assert_array_equal(jt.diagonal(x2, 0, 0, 1).numpy(), np.diagonal(arr2, 0, 0, 1))
                np.testing.assert_array_equal(jt.diagonal(x2, 1, 0, 1).numpy(), np.diagonal(arr2, 1, 0, 1))
                np.testing.assert_array_equal(jt.diagonal(x2, -1, 1, 0).numpy(), np.diagonal(arr2, -1, 1, 0))
                np.testing.assert_array_equal(jt.diagonal(x3, 0, 1, 2).numpy(), np.diagonal(arr3, 0, 1, 2))
                np.testing.assert_array_equal(jt.diagonal(x3, 1, 0, 2).numpy(), np.diagonal(arr3, 1, 0, 2))
                np.testing.assert_array_equal(jt.diagonal(x3, -1, 2, 1).numpy(), np.diagonal(arr3, -1, 2, 1))
                self.assertEqual(tuple(jt.diagonal(x3, 10, 1, 2).shape), (2, 0))

    def test_hccl_rootinfo_path_multinode_and_configurable_dirs(self):
        from jittor.compat.torch.installers.distributed import _resolve_hccl_rootinfo_path

        keys = (
            "JT_HCCL_ROOTINFO_FILE",
            "JITTOR_HCCL_ROOT_INFO_DIR",
            "JITTOR_DIST_RENDEZVOUS_DIR",
            "JITTOR_HCCL_RUN_ID",
            "JITTOR_LAUNCHER_RUN_ID",
            "TORCHELASTIC_RUN_ID",
            "TORCHELASTIC_RESTART_COUNT",
            "SLURM_JOB_ID",
            "SLURM_STEP_ID",
            "SLURM_RESTART_COUNT",
            "LOCAL_WORLD_SIZE",
            "JT_HCCL_LOCAL_WORLD_SIZE",
            "RAY_LOCAL_WORLD_SIZE",
            "LOCAL_RANK",
            "JT_HCCL_LOCAL_RANK",
            "NNODES",
            "NODE_RANK",
            "MASTER_ADDR",
            "MASTER_PORT",
            "TMPDIR",
        )
        with tempfile.TemporaryDirectory() as tmp:
            clean_env = {k: "" for k in keys}
            clean_env["MASTER_ADDR"] = "fd00::1"
            clean_env["MASTER_PORT"] = "29500"
            clean_env["TMPDIR"] = tmp

            # 1) Storeless multi-rank without generation token must fail loudly
            with mock.patch.dict(os.environ, clean_env, clear=False):
                for k in keys:
                    if not clean_env[k]:
                        os.environ.pop(k, None)
                with self.assertRaisesRegex(RuntimeError, "JITTOR_HCCL_RUN_ID"):
                    _resolve_hccl_rootinfo_path(rank=0, world_size=2, store=None)
                explicit_no_gen = os.path.join(tmp, "custom", "root.bin")
                os.environ["JT_HCCL_ROOTINFO_FILE"] = explicit_no_gen
                with self.assertRaisesRegex(RuntimeError, "JITTOR_HCCL_RUN_ID"):
                    _resolve_hccl_rootinfo_path(rank=0, world_size=2, store=None)
                os.environ.pop("JT_HCCL_ROOTINFO_FILE", None)

                # Single-rank (world_size=1) works storeless without a generation token
                single_path = _resolve_hccl_rootinfo_path(rank=0, world_size=1, store=None)
                self.assertEqual(os.path.dirname(single_path), tmp)
                self.assertIn("jittor-hccl-fd00__1-29500", os.path.basename(single_path))

                # With generation token, storeless multi-rank respects TMPDIR & sanitizes IPv6
                os.environ["JITTOR_HCCL_RUN_ID"] = "gen1"
                path = _resolve_hccl_rootinfo_path(rank=0, world_size=8, store=None)
                self.assertEqual(os.path.dirname(path), tmp)
                self.assertIn("jittor-hccl-fd00__1-29500-gen1", os.path.basename(path))
                os.environ.pop("JITTOR_HCCL_RUN_ID", None)

                # With store, rank 0 publishes and rank 1 reads identical path (no gen token needed)
                store = _DictStore()
                p0 = _resolve_hccl_rootinfo_path(rank=0, world_size=8, store=store)
                p1 = _resolve_hccl_rootinfo_path(rank=1, world_size=8, store=store)
                self.assertEqual(p0, p1)
                self.assertEqual(os.path.dirname(p0), tmp)

                # 2) Multi-node without explicit shared dir/file must fail loudly (no /tmp hang)
                os.environ["LOCAL_WORLD_SIZE"] = "8"
                with self.assertRaisesRegex(RuntimeError, "JITTOR_HCCL_ROOT_INFO_DIR"):
                    _resolve_hccl_rootinfo_path(rank=0, world_size=16, store=store)

                # 3) Multi-node with JITTOR_HCCL_ROOT_INFO_DIR succeeds
                shared_dir = os.path.join(tmp, "shared_hccl")
                os.environ["JITTOR_HCCL_ROOT_INFO_DIR"] = shared_dir
                store2 = _DictStore()
                mp0 = _resolve_hccl_rootinfo_path(rank=0, world_size=16, store=store2)
                mp1 = _resolve_hccl_rootinfo_path(rank=9, world_size=16, store=store2)
                self.assertEqual(mp0, mp1)
                self.assertEqual(os.path.dirname(mp0), shared_dir)

                # 4) Multi-node with JITTOR_DIST_RENDEZVOUS_DIR + launch generation succeeds storeless
                os.environ.pop("JITTOR_HCCL_ROOT_INFO_DIR", None)
                shared_dir2 = os.path.join(tmp, "shared_dist")
                os.environ["JITTOR_DIST_RENDEZVOUS_DIR"] = shared_dir2
                os.environ["JITTOR_HCCL_RUN_ID"] = "gen2"
                mp2 = _resolve_hccl_rootinfo_path(rank=0, world_size=16, store=None)
                self.assertEqual(os.path.dirname(mp2), shared_dir2)

                # 5) Explicit JT_HCCL_ROOTINFO_FILE takes highest priority (exact with store, suffixed storeless)
                explicit_file = os.path.join(tmp, "custom", "root.bin")
                os.environ["JT_HCCL_ROOTINFO_FILE"] = explicit_file
                self.assertEqual(
                    _resolve_hccl_rootinfo_path(rank=0, world_size=16, store=None),
                    f"{explicit_file}.gen2",
                )
                os.environ.pop("JITTOR_HCCL_RUN_ID", None)
                self.assertEqual(
                    _resolve_hccl_rootinfo_path(rank=0, world_size=16, store=store2),
                    explicit_file,
                )


    def _run_fp16_loss_scale_and_edge_cases(self, device):
        from jittor._core.dtypes import dtype_name as _dtype_name
        from jittor.kernels import fused_linear_cross_entropy

        rng = np.random.default_rng(123)
        x_np = rng.standard_normal((16, 32)).astype(np.float32) * 0.15
        w_np = rng.standard_normal((64, 32)).astype(np.float32) * 0.15
        t_np = rng.integers(0, 64, size=(16,), dtype=np.int64)
        t_np[1] = -100
        loss_ref, _, dx_ref, dw_ref = _unfused_ce_reference(x_np, w_np, t_np)

        use_cuda = 1 if device == "cuda" else 0
        with jt.flag_scope(use_cuda=use_cuda):
            # P1-1: FP16 inputs + 65536.0 loss scale must keep FP32 loss and finite accurate grads
            x16 = jt.array(x_np).float16(); x16.start_grad()
            w16 = jt.array(w_np).float16(); w16.start_grad()
            t = jt.array(t_np)
            loss = fused_linear_cross_entropy(
                x16, w16, t, ignore_index=-100, reduction="mean", chunk_size=8
            )
            self.assertEqual(_dtype_name(loss.dtype), "float32")
            scaled = loss * 65536.0
            self.assertTrue(np.isfinite(float(scaled.numpy())))
            dx16, dw16 = jt.grad(scaled, [x16, w16])
            dx16_np = dx16.float32().numpy()
            dw16_np = dw16.float32().numpy()
            self.assertTrue(np.all(np.isfinite(dx16_np)))
            self.assertTrue(np.all(np.isfinite(dw16_np)))
            np.testing.assert_allclose(float(loss.numpy()), loss_ref, rtol=5e-3, atol=5e-3)
            np.testing.assert_allclose(dx16_np / 65536.0, dx_ref, rtol=2e-2, atol=2e-3)
            np.testing.assert_allclose(dw16_np / 65536.0, dw_ref, rtol=2e-2, atol=2e-3)

            # P2-1: invalid chunk_size must raise ValueError
            for bad_cs in (0, -4, False, 1.5):
                with self.assertRaises(ValueError):
                    fused_linear_cross_entropy(x16, w16, t, chunk_size=bad_cs)

            # P2-1: empty batch (0, H) must succeed cleanly across all reductions & backward
            h_empty = jt.zeros((0, 32), dtype="float32"); h_empty.start_grad()
            w_f32 = jt.array(w_np); w_f32.start_grad()
            t_empty = jt.zeros((0,), dtype="int64")
            l_none = fused_linear_cross_entropy(h_empty, w_f32, t_empty, reduction="none", chunk_size=8)
            self.assertEqual(tuple(l_none.shape), (0,))
            l_sum = fused_linear_cross_entropy(h_empty, w_f32, t_empty, reduction="sum", chunk_size=8)
            self.assertEqual(float(l_sum.numpy()), 0.0)
            dh_e, dw_e = jt.grad(l_sum, [h_empty, w_f32])
            self.assertEqual(tuple(dh_e.shape), (0, 32))
            self.assertEqual(tuple(dw_e.shape), (64, 32))
            np.testing.assert_array_equal(dw_e.numpy(), np.zeros_like(w_np))
            l_mean = fused_linear_cross_entropy(h_empty, w_f32, t_empty, reduction="mean", chunk_size=8)
            self.assertTrue(np.isnan(float(l_mean.numpy())))

    def test_fused_linear_ce_fp16_loss_scale_and_edge_cases_cpu(self):
        self._run_fp16_loss_scale_and_edge_cases("cpu")

    def test_fused_linear_ce_fp16_loss_scale_and_edge_cases_cuda(self):
        if not (jt.has_cuda and not getattr(jt.compiler, "has_acl", False)):
            self.skipTest("CUDA backend required")
        self._run_fp16_loss_scale_and_edge_cases("cuda")

    def test_hccl_stale_rootinfo_and_restart_generation_handling(self):
        import threading
        from jittor.compat.torch.installers.distributed import (
            _clear_stale_rendezvous,
            _resolve_hccl_rootinfo_path,
            _sync_hccl_rendezvous_ready,
        )

        class _BlockingStore:
            def __init__(self):
                self._cond = threading.Condition()
                self._data = {}

            def set(self, key, value):
                with self._cond:
                    self._data[key] = value.encode("utf-8") if isinstance(value, str) else value
                    self._cond.notify_all()

            def get(self, key):
                with self._cond:
                    while key not in self._data:
                        self._cond.wait(timeout=5.0)
                    return self._data[key]

        gen_keys = (
            "JT_HCCL_ROOTINFO_FILE",
            "JITTOR_HCCL_ROOT_INFO_DIR",
            "JITTOR_DIST_RENDEZVOUS_DIR",
            "JITTOR_HCCL_RUN_ID",
            "JITTOR_LAUNCHER_RUN_ID",
            "TORCHELASTIC_RUN_ID",
            "TORCHELASTIC_RESTART_COUNT",
            "SLURM_JOB_ID",
            "SLURM_STEP_ID",
            "SLURM_RESTART_COUNT",
            "LOCAL_WORLD_SIZE",
            "JT_HCCL_LOCAL_WORLD_SIZE",
            "RAY_LOCAL_WORLD_SIZE",
            "NNODES",
            "NODE_RANK",
            "MASTER_ADDR",
            "MASTER_PORT",
            "TMPDIR",
        )
        with tempfile.TemporaryDirectory() as tmp:
            base = {k: "" for k in gen_keys}
            base["MASTER_ADDR"] = "127.0.0.1"
            base["MASTER_PORT"] = "29501"
            base["TMPDIR"] = tmp

            # 1) Without a store, restart generation tokens isolate interrupted runs
            with mock.patch.dict(os.environ, base, clear=False):
                for k in gen_keys:
                    if not base[k]:
                        os.environ.pop(k, None)
                os.environ["TORCHELASTIC_RUN_ID"] = "runA"
                os.environ["TORCHELASTIC_RESTART_COUNT"] = "0"
                p_r0 = _resolve_hccl_rootinfo_path(0, 2, store=None)
                p_r0_peer = _resolve_hccl_rootinfo_path(1, 2, store=None)
                self.assertEqual(p_r0, p_r0_peer)
                os.environ["TORCHELASTIC_RESTART_COUNT"] = "1"
                p_r1 = _resolve_hccl_rootinfo_path(0, 2, store=None)
                self.assertNotEqual(p_r0, p_r1)
                self.assertIn("runA-restart1", os.path.basename(p_r1))

                # SLURM_JOB_ID fallback when TORCHELASTIC_RUN_ID is unset
                os.environ.pop("TORCHELASTIC_RUN_ID", None)
                os.environ.pop("TORCHELASTIC_RESTART_COUNT", None)
                os.environ["SLURM_JOB_ID"] = "424242"
                p_slurm = _resolve_hccl_rootinfo_path(0, 2, store=None)
                self.assertIn("slurm424242", os.path.basename(p_slurm))

                # JITTOR_HCCL_RUN_ID takes priority over SLURM_JOB_ID
                os.environ["JITTOR_HCCL_RUN_ID"] = "gen99"
                p_custom = _resolve_hccl_rootinfo_path(0, 2, store=None)
                self.assertIn("gen99", os.path.basename(p_custom))

                # 2) Explicit JT_HCCL_ROOTINFO_FILE with stale file on disk + store:
                # rank 1 arriving first must block on _sync_hccl_rendezvous_ready until
                # rank 0 unlinks the stale file and publishes ready.
                stale_file = os.path.join(tmp, "explicit-rootinfo.bin")
                with open(stale_file, "wb") as f:
                    f.write(b"STALE_ROOTINFO")
                os.environ["JT_HCCL_ROOTINFO_FILE"] = stale_file
                store = _BlockingStore()
                peer_observed = []
                peer_started = threading.Event()

                def _rank1():
                    rpath = _resolve_hccl_rootinfo_path(1, 2, store=store)
                    _clear_stale_rendezvous(rpath, 1)
                    peer_started.set()
                    _sync_hccl_rendezvous_ready(store, 1, rpath)
                    peer_observed.append(os.path.exists(rpath))

                t1 = threading.Thread(target=_rank1)
                t1.start()
                self.assertTrue(peer_started.wait(timeout=2.0))
                # Rank 1 arrived while stale file still existed; it must not have returned yet.
                self.assertTrue(os.path.exists(stale_file))
                self.assertEqual(peer_observed, [])

                r0_path = _resolve_hccl_rootinfo_path(0, 2, store=store)
                _clear_stale_rendezvous(r0_path, 0)
                self.assertFalse(os.path.exists(r0_path))
                _sync_hccl_rendezvous_ready(store, 0, r0_path)
                t1.join(timeout=5.0)
                self.assertFalse(t1.is_alive())
                self.assertEqual(peer_observed, [False])

                # 3) Explicit JT_HCCL_ROOTINFO_FILE with store=None across restart0 -> restart1:
                # rank 1 arriving before rank 0 on restart1 must resolve an isolated
                # per-generation file and never see restart0's stale file.
                os.environ.pop("JITTOR_HCCL_RUN_ID", None)
                os.environ.pop("SLURM_JOB_ID", None)
                os.environ["TORCHELASTIC_RUN_ID"] = "expRun"
                os.environ["TORCHELASTIC_RESTART_COUNT"] = "0"
                exp_r0 = _resolve_hccl_rootinfo_path(0, 2, store=None)
                self.assertEqual(exp_r0, f"{stale_file}.expRun-restart0")
                with open(exp_r0, "wb") as f:
                    f.write(b"STALE_RESTART0")
                os.environ["TORCHELASTIC_RESTART_COUNT"] = "1"
                # Rank 1 arrives before rank 0 on restart1:
                exp_r1_peer = _resolve_hccl_rootinfo_path(1, 2, store=None)
                self.assertEqual(exp_r1_peer, f"{stale_file}.expRun-restart1")
                self.assertFalse(os.path.exists(exp_r1_peer))
                # Rank 0 arrives later and resolves the identical isolated path:
                exp_r1_root = _resolve_hccl_rootinfo_path(0, 2, store=None)
                self.assertEqual(exp_r1_root, exp_r1_peer)


if __name__ == "__main__":
    unittest.main()


def test_hccl_restart_count_alone_rejected_without_launch_id(tmp_path, monkeypatch):
    from jittor.compat.torch.installers import distributed as dist_mod
    for key in (
        "JITTOR_HCCL_RUN_ID", "JITTOR_LAUNCHER_RUN_ID", "TORCHELASTIC_RUN_ID",
        "SLURM_JOB_ID", "SLURM_STEP_ID", "SLURM_RESTART_COUNT",
        "TORCHELASTIC_RESTART_COUNT", "JT_HCCL_ROOTINFO_FILE",
        "JITTOR_HCCL_ROOT_INFO_DIR", "JITTOR_DIST_RENDEZVOUS_DIR",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", "0")
    assert dist_mod._hccl_launch_generation() == ""
    # TORCHELASTIC_RESTART_COUNT="0" alone must NOT bypass the launch-ID requirement
    with pytest.raises(RuntimeError, match="generation|store"):
        dist_mod._resolve_hccl_rootinfo_path(rank=1, world_size=2, store=None)
    monkeypatch.setenv("JT_HCCL_ROOTINFO_FILE", str(tmp_path / "root.bin"))
    with pytest.raises(RuntimeError, match="generation|store"):
        dist_mod._resolve_hccl_rootinfo_path(rank=1, world_size=2, store=None)


def test_explicit_gloo_subgroup_closed_on_world_destroy(monkeypatch):
    import torch.distributed as dist
    from jittor.compat.torch.context import get_install_context
    from jittor.compat.torch.installers import distributed as dist_mod
    from jittor.distributed import gloo as gloo_mod
    from jittor.distributed import process_group as pg_mod

    ctx = get_install_context(jt).state["distributed_api"]
    world_group = ctx["world_group"]
    saved_ctx_state = dict(ctx["state"])
    saved_ctx_pg_map = dict(ctx["pg_map"])
    saved_native_state = dict(pg_mod._STATE)
    saved_native_pg_map = dict(pg_mod._STATE["pg_map"])
    saved_destroyed = getattr(world_group, "_compat_destroyed", False)
    saved_destroyed_backend = getattr(world_group, "_compat_destroyed_backend", None)

    created = []

    class _FakeGlooCommunicator:
        def __init__(self, store, rank, world_size, prefix, timeout):
            self.store = store
            self.rank = rank
            self.world_size = world_size
            self.prefix = prefix
            self.timeout = timeout
            self.close_calls = 0
            created.append(self)

        def close(self):
            self.close_calls += 1

    class _DummyStore:
        def close(self):
            pass

    monkeypatch.setattr(gloo_mod, "GlooCommunicator", _FakeGlooCommunicator)
    try:
        for destroy_fn in (dist.destroy_process_group, pg_mod.destroy_process_group):
            created.clear()
            store = _DummyStore()
            world_group._compat_destroyed = False
            world_group._compat_destroyed_backend = None
            ctx["state"]["initialized"] = True
            ctx["state"]["store"] = store
            pg_mod._STATE["initialized"] = True
            pg_mod._STATE["destroyed"] = False
            pg_mod._STATE["backend"] = "hccl"
            pg_mod._STATE["rank"] = 0
            pg_mod._STATE["world_size"] = 2
            pg_mod._STATE["store"] = store
            ctx["pg_map"].clear()
            ctx["pg_map"][world_group] = ("hccl",)
            pg_mod._STATE["pg_map"].clear()
            pg_mod._STATE["pg_map"][pg_mod._WORLD] = ("hccl",)

            subgroup = dist.new_group([0, 1], backend="gloo")
            assert len(created) == 1
            fake_comm = created[0]
            assert subgroup._gloo_comm is fake_comm
            assert subgroup in pg_mod._STATE["pg_map"]
            assert subgroup in ctx["pg_map"]

            destroy_fn()
            assert fake_comm.close_calls == 1
            assert subgroup._gloo_comm is None
            assert subgroup not in pg_mod._STATE["pg_map"]
            if destroy_fn is dist.destroy_process_group:
                assert subgroup not in ctx["pg_map"]
    finally:
        ctx["state"].clear()
        ctx["state"].update(saved_ctx_state)
        ctx["pg_map"].clear()
        ctx["pg_map"].update(saved_ctx_pg_map)
        pg_mod._STATE.clear()
        pg_mod._STATE.update(saved_native_state)
        pg_mod._STATE["pg_map"] = saved_native_pg_map
        world_group._compat_destroyed = saved_destroyed
        world_group._compat_destroyed_backend = saved_destroyed_backend
