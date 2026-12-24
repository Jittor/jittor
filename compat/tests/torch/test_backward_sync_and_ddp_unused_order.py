"""Regression tests for backward forward-sync error propagation and DDP unused-state ordering."""

import types
import unittest

import numpy as np

import jittor as jt
import torch
import torch.nn as nn

from _helpers.child_process import run_child_script
from jittor import distributed as jt_dist
from jittor.compat import diagnostics as compat_diag
from jittor.compat.torch.installers import tensor as tensor_pkg
from jittor.compat.torch.installers.tensor import distributed as dist_mod


class _CustomSyncTensor(torch.Tensor):
    def sync(self):
        return self


_CUDA_OOB_BACKWARD_SCRIPT = r"""
import torch
from jittor.compat import diagnostics as compat_diag

assert torch.cuda.is_available()
x = torch.randn(4, device="cuda", requires_grad=True)
idx = torch.tensor([99], device="cuda", dtype=torch.int64)
loss = x[idx].sum()
compat_diag.clear()
try:
    loss.backward()
except IndexError:
    assert compat_diag.records("_backward: self.sync()") == [], compat_diag.records()
    print("CUDA_OOB_BACKWARD_OK")
else:
    raise AssertionError("expected IndexError from lazy CUDA OOB forward in backward()")
"""


class TestBackwardSyncPropagation(unittest.TestCase):
    def test_backward_propagates_lazy_forward_index_error(self):
        x = torch.randn(4, device="cpu", requires_grad=True)
        idx = torch.tensor([99], device="cpu", dtype=torch.int64)
        loss = x[idx].sum()
        compat_diag.clear()
        with self.assertRaises(IndexError):
            loss.backward()
        self.assertEqual(compat_diag.records("_backward: self.sync()"), [])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_backward_propagates_lazy_forward_index_error_on_cuda(self):
        # Run in an isolated child process because a device-side OOB index trap
        # leaves the CUDA context with a sticky launch failure.
        completed = run_child_script(
            _CUDA_OOB_BACKWARD_SCRIPT,
            crash_isolated=True,
            text=True,
            merge_stderr=True,
            name="cuda_oob_backward",
        )
        self.assertEqual(completed.returncode, 0, completed.stdout[-3000:])
        self.assertIn("CUDA_OOB_BACKWARD_OK", completed.stdout)

    def test_backward_propagates_lazy_forward_runtime_error(self):
        def _fail_forward(np_mod, data):
            raise RuntimeError("injected lazy forward failure")

        x = torch.randn(4, device="cpu", requires_grad=True)
        bad = jt.numpy_code(
            (4,), "float32", [x], _fail_forward, [lambda np_mod, data: None]
        )
        loss = bad.sum()
        compat_diag.clear()
        with self.assertRaisesRegex(RuntimeError, "injected lazy forward failure"):
            loss.backward()
        self.assertEqual(compat_diag.records("_backward: self.sync()"), [])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_backward_propagates_lazy_forward_runtime_error_on_cuda(self):
        def _fail_forward(np_mod, data):
            raise RuntimeError("injected cuda-path lazy forward failure")

        x = torch.randn(4, device="cuda", requires_grad=True)
        bad = jt.numpy_code(
            (4,), "float32", [x.cpu()], _fail_forward, [lambda np_mod, data: None]
        ).cuda()
        loss = (bad * x).sum()
        compat_diag.clear()
        with self.assertRaisesRegex(RuntimeError, "injected cuda-path lazy forward failure"):
            loss.backward()
        self.assertEqual(compat_diag.records("_backward: self.sync()"), [])

    def test_custom_tensor_subclass_with_zero_arg_sync_works_in_backward(self):
        base = torch.tensor([2.0], device="cpu", requires_grad=True)
        sub1 = torch.Tensor._make_subclass(_CustomSyncTensor, base.detach(), requires_grad=True)
        loss1 = sub1.sum()
        loss1.backward()
        np.testing.assert_allclose(sub1.grad.cpu().numpy(), [1.0], atol=1e-6)

        x = torch.tensor([3.0], device="cpu", requires_grad=True)
        sub2 = (x * x).as_subclass(_CustomSyncTensor)
        sub2.sum().backward()
        np.testing.assert_allclose(x.grad.cpu().numpy(), [6.0], atol=1e-6)

    def test_meta_tensor_backward_still_skips_sync(self):
        x = torch.empty((2, 3), device="meta", requires_grad=True)
        loss = (x * 2.0).sum()
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertEqual(tuple(x.grad.shape), (2, 3))
        self.assertTrue(getattr(x.grad, "_is_meta", False))


class TestDDPUnusedStateOrdering(unittest.TestCase):
    def test_unused_states_sorted_by_instance_ordinal_regardless_of_leaf_order(self):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        params = [nn.Parameter(torch.ones(2, device=dev)) for _ in range(3)]
        states = [
            types.SimpleNamespace(
                instance_ordinal=idx,
                sync_enabled=True,
                world_size=2,
                find_unused_parameters=True,
                parameters=(params[idx],),
                process_group=None,
            )
            for idx in range(3)
        ]
        for p, st in zip(params, states):
            object.__setattr__(p, "_jittor_ddp_state", st)

        seen_orders = []
        orig_ws = tensor_pkg._collectives._world_size
        orig_unused = dist_mod._ddp_all_reduce_unused_state
        try:
            tensor_pkg._collectives._world_size = lambda: 2
            dist_mod._ddp_all_reduce_unused_state = (
                lambda owner, st: seen_orders[-1].append(st.instance_ordinal)
            )
            for perm in ([2, 0, 1], [1, 2, 0], [2, 1, 0], [0, 1, 2]):
                seen_orders.append([])
                dist_mod._ddp_all_reduce_grads([params[i] for i in perm])
        finally:
            tensor_pkg._collectives._world_size = orig_ws
            dist_mod._ddp_all_reduce_unused_state = orig_unused

        for order in seen_orders:
            self.assertEqual(order, [0, 1, 2])

    def test_unused_states_handle_missing_or_none_ordinal(self):
        p_ord0 = nn.Parameter(torch.ones(2, device="cpu"))
        p_ord1 = nn.Parameter(torch.ones(2, device="cpu"))
        p_none = nn.Parameter(torch.ones(2, device="cpu"))
        p_missing = nn.Parameter(torch.ones(2, device="cpu"))

        s_ord0 = types.SimpleNamespace(
            tag="ord0", instance_ordinal=0, sync_enabled=True, world_size=2,
            find_unused_parameters=True, parameters=(p_ord0,), process_group=None,
        )
        s_ord1 = types.SimpleNamespace(
            tag="ord1", instance_ordinal=1, sync_enabled=True, world_size=2,
            find_unused_parameters=True, parameters=(p_ord1,), process_group=None,
        )
        s_none = types.SimpleNamespace(
            tag="none", instance_ordinal=None, sync_enabled=True, world_size=2,
            find_unused_parameters=True, parameters=(p_none,), process_group=None,
        )
        s_missing = types.SimpleNamespace(
            tag="missing", sync_enabled=True, world_size=2,
            find_unused_parameters=True, parameters=(p_missing,), process_group=None,
        )
        for p, st in ((p_ord0, s_ord0), (p_ord1, s_ord1), (p_none, s_none), (p_missing, s_missing)):
            object.__setattr__(p, "_jittor_ddp_state", st)

        seen = []
        orig_ws = tensor_pkg._collectives._world_size
        orig_unused = dist_mod._ddp_all_reduce_unused_state
        try:
            tensor_pkg._collectives._world_size = lambda: 2
            dist_mod._ddp_all_reduce_unused_state = lambda owner, st: seen.append(st.tag)
            dist_mod._ddp_all_reduce_grads([p_missing, p_ord1, p_none, p_ord0])
        finally:
            tensor_pkg._collectives._world_size = orig_ws
            dist_mod._ddp_all_reduce_unused_state = orig_unused

        self.assertEqual(seen, ["ord0", "ord1", "missing", "none"])

    def test_lazy_execution_order_across_unused_and_pending_states_even_under_reverse_consumption(self):
        # Verify actual Jittor lazy collective execution order (not just Python
        # invocation order) stays fixed across two unused-enabled wrappers and
        # across an unused-enabled + ordinary wrapper even when gradients are
        # materialized in reverse order.
        for second_unused in (True, False):
            with self.subTest(second_unused=second_unused):
                m0 = nn.Linear(2, 1, bias=False)
                m1 = nn.Linear(2, 1, bias=False)
                d0 = nn.parallel.DistributedDataParallel(m0, find_unused_parameters=True)
                d1 = nn.parallel.DistributedDataParallel(m1, find_unused_parameters=second_unused)
                self.assertLess(
                    d0._jittor_ddp_state.instance_ordinal,
                    d1._jittor_ddp_state.instance_ordinal,
                )

                # Attach local gradients directly.
                g0 = jt.array([[1.0, 2.0]], dtype="float32").cpu().stop_grad()
                g1 = jt.array([[3.0, 4.0]], dtype="float32").cpu().stop_grad()
                object.__setattr__(m0.weight, "_torch_grad", g0)
                object.__setattr__(m1.weight, "_torch_grad", g1)

                exec_log = []
                state_tags = {
                    id(d0._jittor_ddp_state): "state0",
                    id(d1._jittor_ddp_state): "state1",
                }

                def _make_lazy_reduce(tag):
                    def _cb(np_mod, data):
                        exec_log.append(tag)
                        data["outputs"][0][:] = data["inputs"][0]
                    return _cb

                def _fake_reduce_one(owner, contrib, st):
                    tag = state_tags[id(st)]
                    return jt.numpy_code(
                        contrib.shape,
                        contrib.dtype,
                        [contrib],
                        _make_lazy_reduce(tag),
                    )

                def _fake_mask_all_reduce(var, op="sum", group=None):
                    return jt.numpy_code(
                        var.shape,
                        var.dtype,
                        [var],
                        _make_lazy_reduce("mask"),
                    )

                orig_ws = tensor_pkg._collectives._world_size
                orig_reduce_one = dist_mod._ddp_all_reduce_one
                orig_dist_ar = jt_dist.all_reduce
                orig_ws0 = d0._jittor_ddp_state.world_size
                orig_ws1 = d1._jittor_ddp_state.world_size
                try:
                    tensor_pkg._collectives._world_size = lambda: 2
                    d0._jittor_ddp_state.world_size = 2
                    d1._jittor_ddp_state.world_size = 2
                    dist_mod._ddp_all_reduce_one = _fake_reduce_one
                    jt_dist.all_reduce = _fake_mask_all_reduce
                    # Pass leaves in reversed order (m1 before m0).
                    dist_mod._ddp_all_reduce_grads([m1.weight, m0.weight])
                finally:
                    d0._jittor_ddp_state.world_size = orig_ws0
                    d1._jittor_ddp_state.world_size = orig_ws1
                    tensor_pkg._collectives._world_size = orig_ws
                    dist_mod._ddp_all_reduce_one = orig_reduce_one
                    jt_dist.all_reduce = orig_dist_ar

                # Consume m1's gradient FIRST (reverse order): dependency chain
                # must force state0's collective to execute BEFORE state1's!
                _ = m1.weight.grad.numpy()
                _ = m0.weight.grad.numpy()
                state_events = [e for e in exec_log if e in ("state0", "state1")]
                self.assertEqual(state_events, ["state0", "state1"], exec_log)


if __name__ == "__main__":
    unittest.main()
