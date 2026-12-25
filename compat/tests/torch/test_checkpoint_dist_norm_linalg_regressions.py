"""Regression tests for DDP unused-param grad sync, FSDP2 wrapper checkpoints,
portable OrderedDict metadata, ChainedScheduler resume, scatter_reduce,
activation checkpointing helpers, unbatched InstanceNorm, complex Frobenius
norm, and nearest grid_sample CPU gradients.
"""

from collections import OrderedDict
import io
import math
import unittest

import numpy as np

import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint


_HELPER_LINEAR = None
_HELPER_WEIGHT = None


def _run_module_helper(x):
    return _HELPER_LINEAR(x)


def _block_calling_module_helper(x):
    return _run_module_helper(x)


def _run_bare_var_helper(x):
    return x * _HELPER_WEIGHT


def _block_calling_bare_var_helper(x):
    return _run_bare_var_helper(x)


class _DummyFSDPEntry:
    def __init__(self, name, shard):
        self.name = name
        self.shard = shard
        self.full_param = None


class _DummyFSDPState:
    def __init__(self, entries):
        self.true_fsdp_initialized = True
        self.true_fsdp_params = entries


class _DummyCheckpointWrapper(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self._checkpoint_wrapped_module = inner

    def state_dict(self, *args, **kwargs):
        raw = super().state_dict(*args, **kwargs)
        cleaned = OrderedDict()
        prefix = "_checkpoint_wrapped_module."
        for key, value in raw.items():
            cleaned[key[len(prefix):] if key.startswith(prefix) else key] = value
        return cleaned


def _devices():
    return ("cpu", "cuda") if jt.has_cuda else ("cpu",)


class TestCheckpointDistNormLinalgRegressions(unittest.TestCase):
    def test_ddp_unused_param_publishes_grad_to_sgd_slot(self):
        import types
        from jittor import distributed as jt_dist
        from jittor.compat.torch.installers import tensor as tensor_pkg
        from jittor.compat.torch.installers.tensor import distributed as dist_mod

        p_used = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
        p_unused = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
        opt = torch.optim.SGD([p_used, p_unused], lr=0.1)
        opt.zero_grad(set_to_none=True)

        # Simulate backward touching only p_used locally while p_unused was
        # used on another rank.
        loss = (p_used * 2.0).sum()
        loss.backward()
        self.assertIsNotNone(p_used.grad)
        self.assertIsNone(p_unused.grad)

        orig_all_reduce = jt_dist.all_reduce
        orig_reduce_one = dist_mod._ddp_all_reduce_one
        try:
            # Global usage mask indicates both parameters were used across ranks.
            jt_dist.all_reduce = lambda v, op="sum", group=None: jt.array([1.0, 1.0], dtype="float32")
            # Reduced average gradient across 2 ranks is 1.0 for both heads.
            dist_mod._ddp_all_reduce_one = lambda owner, contrib, state: jt.array([1.0], dtype="float32")
            state = types.SimpleNamespace(
                parameters=[p_used, p_unused],
                process_group=None,
                find_unused_parameters=True,
            )
            dist_mod._ddp_all_reduce_unused_state(tensor_pkg, state)
        finally:
            jt_dist.all_reduce = orig_all_reduce
            dist_mod._ddp_all_reduce_one = orig_reduce_one

        self.assertIsNotNone(p_unused.grad)
        opt.step()
        np.testing.assert_allclose(p_used.detach().cpu().numpy(), [0.9], atol=1e-6)
        np.testing.assert_allclose(p_unused.detach().cpu().numpy(), [0.9], atol=1e-6)

    def test_fsdp2_optimizer_checkpoint_names_strip_checkpoint_wrapper_prefix(self):
        from jittor.compat.fsdp2 import _state_dict as fsdp_sd

        inner = nn.Linear(4, 4, bias=False)
        entry = _DummyFSDPEntry("weight", inner.weight)
        state = _DummyFSDPState([entry])
        inner._fsdp_state = state
        inner._is_fsdp_module = True
        inner.weight._jittor_fsdp2_state = state
        inner.weight._jittor_fsdp2_entry = entry

        wrapped = _DummyCheckpointWrapper(inner)
        names = fsdp_sd._optimizer_checkpoint_parameter_names(wrapped)
        self.assertEqual(names[id(inner.weight)], "weight")
        entries = list(fsdp_sd._checkpoint_entries(wrapped))
        self.assertEqual([name for name, _, _ in entries], ["weight"])

    def test_portable_save_load_preserves_ordered_dict_and_metadata(self):
        class _VersionedModule(nn.Module):
            _version = 2

            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(2, dtype=torch.float32))
                self._register_load_state_dict_pre_hook(self._migrate)

            def _migrate(self, state_dict, prefix, local_metadata, strict, missing, unexpected, errors):
                version = local_metadata.get("version")
                if version == 1 and (prefix + "legacy_weight") in state_dict:
                    state_dict[prefix + "weight"] = state_dict.pop(prefix + "legacy_weight")

        payload = OrderedDict([("legacy_weight", torch.tensor([3.0, 4.0], dtype=torch.float32))])
        payload._metadata = OrderedDict([("", {"version": 1})])

        buf = io.BytesIO()
        torch.save(payload, buf)
        buf.seek(0)
        loaded = torch.load(buf, map_location="cpu", weights_only=False)

        self.assertIsInstance(loaded, OrderedDict)
        self.assertEqual(getattr(loaded, "_metadata", None), {"": {"version": 1}})

        mod = _VersionedModule()
        mod.load_state_dict(loaded, strict=True)
        np.testing.assert_allclose(mod.weight.detach().cpu().numpy(), [3.0, 4.0], atol=1e-6)

    def test_chained_scheduler_state_dict_resume(self):
        def _make_chain():
            p = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
            opt = torch.optim.SGD([p], lr=1.0)
            s1 = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.1)
            s2 = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.5)
            return opt, torch.optim.lr_scheduler.ChainedScheduler([s1, s2])

        opt_ref, chain_ref = _make_chain()
        chain_ref.step()
        saved_opt = opt_ref.state_dict()
        saved_chain = chain_ref.state_dict()
        chain_ref.step()
        expected_step2 = opt_ref.param_groups[0]["lr"]
        chain_ref.step()
        expected_step3 = opt_ref.param_groups[0]["lr"]

        opt_resumed, chain_resumed = _make_chain()
        opt_resumed.load_state_dict(saved_opt)
        chain_resumed.load_state_dict(saved_chain)
        chain_resumed.step()
        self.assertAlmostEqual(opt_resumed.param_groups[0]["lr"], expected_step2, places=7)
        chain_resumed.step()
        self.assertAlmostEqual(opt_resumed.param_groups[0]["lr"], expected_step3, places=7)

    def test_scatter_reduce_shorter_index_and_shape_validation(self):
        for dev in _devices():
            with jt.flag_scope(use_cuda=int(dev == "cuda")):
                x = torch.zeros(3, dtype=torch.float32, device=dev)
                idx = torch.tensor([0, 2], dtype=torch.int64, device=dev)
                src = torch.tensor([5.0, 7.0, 11.0], dtype=torch.float32, device=dev)
                out_sum = x.scatter_reduce(0, idx, src, reduce="sum")
                np.testing.assert_allclose(out_sum.cpu().numpy(), [5.0, 0.0, 7.0], atol=1e-6)

                out_mean = x.scatter_reduce(0, idx, src, reduce="mean", include_self=False)
                np.testing.assert_allclose(out_mean.cpu().numpy(), [5.0, 0.0, 7.0], atol=1e-6)

                out_amax = torch.full((3,), -1.0, dtype=torch.float32, device=dev).scatter_reduce(
                    0, idx, src, reduce="amax", include_self=True
                )
                np.testing.assert_allclose(out_amax.cpu().numpy(), [5.0, -1.0, 7.0], atol=1e-6)

                # Multi-dim shorter index
                x2 = torch.zeros((3, 3), dtype=torch.float32, device=dev)
                idx2 = torch.tensor([[0, 2]], dtype=torch.int64, device=dev)
                src2 = torch.tensor([[1.0, 2.0, 99.0], [3.0, 4.0, 88.0]], dtype=torch.float32, device=dev)
                out2 = x2.scatter_reduce(0, idx2, src2, reduce="sum")
                expected2 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float32)
                np.testing.assert_allclose(out2.cpu().numpy(), expected2, atol=1e-6)

                # Invalid: index larger than src
                with self.assertRaises(RuntimeError):
                    x.scatter_reduce(0, torch.tensor([0, 1, 2], dtype=torch.int64, device=dev),
                                     torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev),
                                     reduce="sum")

    def test_checkpoint_replay_traces_global_helper_functions(self):
        global _HELPER_LINEAR, _HELPER_WEIGHT
        for dev in _devices():
            with jt.flag_scope(use_cuda=int(dev == "cuda")):
                layer = nn.Linear(1, 1, bias=False).to(dev)
                with torch.no_grad():
                    layer.weight.fill_(3.0)
                _HELPER_LINEAR = layer
                try:
                    x = torch.tensor([[2.0]], dtype=torch.float32, device=dev, requires_grad=True)
                    y = torch_checkpoint(_block_calling_module_helper, x, use_reentrant=False)
                    y.sum().backward()
                    self.assertIsNotNone(layer.weight.grad)
                    np.testing.assert_allclose(layer.weight.grad.cpu().numpy(), [[2.0]], atol=1e-6)
                    np.testing.assert_allclose(x.grad.cpu().numpy(), [[3.0]], atol=1e-6)
                finally:
                    _HELPER_LINEAR = None

                w = torch.tensor([[4.0]], dtype=torch.float32, device=dev, requires_grad=True)
                _HELPER_WEIGHT = w
                try:
                    x2 = torch.tensor([[5.0]], dtype=torch.float32, device=dev, requires_grad=True)
                    y2 = torch_checkpoint(_block_calling_bare_var_helper, x2, use_reentrant=False)
                    y2.sum().backward()
                    self.assertIsNotNone(w.grad)
                    np.testing.assert_allclose(w.grad.cpu().numpy(), [[5.0]], atol=1e-6)
                    np.testing.assert_allclose(x2.grad.cpu().numpy(), [[4.0]], atol=1e-6)
                finally:
                    _HELPER_WEIGHT = None

    def test_unbatched_instance_norm_1d_2d_3d(self):
        for dev in _devices():
            with jt.flag_scope(use_cuda=int(dev == "cuda")):
                x2d = torch.tensor([[[0.0, 2.0], [4.0, 6.0]]], dtype=torch.float32, device=dev)
                out2d = nn.InstanceNorm2d(1)(x2d)
                expected2d = (np.array([[[0.0, 2.0], [4.0, 6.0]]], dtype=np.float32) - 3.0) / math.sqrt(5.0 + 1e-5)
                np.testing.assert_allclose(out2d.cpu().numpy(), expected2d, atol=1e-5)

                x1d = torch.tensor([[0.0, 2.0, 4.0, 6.0]], dtype=torch.float32, device=dev)
                out1d = nn.InstanceNorm1d(1)(x1d)
                expected1d = (np.array([[0.0, 2.0, 4.0, 6.0]], dtype=np.float32) - 3.0) / math.sqrt(5.0 + 1e-5)
                np.testing.assert_allclose(out1d.cpu().numpy(), expected1d, atol=1e-5)

                x3d = torch.arange(8, dtype=torch.float32, device=dev).reshape(1, 2, 2, 2)
                out3d = nn.InstanceNorm3d(1)(x3d)
                vals3d = np.arange(8, dtype=np.float32).reshape(1, 2, 2, 2)
                expected3d = (vals3d - vals3d.mean()) / math.sqrt(vals3d.var() + 1e-5)
                np.testing.assert_allclose(out3d.cpu().numpy(), expected3d, atol=1e-5)

    def test_complex_frobenius_matrix_norm(self):
        for dev in _devices():
            with jt.flag_scope(use_cuda=int(dev == "cuda")):
                for dtype in (torch.complex64, torch.complex128):
                    x = torch.tensor([[4.0 + 3.0j, 4.0 - 3.0j]], dtype=dtype, device=dev)
                    out = torch.linalg.matrix_norm(x, ord="fro")
                    self.assertFalse(out.is_complex())
                    np.testing.assert_allclose(out.cpu().numpy(), math.sqrt(50.0), rtol=1e-5, atol=1e-5)

    def test_nearest_grid_sample_cpu_materializes_zero_grid_grad(self):
        with jt.flag_scope(use_cuda=0):
            img2 = torch.arange(4, dtype=torch.float32).reshape(1, 1, 2, 2).requires_grad_(True)
            grid2 = torch.full((1, 1, 1, 2), -0.25, dtype=torch.float32, requires_grad=True)
            out2 = F.grid_sample(img2, grid2, mode="nearest", align_corners=False)
            out2.sum().backward()
            self.assertIsNotNone(img2.grad)
            self.assertIsNotNone(grid2.grad)
            np.testing.assert_allclose(grid2.grad.cpu().numpy(), np.zeros((1, 1, 1, 2)), atol=0.0)

            img3 = torch.arange(8, dtype=torch.float32).reshape(1, 1, 2, 2, 2).requires_grad_(True)
            grid3 = torch.full((1, 1, 1, 1, 3), -0.25, dtype=torch.float32, requires_grad=True)
            out3 = F.grid_sample(img3, grid3, mode="nearest", align_corners=False)
            out3.sum().backward()
            self.assertIsNotNone(img3.grad)
            self.assertIsNotNone(grid3.grad)
            np.testing.assert_allclose(grid3.grad.cpu().numpy(), np.zeros((1, 1, 1, 1, 3)), atol=0.0)


if __name__ == "__main__":
    unittest.main()
