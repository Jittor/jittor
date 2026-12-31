"""FSDP2 public contracts shared with PyTorch 2.11, using CPU process groups."""

import copy
import dataclasses
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import (
    CPUOffloadPolicy, FSDPModule, FullStateDictConfig, MixedPrecision,
    MixedPrecisionPolicy, OffloadPolicy, ShardedStateDictConfig, StateDictSettings,
    StateDictType, fully_shard, register_fsdp_forward_method, share_comm_ctx,
)
from torch.distributed.tensor import DTensor, Shard


class HasMethod(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.net(x)

    def custom(self, x):
        return torch.nn.functional.linear(x, self.net.weight, self.net.bias)


def _weights():
    return {
        "0.weight": torch.arange(16, dtype=torch.float32).reshape(4, 4) * .05 - .3,
        "0.bias": torch.arange(4, dtype=torch.float32) * .1,
        "2.weight": torch.arange(8, dtype=torch.float32).reshape(2, 4) * .05 - .1,
        "2.bias": torch.arange(2, dtype=torch.float32) * .2,
    }


def _check_shard(value, full, rank):
    assert isinstance(value, DTensor)
    assert tuple(value.shape) == tuple(value.size()) == tuple(full.shape)
    assert value.numel() == full.numel()
    assert tuple(value.placements) == (Shard(0),)
    rows = (full.shape[0] + 1) // 2
    expected = full.detach().numpy()[rank * rows:(rank + 1) * rows]
    np.testing.assert_allclose(value.to_local().detach().numpy(), expected, atol=1e-6)


def _check_training(rank, x, timing, mesh):
    def build():
        model = torch.nn.Sequential(
            torch.nn.Linear(4, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))
        model.load_state_dict(_weights())
        return model

    reference = build()
    reference(x).square().sum().backward()
    model = fully_shard(build(), mesh=mesh, reshard_after_forward=True)
    expected = _weights()
    for items in (dict(model.named_parameters()), model.state_dict()):
        assert set(items) == set(expected)
        for name, value in items.items():
            _check_shard(value, expected[name], rank)

    if timing == "early":
        opt = torch.optim.SGD(model.parameters(), lr=.1)
    y = model(x)
    np.testing.assert_allclose(y.detach().numpy(), [[.022, .42], [.054, .62]], atol=1e-6)
    y.square().sum().backward()
    grads = {name: p.grad for name, p in reference.named_parameters()}
    for name, p in model.named_parameters():
        _check_shard(p.grad, grads[name], rank)
    if timing == "none":
        total = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        assert round(float(total), 4) == 3.1533
        for name, p in model.named_parameters():
            _check_shard(p.grad, grads[name] / (float(total) + 1e-6), rank)
        return
    if timing == "late":
        opt = torch.optim.SGD(model.parameters(), lr=.1)
    opt.step()
    for name, p in model.named_parameters():
        _check_shard(p, expected[name] - .1 * grads[name], rank)
    opt.zero_grad(set_to_none=True)
    assert all(p.grad is None for p in model.parameters())
    np.testing.assert_allclose(model(x).detach().numpy(),
                               _updated_output(reference, x), atol=1e-6)


def _updated_output(reference, x):
    torch.optim.SGD(reference.parameters(), lr=.1).step()
    return reference(x).detach().numpy()


def _run_rank(rank, rendezvous):
    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank,
                            world_size=2, timeout=timedelta(seconds=60))
    try:
        mesh = init_device_mesh("cpu", (2,))
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4) * .1
        for flat in (None, "0"):
            if flat is None:
                os.environ.pop("JITTOR_FSDP2_FLAT", None)
            else:
                os.environ["JITTOR_FSDP2_FLAT"] = flat
            root = HasMethod()
            weights = _weights()
            root.load_state_dict({"net.weight": weights["0.weight"],
                                  "net.bias": weights["0.bias"]})
            fully_shard(root, mesh=mesh, reshard_after_forward=True)
            assert register_fsdp_forward_method(root, "custom") is None
            for call in (root.custom, root, root.custom):
                np.testing.assert_allclose(
                    call(x).detach().numpy(),
                    [[-.11, .11, .33, .55], [-.47, .07, .61, 1.15]], atol=1e-6)
                _check_shard(root.net.weight, weights["0.weight"], rank)
            for timing in ("none", "late", "early"):
                _check_training(rank, x, timing, mesh)
            uneven = torch.nn.Linear(3, 5)
            full = torch.arange(15, dtype=torch.float32).reshape(5, 3)
            uneven.load_state_dict({"weight": full, "bias": torch.zeros(5)})
            fully_shard(uneven, mesh=mesh, reshard_after_forward=True)
            _check_shard(uneven.weight, full, rank)
            restored = fully_shard(torch.nn.Linear(3, 5), mesh=mesh, reshard_after_forward=True)
            restored.load_state_dict(uneven.state_dict())
            _check_shard(restored.weight, full, rank)
            opt = torch.optim.AdamW(restored.parameters(), lr=.1, weight_decay=0.)
            for step in range(2):
                opt.zero_grad()
                restored(torch.ones(1, 3)).sum().backward()
                opt.step()
                _check_shard(restored.weight, full - .1 * (step + 1), rank)
            np.testing.assert_allclose(uneven(torch.ones(1, 3)).detach().numpy(),
                                       [[3., 12., 21., 30., 39.]])
            restored.weight.requires_grad_(False)
            opt.zero_grad()
            restored(torch.ones(1, 3)).sum().backward()
            assert restored.weight.grad is None and restored.bias.grad is not None
            # Rank-dependent inputs distinguish averaging from local gradients.
            uneven.set_requires_gradient_sync(False)
            uneven(torch.ones(1, 3) * (rank + 1)).sum().backward()
            uneven.set_requires_gradient_sync(True)
            uneven(torch.ones(1, 3) * 2).sum().backward()
            _check_shard(uneven.weight.grad, torch.ones(5, 3) * 3.5, rank)
            uneven(torch.ones(1, 3)).sum().backward()
            _check_shard(uneven.weight.grad, torch.ones(5, 3) * 4.5, rank)
    finally:
        dist.destroy_process_group()


class TestFSDP2Contracts(unittest.TestCase):
    def test_configuration(self):
        for cls in (MixedPrecisionPolicy, MixedPrecision, CPUOffloadPolicy, OffloadPolicy):
            self.assertTrue(dataclasses.is_dataclass(cls))
            self.assertEqual(cls(), cls())
            self.assertTrue(repr(cls()).startswith(cls.__name__ + "("))
            with self.assertRaises(TypeError):
                cls(bogus=1)
        mp = MixedPrecisionPolicy()
        self.assertEqual(dataclasses.astuple(mp), (None, None, None, True))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            mp.param_dtype = torch.float16
        self.assertFalse(issubclass(MixedPrecision, MixedPrecisionPolicy))
        legacy = MixedPrecision()
        self.assertEqual(dataclasses.astuple(legacy), (
            None, None, None, False, False, True, (torch.nn.modules.batchnorm._BatchNorm,)))
        self.assertFalse(hasattr(legacy, "output_dtype"))
        self.assertEqual(MixedPrecision(buffer_dtype=torch.float16).buffer_dtype, torch.float16)
        with self.assertRaises(TypeError):
            MixedPrecision(output_dtype=torch.float16)
        with self.assertRaises(TypeError):
            OffloadPolicy(pin_memory=True)
        cpu = CPUOffloadPolicy()
        self.assertTrue(cpu.pin_memory)
        cpu.pin_memory = False
        self.assertEqual(cpu, CPUOffloadPolicy(False))
        with self.assertRaises(TypeError):
            CPUOffloadPolicy(offload_params=False)
        with self.assertRaises(TypeError):
            StateDictSettings()
        args = (StateDictType.FULL_STATE_DICT, FullStateDictConfig(), ShardedStateDictConfig())
        settings = StateDictSettings(*args)
        self.assertTrue(dataclasses.is_dataclass(settings))
        self.assertEqual((settings.state_dict_type, settings.state_dict_config,
                          settings.optim_state_dict_config), args)

    def test_module_helpers(self):
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1,
                                timeout=timedelta(seconds=60))
        self.addCleanup(dist.destroy_process_group)
        mesh = init_device_mesh("cpu", (1,))
        model = fully_shard(HasMethod(), mesh=mesh)
        self.assertEqual(type(model).__name__, "FSDPHasMethod")
        self.assertEqual(type(model).__mro__[1:3], (FSDPModule, HasMethod))
        self.assertIsInstance(model, FSDPModule)
        self.assertTrue(model.net._is_fsdp_managed_module)
        self.assertTrue(model.net._fsdp_use_orig_params)
        self.assertEqual(type(model._get_fsdp_state()).__name__, "FSDPState")
        with self.assertRaisesRegex(AssertionError, "does not support deepcopy"):
            copy.deepcopy(model)
        plain = torch.nn.Linear(2, 2)
        with self.assertRaisesRegex(AssertionError, "No FSDP state"):
            FSDPModule._get_fsdp_state(plain)
        self.assertIsNone(model.set_requires_gradient_sync(False))
        with self.assertRaises(TypeError):
            model.set_requires_gradient_sync(False, True)
        self.assertIsNone(model.set_reshard_after_forward(True, True))
        with self.assertRaisesRegex(ValueError, "should be a bool"):
            model.set_reshard_after_forward("yes")
        self.assertIsNone(share_comm_ctx([model]))
        with self.assertRaises(TypeError):
            with share_comm_ctx([model]):
                self.fail("unexpected context manager")
        with self.assertRaises(ValueError):
            share_comm_ctx([plain])
        self.assertIsNone(register_fsdp_forward_method(plain, "generate"))
        other = fully_shard(torch.nn.Linear(4, 4), mesh=mesh)
        with self.assertRaises(ValueError):
            register_fsdp_forward_method(other, "generate")
        self.assertIsNone(register_fsdp_forward_method(model, "custom"))
        for setter in (model.set_modules_to_forward_prefetch, model.set_modules_to_backward_prefetch):
            with self.assertRaises(ValueError):
                setter([plain])
            self.assertIsNone(setter([other]))
        self.assertIsNone(share_comm_ctx([model, other]))
        self.assertIs(model._get_fsdp_state()._comm_ctx, other._get_fsdp_state()._comm_ctx)

    def test_two_rank_gloo(self):
        from _helpers.child_process import run_python_child

        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=2) as pool:
            workers = [
                pool.submit(run_python_child, [__file__], timeout=180,
                            env={"FSDP_TEST_RANK": rank, "FSDP_TEST_RDV": os.path.join(tmp, "rdv")})
                for rank in range(2)
            ]
            for worker in workers:
                result = worker.result(timeout=200)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    _run_rank(int(os.environ["FSDP_TEST_RANK"]), os.environ["FSDP_TEST_RDV"])
