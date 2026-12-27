"""Sharded AMP math on each selected device; local collective plumbing is mocked.

The companion NCCL test checks real cross-rank overflow synchronization.
"""
from contextlib import contextmanager
from unittest import mock

import numpy as np
import torch
import jittor as jt
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

from _helpers import common as cu
from _helpers.device_types import instantiate_device_type_tests
from jittor._runtime import forbid_backend_fallbacks


@contextmanager
def _local_collective(device, remote_overflow=False):
    calls = []

    class Work:
        def __init__(self, value):
            self.value = value

        def wait(self):
            if remote_overflow:
                self.value.fill_(1.0)

    def all_reduce(value, op=None, group=None, async_op=False):
        value.sync()
        assert value.location() == ("cpu" if device == "cpu" else "device")
        assert async_op
        calls.append(value)
        return Work(value)

    with mock.patch.object(torch.distributed, "is_initialized", return_value=True), \
            mock.patch.object(torch.distributed, "get_backend",
                              return_value="gloo" if device == "cpu" else "nccl"), \
            mock.patch.object(torch.distributed, "all_reduce", side_effect=all_reduce):
        yield calls


class TestShardedGradScaler(cu.JittorTestCase):
    def test_fp16_three_real_updates_and_state_restore(self, device):
        with forbid_backend_fallbacks(), _local_collective(device) as calls:
            p = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float16, device=device))
            opt = torch.optim.SGD([p], lr=0.25)
            scaler = ShardedGradScaler(device, init_scale=8., growth_interval=2)
            for step in range(3):
                opt.zero_grad()
                loss = p.float().sum()
                scaled = scaler.scale(loss)
                np.testing.assert_array_equal(scaled.numpy(), loss.numpy() * scaler.get_scale())
                scaled.backward()
                scaler.unscale_(opt)
                np.testing.assert_array_equal(p.grad.numpy(), [1.0])
                scaler.step(opt)
                scaler.update()
                p.sync()
                self.assertEqual(p.location(), "cpu" if device == "cpu" else "device")
                np.testing.assert_array_equal(p.numpy(), [1.0 - (step + 1) * 0.25])
                if step == 0:
                    saved = scaler.state_dict()
                    restored = ShardedGradScaler(device, init_scale=1.)
                    restored.load_state_dict(saved)
                    self.assertDictEqual(restored.state_dict(), saved)
                    scaler = restored
            self.assertEqual(len(calls), 3)
            self.assertEqual(scaler.get_scale(), 16.)
            self.assertSetEqual(set(scaler.state_dict()), {
                "scale", "growth_factor", "backoff_factor", "growth_interval", "_growth_tracker"})

    def test_positional_backoff_and_growth_match_keyword_configuration(self, device):
        with forbid_backend_fallbacks(), _local_collective(device) as calls:
            group = object()
            positional = ShardedGradScaler(device, 8., .25, 4., 1, True, group)
            keyword = ShardedGradScaler(
                device=device, init_scale=8., backoff_factor=.25,
                growth_factor=4., growth_interval=1, enabled=True,
                process_group=group)
            expected = {"scale": 8., "backoff_factor": .25, "growth_factor": 4.,
                        "growth_interval": 1, "_growth_tracker": 0}
            self.assertDictEqual(positional.state_dict(), expected)
            self.assertDictEqual(keyword.state_dict(), expected)
            self.assertIs(positional.process_group, group)
            self.assertIs(keyword.process_group, group)
            parameters = []
            for scaler in (positional, keyword):
                p = torch.nn.Parameter(torch.tensor([1.], dtype=torch.float16, device=device))
                opt = torch.optim.SGD([p], lr=.25)
                opt.zero_grad()
                scaler.scale(p.float().sum()).backward()
                scaler.unscale_(opt)
                np.testing.assert_array_equal(p.grad.numpy(), [1.])
                scaler.step(opt)
                scaler.update()
                p.sync()
                self.assertEqual(p.location(), "cpu" if device == "cpu" else "device")
                np.testing.assert_array_equal(p.numpy(), [.75])
                parameters.append(p.detach().cpu().numpy())
            np.testing.assert_array_equal(parameters[0], parameters[1])
            self.assertDictEqual(positional.state_dict(), keyword.state_dict())
            self.assertDictEqual(positional.state_dict(), {**expected, "scale": 32.})
            self.assertEqual(len(calls), 2)

    def test_nonfinite_skips_step_and_backs_off(self, device):
        for bad in (float("inf"), float("nan")):
            with self.subTest(bad=bad), forbid_backend_fallbacks(), _local_collective(device):
                p = torch.nn.Parameter(torch.tensor([1.], dtype=torch.float16, device=device))
                opt = torch.optim.SGD([p], lr=0.25)
                scaler = ShardedGradScaler(device, init_scale=8.)
                opt.zero_grad()
                scaler.scale(p.float().sum()).backward()
                p.grad.fill_(bad)
                with mock.patch.object(opt, "step", wraps=opt.step) as step:
                    self.assertIsNone(scaler.step(opt))
                    step.assert_not_called()
                scaler.update()
                np.testing.assert_array_equal(p.numpy(), [1.])
                self.assertEqual(scaler.get_scale(), 4.)

    def test_failed_collective_blocks_update_after_a_finite_optimizer(self, device):
        with forbid_backend_fallbacks(), _local_collective(device):
            p, q = (torch.nn.Parameter(torch.ones(1, device=device)) for _ in range(2))
            first = torch.optim.SGD([p], lr=.25)
            second = torch.optim.SGD([q], lr=.25)
            scaler = ShardedGradScaler(device, init_scale=8., growth_interval=1)
            scaler.scale((p + q).sum()).backward()
            scaler.step(first)
            self.assertEqual(p.item(), .75)
            work = mock.Mock()
            work.wait.side_effect = RuntimeError("collective failed")
            with mock.patch.object(torch.distributed, "all_reduce", return_value=work):
                with self.assertRaisesRegex(RuntimeError, "collective failed"):
                    scaler.step(second)
            with self.assertRaisesRegex(RuntimeError, "synchronization failed"):
                scaler.update()
            self.assertEqual(scaler.get_scale(), 8.)
            with self.assertRaisesRegex(RuntimeError, "synchronization failed"):
                scaler.step(second)
            with self.assertRaisesRegex(RuntimeError, "already been called"):
                scaler.unscale_(second)
            self.assertEqual(q.grad.item(), 1.)
            self.assertEqual(q.item(), 1.)

    def test_empty_rank_still_collects_remote_overflow(self, device):
        class EmptyOptimizer:
            param_groups = [{"params": [], "grads": []}]

            def step(self):
                raise AssertionError("remote overflow must skip empty-rank optimizer")

        with forbid_backend_fallbacks(), _local_collective(device, remote_overflow=True) as calls:
            scaler = ShardedGradScaler(device, init_scale=8.)
            scaler.scale(torch.tensor(1., device=device))
            self.assertIsNone(scaler.step(EmptyOptimizer()))
            scaler.update()
            self.assertEqual(len(calls), 1)
            self.assertEqual(scaler.get_scale(), 4.)

    def test_regular_scaler_still_rejects_fp16(self, device):
        p = torch.nn.Parameter(torch.tensor([1.], dtype=torch.float16, device=device))
        opt = torch.optim.SGD([p], lr=0.25)
        scaler = torch.amp.GradScaler(device, init_scale=8.)
        opt.zero_grad()
        scaler.scale(p.float().sum()).backward()
        with self.assertRaisesRegex(ValueError, "FP16"):
            scaler.unscale_(opt)

    def test_duplicate_unscale_is_rejected(self, device):
        with forbid_backend_fallbacks(), _local_collective(device):
            p = torch.nn.Parameter(torch.tensor([1.], dtype=torch.float16, device=device))
            opt = torch.optim.SGD([p], lr=0.25)
            scaler = ShardedGradScaler(device, init_scale=8.)
            opt.zero_grad()
            scaler.scale(p.float().sum()).backward()
            scaler.unscale_(opt)
            with self.assertRaisesRegex(RuntimeError, "already been called"):
                scaler.unscale_(opt)

    def test_captured_scale_is_rejected_without_poisoning_scaler(self, device):
        from jittor._runtime import step_capture

        with forbid_backend_fallbacks(), _local_collective(device) as calls:
            scaler = ShardedGradScaler(device, init_scale=8., growth_interval=1)
            # Reject during capture before creating device state so the scaler
            # stays clean for subsequent eager training steps.
            run = jt.capture_step(lambda value: scaler.scale(value), record=False)
            value = torch.tensor(1., device=device)
            run(value).sync()
            with self.assertRaisesRegex(NotImplementedError, "collective replay"):
                run(value).sync()
            self.assertIsNone(scaler._device)
            self.assertFalse(step_capture.active())
            self.assertListEqual(calls, [])

            p = torch.nn.Parameter(torch.tensor([1.], dtype=torch.float16, device=device))
            opt = torch.optim.SGD([p], lr=0.25)
            opt.zero_grad()
            scaler.scale(p.float().sum()).backward()
            scaler.step(opt)
            scaler.update()
            np.testing.assert_array_equal(p.numpy(), [.75])
            self.assertEqual(scaler.get_scale(), 16.)
            self.assertEqual(len(calls), 1)

    def test_device_none_defaults_to_cuda_and_gloo_places_flag_on_cpu(self, device):
        for scaler in (ShardedGradScaler(device=None, init_scale=8.),
                       ShardedGradScaler(None, 8.)):
            self.assertEqual(scaler._device_type, "cuda")
            self.assertEqual(scaler.get_scale(), 8.)

        flag_locations = []

        class Work:
            def wait(self):
                return None

        def gloo_all_reduce(value, op=None, group=None, async_op=False):
            value.sync()
            flag_locations.append(value.location())
            return Work()

        with forbid_backend_fallbacks(), \
                mock.patch.object(torch.distributed, "is_initialized", return_value=True), \
                mock.patch.object(torch.distributed, "get_backend", return_value="gloo"), \
                mock.patch.object(torch.distributed, "all_reduce", side_effect=gloo_all_reduce):
            p = torch.nn.Parameter(torch.tensor([1.], dtype=torch.float16, device=device))
            opt = torch.optim.SGD([p], lr=0.25)
            scaler = ShardedGradScaler(device, init_scale=8.)
            opt.zero_grad()
            scaler.scale(p.float().sum()).backward()
            scaler.step(opt)
            scaler.update()
            self.assertEqual(flag_locations, ["cpu"])
            np.testing.assert_array_equal(p.numpy(), [.75])

    def test_disabled_scaler_needs_no_collective(self, device):
        scaler = ShardedGradScaler(device, enabled=False)
        value = torch.tensor(1., device=device)
        self.assertIs(scaler.scale(value), value)
        self.assertFalse(scaler.is_enabled())
        self.assertDictEqual(scaler.state_dict(), {})
        self.assertEqual(scaler.get_scale(), 1.)


instantiate_device_type_tests(TestShardedGradScaler, globals())
