"""Independent arithmetic references for shared native/FSDP update kernels."""

import unittest

import numpy as np


class TestSharedOptimizerMath(unittest.TestCase):
    def test_adam_epsilon_policies_and_weight_decay(self):
        import jittor as jt
        from jittor.optim.algorithms.adam import adam_update

        for torch_math, decoupled in ((False, False), (True, False), (True, True), (False, True)):
            with self.subTest(torch_math=torch_math, decoupled=decoupled):
                p = np.array([1.0, -2.0], dtype=np.float32)
                g = np.array([0.1, -0.3], dtype=np.float32)
                v = np.array([0.2, 0.4], dtype=np.float32)
                m = np.array([0.3, -0.1], dtype=np.float32)
                pg = p * 0.05 + g if not decoupled else g
                expected_m = 0.9 * m + 0.1 * pg
                expected_v = 0.99 * v + 0.01 * pg * pg
                base = p * (1 - 0.02 * 0.05) if decoupled else p
                scale = 0.02 / (1 - 0.9 ** 3)
                denominator = np.sqrt(expected_v)
                if torch_math or decoupled:
                    denominator = denominator / np.sqrt(1 - 0.99 ** 3) + 0.1
                else:
                    denominator = (denominator + 0.1) / np.sqrt(1 - 0.99 ** 3)
                expected = base - expected_m * scale / denominator
                value, momentum = jt.array(v).stop_grad(), jt.array(m).stop_grad()
                result = adam_update(jt.array(p), jt.array(g), value, momentum,
                                     lr=0.02, eps=0.1, weight_decay=0.05,
                                     betas=(0.9, 0.99), step=3,
                                     decoupled_weight_decay=decoupled, torch_math=torch_math)
                np.testing.assert_allclose(result.numpy(), expected, rtol=2e-6, atol=2e-7)
                np.testing.assert_allclose(value.numpy(), expected_v, rtol=2e-6)
                np.testing.assert_allclose(momentum.numpy(), expected_m, rtol=2e-6)

    def test_sgd_momentum_and_nesterov(self):
        import jittor as jt
        from jittor.optim.algorithms.sgd import sgd_update

        # v starts nonzero (0.2, 0.4): this deliberately exercises the
        # RECURRENCE path (a buffer that already holds real running
        # momentum), so momentum_initialized=True -- whether the update is a
        # buffer's first is per-buffer state the caller passes in.
        for momentum, dampening, nesterov in ((0, 0, False), (0.9, 0.1, False), (0.9, 0, True)):
            p = np.array([1, -2], dtype=np.float32)
            g = np.array([0.1, -0.3], dtype=np.float32)
            v = np.array([0.2, 0.4], dtype=np.float32)
            direction = g + 0.05 * p
            new_v = momentum * v + (1 - dampening) * direction
            update = direction if momentum == 0 else direction + momentum * new_v if nesterov else new_v
            value = jt.array(v).stop_grad()
            result = sgd_update(jt.array(p), jt.array(g), value, lr=0.02,
                                momentum=momentum, dampening=dampening,
                                nesterov=nesterov, weight_decay=0.05,
                                momentum_initialized=True)
            np.testing.assert_allclose(result.numpy(), p - 0.02 * update, rtol=2e-6, atol=2e-7)

    def test_sgd_momentum_first_touch_seeds_from_raw_gradient(self):
        # Companion to the recurrence case above: the buffer's first touch
        # (momentum_initialized=False) must seed v from the raw (undampened)
        # dp, ignoring whatever the caller passed as the existing buffer.
        import jittor as jt
        from jittor.optim.algorithms.sgd import sgd_update

        p = np.array([1, -2], dtype=np.float32)
        g = np.array([0.1, -0.3], dtype=np.float32)
        v = np.array([0.2, 0.4], dtype=np.float32)  # must be ignored on first touch
        momentum, dampening = 0.9, 0.5
        direction = g + 0.05 * p
        new_v = direction  # undampened first touch
        update = new_v
        value = jt.array(v).stop_grad()
        result = sgd_update(jt.array(p), jt.array(g), value, lr=0.02,
                            momentum=momentum, dampening=dampening,
                            nesterov=False, weight_decay=0.05,
                            momentum_initialized=False)
        np.testing.assert_allclose(result.numpy(), p - 0.02 * update, rtol=2e-6, atol=2e-7)
        np.testing.assert_allclose(value.numpy(), new_v, rtol=2e-6, atol=2e-7)

    def test_flat_fsdp_optimizer_step_updates_in_place_and_matches_reference(self):
        from unittest import mock
        import jittor as jt
        import torch
        from jittor.compat.fsdp2 import common as fsdp_common
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy

        devices = ["cpu"]
        if jt.flags.use_cuda:
            devices.append("cuda")
        for device in devices:
            with self.subTest(device=device):
                torch.manual_seed(42)
                scope = jt.flag_scope(use_cuda=1) if device == "cuda" else jt.flag_scope(use_cuda=0)
                with scope:
                    ref = torch.nn.Sequential(
                        torch.nn.Linear(8, 12),
                        torch.nn.ReLU(),
                        torch.nn.Linear(12, 4),
                    ).to(device)
                    fsdp_inner = torch.nn.Sequential(
                        torch.nn.Linear(8, 12),
                        torch.nn.ReLU(),
                        torch.nn.Linear(12, 4),
                    ).to(device)
                    fsdp_inner.load_state_dict(ref.state_dict())
                    mesh = init_device_mesh(device, (1,))
                    with mock.patch.object(fsdp_common, "_in_true_distributed", return_value=True):
                        fsdp_model = FSDP(
                            fsdp_inner, device_mesh=mesh,
                            sharding_strategy=ShardingStrategy.NO_SHARD,
                        )

                        ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-2, weight_decay=0.05)
                        fsdp_opt = torch.optim.AdamW(fsdp_model.parameters(), lr=1e-2, weight_decay=0.05)
                        state = getattr(fsdp_model, "_fsdp_state", None)
                        self.assertIsNotNone(state)
                        self.assertTrue(getattr(state, "true_fsdp_flat", False))
                        flat_before = state.true_fsdp_flat_shard
                        flat_before.sync()
                        ptr_before = flat_before.data_ptr()

                        for _ in range(2):
                            x = torch.randn(3, 8, device=device)
                            ref_opt.zero_grad()
                            fsdp_opt.zero_grad()
                            ref(x).square().mean().backward()
                            fsdp_model(x).square().mean().backward()
                            ref_opt.step()
                            with mock.patch.object(
                                jt, "concat",
                                side_effect=AssertionError("flat FSDP optimizer should update in place"),
                            ):
                                fsdp_opt.step()
                            self.assertEqual(state.true_fsdp_flat_shard.data_ptr(), ptr_before)
                            self.assertFalse(state.true_fsdp_flat_shard.is_stop_grad())

                    for (name, p_ref), (_, p_fsdp) in zip(
                        ref.named_parameters(), fsdp_model.named_parameters()
                    ):
                        with self.subTest(param=name):
                            np.testing.assert_allclose(
                                p_fsdp.full_tensor().detach().cpu().numpy(),
                                p_ref.detach().cpu().numpy(),
                                rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
