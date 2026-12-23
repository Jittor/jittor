# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Regression tests for Torch-compat module.to frozen-parameter preservation,
AMP custom_fwd BF16 casting, boolean masked assignment, functional losses,
and distributed subgroup APIs."""

import math
import unittest

import numpy as np
import pytest

import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F


_HAS_CUDA = bool(torch.cuda.is_available() and getattr(jt.compiler, "has_cuda", False))


class _LoRALinear(nn.Module):
    def __init__(self, in_f, out_f, rank=4):
        super().__init__()
        self.base = nn.Linear(in_f, out_f, bias=False)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_a = nn.Linear(in_f, rank, bias=False)
        self.lora_b = nn.Linear(rank, out_f, bias=False)

    def forward(self, x):
        return self.base(x) + self.lora_b(self.lora_a(x)) * 0.5


class TestModuleFreezeAndCompatRegressions(unittest.TestCase):
    def test_module_to_preserves_frozen_parameters_and_reversibility_cpu(self):
        m = _LoRALinear(16, 16, rank=4)
        self.assertFalse(m.base.weight.requires_grad)
        self.assertTrue(m.lora_a.weight.requires_grad)

        # Casting & moving after requires_grad_(False) must keep base frozen.
        m.to(dtype=torch.bfloat16)
        self.assertFalse(m.base.weight.requires_grad)
        self.assertTrue(m.lora_a.weight.requires_grad)
        self.assertTrue(m.lora_b.weight.requires_grad)

        base_before = m.base.weight.detach().float().numpy().copy()
        trainable = [p for p in m.parameters() if p.requires_grad]
        self.assertEqual(len(trainable), 2)
        opt = torch.optim.AdamW(trainable, lr=1e-2)
        x = torch.randn(2, 16, dtype=torch.bfloat16)
        loss = m(x).float().pow(2).mean()
        loss.backward()
        self.assertIsNone(m.base.weight.grad)
        self.assertIsNotNone(m.lora_a.weight.grad)
        opt.step()
        np.testing.assert_array_equal(
            m.base.weight.detach().float().numpy(), base_before
        )

        # Frozen state must remain reversible via requires_grad_(True).
        m.base.weight.requires_grad_(True)
        self.assertTrue(m.base.weight.requires_grad)
        opt.zero_grad(set_to_none=True)
        m(x).float().pow(2).mean().backward()
        self.assertIsNotNone(m.base.weight.grad)

    @unittest.skipUnless(_HAS_CUDA, "requires CUDA")
    def test_module_to_cuda_bf16_preserves_frozen_lora_base(self):
        m = _LoRALinear(32, 32, rank=4)
        m = m.to(device="cuda", dtype=torch.bfloat16).train()
        trainable = [n for n, p in m.named_parameters() if p.requires_grad]
        frozen = [n for n, p in m.named_parameters() if not p.requires_grad]
        self.assertEqual(trainable, ["lora_a.weight", "lora_b.weight"])
        self.assertEqual(frozen, ["base.weight"])

        base_before = m.base.weight.detach().float().cpu().numpy().copy()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
        x = torch.randn(4, 32, device="cuda", dtype=torch.bfloat16)
        loss = m(x).float().pow(2).mean()
        loss.backward()
        self.assertIsNone(m.base.weight.grad)
        opt.step()
        np.testing.assert_array_equal(
            m.base.weight.detach().float().cpu().numpy(), base_before
        )

    @unittest.skipUnless(_HAS_CUDA, "requires CUDA")
    def test_torch_parent_cuda_moves_native_child_existing_grad(self):
        class _NativeChild(jt.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.ones(4, dtype=torch.float32))

            def execute(self, x):
                return x * self.w

        class _TorchParent(nn.Module):
            def __init__(self):
                super().__init__()
                self.child = _NativeChild()

            def forward(self, x):
                return self.child(x)

        parent = _TorchParent()
        (parent(torch.ones(4)) * 2.0).sum().backward()
        self.assertEqual(parent.child.w.grad.device.type, "cpu")
        parent.cuda()
        self.assertEqual(parent.child.w.device.type, "cuda")
        self.assertEqual(parent.child.w.grad.device.type, "cuda")
        # Subsequent CUDA backward accumulates cleanly into the migrated grad.
        (parent(torch.ones(4, device="cuda")) * 3.0).sum().backward()
        np.testing.assert_allclose(parent.child.w.grad.cpu().numpy(), [5.0, 5.0, 5.0, 5.0])

    def test_custom_fwd_casts_bfloat16_under_cpu_autocast(self):
        seen = []

        class _Fn(torch.autograd.Function):
            @staticmethod
            @torch.amp.custom_fwd(device_type="cpu", cast_inputs=torch.float32)
            def forward(ctx, x):
                seen.append(x.dtype)
                return x + 1.0

            @staticmethod
            @torch.amp.custom_bwd(device_type="cpu")
            def backward(ctx, grad_output):
                return grad_output

        x = torch.ones(4, dtype=torch.bfloat16)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            y = _Fn.apply(x)
        self.assertEqual(seen, [torch.float32])
        self.assertEqual(y.dtype, torch.float32)

    def test_boolean_row_assignment_inf_and_per_row_rhs_layout(self):
        # Rank-1 RHS over +inf destination must not produce NaN.
        dst = torch.tensor([[float("inf"), 2.0], [3.0, 4.0]], dtype=torch.float32)
        mask = torch.tensor([True, False])
        rhs = torch.tensor([1.0, 5.0], dtype=torch.float32, requires_grad=True)
        dst[mask] = rhs
        np.testing.assert_allclose(dst.detach().numpy(), [[1.0, 5.0], [3.0, 4.0]])

        # Per-selected-row RHS must scatter into rows, not columns.
        dst2 = torch.zeros((2, 2), dtype=torch.float32)
        rhs2 = torch.tensor([[1.0, 2.0]], dtype=torch.float32, requires_grad=True)
        dst2[mask] = rhs2
        np.testing.assert_allclose(dst2.detach().numpy(), [[1.0, 2.0], [0.0, 0.0]])
        loss = (dst2 * torch.tensor([[10.0, 20.0], [30.0, 40.0]])).sum()
        loss.backward()
        np.testing.assert_allclose(rhs2.grad.numpy(), [[10.0, 20.0]])

    def test_functional_losses_and_threshold_regressions(self):
        # F.threshold inplace and -inf handling
        x = torch.tensor([-float("inf"), -1.0, 2.0], dtype=torch.float32)
        out = F.threshold(x, 0.0, 7.0, inplace=True)
        self.assertIs(out, x)
        np.testing.assert_allclose(x.numpy(), [7.0, 7.0, 2.0])

        # F.triplet_margin_loss eps inside power sum + legacy reduce=False
        a = torch.tensor([[0.0]], dtype=torch.float32)
        p = torch.tensor([[0.0]], dtype=torch.float32)
        n = torch.tensor([[1.0]], dtype=torch.float32)
        t_loss = F.triplet_margin_loss(a, p, n, margin=1.0, p=2.0, eps=1.0)
        self.assertAlmostEqual(float(t_loss.item()), 2.0, places=5)
        t_unreduced = F.triplet_margin_loss(
            torch.zeros(2, 1), torch.zeros(2, 1), torch.ones(2, 1), reduce=False
        )
        self.assertEqual(tuple(t_unreduced.shape), (2,))

        # F.poisson_nll_loss honors legacy reduce=False
        pn = F.poisson_nll_loss(torch.zeros(2), torch.zeros(2), reduce=False)
        self.assertEqual(tuple(pn.shape), (2,))

        # F.cross_entropy label_smoothing with ignored -inf row must not be NaN
        logits = torch.tensor([[0.0, 0.0], [-float("inf"), 0.0]], dtype=torch.float32)
        targets = torch.tensor([0, -100], dtype=torch.long)
        ce = F.cross_entropy(logits, targets, ignore_index=-100, label_smoothing=0.1)
        self.assertAlmostEqual(float(ce.item()), math.log(2.0), places=5)

    @pytest.mark.usefixtures("single_rank_world")
    def test_distributed_new_subgroups_order_and_subgroup_destroy(self):
        import torch.distributed as dist

        cur, groups = dist.new_subgroups_by_enumeration([[0]])
        self.assertIs(cur, dist.group.WORLD)
        self.assertEqual(groups, [dist.group.WORLD])

        # Destroying a non-WORLD subgroup object must not tear down WORLD.
        fake_sub = object()
        dist.destroy_process_group(fake_sub)


if __name__ == "__main__":
    unittest.main()
