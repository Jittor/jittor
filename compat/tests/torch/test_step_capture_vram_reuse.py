"""Storage and replay contracts for FP32 inference projections."""

import numpy as np
import pytest
import torch

import jittor as jt
from jittor._runtime.step_capture import (
    _make_capture_linear_discovery,
    _make_capture_packed_linears,
    capture_step,
)


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs required")


def test_standalone_projections_reuse_parameter_storage():
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        x = torch.randn((64, 512), device="cuda")
        layers = [torch.nn.Linear(512, 2048).cuda() for _ in range(4)]
        discovery = _make_capture_linear_discovery([x])
        for layer in layers:
            discovery(x, layer.weight, layer.bias)
        candidates = discovery.fp32_nn_candidates()
        assert len(candidates) == len(layers)
        jt.sync_all(True)
        before = torch.cuda.memory_allocated()
        planner = _make_capture_packed_linears([], candidates, None)
        assert torch.cuda.memory_allocated() == before
        for key, (weight, *_) in candidates:
            assert planner._fp32_nn_map[key][0].var_ptr == weight.var_ptr


def test_projection_replay_reuses_scratch_and_guards_parameters():
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        up = torch.nn.Linear(256, 1024).cuda()
        down = torch.nn.Linear(1024, 256).cuda()

        def step(x):
            return down(up(x))

        run = capture_step(step)
        x = torch.randn((64, 256), device="cuda")
        for _ in range(6):
            run(x)
            torch.cuda.synchronize()
        assert run.stats["graph"] > 0
        pool = run._pool.handle
        reserved = jt.core._graph_pool_stats(pool)[1]
        for _ in range(3):
            x = torch.randn_like(x)
            actual = run(x)
            np.testing.assert_allclose(actual.cpu().numpy(), step(x).cpu().numpy(),
                                       rtol=1e-4, atol=2e-4)
        assert jt.core._graph_pool_stats(pool)[1] == reserved
        up.weight.mul_(0.5)
        actual = run(x)
        assert run.last_invalidated is not None
        np.testing.assert_allclose(actual.cpu().numpy(), step(x).cpu().numpy(),
                                   rtol=1e-4, atol=2e-4)


def test_busy_projections_share_a_bounded_copy_budget():
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        layers = [torch.nn.Linear(512, 512).cuda() for _ in range(12)]
        x = torch.randn((256, 512), device="cuda")
        discovery = _make_capture_linear_discovery([x])
        for layer in layers:
            discovery(x, layer.weight, layer.bias)
        # A second use should move this layer ahead of the other candidates.
        discovery(x, layers[-1].weight, layers[-1].bias)
        candidates = discovery.fp32_nn_candidates()
        jt.sync_all(True)
        before = torch.cuda.memory_allocated()
        planner = _make_capture_packed_linears([], candidates, 1 << 20)
        copied = [weight for key, (weight, *_) in candidates
                  if planner._fp32_nn_map[key][0].var_ptr != weight.var_ptr]
        assert len(copied) == 1 and copied[0].var_ptr == layers[-1].weight.var_ptr
        assert torch.cuda.memory_allocated() - before == 1 << 20
