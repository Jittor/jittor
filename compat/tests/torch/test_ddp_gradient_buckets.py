"""CUDA buckets retain shared gradients and a rank-agreed order."""
import os

import numpy as np
import pytest
import torch
import torch.distributed as dist
import jittor as jt
from jittor.compat import collectives


pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not torch.cuda.is_available() or not dist.is_initialized() or dist.get_world_size() != 2,
    reason='requires two real CUDA ranks',
)]


@jt.flag_scope(backend_fallback='error')
def test_shared_parameter_bucket_order_and_captured_updates():
    rank = dist.get_rank()
    rng = np.random.default_rng(193)
    weights = [rng.normal(0, .15, (8, 8)).astype('float32') for _ in range(3)]
    inputs = [rng.normal(size=(4, 8)).astype('float32') for _ in range(2)]

    class Shared(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.middle = torch.nn.Parameter(torch.tensor(weights[1], device='cuda'))
            self.last = torch.nn.Parameter(torch.tensor(weights[2], device='cuda'))
            # Last registration would put this late, shared gradient first
            # in reverse registration order.
            self.shared = torch.nn.Parameter(torch.tensor(weights[0], device='cuda'))

        def forward(self, x):
            return torch.tanh(x @ self.shared @ self.middle) @ self.last @ self.shared

    module = Shared()
    ddp = torch.nn.parallel.DistributedDataParallel(module, bucket_cap_mb=.0001)
    optimizer = torch.optim.SGD(ddp.parameters(), lr=.03, momentum=.9)

    def step(x):
        loss = ddp(x).square().mean()
        loss.backward()
        gradients = tuple(p.grad.clone() for p in module.parameters())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return loss.detach(), gradients

    runner = torch.compile(step, mode='reduce-overhead', dynamic=False)
    expected = [w.astype('float64') for w in weights]
    velocity = [np.zeros_like(w) for w in expected]
    x = torch.tensor(inputs[rank], device='cuda')
    before = jt.core.backend_fallback_count()
    try:
        for index in range(10):
            total = [np.zeros_like(w) for w in expected]
            losses = []
            shared, middle, last = expected
            for values in inputs:
                first = values @ shared
                hidden = np.tanh(first @ middle)
                final = hidden @ last
                output = final @ shared
                losses.append(np.mean(output**2))
                dout = 2*output/output.size
                total[0] += final.T @ dout / 2
                dfinal = dout @ shared.T
                total[2] += hidden.T @ dfinal / 2
                dhidden = dfinal @ last.T * (1-hidden**2)
                total[1] += first.T @ dhidden / 2
                total[0] += values.T @ (dhidden @ middle.T) / 2
            loss, gradients = runner(x)
            assert loss.item() == pytest.approx(losses[rank], rel=2e-5, abs=1e-7)
            for gradient, reference in zip(gradients, (total[1], total[2], total[0])):
                np.testing.assert_allclose(gradient.cpu().numpy(), reference, rtol=2e-5, atol=2e-7)
            for i in range(3):
                velocity[i] = .9*velocity[i]+total[i]
                expected[i] = expected[i]-.03*velocity[i]
            for actual, reference in zip(module.parameters(), (expected[1], expected[2], expected[0])):
                np.testing.assert_allclose(actual.detach().cpu().numpy(), reference, rtol=2e-5, atol=2e-7)
        order = ddp._jittor_ddp_state.bucket_param_order
        assert sorted(order) == [0, 1, 2]
        assert order[-1] == 2, order
        assert runner.stats['graph'] >= 4, runner._graph_refused
        assert jt.core.backend_fallback_count() == before
    finally:
        runner.invalidate()


@jt.flag_scope(backend_fallback='error')
def test_bucket_reduction_keeps_aligned_gradient_views():
    rank = dist.get_rank()
    with torch.no_grad():
        gradients = [torch.arange(size, dtype=torch.float32, device='cuda') + rank
                     for size in (3, 4, 12, 5)]
        before = jt.core.backend_fallback_count()
        reduced = collectives._all_reduce_mean_bucketed(gradients, 48)
        jt.sync(reduced, True, False)
        assert reduced[1]._storage_offset() % 4 == 0
        for original, value in zip(gradients, reduced, strict=True):
            assert value.device.type == 'cuda'
            np.testing.assert_array_equal(value.cpu().numpy(), np.arange(original.numel()) + .5)
        assert jt.core.backend_fallback_count() == before


@jt.flag_scope(backend_fallback='error')
def test_grouped_reduction_orders_all_inputs_with_one_wait():
    rank = dist.get_rank()
    device = torch.cuda.current_device()
    with torch.no_grad(), jt.flag_scope(auto_flush_ops=0):
        values = [torch.empty(0, dtype=torch.float32, device='cuda')]
        values += [torch.arange(1024, dtype=torch.float32, device='cuda') + i + rank
                   for i in range(4)]
        before = jt.core._cuda_stream_dependency_count(1, device)
        reduced = collectives._all_reduce_mean_many(values)
        jt.sync(reduced, True, False)
        assert jt.core._cuda_stream_dependency_count(1, device) - before == 2
        assert reduced[0].numel() == 0
        for i, value in enumerate(reduced[1:]):
            assert value.device.type == 'cuda'
            np.testing.assert_array_equal(value.cpu().numpy(), np.arange(1024) + i + .5)


@jt.flag_scope(backend_fallback='error')
def test_eager_backward_joins_buckets_after_no_sync_accumulation():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weights = torch.nn.ParameterList([
                torch.nn.Parameter(torch.ones(4, 4, device='cuda')) for _ in range(4)
            ])

        def forward(self, x):
            return sum(weight * x * (index + 1) for index, weight in enumerate(self.weights))

    model = Model()
    ddp = torch.nn.parallel.DistributedDataParallel(model, bucket_cap_mb=128 / 1024**2)
    opt = torch.optim.SGD(ddp.parameters(), lr=.1)
    rank = dist.get_rank()
    device = torch.cuda.current_device()
    x = torch.full((4, 4), rank + 1.0, device='cuda')
    before = jt.core.backend_fallback_count()
    ddp(x).sum().backward()
    opt.zero_grad(set_to_none=True)
    events = jt.core._cuda_stream_dependency_count(1, device)
    with ddp.no_sync():
        ddp(x).sum().backward()
        for index, param in enumerate(model.weights):
            np.testing.assert_array_equal(param.grad.cpu().numpy(), (rank + 1) * (index + 1))
    assert jt.core._cuda_stream_dependency_count(1, device) == events

    held = [param.grad for param in model.weights]
    ddp(2 * x).sum().backward()
    assert jt.core._cuda_stream_dependency_count(1, device) == events + 3
    for index, (param, grad) in enumerate(zip(model.weights, held)):
        assert param.grad is grad
        np.testing.assert_array_equal(grad.cpu().numpy(), 4.5 * (index + 1))
    assert jt.core.backend_fallback_count() == before


@jt.flag_scope(backend_fallback='error', auto_flush_ops=0)
def test_eager_ddp_adamw_consumes_ordered_buckets():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weights = torch.nn.ParameterList([
                torch.nn.Parameter(torch.ones(16, device='cuda')) for _ in range(96)
            ])

        def forward(self, x):
            return sum((i + 1) * weight.square().sum() * x
                       for i, weight in enumerate(self.weights))

    model = Model()
    ddp = torch.nn.parallel.DistributedDataParallel(model, bucket_cap_mb=512 / 1024**2)
    optimizer = torch.optim.AdamW(ddp.parameters(), lr=.01, weight_decay=.02)
    rank = dist.get_rank()
    x = torch.full((), rank + 1.0, device='cuda')
    reference = np.ones(len(model.weights), dtype='float64')
    moment = np.zeros_like(reference)
    variance = np.zeros_like(reference)
    nccl = jt.compile_extern.nccl

    for step in range(1, 4):
        ddp(x).backward()
        params = list(model.weights)
        gradients = [p.grad for p in params]
        # All collectives must be submitted even if ranks read different
        # subsets before the optimizer. The WAW guard also rejects aliases.
        order = nccl.nccl_gradient_ready_order(gradients, params)
        if os.environ.get('NCCL_P2P_DISABLE') == '1':
            assert len(order) == len(params)
            assert len(set(order)) > 3
        else:
            assert not order
        assert not nccl.nccl_gradient_ready_order(gradients, [params[0], params[0]])
        want_grad = 3 * np.arange(1, len(params) + 1) * reference
        if step == 1:
            index = 0 if rank == 0 else len(params) - 1
            np.testing.assert_allclose(gradients[index].cpu().numpy(), want_grad[index], rtol=2e-6)

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        moment = .9 * moment + .1 * want_grad
        variance = .999 * variance + .001 * want_grad**2
        reference *= 1 - .01 * .02
        reference -= .01 * (moment / (1 - .9**step)) / (
            np.sqrt(variance / (1 - .999**step)) + 1e-8)
        for weight, expected in zip(params, reference):
            np.testing.assert_allclose(weight.detach().cpu().numpy(), expected, rtol=2e-6)


@jt.flag_scope(backend_fallback='error')
def test_deferred_inplace_all_reduce_and_per_bucket_wait():
    rank = dist.get_rank()
    ops = jt.compile_extern.nccl_ops
    nccl = jt.compile_extern.nccl
    with torch.no_grad():
        # Finished inputs must not be mutated when check_private=True.
        leaf = torch.arange(16, dtype=torch.float32, device='cuda') + rank
        jt.sync([leaf], True, False)
        f_leaf = ops.nccl_all_reduce_deferred(leaf, 0, True, True, True)
        w_leaf = nccl.nccl_wait_buckets([f_leaf])[0]
        jt.sync([w_leaf], True, False)
        np.testing.assert_array_equal(leaf.cpu().numpy(), np.arange(16, dtype=np.float32) + rank)
        np.testing.assert_array_equal(w_leaf.cpu().numpy(), np.arange(16, dtype=np.float32) + 0.5)

        # Freshly produced private buffers alias storage in place across multiple buckets.
        base0 = torch.arange(32, dtype=torch.float32, device='cuda')
        base1 = torch.arange(32, 64, dtype=torch.float32, device='cuda')
        jt.sync([base0, base1], True, False)
        priv0 = base0 + float(rank)
        priv1 = base1 + float(rank)
        f0 = ops.nccl_all_reduce_deferred(priv0, 0, True, True, False)
        f1 = ops.nccl_all_reduce_deferred(priv1, 0, True, True, True)
        f1._add_dependency([f0])
        joined = nccl.nccl_wait_buckets([f0, f1])
        jt.sync(joined, True, False)
        np.testing.assert_array_equal(joined[0].cpu().numpy(), np.arange(32, dtype=np.float32) + 0.5)
        np.testing.assert_array_equal(joined[1].cpu().numpy(), np.arange(32, 64, dtype=np.float32) + 0.5)


@jt.flag_scope(backend_fallback='error')
def test_captured_multi_bucket_ddp_adamw_per_bucket_wait_parity():
    rank = dist.get_rank()
    rng = np.random.default_rng(271)
    weights = [rng.normal(0, 0.1, (16, 16)).astype('float32') for _ in range(8)]
    inputs = [rng.normal(size=(4, 16)).astype('float32') for _ in range(2)]

    class Chain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ParameterList([
                torch.nn.Parameter(torch.tensor(w, device='cuda')) for w in weights
            ])

        def forward(self, x):
            h = x
            for w in self.layers:
                h = torch.tanh(h @ w)
            return h

    model = Chain()
    ddp = torch.nn.parallel.DistributedDataParallel(model, bucket_cap_mb=2048 / 1024**2)
    optimizer = torch.optim.AdamW(ddp.parameters(), lr=0.01, weight_decay=0.02)

    def step(x):
        loss = ddp(x).square().mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return loss.detach()

    runner = torch.compile(step, mode='reduce-overhead', dynamic=False)
    x = torch.tensor(inputs[rank], device='cuda')
    expected = [w.astype('float64') for w in weights]
    m_state = [np.zeros_like(w) for w in expected]
    v_state = [np.zeros_like(w) for w in expected]
    before = jt.core.backend_fallback_count()
    try:
        for step_idx in range(1, 10):
            grads = [np.zeros_like(w) for w in expected]
            losses = []
            for inp in inputs:
                acts = [inp.astype('float64')]
                for w in expected:
                    acts.append(np.tanh(acts[-1] @ w))
                out = acts[-1]
                losses.append(np.mean(out**2))
                dh = 2.0 * out / out.size
                for idx in range(len(expected) - 1, -1, -1):
                    dz = dh * (1.0 - acts[idx + 1] ** 2)
                    grads[idx] += (acts[idx].T @ dz) / 2.0
                    dh = dz @ expected[idx].T
            loss = runner(x)
            assert loss.item() == pytest.approx(losses[rank], rel=2e-5, abs=1e-6)
            for i in range(len(expected)):
                m_state[i] = 0.9 * m_state[i] + 0.1 * grads[i]
                v_state[i] = 0.999 * v_state[i] + 0.001 * (grads[i] ** 2)
                expected[i] *= 1.0 - 0.01 * 0.02
                expected[i] -= 0.01 * (m_state[i] / (1.0 - 0.9**step_idx)) / (
                    np.sqrt(v_state[i] / (1.0 - 0.999**step_idx)) + 1e-8)
            for actual, ref in zip(model.layers, expected):
                np.testing.assert_allclose(actual.detach().cpu().numpy(), ref, rtol=3e-5, atol=2e-6)
        assert runner.stats['graph'] >= 4, runner._graph_refused
        assert jt.core.backend_fallback_count() == before
    finally:
        runner.invalidate()
