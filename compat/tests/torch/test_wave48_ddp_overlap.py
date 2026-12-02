"""2-GPU CUDA DDP overlap, sparse scatter-add decomposition, and deadlock-safety tests."""
import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
import jittor as jt


pytestmark = [pytest.mark.cuda, pytest.mark.skipif(
    not torch.cuda.is_available() or not dist.is_initialized() or dist.get_world_size() != 2,
    reason='requires two real CUDA ranks',
)]


@jt.flag_scope(backend_fallback='error')
def test_deferred_all_gather_and_wait_buckets_deadlock_safety():
    rank = dist.get_rank()
    ops = jt.compile_extern.nccl_ops
    nccl = jt.compile_extern.nccl
    with torch.no_grad():
        a = torch.arange(32, dtype=torch.float32, device='cuda') + float(rank)
        b = torch.arange(32, 64, dtype=torch.float32, device='cuda') + 2.0 * float(rank)
        idx = torch.tensor([rank * 2, rank * 2 + 1, 5, 6], dtype=torch.int64, device='cuda')
        val = torch.full((4, 8), float(rank + 1), dtype=torch.float32, device='cuda')
        jt.sync([a, b, idx, val], True, False)

        # Build chained deferred all-reduce + deferred all-gather futures.
        f0 = ops.nccl_all_reduce_many([a + 1.0], 0, True, True, True)[0]
        f1 = ops.nccl_all_reduce_many([b + 1.0], 0, True, True, True)[0]
        f1._add_dependency([f0])
        g0 = ops.nccl_all_gather(idx, 0, True)
        g0._add_dependency([f1])
        g1 = ops.nccl_all_gather(val, 0, True)
        g1._add_dependency([g0])
        joined = nccl.nccl_wait_buckets([f0, f1, g0, g1])

        # Rank 0 reads only the first dense output; rank 1 reads only the last
        # gathered output. Both ranks must still launch every collective in order.
        if rank == 0:
            jt.sync([joined[0]], True, False)
            np.testing.assert_allclose(joined[0].cpu().numpy(), np.arange(32, dtype=np.float32) + 1.5)
        else:
            jt.sync([joined[3]], True, False)
            want = np.concatenate([np.full((4, 8), 1.0, dtype=np.float32),
                                   np.full((4, 8), 2.0, dtype=np.float32)], axis=0)
            np.testing.assert_allclose(joined[3].cpu().numpy(), want)
        jt.sync(joined, True, False)
        np.testing.assert_array_equal(joined[2].cpu().numpy(), np.array([0, 1, 5, 6, 2, 3, 5, 6], dtype=np.int64))


@jt.flag_scope(backend_fallback='error')
def test_sparse_embedding_ddp_captured_parity_untied():
    rank = dist.get_rank()
    rng = np.random.default_rng(4801)
    vocab, dim = 32768, 128  # 16 MiB FP32 table (>= 8 MiB sparse threshold)
    w_emb_init = rng.normal(0.0, 0.05, (vocab, dim)).astype('float32')
    w_mid_init = rng.normal(0.0, 0.05, (dim, dim)).astype('float32')
    w_head_init = rng.normal(0.0, 0.05, (dim, 16)).astype('float32')
    # Include duplicate token ids and padding_idx=0 across ranks
    ids_per_rank = [
        np.array([[0, 3, 7, 3, 15, 1024, 2048, 7],
                  [9, 0, 15, 500, 500, 12, 33, 44]], dtype='int64'),
        np.array([[7, 15, 0, 99, 99, 2048, 30000, 3],
                  [0, 12, 44, 500, 600, 700, 800, 0]], dtype='int64'),
    ]

    class UntiedEmbNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, dim, padding_idx=0)
            with torch.no_grad():
                self.emb.weight.copy_(torch.tensor(w_emb_init))
            self.mid = torch.nn.Parameter(torch.tensor(w_mid_init))
            self.head = torch.nn.Parameter(torch.tensor(w_head_init))

        def forward(self, ids):
            x = self.emb(ids)
            h = torch.tanh(x @ self.mid)
            return h @ self.head

    model = UntiedEmbNet().to('cuda')
    ddp = torch.nn.parallel.DistributedDataParallel(model, bucket_cap_mb=0.05)
    opt = torch.optim.AdamW(ddp.parameters(), lr=1e-2, weight_decay=1e-2)

    def step(ids):
        loss = ddp(ids).square().mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss.detach()

    runner = torch.compile(step, mode='reduce-overhead', dynamic=False)
    ids_t = torch.tensor(ids_per_rank[rank], dtype=torch.int64, device='cuda')

    ref_w = [w_emb_init.astype('float64'), w_mid_init.astype('float64'), w_head_init.astype('float64')]
    ref_m = [np.zeros_like(w) for w in ref_w]
    ref_v = [np.zeros_like(w) for w in ref_w]
    before = jt.core.backend_fallback_count()
    try:
        for step_idx in range(1, 7):
            grads = [np.zeros_like(w) for w in ref_w]
            losses = []
            for r_ids in ids_per_rank:
                x = ref_w[0][r_ids]
                z = x @ ref_w[1]
                h = np.tanh(z)
                out = h @ ref_w[2]
                losses.append(float(np.mean(out ** 2)))
                dout = 2.0 * out / out.size
                grads[2] += np.einsum('bsi,bso->io', h, dout) / 2.0
                dh = dout @ ref_w[2].T
                dz = dh * (1.0 - h ** 2)
                grads[1] += np.einsum('bsi,bso->io', x, dz) / 2.0
                dx = dz @ ref_w[1].T
                dx[r_ids == 0] = 0.0
                np.add.at(grads[0], r_ids, dx / 2.0)

            loss = runner(ids_t)
            assert loss.item() == pytest.approx(losses[rank], rel=2e-5, abs=1e-6)
            for i in range(3):
                ref_m[i] = 0.9 * ref_m[i] + 0.1 * grads[i]
                ref_v[i] = 0.999 * ref_v[i] + 0.001 * (grads[i] ** 2)
                ref_w[i] *= (1.0 - 1e-2 * 1e-2)
                ref_w[i] -= 1e-2 * (ref_m[i] / (1.0 - 0.9 ** step_idx)) / (
                    np.sqrt(ref_v[i] / (1.0 - 0.999 ** step_idx)) + 1e-8)

            # Check touched rows + padding_idx=0 row + dense weights
            emb_actual = model.emb.weight.detach().cpu().numpy()
            touched = np.unique(np.concatenate([ids_per_rank[0].ravel(), ids_per_rank[1].ravel()]))
            np.testing.assert_allclose(emb_actual[touched], ref_w[0][touched], rtol=3e-5, atol=5e-6)
            np.testing.assert_allclose(model.mid.detach().cpu().numpy(), ref_w[1], rtol=3e-5, atol=5e-6)
            np.testing.assert_allclose(model.head.detach().cpu().numpy(), ref_w[2], rtol=3e-5, atol=5e-6)

        specs = ddp._jittor_ddp_state.sparse_scatter_specs
        assert specs == {model.emb.weight._jittor_ddp_order: (16, False)}, specs
        assert runner.stats['graph'] >= 2, runner._graph_refused
        assert jt.core.backend_fallback_count() == before
    finally:
        runner.invalidate()


@jt.flag_scope(backend_fallback='error')
def test_sparse_tied_embedding_ddp_captured_parity():
    rank = dist.get_rank()
    rng = np.random.default_rng(4802)
    vocab, dim = 32768, 128  # 16 MiB tied embedding + lm_head
    w_emb_init = rng.normal(0.0, 0.03, (vocab, dim)).astype('float32')
    w_layers_init = [rng.normal(0.0, 0.08, (dim, dim)).astype('float32') for _ in range(5)]
    ids_per_rank = [
        np.array([[1, 5, 17, 17, 4096, 12000], [8, 9, 10, 11, 12, 13]], dtype='int64'),
        np.array([[17, 25, 4096, 30000, 1, 2], [13, 14, 15, 16, 17, 18]], dtype='int64'),
    ]

    class TiedEmbLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Parameter(torch.tensor(w_emb_init))
            self.layers = torch.nn.ParameterList([
                torch.nn.Parameter(torch.tensor(w)) for w in w_layers_init
            ])

        def forward(self, ids):
            h = F.embedding(ids, self.emb)
            for w in self.layers:
                h = torch.tanh(h @ w)
            # Tied lm_head: matmul against emb.T
            return h @ self.emb.t()

    model = TiedEmbLM().to('cuda')
    ddp = torch.nn.parallel.DistributedDataParallel(model, bucket_cap_mb=0.05)
    opt = torch.optim.AdamW(ddp.parameters(), lr=5e-3, weight_decay=1e-2)

    def step(ids):
        loss = ddp(ids).square().mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss.detach()

    runner = torch.compile(step, mode='reduce-overhead', dynamic=False)
    ids_t = torch.tensor(ids_per_rank[rank], dtype=torch.int64, device='cuda')

    ref_w = [w_emb_init.astype('float64')] + [w.astype('float64') for w in w_layers_init]
    ref_m = [np.zeros_like(w) for w in ref_w]
    ref_v = [np.zeros_like(w) for w in ref_w]
    before = jt.core.backend_fallback_count()
    try:
        for step_idx in range(1, 7):
            grads = [np.zeros_like(w) for w in ref_w]
            losses = []
            for r_ids in ids_per_rank:
                acts = [ref_w[0][r_ids]]
                for w in ref_w[1:]:
                    acts.append(np.tanh(acts[-1] @ w))
                logits = acts[-1] @ ref_w[0].T
                losses.append(float(np.mean(logits ** 2)))
                dlogits = 2.0 * logits / logits.size
                # lm_head weight grad
                grads[0] += np.einsum('bsv,bsd->vd', dlogits, acts[-1]) / 2.0
                dh = dlogits @ ref_w[0]
                for idx_l in range(len(w_layers_init) - 1, -1, -1):
                    dz = dh * (1.0 - acts[idx_l + 1] ** 2)
                    grads[idx_l + 1] += np.einsum('bsi,bso->io', acts[idx_l], dz) / 2.0
                    dh = dz @ ref_w[idx_l + 1].T
                np.add.at(grads[0], r_ids, dh / 2.0)

            loss = runner(ids_t)
            assert loss.item() == pytest.approx(losses[rank], rel=3e-5, abs=1e-6)
            for i in range(len(ref_w)):
                ref_m[i] = 0.9 * ref_m[i] + 0.1 * grads[i]
                ref_v[i] = 0.999 * ref_v[i] + 0.001 * (grads[i] ** 2)
                ref_w[i] *= (1.0 - 5e-3 * 1e-2)
                ref_w[i] -= 5e-3 * (ref_m[i] / (1.0 - 0.9 ** step_idx)) / (
                    np.sqrt(ref_v[i] / (1.0 - 0.999 ** step_idx)) + 1e-8)

            emb_actual = model.emb.detach().cpu().numpy()
            touched = np.unique(np.concatenate([ids_per_rank[0].ravel(), ids_per_rank[1].ravel()]))
            np.testing.assert_allclose(emb_actual[touched], ref_w[0][touched], rtol=3e-5, atol=1e-6)
            np.testing.assert_allclose(emb_actual[:64], ref_w[0][:64], rtol=3e-5, atol=1e-6)
            for l_idx, p in enumerate(model.layers):
                np.testing.assert_allclose(p.detach().cpu().numpy(), ref_w[l_idx + 1], rtol=3e-5, atol=1e-6)

        state = ddp._jittor_ddp_state
        assert state.sparse_scatter_specs == {0: (12, True)}, state.sparse_scatter_specs
        # Captured order places tied lm_head base early (ahead of bottom layers),
        # while eager bucket_param_order keeps full emb grad at the end.
        assert state.captured_bucket_param_order.index(0) < state.bucket_param_order.index(0)
        assert runner.stats['graph'] >= 2, runner._graph_refused
        assert jt.core.backend_fallback_count() == before
    finally:
        runner.invalidate()


@jt.flag_scope(backend_fallback='error')
def test_sparse_scatter_ddp_subset_grad_no_deadlock():
    rank = dist.get_rank()
    rng = np.random.default_rng(4803)
    vocab, dim = 32768, 128
    w_emb = rng.normal(0.0, 0.05, (vocab, dim)).astype('float32')
    w_head = rng.normal(0.0, 0.05, (dim, 16)).astype('float32')
    ids_per_rank = [
        np.array([[2, 4, 6, 8]], dtype='int64'),
        np.array([[4, 6, 10, 12]], dtype='int64'),
    ]

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Parameter(torch.tensor(w_emb))
            self.head = torch.nn.Parameter(torch.tensor(w_head))

        def forward(self, ids):
            return F.embedding(ids, self.emb) @ self.head

    model = Model().to('cuda')
    ddp = torch.nn.parallel.DistributedDataParallel(model, bucket_cap_mb=0.05)

    def step_subset(ids):
        loss = ddp(ids).square().mean()
        loss.backward()
        # Rank 0 reads only head.grad (dense); rank 1 reads only emb.grad (sparse).
        out = model.head.grad.sum() if rank == 0 else model.emb.grad.sum()
        model.emb.grad = None
        model.head.grad = None
        return out.detach()

    runner = torch.compile(step_subset, mode='reduce-overhead', dynamic=False)
    ids_t = torch.tensor(ids_per_rank[rank], dtype=torch.int64, device='cuda')
    try:
        for _ in range(4):
            val = runner(ids_t)
            assert np.isfinite(val.item())
        assert ddp._jittor_ddp_state.sparse_scatter_specs == {0: (4, False)}
    finally:
        runner.invalidate()
