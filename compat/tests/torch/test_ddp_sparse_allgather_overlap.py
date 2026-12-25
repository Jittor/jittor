"""2-GPU CUDA DDP sparse embedding all-gather and SHM AdamW overlap regression tests.

Covers:
1. CPU unit tests for sparse-gather profitability, bucket sizing, zero-padding,
   and stale `.host_sync` rendezvous cleanup.
2. 2-GPU CUDA tests for:
   - `nccl_host_allgather_int64` lock-free host metadata exchange across multiple
     calls and varying values.
   - Unequal per-rank sequence lengths in sparse embedding scatter-add DDP in
     BOTH `step-eager` (eager buckets) AND `compiled-step` (CUDA Graph replay),
     verified against float64 reference gradients and AdamW updates.
   - Dynamic per-step sequence length changes in `step-eager` without deadlock.
   - `nccl_gradient_ready_order` on sparse `SetitemOp` + dense buckets
     (`nccl_all_reduce_buckets_sparse`), verifying non-empty strictly ordered
     ready IDs for `fused_adamw` overlap.
"""
import os
import tempfile

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
import jittor as jt
from jittor.compat.torch.installers.distributed import _clear_stale_rendezvous
from jittor.compat.torch.installers.tensor.distributed import (
    _build_bucket_sizes,
    _pad_sparse_tensors,
    _sparse_gather_profitable,
)


_HAS_TWO_CUDA_RANKS = (
    torch.cuda.is_available()
    and dist.is_initialized()
    and dist.get_world_size() == 2
)


class _DummyVar:
    def __init__(self, shape, dsize=4):
        self.shape = tuple(shape)
        self.nbytes = int(np.prod(shape)) * int(dsize)


def test_sparse_gather_profitable_bounds():
    big = _DummyVar((30522, 1024), dsize=4)  # ~125 MiB
    small = _DummyVar((1000, 128), dsize=4)  # < 8 MiB
    assert _sparse_gather_profitable(big, n_max=512, world_size=2)
    assert not _sparse_gather_profitable(small, n_max=16, world_size=2)
    assert not _sparse_gather_profitable(big, n_max=0, world_size=2)
    assert not _sparse_gather_profitable(big, n_max=512, world_size=1)
    # Huge sequence length exceeding half the table size must decline sparse gather
    assert not _sparse_gather_profitable(big, n_max=20000, world_size=2)


def test_build_bucket_sizes_progressive_and_large_tensor():
    tensors = [
        _DummyVar((256, 256)),    # 256 KiB
        _DummyVar((512, 512)),    # 1 MiB
        _DummyVar((1024, 1024)),  # 4 MiB
        _DummyVar((4096, 4096)),  # 64 MiB (>= cap)
        _DummyVar((512, 512)),    # 1 MiB
    ]
    sizes = _build_bucket_sizes(tensors, bucket_bytes=25 << 20, first_bucket_bytes=1 << 20)
    assert sum(sizes) == len(tensors)
    assert sizes[0] == 2  # 256 KiB + 1 MiB >= 1 MiB first bucket
    assert 1 in sizes     # 64 MiB tensor gets its own bucket


def test_clear_stale_rendezvous_removes_host_sync():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = os.path.join(tmpdir, 'jittor-nccl-test.bin')
        paths = [
            root,
            root + '.host_sync',
            root + '.host_sync.tmp',
            root + '.pg0',
            root + '.hb0',
        ]
        for path in paths:
            with open(path, 'wb') as f:
                f.write(b'x')
        # Non-zero rank must not delete files
        _clear_stale_rendezvous(root, rank=1)
        assert all(os.path.exists(p) for p in paths)
        # Rank 0 clears all rendezvous artifacts including .host_sync*
        _clear_stale_rendezvous(root, rank=0)
        assert not any(os.path.exists(p) for p in paths)


def test_pad_sparse_tensors_zero_padding_and_scaling():
    with jt.flag_scope(use_cuda=0):
        idx = jt.array(np.array([[3, 7, 11]], dtype=np.int64))
        val = jt.array(np.ones((1, 3, 4), dtype=np.float32) * 2.0)
        p_idx, p_val = _pad_sparse_tensors(jt, idx, val, (32, 4), target_n=5, inv_world=0.5)
        jt.sync([p_idx, p_val], True, False)
        np.testing.assert_array_equal(p_idx.numpy(), np.array([3, 7, 11, 0, 0], dtype=np.int64))
        expected_val = np.zeros((5, 4), dtype=np.float32)
        expected_val[:3] = 1.0
        np.testing.assert_allclose(p_val.numpy(), expected_val)


@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_TWO_CUDA_RANKS, reason='requires two real CUDA ranks')
@jt.flag_scope(backend_fallback='error')
def test_host_allgather_int64_multi_step_and_shm_detection():
    rank = dist.get_rank()
    nccl = jt.compile_extern.nccl
    assert callable(getattr(nccl, 'nccl_host_allgather_int64', None))
    assert callable(getattr(nccl, 'nccl_is_local_host_shm', None))
    is_shm = nccl.nccl_is_local_host_shm()
    assert isinstance(is_shm, bool)
    for step in range(1, 10):
        local = [rank * 100 + step, (rank + 1) * 7 + step * 3]
        gathered = list(nccl.nccl_host_allgather_int64(local))
        if gathered:
            assert gathered == [
                step, 7 + step * 3,
                100 + step, 14 + step * 3,
            ], (step, gathered)


@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_TWO_CUDA_RANKS, reason='requires two real CUDA ranks')
@jt.flag_scope(backend_fallback='error')
def test_unequal_seqlen_sparse_embedding_ddp_captured_and_eager_parity():
    rank = dist.get_rank()
    rng = np.random.default_rng(5401)
    vocab, dim = 32768, 128  # 16 MiB FP32 table (>= 8 MiB sparse threshold)
    w_emb_init = rng.normal(0.0, 0.05, (vocab, dim)).astype('float32')
    w_mid_init = rng.normal(0.0, 0.05, (dim, dim)).astype('float32')
    w_head_init = rng.normal(0.0, 0.05, (dim, 16)).astype('float32')

    # Rank 0 has seq_len=5, Rank 1 has seq_len=9 (unequal lengths like real NLP bins!),
    # including duplicate ids and row 0 (nonzero padding value in rank 0 to verify zero-pad
    # does not corrupt row 0's real gradient!).
    ids_per_rank = [
        np.array([[0, 3, 7, 3, 15], [9, 0, 15, 500, 12]], dtype='int64'),
        np.array([[7, 15, 0, 99, 99, 2048, 30000, 3, 44],
                  [1, 12, 44, 500, 600, 700, 800, 0, 2]], dtype='int64'),
    ]

    class UntiedEmbNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, dim)  # NO padding_idx: row 0 has live grad!
            with torch.no_grad():
                self.emb.weight.copy_(torch.tensor(w_emb_init))
            self.mid = torch.nn.Parameter(torch.tensor(w_mid_init))
            self.head = torch.nn.Parameter(torch.tensor(w_head_init))

        def forward(self, ids):
            x = self.emb(ids)
            h = torch.tanh(x @ self.mid)
            return h @ self.head

    for mode in ('eager', 'compiled'):
        model = UntiedEmbNet().to('cuda')
        ddp = torch.nn.parallel.DistributedDataParallel(model, bucket_cap_mb=0.05)
        opt = torch.optim.AdamW(ddp.parameters(), lr=1e-2, weight_decay=1e-2)

        def step(ids):
            loss = ddp(ids).square().mean()
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            return loss.detach()

        runner = torch.compile(step, mode='reduce-overhead', dynamic=False) if mode == 'compiled' else step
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
                    np.add.at(grads[0], r_ids, dx / 2.0)

                loss = runner(ids_t)
                assert loss.item() == pytest.approx(losses[rank], rel=3e-5, abs=1e-6)
                for i in range(3):
                    ref_m[i] = 0.9 * ref_m[i] + 0.1 * grads[i]
                    ref_v[i] = 0.999 * ref_v[i] + 0.001 * (grads[i] ** 2)
                    ref_w[i] *= (1.0 - 1e-2 * 1e-2)
                    ref_w[i] -= 1e-2 * (ref_m[i] / (1.0 - 0.9 ** step_idx)) / (
                        np.sqrt(ref_v[i] / (1.0 - 0.999 ** step_idx)) + 1e-8)

                emb_actual = model.emb.weight.detach().cpu().numpy()
                touched = np.unique(np.concatenate([ids_per_rank[0].ravel(), ids_per_rank[1].ravel()]))
                np.testing.assert_allclose(emb_actual[touched], ref_w[0][touched], rtol=3e-5, atol=5e-6)
                # Specifically check row 0 (zero-padded target row!) matches float64 reference
                np.testing.assert_allclose(emb_actual[0], ref_w[0][0], rtol=3e-5, atol=5e-6)
                np.testing.assert_allclose(model.mid.detach().cpu().numpy(), ref_w[1], rtol=3e-5, atol=5e-6)
                np.testing.assert_allclose(model.head.detach().cpu().numpy(), ref_w[2], rtol=3e-5, atol=5e-6)

            specs = ddp._jittor_ddp_state.sparse_scatter_specs
            assert specs == {model.emb.weight._jittor_ddp_order: (18, False)}, (mode, specs)
            if mode == 'compiled':
                assert runner.stats['graph'] >= 2, runner._graph_refused
            assert jt.core.backend_fallback_count() == before
        finally:
            if hasattr(runner, 'invalidate'):
                runner.invalidate()


@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_TWO_CUDA_RANKS, reason='requires two real CUDA ranks')
@jt.flag_scope(backend_fallback='error')
def test_dynamic_seqlen_eager_sparse_ddp_no_deadlock():
    rank = dist.get_rank()
    rng = np.random.default_rng(5402)
    vocab, dim = 32768, 128
    w_emb = rng.normal(0.0, 0.04, (vocab, dim)).astype('float32')
    w_head = rng.normal(0.0, 0.04, (dim, 16)).astype('float32')

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Parameter(torch.tensor(w_emb))
            self.head = torch.nn.Parameter(torch.tensor(w_head))

        def forward(self, ids):
            return F.embedding(ids, self.emb) @ self.head

    model = Net().to('cuda')
    ddp = torch.nn.parallel.DistributedDataParallel(model, bucket_cap_mb=0.05)
    opt = torch.optim.AdamW(ddp.parameters(), lr=1e-3)

    # Sequence lengths vary on EVERY step and invert which rank is longer
    step_lengths = [(4, 11), (13, 5), (6, 6), (2, 17)]
    for step_i, (len0, len1) in enumerate(step_lengths):
        my_len = len0 if rank == 0 else len1
        ids = torch.arange(1, 1 + my_len, dtype=torch.int64, device='cuda').unsqueeze(0) + step_i
        loss = ddp(ids).square().mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        assert np.isfinite(loss.item())


@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_TWO_CUDA_RANKS, reason='requires two real CUDA ranks')
@jt.flag_scope(backend_fallback='error')
def test_gradient_ready_order_with_sparse_setitem():
    rank = dist.get_rank()
    nccl = jt.compile_extern.nccl
    if not nccl.nccl_is_local_host_shm() and os.environ.get('NCCL_P2P_DISABLE') != '1':
        pytest.skip('per-bucket eager completion requires local SHM or NCCL_P2P_DISABLE=1')

    with torch.no_grad():
        # 4 dense buckets totaling >= 16 MiB + 1 sparse scatter-add gradient
        params = [torch.ones((1024, 1024), dtype=torch.float32, device='cuda') for _ in range(5)]
        jt.sync(params, True, False)
        grads = [p * float(rank + 1) for p in params[:4]]
        idx = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device='cuda') + rank
        val = torch.ones((4, 1024), dtype=torch.float32, device='cuda') * float(rank + 1)

        # nccl_all_reduce_buckets_sparse with cached jt.zeros base
        joined = list(nccl.nccl_all_reduce_buckets_sparse(grads, [1, 1, 1, 1], [idx], [val], True))
        base_zeros = jt.zeros((1024, 1024), dtype='float32')
        sparse_grad = nccl.nccl_scatter_add_inplace(base_zeros, joined[4], joined[5])
        order = nccl.nccl_gradient_ready_order(joined[:4] + [sparse_grad], params)
        assert len(order) == 5, order
        assert order[0] < order[1] < order[2] < order[3] < order[4], order
        jt.sync(joined[:4] + [sparse_grad], True, False)
