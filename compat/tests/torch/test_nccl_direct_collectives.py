"""Two-rank NCCL regression tests for native non-sum all_reduce and direct collectives.

Run via python/jittor/distributed/launch.py -n 2 --backend nccl --logdir ...
with JITTOR_TORCH_SHIM=1 and isolated rank caches.
"""
import os

import numpy as np
import pytest
import torch
import jittor as jt
from jittor._runtime import forbid_backend_fallbacks


@pytest.mark.skipif(os.environ.get("JT_NCCL_WORLD_SIZE") != "2",
                    reason="requires actual two-rank NCCL allocation")
def test_nccl_all_reduce_ops_and_direct_collectives():
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl")
    rank = torch.distributed.get_rank()
    world = torch.distributed.get_world_size()
    assert world == 2

    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        # 1. Native MAX/MIN/PRODUCT/SUM/AVG across uint8, bool, float32, bfloat16, int64
        u8 = torch.tensor([rank], dtype=torch.uint8, device="cuda")
        torch.distributed.all_reduce(u8, op=torch.distributed.ReduceOp.MAX)
        assert int(u8.item()) == 1

        u8_min = torch.tensor([rank + 3], dtype=torch.uint8, device="cuda")
        torch.distributed.all_reduce(u8_min, op=torch.distributed.ReduceOp.MIN)
        assert int(u8_min.item()) == 3

        b = torch.tensor([rank == 1], dtype=torch.bool, device="cuda")
        torch.distributed.all_reduce(b, op=torch.distributed.ReduceOp.MAX)
        assert bool(b.item()) is True

        # Bool SUM uses logical OR semantics (default op and explicit SUM).
        b_sum = torch.tensor([rank == 0, False, True], dtype=torch.bool, device="cuda")
        torch.distributed.all_reduce(b_sum)
        assert b_sum.dtype == torch.bool
        assert b_sum.cpu().tolist() == [True, False, True]

        # Bool AVG is rejected with TypeError matching PyTorch 2.11 (#19165).
        with pytest.raises(TypeError):
            torch.distributed.all_reduce(
                torch.tensor([rank == 0, True], dtype=torch.bool, device="cuda"),
                op=torch.distributed.ReduceOp.AVG,
            )

        # Integer AVG preserves original dtype with truncating division toward zero.
        i32_avg = torch.tensor([rank + 1, rank + 2, -(rank + 1), -2], dtype=torch.int32, device="cuda")
        torch.distributed.all_reduce(i32_avg, op=torch.distributed.ReduceOp.AVG)
        assert i32_avg.dtype == torch.int32
        np.testing.assert_array_equal(i32_avg.cpu().numpy(), [1, 2, -1, -2])

        # uint8 AVG wraps modulo 256 during SUM before integer division, matching PyTorch (#19165).
        # w=2: [3+4, 4+5, 200+200, 250+250] mod 256 = [7, 9, 144, 244] // 2 = [3, 4, 72, 122].
        u8_avg = torch.tensor([rank + 3, rank + 4, 200, 250], dtype=torch.uint8, device="cuda")
        torch.distributed.all_reduce(u8_avg, op=torch.distributed.ReduceOp.AVG)
        assert u8_avg.dtype == torch.uint8
        np.testing.assert_array_equal(u8_avg.cpu().numpy(), [3, 4, 72, 122])

        u8_wrap = torch.tensor([200 + rank, 201 + rank, 250 + rank, 255 - rank], dtype=torch.uint8, device="cuda")
        u8_snap = u8_wrap.int32() + 1
        work_u8 = torch.distributed.all_reduce(u8_wrap, op=torch.distributed.ReduceOp.AVG, async_op=True)
        work_u8.wait()
        assert u8_wrap.dtype == torch.uint8
        np.testing.assert_array_equal(u8_wrap.cpu().numpy(), [72, 73, 122, 126])
        np.testing.assert_array_equal(u8_snap.cpu().numpy(), [201 + rank, 202 + rank, 251 + rank, 256 - rank])

        i64_avg = torch.tensor([rank + 10, -(rank + 1)], dtype=torch.int64, device="cuda")
        torch.distributed.all_reduce(i64_avg, op=torch.distributed.ReduceOp.AVG)
        assert i64_avg.dtype == torch.int64
        np.testing.assert_array_equal(i64_avg.cpu().numpy(), [10, -1])

        # Subgroup ProcessGroup path: bool SUM and integer AVG.
        pg_all = torch.distributed.new_group([0, 1])
        b_pg = torch.tensor([rank == 0, False], dtype=torch.bool, device="cuda")
        torch.distributed.all_reduce(b_pg, op=torch.distributed.ReduceOp.SUM, group=pg_all)
        assert b_pg.dtype == torch.bool
        assert b_pg.cpu().tolist() == [True, False]
        i32_pg = torch.tensor([rank + 1, -(rank + 1)], dtype=torch.int32, device="cuda")
        torch.distributed.all_reduce(i32_pg, op=torch.distributed.ReduceOp.AVG, group=pg_all)
        assert i32_pg.dtype == torch.int32
        np.testing.assert_array_equal(i32_pg.cpu().numpy(), [1, -1])
        u8_pg = torch.tensor([rank + 3, 200], dtype=torch.uint8, device="cuda")
        torch.distributed.all_reduce(u8_pg, op=torch.distributed.ReduceOp.AVG, group=pg_all)
        assert u8_pg.dtype == torch.uint8
        np.testing.assert_array_equal(u8_pg.cpu().numpy(), [3, 72])

        f32 = torch.tensor([float(rank + 2), float(rank + 4)], dtype=torch.float32, device="cuda")
        torch.distributed.all_reduce(f32, op=torch.distributed.ReduceOp.PRODUCT)
        np.testing.assert_allclose(f32.cpu().numpy(), [6.0, 20.0])

        bf16 = torch.tensor([float(rank + 1), float(rank + 3)], dtype=torch.bfloat16, device="cuda")
        torch.distributed.all_reduce(bf16, op=torch.distributed.ReduceOp.AVG)
        np.testing.assert_allclose(bf16.float().cpu().numpy(), [1.5, 3.5], rtol=1e-2, atol=1e-2)

        # Asymmetric AVG: rank 0 materialized, rank 1 has a pending reader on the same tensor.
        asym = torch.tensor([float(rank + 1), float(rank + 5)], dtype=torch.float32, device="cuda")
        asym.sync()
        snap_asym = asym * 2.0 if rank == 1 else None
        torch.distributed.all_reduce(asym, op=torch.distributed.ReduceOp.AVG)
        np.testing.assert_allclose(asym.cpu().numpy(), [1.5, 5.5], rtol=1e-5, atol=1e-5)
        if snap_asym is not None:
            np.testing.assert_allclose(snap_asym.cpu().numpy(), [4.0, 12.0], rtol=1e-5, atol=1e-5)

        i64 = torch.tensor([rank * 10 + 1, rank * 10 + 2], dtype=torch.int64, device="cuda")
        torch.distributed.all_reduce(i64, op=torch.distributed.ReduceOp.MAX)
        np.testing.assert_array_equal(i64.cpu().numpy(), [11, 12])

        # 2. Direct all_gather_into_tensor & reduce_scatter_tensor (including narrowed views & pending readers)
        shard = torch.tensor([rank * 4 + i for i in range(4)], dtype=torch.float32, device="cuda")
        out_ag = torch.empty(8, dtype=torch.float32, device="cuda")
        ptr_ag = out_ag.data_ptr()
        torch.distributed.all_gather_into_tensor(out_ag, shard)
        assert out_ag.data_ptr() == ptr_ag
        np.testing.assert_allclose(out_ag.cpu().numpy(), [0, 1, 2, 3, 4, 5, 6, 7])

        # Pending reader on destination must still see pre-collective snapshot.
        out_rs = torch.full((4,), 9.0, dtype=torch.float32, device="cuda")
        snap = out_rs * 2.0
        inp_rs = torch.tensor(
            [1.0 + rank, 2.0 + rank, 3.0 + rank, 4.0 + rank,
             5.0 + rank, 6.0 + rank, 7.0 + rank, 8.0 + rank],
            dtype=torch.float32, device="cuda",
        )
        torch.distributed.reduce_scatter_tensor(out_rs, inp_rs, op=torch.distributed.ReduceOp.SUM)
        np.testing.assert_allclose(snap.cpu().numpy(), [18.0, 18.0, 18.0, 18.0])
        expected_rs = [3.0, 5.0, 7.0, 9.0] if rank == 0 else [11.0, 13.0, 15.0, 17.0]
        np.testing.assert_allclose(out_rs.cpu().numpy(), expected_rs)
