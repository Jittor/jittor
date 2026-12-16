"""Dedicated CUDA segments must remain reclaimable across buffer churn."""

import pytest
import torch
import jittor as jt


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
_MIB = 1 << 20


def _buffer(mib):
    result = torch.empty((mib, _MIB // 4), device="cuda", dtype=torch.float32)
    result.sync()
    return result


def test_reclaim_dedicated_segments_between_gather_rounds():
    # Bound the working space independently of card size. Only reserve the
    # ballast, without filling it or creating a host copy.
    jt.gc()
    free, total = torch.cuda.mem_get_info()
    if free < total // 2 or free < 2048 * _MIB:
        pytest.skip("requires an idle CUDA device")
    ballast = _buffer(free // _MIB - 900)
    try:
        gathered = [_buffer(128) for _ in range(5)]
        del gathered
        kept, scratch = [], []
        for _ in range(5):
            kept.append(_buffer(16))
            scratch.append(_buffer(112))
        del scratch
        jt.gc()
        # Splitting each 128 MiB segment into 16 + 112 strands 560 MiB
        # even after gc. Only 260 MiB would be available for the next round.
        next_round = _buffer(512)
        assert next_round.is_cuda
        assert torch.cuda.memory_stats()["inactive_split_bytes.all.current"] < 16 * _MIB
        del kept, next_round
    finally:
        del ballast
        jt.gc()


def test_first_large_miss_trims_for_driver_headroom():
    jt.gc()
    free, total = torch.cuda.mem_get_info()
    if free < total * 7 // 8 or free < 4096 * _MIB:
        pytest.skip("requires an idle CUDA device")
    ballast = _buffer(free // _MIB - 768)
    try:
        cached = _buffer(128)
        del cached
        before = torch.cuda.memory_reserved()
        large = _buffer(512)
        assert torch.cuda.memory_reserved() <= before + 384 * _MIB
        del large
    finally:
        del ballast
        jt.gc()


@pytest.fixture
def pressure():
    jt.gc()
    free, total = torch.cuda.mem_get_info()
    if free < total // 2:
        pytest.skip("requires an idle CUDA device")
    reserve = _buffer(total // (3 * _MIB) + 1)
    yield
    del reserve
    jt.gc()


def test_reuse_dedicated_segment_with_rounding_slack(pressure):
    first = _buffer(48)
    ptr = first.data_ptr()
    del first
    second = _buffer(47)
    assert second.data_ptr() == ptr


def test_skip_whole_segment_to_reuse_split_tail():
    jt.gc()
    free, total = torch.cuda.mem_get_info()
    if free < total // 2:
        pytest.skip("requires an idle CUDA device")
    whole = _buffer(48)
    large = _buffer(80)
    ptr = large.data_ptr()
    del large
    prefix = _buffer(24)
    assert prefix.data_ptr() == ptr
    del whole
    # This miss flushes the whole segment from the fast bin into the tree.
    ballast = _buffer(total // (3 * _MIB) + 1)
    try:
        part = _buffer(32)
        assert part.data_ptr() == ptr + 24 * _MIB
    finally:
        del ballast, prefix
        jt.gc()
