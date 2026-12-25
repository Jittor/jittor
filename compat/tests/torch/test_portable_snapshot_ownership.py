"""The portable checkpoint owns all host buffers until pickle finishes."""
import numpy as np
import pytest
from jittor.compat.torch.serialization.portable import _owned_snapshot


@pytest.mark.parametrize('dtype', [np.float16, np.int64])
def test_snapshot_reuses_only_private_storage(dtype):
    buffer = np.arange(12, dtype=dtype)
    assert _owned_snapshot(buffer) is buffer
    for borrowed in (buffer[1:7], buffer[::2]):
        snapshot = _owned_snapshot(borrowed)
        assert snapshot.flags.owndata
        assert not np.shares_memory(snapshot, buffer)
        assert snapshot.dtype == borrowed.dtype
        np.testing.assert_array_equal(snapshot, borrowed)
        buffer[:] = -1
        assert not np.shares_memory(snapshot, buffer)


@pytest.mark.cuda
def test_pinned_snapshot_lease_survives_exported_slice(monkeypatch):
    import gc
    import torch
    from jittor.compat.torch.serialization import _cuda_snapshot

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    n = 1 << 19
    pool = _cuda_snapshot._Staging(2 * n)
    monkeypatch.setattr(_cuda_snapshot, "_POOL", pool)
    source = torch.full((n,), 1.5, device="cuda", dtype=torch.float16)
    source.sync()
    torch.cuda.synchronize()
    staged = _cuda_snapshot.capture(torch, [source])
    assert list(staged) == [0]
    exported = memoryview(staged.pop(0)[::2])
    gc.collect()
    assert pool.take(torch, (n,), 2 * n) is None
    source.fill_(2.5)
    source.sync()
    torch.cuda.synchronize()
    spill = _cuda_snapshot.capture(torch, [source])[0]
    assert spill.flags.owndata and pool.used == 2 * n
    np.testing.assert_array_equal(spill, np.full(n, 2.5, np.float16))
    np.testing.assert_array_equal(np.asarray(exported), np.full(n // 2, 1.5, np.float16))
    exported.release()
    del exported
    gc.collect()
    reused = _cuda_snapshot.capture(torch, [source])[0]
    assert not reused.flags.owndata and pool.used == 2 * n
    assert not np.shares_memory(spill, reused)


@pytest.mark.cuda
def test_checkpoint_preserves_cuda_views_and_previous_snapshot(monkeypatch, tmp_path):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from jittor.compat.torch.serialization import _cuda_snapshot

    monkeypatch.setattr(_cuda_snapshot, "_POOL", _cuda_snapshot._Staging(2 << 30))
    monkeypatch.setenv("JITTOR_TORCH_CUDA_SNAPSHOT", "1")
    data = torch.full((1 << 20,), 1.25, device="cuda", dtype=torch.float16)
    view = data[16:-16]
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    torch.save({"base": data, "view": view}, first, pickle_protocol=5)
    data.fill_(2.5)
    torch.save({"base": data, "view": view}, second, pickle_protocol=5)
    for path, expected in ((first, 1.25), (second, 2.5)):
        restored = torch.load(path, weights_only=True, map_location="cuda")
        base, part = restored["base"], restored["view"]
        assert base.is_cuda and part.is_cuda
        assert part.storage_offset() == 16
        assert base.untyped_storage().data_ptr() == part.untyped_storage().data_ptr()
        np.testing.assert_array_equal(base.cpu().numpy(), np.full(1 << 20, expected, np.float16))


@pytest.mark.cuda
def test_mixed_staged_and_ordinary_checkpoint_order(monkeypatch):
    import io
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from jittor.compat.torch.serialization import _cuda_snapshot

    monkeypatch.setenv("JITTOR_TORCH_CUDA_SNAPSHOT", "1")
    original = _cuda_snapshot.capture
    observed = []

    def record(*args):
        result = original(*args)
        observed.append(tuple(result))
        return result

    monkeypatch.setattr(_cuda_snapshot, "capture", record)
    source = [torch.tensor([2.0], device="cuda"),
              torch.full((1 << 19,), 1.5, device="cuda", dtype=torch.float16),
              torch.tensor([-4.0], device="cuda")]
    buf = io.BytesIO()
    torch.save(source, buf)
    assert observed == [(1,)]
    buf.seek(0)
    first, middle, last = torch.load(buf, weights_only=True, map_location="cpu")
    assert first.item() == 2.0 and last.item() == -4.0
    np.testing.assert_array_equal(middle.numpy(), np.full(1 << 19, 1.5, np.float16))
