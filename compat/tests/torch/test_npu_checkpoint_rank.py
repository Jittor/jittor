"""Checkpoint a nonzero ACL rank without staging through device zero."""
import io

import numpy as np
import pytest

import jittor as jt
from jittor._core.var import device_scope_like
from jittor.compat.torch.serialization import portable as _portable


def _require_two_npus():
    import torch

    if not hasattr(torch, "npu") or not torch.npu.is_available() or torch.npu.device_count() < 2:
        pytest.skip("requires two visible NPUs")
    return torch


@pytest.mark.npu
def test_npu_checkpoint_nonzero_rank():
    torch = _require_two_npus()
    previous = torch.npu.current_device()
    try:
        torch.npu.set_device(1)
        x = torch.arange(12, dtype=torch.float16, device="npu:1")
        y = torch.tensor([7.25, -1.5], dtype=torch.float32, device="npu:1")
        address = x.data_ptr()
        buf = io.BytesIO()
        torch.save({"x": x, "y": y, "view": x[2:6]}, buf)
        assert x.device.index == 1 and x.data_ptr() == address
        assert y.device.index == 1 and torch.npu.current_device() == 1
        buf.seek(0)
        values = torch.load(buf, map_location="cpu", weights_only=False)
        np.testing.assert_array_equal(values["x"].numpy(), np.arange(12, dtype=np.float16))
        np.testing.assert_array_equal(values["y"].numpy(), np.array([7.25, -1.5], dtype=np.float32))
        np.testing.assert_array_equal(values["view"].numpy(), np.arange(2, 6, dtype=np.float16))
        assert values["x"].untyped_storage().data_ptr() == values["view"].untyped_storage().data_ptr()
    finally:
        torch.npu.set_device(previous)


@pytest.mark.npu
def test_npu_checkpoint_native_jt_var_on_nonzero_rank():
    torch = _require_two_npus()
    previous = torch.npu.current_device()
    try:
        for active_rank in (0, 1):
            torch.npu.set_device(active_rank)
            raw = np.arange(8, dtype=np.float32) * 0.5 - 1.0
            with jt.flag_scope(use_cuda=1):
                native = jt.array(raw).to_device(1)
                native.sync()
            assert type(native) is jt.Var
            assert native.device == "npu:1"
            buf = io.BytesIO()
            torch.save({"v": native}, buf)
            assert native.device == "npu:1"
            assert torch.npu.current_device() == active_rank
            buf.seek(0)
            loaded = torch.load(buf, map_location="cpu", weights_only=False)
            np.testing.assert_array_equal(loaded["v"].numpy(), raw)
    finally:
        torch.npu.set_device(previous)


@pytest.mark.npu
def test_npu_checkpoint_shared_view_and_mixed_cpu_npu1():
    torch = _require_two_npus()
    previous = torch.npu.current_device()
    try:
        torch.npu.set_device(1)
        flat = torch.arange(16, dtype=torch.float32, device="npu:1")
        base = flat.reshape(4, 4)
        shared_view = flat[4:12]
        strided_view = base[:, 1::2]
        assert base.untyped_storage().data_ptr() == shared_view.untyped_storage().data_ptr()
        cpu_tensor = torch.tensor([1.0, -2.0, 3.5], dtype=torch.float32, device="cpu")
        with jt.flag_scope(use_cuda=1):
            native_npu1 = jt.array(np.array([4.0, 5.0, 6.0], dtype=np.float32)).to_device(1)
            native_npu1.sync()
        base_ptr = base.data_ptr()

        buf = io.BytesIO()
        torch.save(
            {
                "cpu": cpu_tensor,
                "base": base,
                "shared": shared_view,
                "strided": strided_view,
                "native": native_npu1,
            },
            buf,
        )
        assert base.device.index == 1 and base.data_ptr() == base_ptr
        assert native_npu1.device == "npu:1"
        assert torch.npu.current_device() == 1

        buf.seek(0)
        loaded = torch.load(buf, map_location="cpu", weights_only=False)
        np.testing.assert_array_equal(loaded["cpu"].numpy(), np.array([1.0, -2.0, 3.5], dtype=np.float32))
        expected_base = np.arange(16, dtype=np.float32).reshape(4, 4)
        np.testing.assert_array_equal(loaded["base"].numpy(), expected_base)
        np.testing.assert_array_equal(loaded["shared"].numpy(), np.arange(4, 12, dtype=np.float32))
        np.testing.assert_array_equal(loaded["strided"].numpy(), expected_base[:, 1::2])
        np.testing.assert_array_equal(loaded["native"].numpy(), np.array([4.0, 5.0, 6.0], dtype=np.float32))
        assert loaded["base"].untyped_storage().data_ptr() == loaded["shared"].untyped_storage().data_ptr()
    finally:
        torch.npu.set_device(previous)


@pytest.mark.npu
def test_fetch_arrays_noncontiguous_rank1_under_conflicting_rank0_scope():
    torch = _require_two_npus()
    previous = torch.npu.current_device()
    try:
        torch.npu.set_device(0)
        rank0_anchor = torch.zeros(4, dtype=torch.float32, device="npu:0")
        rank0_anchor.sync()
        torch.npu.set_device(1)
        base = torch.arange(12, dtype=torch.float32, device="npu:1").reshape(3, 4)
        base.sync()
        transposed = base.transpose(0, 1)
        assert not transposed.is_contiguous()
        assert transposed.device.index == 1

        observed_devices = []
        orig_fetch_sync = jt.fetch_sync

        def spy_fetch_sync(operands):
            observed_devices.extend(str(getattr(op, "device", "")) for op in operands)
            return orig_fetch_sync(operands)

        with device_scope_like(rank0_anchor, prefer_reference=True):
            assert torch.npu.current_device() == 0
            jt.fetch_sync = spy_fetch_sync
            try:
                arrays = _portable._fetch_arrays([transposed])
            finally:
                jt.fetch_sync = orig_fetch_sync
            assert torch.npu.current_device() == 0
        assert observed_devices == ["npu:1"]
        expected = np.arange(12, dtype=np.float32).reshape(3, 4).T
        np.testing.assert_array_equal(arrays[0], expected)
        assert transposed.device.index == 1
        assert torch.npu.current_device() == 1
    finally:
        torch.npu.set_device(previous)


@pytest.mark.npu
def test_npu_checkpoint_cpu_only_and_d2h_copy_stay_off_nonzero_acl_path(monkeypatch):
    torch = _require_two_npus()
    previous = torch.npu.current_device()
    try:
        torch.npu.set_device(1)
        cpu_plain = torch.tensor([1.5, -2.5, 3.0], dtype=torch.float32, device="cpu")
        npu1_src = torch.tensor([9.0, 10.0], dtype=torch.float32, device="npu:1")
        cpu_from_npu1 = npu1_src.cpu()
        cpu_from_npu1.sync()
        with jt.flag_scope(use_cuda=1):
            native_npu1 = jt.array(np.array([11.0, 12.0], dtype=np.float32)).to_device(1)
            native_cpu_from_npu1 = native_npu1.cpu()
            native_cpu_from_npu1.sync()

        assert not _portable._is_nonzero_acl_device(cpu_plain)
        assert not _portable._is_nonzero_acl_device(cpu_from_npu1)
        assert not _portable._is_nonzero_acl_device(native_cpu_from_npu1)

        called_fetch_sync = []
        orig_fetch_sync = jt.fetch_sync

        def spy_fetch_sync(operands):
            called_fetch_sync.append(len(operands))
            return orig_fetch_sync(operands)

        monkeypatch.setattr(jt, "fetch_sync", spy_fetch_sync)
        buf = io.BytesIO()
        torch.save(
            {
                "plain": cpu_plain,
                "from_npu1": cpu_from_npu1,
                "native_from_npu1": native_cpu_from_npu1,
            },
            buf,
        )
        assert called_fetch_sync == []
        assert torch.npu.current_device() == 1
        buf.seek(0)
        loaded = torch.load(buf, map_location="cpu", weights_only=False)
        np.testing.assert_array_equal(loaded["plain"].numpy(), np.array([1.5, -2.5, 3.0], dtype=np.float32))
        np.testing.assert_array_equal(loaded["from_npu1"].numpy(), np.array([9.0, 10.0], dtype=np.float32))
        np.testing.assert_array_equal(loaded["native_from_npu1"].numpy(), np.array([11.0, 12.0], dtype=np.float32))
    finally:
        torch.npu.set_device(previous)
