"""Logical snapshots, raw storage and placement must agree across codecs."""
import os
import textwrap

import jittor as jt
import numpy as np
import pytest
import torch

from _helpers.child_process import run_python_child
from jittor.compat.torch.serialization import portable, safetensors as codec


def _words(value):
    return value.contiguous().reinterpret_view(value.shape, "uint16").cpu().numpy()


def test_snapshot_on_cpu_keeps_rank_layout_and_file_order(tmp_path, monkeypatch):
    data = torch.tensor(np.arange(16, dtype=np.float32), device="cpu")
    left, right = data[1:5], data[6:12]
    empty = data[3:3].reshape(0, 1)
    before = (left.data_ptr(), right.data_ptr())
    packed = {"right": right, "empty": empty, "left": left,
              "scalar": torch.tensor(7., device="cpu"), "wide": np.array([2 ** 43], np.int64)}
    with monkeypatch.context() as patch:
        def unexpected(*args):
            pytest.fail("CPU values were routed through the ACL storage path")

        patch.setattr(portable, "_snapshot_storages", unexpected)
        path = tmp_path / "layout.safetensors"
        codec._save_file(packed, path)
        assert path.read_bytes() == codec._save_dict(packed)
    loaded = codec._load_file(path, device="cpu")
    assert list(loaded) == list(packed)
    assert tuple(loaded["scalar"].shape) == () and loaded["scalar"].item() == 7.
    assert tuple(loaded["empty"].shape) == (0, 1)
    assert loaded["wide"].tolist() == [2 ** 43]
    assert loaded["left"].tolist() == [1., 2., 3., 4.]
    assert loaded["right"].tolist() == [6., 7., 8., 9., 10., 11.]
    assert before == (left.data_ptr(), right.data_ptr())


def test_overlap_rejected_before_opening_destination(tmp_path):
    path = tmp_path / "never-truncate.safetensors"
    path.write_bytes(b"previous")
    base = torch.tensor(np.arange(10, dtype=np.float32), device="cpu")
    for tensors in ({"base": base, "again": base}, {"prefix": base[1:6], "suffix": base[4:8]}):
        with pytest.raises(RuntimeError, match="share memory"):
            codec._save_file(tensors, path)
    assert path.read_bytes() == b"previous"


def test_snapshot_checks_the_span_of_each_view_before_saving(tmp_path):
    base = torch.tensor(np.arange(16, dtype=np.float32), device="cpu")
    even, adjacent = base[:7:2], base[7:12]
    assert even.untyped_storage().data_ptr() == adjacent.untyped_storage().data_ptr()
    assert even.untyped_storage().nbytes() == adjacent.untyped_storage().nbytes() == 64
    assert even.stride() == (2,) and adjacent.storage_offset() == 7
    encoded = codec._save_dict({"adjacent": adjacent, "even": even})
    decoded = codec._load_bytes(encoded)
    assert decoded["even"].tolist() == [0., 2., 4., 6.]
    assert decoded["adjacent"].tolist() == [7., 8., 9., 10., 11.]

    # Overlap at the final strided element is invisible to a numel-based check.
    path = tmp_path / "strided.safetensors"
    path.write_bytes(encoded)
    with pytest.raises(RuntimeError, match="share memory"):
        codec._save_file({"even": even, "last": base[6:7]}, path)
    assert path.read_bytes() == encoded


def test_snapshot_bare_var_views_reuse_storage_identity():
    token = jt.core._set_tensor_frontend_type(jt.core.Var)
    try:
        base = jt.core.Var(np.arange(12, dtype=np.float32))
        view = base._strided_view((3, 2), (4, 1), 1)
    finally:
        jt.core._reset_tensor_frontend_type(token)
    assert type(view) is jt.core.Var
    with pytest.raises(RuntimeError, match="share memory"):
        codec._save_dict({"base": base, "view": view})
    result = codec._load_bytes(codec._save_dict({"view": view}))
    assert result["view"].tolist() == [[1., 2.], [5., 6.], [9., 10.]]


def test_bf16_payload_and_offset_view_round_trip_in_fresh_process(tmp_path):
    pytest.importorskip("safetensors.torch")
    words = np.array([[1, 0x8000, 0x7fa1], [0xff83, 0x7f80, 0x3f80]], np.uint16)
    src = torch.tensor(words, dtype="uint16", device="cpu").reinterpret_view(words.shape, "bfloat16")
    path = tmp_path / "weights.safetensors"
    codec._save_file({"words": src}, path, metadata={"origin": "cpu"})
    assert path.read_bytes().endswith(words.tobytes())
    with codec._PySafeOpen(path, device="cpu") as reader:
        np.testing.assert_array_equal(_words(reader.get_slice("words")[:, ::2]), words[:, ::2])
    base = torch.tensor([2., 3., 4., 5.], device="cpu")
    torch.save({"a": base, "b": base[1:3]}, tmp_path / "views.pt")
    result = run_python_child(["-c", textwrap.dedent("""
        from pathlib import Path
        import sys
        import jittor as jt
        from jittor.compat.shim import activate
        torch = activate(auto_scan_extensions=False, build_extensions=False,
                         configure_cuda=False, local_home=False, verbose=False)["torch"]
        from safetensors import safe_open
        path = Path(sys.argv[1])
        with safe_open(str(path / "weights.safetensors"), framework="pt", device="cpu") as f:
            assert f.metadata() == {"origin": "cpu"}
            t = f.get_tensor("words")
        assert t.device.type == "cpu" and t.dtype == torch.bfloat16
        assert t.reinterpret_view(t.shape, "uint16").tolist() == [
            [1, 0x8000, 0x7fa1], [0xff83, 0x7f80, 0x3f80]]
        state = torch.load(path / "views.pt", weights_only=False, map_location="cpu")
        a, b = state["a"], state["b"]
        assert b.tolist() == [3., 4.] and b.storage_offset() == 1
        assert a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
        b[0] = -8.
        assert a.tolist() == [2., -8., 4., 5.]
        print("fresh-readback")
    """), str(tmp_path)], without_torch_mode=True, merge_stderr=True)
    assert result.returncode == 0 and "fresh-readback" in result.stdout, result.stdout


@pytest.mark.npu
@pytest.mark.skipif(os.environ.get("JITTOR_TEST_DEVICES") != "npu", reason="requires a real ACL allocation")
def test_save_mixed_device_snapshot_preserves_placement(tmp_path, monkeypatch):
    words = np.array([0, 0x8000, 0x3f80, 0x7fc5, 0x7f80, 1], np.uint16)
    host = torch.tensor([7, 8], dtype=torch.int32, device="cpu")
    t = torch.tensor(words, dtype="uint16", device="npu").reinterpret_view(words.shape, "bfloat16")
    base = torch.tensor(np.arange(12, dtype=np.float32), device="npu")
    view = base[2:8]
    tensors = {"host": host, "bits": t, "view": view}
    jt.sync(list(tensors.values()), device_sync=True, weak_sync=False)
    identity = [(v.device, v.location(), v.data_ptr()) for v in tensors.values()]
    assert [loc for _, loc, _ in identity] == ["cpu", "device", "device"]
    calls = []
    original = portable._snapshot_storages

    def record(batch):
        calls.append(set(batch))
        return original(batch)

    monkeypatch.setattr(portable, "_snapshot_storages", record)
    path = tmp_path / "mixed.safetensors"
    codec._save_file(tensors, path)
    assert calls == [{"bits", "view"}]
    assert identity == [(v.device, v.location(), v.data_ptr()) for v in tensors.values()]
    result = codec._load_file(path, device="cpu")
    np.testing.assert_array_equal(_words(result["bits"]), words)
    assert result["host"].tolist() == [7, 8]
    assert result["view"].tolist() == [2., 3., 4., 5., 6., 7.]


def test_snapshot_array_recovers_bf16_words_for_all_view_dtypes():
    f32_backing = np.array([1.0, 2.0, -1.0, 3.0], dtype=np.float32)
    expected_u16 = (f32_backing.view(np.uint32) >> 16).astype(np.uint16)
    expected_i16 = expected_u16.view(np.int16)
    expected_u8 = expected_u16.view(np.uint8)

    base = torch.tensor(f32_backing, dtype=torch.bfloat16, device="cpu")
    bf16_strided = base[1::2]
    u16_view = base.reinterpret_view((4,), "uint16")
    i16_view = base.reinterpret_view((4,), "int16")
    u8_view = base.reinterpret_view((8,), "uint8")
    u8_slice = u8_view[2:6]

    storage = {0: {"dtype": "bfloat16", "data": f32_backing}}

    got_bf16 = codec._snapshot_array(base, {}, storage, {id(base): 0})
    assert got_bf16.dtype == np.uint16
    np.testing.assert_array_equal(got_bf16, expected_u16)
    code, encoded_bf16 = codec._encode_array(base, got_bf16)
    assert code == "BF16"
    np.testing.assert_array_equal(encoded_bf16, expected_u16)

    got_bf16_strided = codec._snapshot_array(bf16_strided, {}, storage, {id(bf16_strided): 0})
    np.testing.assert_array_equal(got_bf16_strided, expected_u16[1::2])

    got_u16 = codec._snapshot_array(u16_view, {}, storage, {id(u16_view): 0})
    assert got_u16.dtype == np.uint16
    np.testing.assert_array_equal(got_u16, expected_u16)

    got_i16 = codec._snapshot_array(i16_view, {}, storage, {id(i16_view): 0})
    assert got_i16.dtype == np.int16
    np.testing.assert_array_equal(got_i16, expected_i16)

    got_u8 = codec._snapshot_array(u8_view, {}, storage, {id(u8_view): 0})
    assert got_u8.dtype == np.uint8
    np.testing.assert_array_equal(got_u8, expected_u8)

    got_u8_slice = codec._snapshot_array(u8_slice, {}, storage, {id(u8_slice): 0})
    assert got_u8_slice.dtype == np.uint8
    np.testing.assert_array_equal(got_u8_slice, expected_u8[2:6])

    # Bounds checks must use the recovered 16-bit byte length (8 bytes), not the 16-byte float32 array.
    oob_u8 = torch.empty((9,), dtype=torch.uint8, device="cpu")
    with pytest.raises(RuntimeError, match="exceeds snapshot storage bounds"):
        codec._snapshot_array(oob_u8, {}, storage, {id(oob_u8): 0})
