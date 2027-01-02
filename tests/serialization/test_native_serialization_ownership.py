"""Native runtime round trips for the checkpoint implementation move."""

import importlib
import pickle
import sys
from types import ModuleType

import jittor as jt
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def restore_execution_mode():
    with jt.flag_scope(use_cuda=jt.introspection.policy.runtime.use_cuda):
        yield


def test_native_save_load_roundtrip(tmp_path):
    path = str(tmp_path / "native.pkl")
    source = {"weight": jt.array([[1.25, -2.0], [3.5, 4.0]]), "epoch": 3}
    jt.save(source, path)
    restored = jt.load(path)
    assert restored["epoch"] == 3
    np.testing.assert_array_equal(restored["weight"].numpy(), source["weight"].numpy())


def test_native_save_load_accepts_pathlib_and_formats_checksum_error(tmp_path):
    pkl_path = tmp_path / "pathlib_ckpt.pkl"
    source = {"weight": jt.array([1.5, -2.5]), "step": 7}
    jt.save(source, pkl_path)
    restored = jt.load(pkl_path)
    assert restored["step"] == 7
    np.testing.assert_array_equal(restored["weight"].numpy(), source["weight"].numpy())

    pth_path = tmp_path / "pathlib_ckpt.pth"
    jt.save({"weight": source["weight"]}, pth_path)
    restored_pth = jt.load(pth_path)
    np.testing.assert_array_equal(restored_pth["weight"].numpy(), source["weight"].numpy())

    # Corrupted checksum raises a single-string ValueError message (not a 2-tuple).
    data = bytearray(pkl_path.read_bytes())
    data[0] ^= 0xFF
    pkl_path.write_bytes(bytes(data))
    with pytest.raises(ValueError) as exc_info:
        jt.load(pkl_path)
    assert len(exc_info.value.args) == 1
    assert "Pickle checksum does not match!" in exc_info.value.args[0]
    assert "corrupted" in exc_info.value.args[0]


def test_torch_archive_save_load_roundtrip(tmp_path):
    pytest.importorskip("torch")
    path = str(tmp_path / "weights.pth")
    source = {"weight": jt.array([[1.25, -2.0], [3.5, 4.0]]),
              "steps": jt.array([1, 3, 7]).int32()}
    jt.save(source, path)
    restored = jt.load(path)
    for name in source:
        assert restored[name].dtype == source[name].dtype
        np.testing.assert_array_equal(restored[name].numpy(), source[name].numpy())


def test_torch_archive_does_not_require_preloaded_torch_utils(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    monkeypatch.delitem(sys.modules, "torch._utils", raising=False)
    path = str(tmp_path / "weights.pth")
    source = {"weight": jt.array([1.25, -2.0])}
    jt.save(source, path)
    assert "torch._utils" not in sys.modules
    restored = jt.load(path)
    np.testing.assert_array_equal(restored["weight"].numpy(), source["weight"].numpy())


def test_torch_archive_scalar_and_zero_dim_roundtrip(tmp_path):
    path = str(tmp_path / "scalar.pth")
    source = {
        "scalar": jt.array([3.0], dtype="float32").reshape(()),
        "empty": jt.empty((2, 0, 3), dtype="float32"),
    }
    jt.save(source, path)
    restored = jt.load(path)
    assert tuple(restored["scalar"].shape) == ()
    np.testing.assert_array_equal(restored["scalar"].numpy(), np.array(3.0, dtype=np.float32))
    assert tuple(restored["empty"].shape) == (2, 0, 3)


def test_torch_archive_pickle_globals_are_restored_on_error(monkeypatch):
    from jittor.serialization.save_pytorch import _pickle_targets

    fake_torch = ModuleType("torch")
    original_storage = object()
    fake_torch.FloatStorage = original_storage
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delitem(sys.modules, "torch._utils", raising=False)
    with pytest.raises(RuntimeError, match="forced failure"):
        with _pickle_targets():
            assert fake_torch.FloatStorage is not original_storage
            assert "torch._utils" in sys.modules
            raise RuntimeError("forced failure")
    assert fake_torch.FloatStorage is original_storage
    assert "torch._utils" not in sys.modules


def test_historical_rebuild_pickle_roundtrip():
    args = (np.arange(8, dtype=np.int32), 2, (2, 2), (2, 1), False, {})
    payload = b"cjittor_utils.load_pytorch\njittor_rebuild\n"
    payload += pickle.dumps(args, protocol=0)[:-1] + b"R."
    restored = pickle.loads(payload)
    np.testing.assert_array_equal(restored.numpy(), [[2, 3], [4, 5]])
    legacy = importlib.import_module("jittor_utils.load_pytorch")
    canonical = importlib.import_module("jittor.serialization.load_pytorch")
    assert legacy.jittor_rebuild is canonical.jittor_rebuild
    assert pickle.loads(pickle.dumps(legacy.jittor_rebuild)) is canonical.jittor_rebuild


@pytest.mark.cuda
def test_native_load_parameters_preserves_device_and_trainability_across_devices():
    from _helpers.capability import require_accelerator
    from jittor._core.var import _logical_device_spelling

    require_accelerator("cuda")
    # Explicit CPU Var -> CUDA native module: stays on CUDA, trainable weight stays trainable, frozen bias stays stopped.
    with jt.flag_scope(use_cuda=1):
        dst_cuda = jt.nn.Linear(4, 3)
        dst_cuda.weight.sync()
        dst_cuda.bias.stop_grad()
        src_cpu_w = jt.ones((3, 4), dtype="float32")._copy_to_cpu()
        src_cpu_b = jt.zeros((3,), dtype="float32")._copy_to_cpu()
        src_cpu_w.sync()
        src_cpu_b.sync()
        assert _logical_device_spelling(src_cpu_w) == "cpu"
        dst_cuda.load_parameters({"weight": src_cpu_w, "bias": src_cpu_b})
        assert _logical_device_spelling(dst_cuda.weight).startswith("cuda:")
        assert not dst_cuda.weight.is_stop_grad()
        assert dst_cuda.bias.is_stop_grad()
        x_cuda = jt.ones((2, 4), dtype="float32")
        gw_cuda = jt.grad(dst_cuda(x_cuda).sum(), dst_cuda.weight)
        assert float(np.abs(gw_cuda.fetch_sync()).max()) > 0.0

    # Explicit CUDA Var -> explicit CPU native module: stays on CPU, trainable weight stays trainable, frozen bias stays stopped.
    with jt.flag_scope(use_cuda=1):
        src_cuda_w = jt.ones((3, 4), dtype="float32").to_device(0)
        src_cuda_b = jt.zeros((3,), dtype="float32").to_device(0)
        src_cuda_w.sync()
        src_cuda_b.sync()
        assert _logical_device_spelling(src_cuda_w).startswith("cuda:")
    with jt.flag_scope(use_cuda=0):
        dst_cpu = jt.nn.Linear(4, 3)
        dst_cpu.weight = dst_cpu.weight._copy_to_cpu()
        dst_cpu.bias = dst_cpu.bias._copy_to_cpu()
        dst_cpu.weight.sync()
        dst_cpu.bias.stop_grad()
        assert _logical_device_spelling(dst_cpu.weight) == "cpu"
        dst_cpu.load_parameters({"weight": src_cuda_w, "bias": src_cuda_b})
        assert _logical_device_spelling(dst_cpu.weight) == "cpu"
        assert not dst_cpu.weight.is_stop_grad()
        assert dst_cpu.bias.is_stop_grad()
        x_cpu = jt.ones((2, 4), dtype="float32")
        gw_cpu = jt.grad(dst_cpu(x_cpu).sum(), dst_cpu.weight)
        assert float(np.abs(gw_cpu.fetch_sync()).max()) > 0.0
