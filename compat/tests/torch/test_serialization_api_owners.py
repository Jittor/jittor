"""Serialization owners preserve values and enforce restricted loading."""

from _helpers import capability as _test_capability
import ast
import importlib
import inspect
import io
import pickle
import pickletools
import textwrap
import types
import zipfile
from types import MappingProxyType

import numpy as np
import pytest
import jittor as jt
from jittor.compat.torch.context import get_install_context, ModuleRegistry
from jittor.compat.torch.tensor_state import compatibility_owner
from jittor.compat.torch import serialization
from jittor.compat.torch.serialization import portable, safetensors as safe_owner, torch_archive


def test_cuda_checkpoint_mapped_to_cpu_stays_on_cpu_for_subsequent_ops():
    import jittor as jt
    import torch
    if not _test_capability.check_accelerator('cuda', backend=jt).enabled or not jt.introspection.policy.runtime.use_cuda:
        pytest.skip("requires active CUDA runtime")
    previous = torch.get_default_device()
    try:
        torch.set_default_device("cuda")
        source = torch.tensor([2**40 + 1], dtype=torch.int64, device="cuda")
        stream = io.BytesIO()
        torch.save({"value": source}, stream)
        stream.seek(0)
        restored = torch.load(stream, weights_only=True, map_location="cpu")["value"]
        assert type(restored) is torch.Tensor
        assert restored.device.type == "cpu" and restored.placement_backend == 0
        restored.sync()
        assert restored.location() == "cpu" and restored.device_id == -1
        result = restored + 1
        result.sync()
        assert result.location() == "cpu"
        assert restored.location() == "cpu"
        np.testing.assert_array_equal(result.numpy(), [2**40 + 2])
        assert source.location() == "device"
    finally:
        torch.set_default_device(previous)

_EXECUTED = []


def _payload():
    _EXECUTED.append(True)
    return 42


class _UnsafeObject:
    def __reduce__(self):
        return _payload, ()


def _fragment(value):
    return pickletools.optimize(pickle.dumps(value, protocol=2))[2:-1]


def _torch_archive(stride=(1, 3), offset=0):
    # Build the documented persistent-storage pickle without importing a
    # second tensor framework or invoking any reconstruction while writing.
    persistent = (b"(" + _fragment("storage") + b"ctorch\nDoubleStorage\n" +
                  _fragment("0") + _fragment("cpu") + _fragment(6) + b"tQ")
    data = (b"\x80\x02ctorch._utils\n_rebuild_tensor_v2\n(" + persistent +
            _fragment(offset) + _fragment((3, 2)) + _fragment(stride) + b"\x89NtR.")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("fixture/data.pkl", data)
        archive.writestr("fixture/data/0", np.arange(6, dtype=np.float64).tobytes())
    return stream.getvalue()


def test_serialization_objects_have_real_module_owners():
    torch = compatibility_owner(jt)
    assert torch.load is portable.load and torch.save is portable.save
    for value in (torch.load, torch.save, safe_owner._PySafeOpen,
                  safe_owner._PySafeSlice, torch_archive._ArchiveUnpickler):
        assert "<locals>" not in value.__qualname__
        assert getattr(importlib.import_module(value.__module__), value.__name__) is value
        assert pickle.loads(pickle.dumps(value)) is value
    for function in (serialization.install, safe_owner._install_safetensors_shim):
        node = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
        assert not [child for child in ast.walk(node) if child is not node and
                    isinstance(child, (ast.FunctionDef, ast.ClassDef, ast.Lambda))]


def test_native_archive_meta_load_uses_only_storage_metadata(monkeypatch):
    torch = compatibility_owner(jt)
    payload = _torch_archive(stride=(1, 2), offset=1)
    read = zipfile.ZipFile.read

    def metadata_only(archive, name, *args, **kwargs):
        assert name != "fixture/data/0", "meta loading read the tensor payload"
        return read(archive, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "read", metadata_only)
    for location in ("meta", torch.device("meta"), {"cpu": "meta"}):
        value = torch.load(io.BytesIO(payload), map_location=location, weights_only=True)
        assert value.device.type == "meta" and value.is_meta and not value.is_cpu
        assert value.dtype == torch.float64 and tuple(value.shape) == (3, 2)
        assert value.stride() == (1, 2) and value.storage_offset() == 1
        assert not value.is_contiguous() and value.data_ptr() == 0
        with pytest.raises(pickle.UnpicklingError, match="reaches"):
            torch.load(io.BytesIO(_torch_archive(offset=5)), map_location=location,
                       weights_only=True)


def test_portable_meta_load_preserves_parameter_metadata():
    torch = compatibility_owner(jt)
    original = torch.nn.Parameter(torch.ones((2, 3), dtype=torch.float64, device="cpu"))
    stream = io.BytesIO()
    torch.save({"weight": original}, stream)
    stream.seek(0)
    value = torch.load(stream, map_location="meta", weights_only=True)["weight"]
    assert isinstance(value, torch.nn.Parameter) and value.requires_grad
    assert value.is_meta and value.device.type == "meta" and not value.is_cpu
    assert value.dtype == torch.float64 and tuple(value.shape) == (2, 3)
    assert value.stride() == (3, 1) and value.storage_offset() == 0
    assert value.is_contiguous() and value.data_ptr() == 0


@pytest.mark.parametrize("destination", ("file", "bytes"))
def test_portable_roundtrip_dtype_parameter_view_and_map_location(tmp_path, destination):
    torch = compatibility_owner(jt)
    base = torch.tensor(np.arange(6, dtype=np.float64).reshape(2, 3))
    view = base.transpose(0, 1)
    before = (view.data_ptr(), tuple(view.stride()))
    parameter = torch.nn.Parameter(view)
    values = {"view": view, "parameter": parameter,
              "wide": torch.tensor([2**45, 2**45 + 1], dtype=torch.int64),
              "bf16": torch.tensor(3.25, dtype=torch.bfloat16),
              "shape": view.shape, "dtype": torch.float64}
    output = tmp_path / "weights.pkl" if destination == "file" else io.BytesIO()
    torch.save(values, output)
    assert (view.data_ptr(), tuple(view.stride())) == before
    if destination == "bytes":
        output.seek(0)
    seen = []
    def location(value, source):
        seen.append(source)
        return None
    restored = torch.load(output, map_location=location)
    assert restored["dtype"] is torch.float64
    assert isinstance(restored["shape"], torch.Size)
    assert restored["shape"] == torch.Size((3, 2))
    assert isinstance(restored["parameter"], torch.nn.Parameter)
    assert restored["parameter"].requires_grad
    for name in ("view", "parameter", "wide", "bf16"):
        assert restored[name].dtype is values[name].dtype
        assert tuple(restored[name].shape) == tuple(values[name].shape)
        assert restored[name].stride() == values[name].stride()
        assert restored[name].storage_offset() == values[name].storage_offset()
        assert restored[name] is not values[name]
        np.testing.assert_array_equal(restored[name].numpy(), values[name].numpy())
    assert tuple(restored["bf16"].shape) == ()
    # The callback runs once per saved storage. The view and Parameter are
    # distinct tensors sharing one storage; wide and bf16 have one each.
    # The saved source device follows the runtime policy, not always "cpu".
    assert seen == [str(values["view"].device)] * 3
    assert restored["view"] is not restored["parameter"]
    assert restored["view"].stride() == restored["parameter"].stride() == (1, 3)
    assert restored["view"].storage_offset() == restored["parameter"].storage_offset() == 0
    shared = restored["view"].untyped_storage()
    assert shared.nbytes() == 48 and shared.data_ptr() != 0
    assert shared.data_ptr() == restored["parameter"].untyped_storage().data_ptr()
    assert len({restored[name].untyped_storage().data_ptr()
                for name in ("view", "parameter", "wide", "bf16")}) == 3
    parameter.requires_grad_(False)
    restored["parameter"].requires_grad_(False)
    restored["parameter"].add_(10)
    np.testing.assert_array_equal(restored["view"].numpy(), view.numpy() + 10)
    np.testing.assert_array_equal(view.numpy(), np.arange(6).reshape(2, 3).T)
    np.testing.assert_array_equal(parameter.numpy(), view.numpy())
    assert (view.data_ptr(), tuple(view.stride())) == before
    from jittor.compat.torch.nested import _torch_prune_leaf_registry
    _torch_prune_leaf_registry()


def test_portable_snapshot_fills_one_value_per_operand_including_views():
    """A batched capture must fill a slot for every tensor, views included.

    A non-contiguous operand used to reach the fetch binding unchanged, where
    it was replaced by a *lazy* contiguous copy. `submit_pending_fetches` only
    runs a fetch whose operands are already materialized, so the copy stayed
    pending and `_snapshot_tensors` raised "checkpoint tensor fetch did not
    complete" for a transposed view.
    """
    torch = compatibility_owner(jt)
    base = torch.tensor(np.arange(6, dtype=np.float64).reshape(2, 3))
    view = base.transpose(0, 1)
    permuted = torch.tensor(
        np.arange(24, dtype=np.float64).reshape(2, 3, 4)).permute(2, 0, 1)
    contiguous = base[0:1]
    before = (view.data_ptr(), tuple(view.stride()))
    operands = {"base": base, "view": view, "permuted": permuted,
                "contiguous": contiguous}
    values, shared_storages, tensor_groups = portable._snapshot_tensors(operands)
    assert set(tensor_groups) == {id(value) for value in operands.values()}
    base_group = tensor_groups[id(base)]
    assert tensor_groups[id(view)] == tensor_groups[id(contiguous)] == base_group
    assert tensor_groups[id(permuted)] != base_group
    assert set(shared_storages) == set(tensor_groups.values())
    assert shared_storages[base_group]["dtype"] == "float64"
    assert shared_storages[base_group]["device"] == str(base.device)
    snapshot = {id(value): safe_owner._snapshot_array(
        value, values, shared_storages, tensor_groups) for value in operands.values()}
    assert len(snapshot) == 4
    np.testing.assert_array_equal(snapshot[id(view)], np.arange(6).reshape(2, 3).T)
    np.testing.assert_array_equal(
        snapshot[id(permuted)], np.arange(24).reshape(2, 3, 4).transpose(2, 0, 1))
    np.testing.assert_array_equal(
        snapshot[id(contiguous)], np.arange(6).reshape(2, 3)[0:1])
    assert (view.data_ptr(), tuple(view.stride())) == before


def test_portable_snapshot_waits_for_fetch_callback(monkeypatch):
    torch = compatibility_owner(jt)
    value = torch.tensor(np.array([1.25, -2.5], dtype=np.float32))
    queued = {}
    event_instances = []
    sync_calls = []
    submit_calls = []
    from jittor._core.var import core
    fetch_node = object()

    class DeferredEvent:
        def __init__(self):
            self.completed = False
            self.waited = False
            event_instances.append(self)

        def set(self):
            self.completed = True

        def wait(self):
            self.waited = True
            queued["callback"](np.array([1.25, -2.5], dtype=np.float32))
            assert self.completed
            return True

    def queue_fetch(*args):
        queued["variables"], queued["callback"] = args
        return fetch_node

    def record_sync(variables, *, device_sync=False, weak_sync=True):
        sync_calls.append((variables, device_sync, weak_sync))

    monkeypatch.setattr(portable, "_Event", DeferredEvent)
    monkeypatch.setattr(core.ops, "fetch", queue_fetch)
    monkeypatch.setattr(core, "submit_pending_fetches", lambda: submit_calls.append(True))
    monkeypatch.setattr(portable.jt, "sync", record_sync)

    values, shared_storages, tensor_groups = portable._snapshot_tensors(value)
    assert shared_storages == {}
    assert set(tensor_groups) == {id(value)}

    assert len(queued["variables"]) == 1
    assert queued["variables"][0] is sync_calls[1][0][0]
    assert submit_calls == [True]
    assert len(sync_calls) == 3
    # The producer now materializes source/root storage before grouping it.
    assert len(sync_calls[0][0]) == 1 and sync_calls[0][0][0] is value
    assert sync_calls[0][1:] == (False, False)
    assert len(sync_calls[1][0]) == 1 and sync_calls[1][0][0] is value
    assert sync_calls[1][1:] == (False, False)
    assert len(sync_calls[2][0]) == 1 and sync_calls[2][0][0] is fetch_node
    assert sync_calls[2][1:] == (True, False)
    assert len(event_instances) == 1 and event_instances[0].waited
    np.testing.assert_array_equal(values[id(value)], [1.25, -2.5])


@pytest.mark.parametrize("extension", (".pt", ".pkl"))
def test_weights_only_format_probe_never_executes_payload(tmp_path, extension):
    torch = compatibility_owner(jt)
    _EXECUTED.clear()
    path = tmp_path / ("unsafe" + extension)
    path.write_bytes(pickle.dumps(_UnsafeObject()))
    with pytest.raises(pickle.UnpicklingError, match="not an allowed global"):
        torch.load(path)
    assert _EXECUTED == []
    assert torch.load(path, weights_only=False) == 42
    assert _EXECUTED == [True]
    _EXECUTED.clear()


def test_native_only_paths_require_explicit_unsafe_opt_in(tmp_path, monkeypatch):
    torch = compatibility_owner(jt)
    context = get_install_context(jt)
    calls = []
    def native(path):
        calls.append(path)
        return {"native": True}
    captured = dict(context.state["core_native_api"], load=native)
    monkeypatch.setitem(context.state, "core_native_api", MappingProxyType(captured))
    with pytest.raises(pickle.UnpicklingError, match="native URL loader"):
        torch.load("jittorhub://test-weights")
    assert calls == []
    assert torch.load("jittorhub://test-weights", weights_only=False) == {"native": True}
    legacy = tmp_path / "legacy.pt"
    legacy.write_bytes(pickle.dumps(0x1950a86a20f9469cfc6c))
    module = importlib.import_module("jittor.serialization.load_pytorch")
    monkeypatch.setattr(module, "load_pytorch", native)
    with pytest.raises(pickle.UnpicklingError, match="legacy Torch format"):
        torch.load(legacy)
    assert len(calls) == 1
    assert torch.load(legacy, weights_only=False) == {"native": True}
    assert calls[-1] == str(legacy)


def test_torch_zip_storage_strides_and_invalid_bounds():
    torch = compatibility_owner(jt)
    restored = torch.load(io.BytesIO(_torch_archive()), map_location="cpu")
    assert restored.dtype is torch.float64
    np.testing.assert_array_equal(restored.numpy(), np.arange(6).reshape(2, 3).T)
    for data, message in ((_torch_archive(stride=(-1, 3)), "negative stride"),
                          (_torch_archive(offset=5), "reaches")):
        with pytest.raises(pickle.UnpicklingError, match=message):
            torch.load(io.BytesIO(data))


def test_safetensors_dtype_bytes_reader_and_numpy_delegate(tmp_path):
    st = pytest.importorskip("safetensors.torch")
    numpy_io = importlib.import_module("safetensors.numpy")
    torch = compatibility_owner(jt)
    values = {"wide": torch.tensor([2**45, 2**45 + 1], dtype=torch.int64),
              "bf16": torch.tensor(1.25, dtype=torch.bfloat16)}
    assert st.save is safe_owner._save_dict and st.load is safe_owner._load_bytes
    loaded = st.load(st.save(values))
    assert loaded["bf16"].dtype is torch.bfloat16
    np.testing.assert_array_equal(loaded["wide"].numpy(), values["wide"].numpy())
    path = tmp_path / "wide.safetensors"
    st.save_file({"wide": values["wide"]}, path)
    native = numpy_io.load_file(path)["wide"]
    assert isinstance(native, np.ndarray) and native.dtype == np.int64
    with st.safe_open(path, framework="pt", device="cpu") as reader:
        assert type(reader) is safe_owner._PySafeOpen
        assert reader.get_slice("wide")[1:].item() == 2**45 + 1
    before = path.read_bytes()
    with pytest.raises(NotImplementedError, match="dtype"):
        st.save_file({"bad": np.array([1j], dtype=np.complex64)}, path)
    assert path.read_bytes() == before
    with pytest.raises(NotImplementedError, match="F8"):
        safe_owner._bytes_to_np(b"\x00", "F8_E4M3", [1])


def test_optional_patch_failure_restores_all_owners(monkeypatch):
    context = get_install_context(jt)
    original = object()
    root = types.ModuleType("safetensors")
    root.__path__ = []
    root.safe_open = original
    leaf = types.ModuleType("safetensors.torch")
    leaf.safe_open = leaf.load = leaf.load_file = leaf.save = leaf.save_file = original
    root.torch = leaf
    registry = ModuleRegistry(context.target_namespace, {"safetensors": root},
                              native_backend=context.native_backend)
    import sys
    monkeypatch.setitem(sys.modules, "safetensors", root)
    monkeypatch.setitem(sys.modules, "safetensors.torch", leaf)
    sentinel = object()
    before = context.state.get("safetensors_native_api", sentinel)
    setter = safe_owner.set_attr
    def fail(target, name, value, **kwargs):
        if target is leaf and name == "load_file":
            raise RuntimeError("injected safetensors binding failure")
        return setter(target, name, value, **kwargs)
    monkeypatch.setattr(safe_owner, "set_attr", fail)
    with pytest.raises(RuntimeError, match="injected safetensors"):
        safe_owner._install_safetensors_shim(registry)
    assert root.safe_open is original
    assert not hasattr(root, "_jittor_torch_compat")
    assert leaf.safe_open is leaf.load is leaf.load_file is original
    assert context.state.get("safetensors_native_api", sentinel) is before


def test_snapshot_waits_for_delayed_host_publication(monkeypatch):
    import threading
    import time
    torch = compatibility_owner(jt)
    original_fetch = jt.core.ops.fetch
    workers = []

    def delayed_fetch(operands, callback):
        def publish(*arrays):
            copied = [np.array(a, copy=True) for a in arrays]
            def worker():
                time.sleep(0.1)
                callback(*copied)
            thread = threading.Thread(target=worker)
            workers.append(thread)
            thread.start()
        return original_fetch(operands, publish)

    monkeypatch.setattr(jt.core.ops, 'fetch', delayed_fetch)
    value = torch.tensor([1.25, -2.5])
    try:
        result, shared_storages, tensor_groups = portable._snapshot_tensors(value)
        assert shared_storages == {}
        assert set(tensor_groups) == {id(value)}
        np.testing.assert_array_equal(result[id(value)], [1.25, -2.5])
    finally:
        for thread in workers:
            thread.join(timeout=5)
            assert not thread.is_alive()


def test_snapshot_propagates_capture_failure(monkeypatch):
    torch = compatibility_owner(jt)
    failure = ValueError("injected checkpoint capture failure")

    value = torch.tensor([1.25, -2.5])

    def fail_capture(*args, **kwargs):
        raise failure

    with monkeypatch.context() as patch:
        # Host copies are now captured directly rather than through the old
        # _TensorSnapshots.capture method. Keep fault injection local to owner.
        patch.setattr(portable, "np", types.SimpleNamespace(array=fail_capture))
        with pytest.raises(ValueError) as caught:
            portable._snapshot_tensors(value)
    assert caught.value is failure
    # A Python encoding error must not leave a failed native fetch node.
    value = torch.tensor([3., 4.])
    values, shared_storages, tensor_groups = portable._snapshot_tensors(value)
    assert shared_storages == {}
    assert set(tensor_groups) == {id(value)}
    np.testing.assert_array_equal(values[id(value)], [3., 4.])
    jt.sync_all()
