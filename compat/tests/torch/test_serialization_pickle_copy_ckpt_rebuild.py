"""Tensor copy protocols and PyTorch 2.11 zip checkpoints (#19447–#19450)."""
import copy
import io
import pickle
import pickletools
import struct
import zipfile

import pytest
import torch


_CUDA = pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))


@pytest.fixture(params=["cpu", _CUDA])
def device(request):
    return request.param


def _pickle_roundtrip(value):
    return pickle.loads(pickle.dumps(value))


@pytest.mark.parametrize("duplicate", [_pickle_roundtrip, copy.copy, copy.deepcopy])
def test_view_layout(device, duplicate):
    base = torch.arange(10, dtype=torch.float32, device=device)
    matrix = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)
    pair = torch.tensor([1., 2.], device=device)
    for view, stride, offset, nbytes, values in (
        (base[2:9:2], (2,), 2, 40, [2., 4., 6., 8.]),
        (matrix.t(), (1, 3), 0, 24, [[0., 3.], [1., 4.], [2., 5.]]),
        (pair.expand(3, 2), (0, 1), 0, 8, [[1., 2.]] * 3),
        (base[:3], (1,), 0, 40, [0., 1., 2.]),
    ):
        result = duplicate(view)
        assert result is not view and result.device.type == device
        assert result.dtype == torch.float32 and result.shape == view.shape
        assert (result.stride(), result.storage_offset()) == (stride, offset)
        assert result.untyped_storage().nbytes() == nbytes
        assert result.tolist() == values
        if nbytes == 40:
            assert result.as_strided((10,), (1,), 0).tolist() == list(range(10))
        shared = result.untyped_storage().data_ptr() == view.untyped_storage().data_ptr()
        assert shared == (duplicate is copy.copy)


@pytest.mark.parametrize("reverse", [False, True])
def test_deepcopy_storage_memo(device, reverse):
    base = torch.arange(10, dtype=torch.float32, device=device)
    view = base[2:9:2]
    pair = {"view": view, "base": base} if reverse else {"base": base, "view": view}
    copied = copy.deepcopy(pair)
    new_base, new_view = copied["base"], copied["view"]
    assert new_base.device.type == new_view.device.type == device
    assert new_base.tolist() == list(range(10))
    assert new_view.tolist() == [2., 4., 6., 8.]
    assert (new_view.stride(), new_view.storage_offset()) == ((2,), 2)
    assert new_base.untyped_storage().nbytes() == new_view.untyped_storage().nbytes() == 40
    assert new_base.untyped_storage().data_ptr() == new_view.untyped_storage().data_ptr()
    assert new_base.untyped_storage().data_ptr() != base.untyped_storage().data_ptr()
    new_view.fill_(42)
    assert new_base.tolist() == [0., 1., 42., 3., 42., 5., 42., 7., 42., 9.]
    assert base.tolist() == list(range(10))


# Protocol 2 records from torch.save in PyTorch 2.11. Spell out the GLOBAL,
# REDUCE and persistent-storage references so these run without a second torch.
def _literal(value):
    return pickletools.optimize(pickle.dumps(value, protocol=2))[2:-1]


def _call(path, *args):
    module, name = path.rsplit(".", 1)
    return f"c{module}\n{name}\n(".encode() + b"".join(args) + b"tR"


def _archive(records, storages=()):
    entries = b"".join(_literal(k) + v for k, v in records.items())
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("archive/data.pkl", b"\x80\x02}(" + entries + b"u.")
        archive.writestr("archive/version", b"3\n")
        archive.writestr("archive/byteorder", b"little")
        for i, raw in enumerate(storages):
            archive.writestr(f"archive/data/{i}", raw)
    stream.seek(0)
    return stream


def _tensor(storage, key, count, size, stride, offset=0):
    pid = (b"(" + _literal("storage") + f"ctorch\n{storage}Storage\n".encode()
           + _literal(str(key)) + _literal("cpu") + _literal(count) + b"tQ")
    return _call("torch._utils._rebuild_tensor_v2", pid, _literal(offset),
                 _literal(size), _literal(stride), _literal(False),
                 _call("collections.OrderedDict"))


@pytest.fixture(params=[{}, {"weights_only": False}], ids=["default", "trusted"])
def load_options(request):
    return request.param


@pytest.mark.parametrize("location", [None, "cpu", "cuda"])
def test_checkpoint_metadata(load_options, location):
    records = {
        "dev_cpu": _call("torch.device", _literal("cpu")),
        "dev_cuda": _call("torch.device", _literal("cuda"), _literal(0)),
        "dev_idx": _call("torch.device", _literal("cuda"), _literal(2)),
        "size": _call("torch.Size", _literal((2, 3))),
        "plain_tuple": _literal((2, 3)),
    }
    data = torch.load(_archive(records), map_location=location, **load_options)
    for key, kind, index in (("dev_cpu", "cpu", None), ("dev_cuda", "cuda", 0),
                             ("dev_idx", "cuda", 2)):
        value = data[key]
        assert isinstance(value, torch.device)
        assert (value.type, value.index) == (kind, index)
        assert str(value) == (kind if index is None else f"{kind}:{index}")
    assert isinstance(data["size"], torch.Size)
    assert str(data["size"]) == "torch.Size([2, 3])"
    assert data["size"] == (2, 3) and data["size"].numel() == 6
    assert type(data["plain_tuple"]) is tuple and data["plain_tuple"] == (2, 3)


@pytest.mark.parametrize("location", [None, "cpu", "cuda"])
def test_checkpoint_meta_tensor_and_parameter(load_options, location):
    def meta(dtype, stride, grad):
        return _call("torch._utils._rebuild_meta_tensor_no_storage",
                     f"ctorch\n{dtype}\n".encode(), _literal((2, 3)),
                     _literal(stride), _literal(grad))

    tensor = meta("float32", (3, 1), False)
    records = {
        "meta": tensor,
        "meta_param": _call("torch._utils._rebuild_parameter", tensor,
                            _literal(True), _call("collections.OrderedDict")),
        "other": meta("float64", (1, 2), True),
    }
    data = torch.load(_archive(records), map_location=location, **load_options)
    for name, value in data.items():
        assert isinstance(value, torch.nn.Parameter) == (name == "meta_param")
        assert value.is_meta and value.device.type == "meta" and value.data_ptr() == 0
        assert value.dtype == (torch.float64 if name == "other" else torch.float32)
        assert value.shape == (2, 3) and value.storage_offset() == 0
        assert value.stride() == ((1, 2) if name == "other" else (3, 1))
        assert value.requires_grad == (name != "meta")


def _sparse_archive():
    def sparse(name, *fields):
        layout = _call("torch.serialization._get_layout", _literal("torch.sparse_" + name))
        return _call("torch._utils._rebuild_sparse_tensor", layout, b"(" + b"".join(fields) + b"t")

    indices = _tensor("Long", 0, 4, (2, 2), (2, 1))
    values = _tensor("Float", 1, 2, (2,), (1,))
    crow = _tensor("Long", 2, 3, (3,), (1,))
    col = _tensor("Long", 0, 4, (2,), (1,), offset=2)
    size = _call("torch.Size", _literal((2, 3)))
    return _archive({
        "coo": sparse("coo", indices, values, size, _literal(True)),
        "csr": sparse("csr", crow, col, values, size),
        "uncoalesced": sparse("coo", indices, values, size, _literal(False)),
    }, [struct.pack("<4q", 0, 1, 1, 2), struct.pack("<2f", 1.5, -2.),
        struct.pack("<3q", 0, 1, 2)])


@pytest.mark.parametrize("location", [None, "cpu", _CUDA])
def test_checkpoint_sparse(location, load_options):
    data = torch.load(_sparse_archive(), map_location=location, **load_options)
    device = location or "cpu"
    assert data["coo"].is_coalesced() and not data["uncoalesced"].is_coalesced()
    for name, tensor in data.items():
        assert tensor.layout == (torch.sparse_csr if name == "csr" else torch.sparse_coo)
        assert tensor.is_sparse == (name != "csr")
        assert tuple(tensor.shape) == (2, 3) and tensor.device.type == device
        dense = tensor.to_dense()
        assert dense.device.type == device
        assert dense.tolist() == [[0., 1.5, 0.], [0., 0., -2.]]


def test_sparse_checkpoint_maps_shared_storages_once():
    calls = []

    def location(storage, source):
        calls.append((storage.nbytes(), source))
        return storage

    data = torch.load(_sparse_archive(), map_location=location)
    assert sorted(calls) == [(8, "cpu"), (24, "cpu"), (32, "cpu")]
    assert data["csr"].crow_indices().tolist() == [0, 1, 2]
    assert data["csr"].col_indices().tolist() == [1, 2]
    assert data["coo"].values().tolist() == data["csr"].values().tolist() == [1.5, -2.]


@pytest.mark.parametrize("record", [
    _call("torch.serialization._get_layout", _literal("torch.load")),
    _call("torch._utils._rebuild_sparse_tensor_unknown"),
    _call("builtins.len", _literal([])),
])
def test_restricted_reader_rejects_unknown_layouts_and_globals(record):
    with pytest.raises(pickle.UnpicklingError):
        torch.load(_archive({"bad": record}))
