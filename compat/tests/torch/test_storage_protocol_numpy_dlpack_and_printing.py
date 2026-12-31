"""Regression tests for Storage API (#19306), Python protocols/comparisons (#19296),
NumPy/copy/DLPack zero-copy & layout parity (#19295), and Tensor printing (#19294).
"""

import copy
import operator
import warnings

import numpy as np
import pytest
import torch

_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def test_storage_and_untyped_storage_contract(tmp_path):
    t = torch.arange(8, dtype=torch.float32)
    v = t[2:5]
    u = t.untyped_storage()
    s = t.storage()

    assert type(u).__name__ == "UntypedStorage"
    assert isinstance(u, torch.UntypedStorage)
    assert type(s).__name__ == "TypedStorage"
    assert isinstance(s, torch.FloatStorage)
    assert t.storage_type() is torch.FloatStorage

    assert u.size() == 32
    assert u.nbytes() == 32
    assert u.element_size() == 1
    assert len(u.tolist()) == 32
    assert type(u.clone()).__name__ == "UntypedStorage"

    # Views expose the full underlying storage size/nbytes
    assert v.storage().size() == 8
    assert v.untyped_storage().size() == 32
    assert v.untyped_storage().nbytes() == 32
    assert float(t.storage()[1]) == 1.0

    # TypedStorage mutation reflects into backing tensor
    s[1] = 12.5
    assert float(t[1]) == 12.5
    assert u.fill_(0) is u
    assert t.tolist() == [0.0] * 8

    fs = torch.FloatStorage([1.0, 2.0, 3.0])
    assert type(fs).__name__ == "TypedStorage"
    assert isinstance(fs, torch.FloatStorage)
    assert fs.size() == 3
    assert fs.tolist() == [1.0, 2.0, 3.0]
    assert fs.dtype == torch.float32
    assert torch.FloatStorage.dtype == torch.float32
    assert torch.FloatStorage.from_buffer(bytearray(8), "native").tolist() == [0.0, 0.0]
    assert torch.UntypedStorage(8).nbytes() == 8

    bin_file = tmp_path / "storage.bin"
    bin_file.write_bytes(np.array([4.0, 5.0], dtype=np.float32).tobytes())
    ff = torch.FloatStorage.from_file(str(bin_file), shared=False, size=2)
    assert ff.tolist() == [4.0, 5.0]

    c = fs.clone()
    assert c.tolist() == [1.0, 2.0, 3.0]
    assert c.data_ptr() != fs.data_ptr()
    c.resize_(5)
    assert c.size() == 5

    t2 = torch.arange(6, dtype=torch.float32)
    assert list(t2.set_().shape) == [0]
    assert t2.data_ptr() == 0
    t3 = torch.arange(6, dtype=torch.float32)
    assert list(t3.resize_as_(torch.empty(0)).shape) == [0]


@pytest.mark.parametrize("device", _DEVICES)
def test_empty_tensor_data_ptr_is_zero(device):
    e1 = torch.empty(0, device=device)
    e2 = torch.empty((2, 0, 3), device=device)
    assert e1.data_ptr() == 0
    assert e2.data_ptr() == 0


@pytest.mark.parametrize("device", _DEVICES)
def test_tensor_python_protocols_and_comparisons(device):
    assert operator.index(torch.tensor(2, device=device)) == 2
    assert operator.index(torch.tensor(True, device=device)) == 1
    assert [10, 20, 30][torch.tensor(1, device=device)] == 20
    assert [10, 20, 30][torch.tensor(1.0, dtype=torch.uint8, device=device)] == 20

    for bad_idx in (
        torch.tensor(2.0, device=device),
        torch.tensor([1.7], device=device),
        torch.tensor([1, 2], device=device),
        torch.empty(0, dtype=torch.int64, device=device),
        torch.tensor(float("nan"), device=device),
    ):
        with pytest.raises(TypeError):
            operator.index(bad_idx)
    with pytest.raises(TypeError):
        _ = [10, 20, 30][torch.tensor(1.0, device=device)]

    assert format(torch.tensor(1.5, device=device), "") == "1.5"
    assert format(torch.tensor(1.5, device=device), ".2f") == "1.50"
    t1d = torch.tensor([1.5], device=device)
    assert format(t1d, "") == str(t1d)
    with pytest.raises(TypeError, match="unsupported format string"):
        format(t1d, ".2f")

    tc = torch.tensor([1, 2], device=device)
    assert (1 in tc) is True
    assert (torch.tensor(1, device=device) in tc) is True
    for bad_key in ("a", None, [1, 2]):
        with pytest.raises(RuntimeError, match="Tensor.__contains__ only supports Tensor or scalar"):
            _ = bad_key in tc

    z = torch.tensor([1.0, 2.0], device=device)
    assert z.__setitem__(0, 5.0) is None
    assert float(z[0]) == 5.0

    with pytest.raises(ValueError, match="only one element tensors can be converted to Python scalars"):
        int(torch.tensor([1, 2], device=device))
    with pytest.raises(ValueError, match="only one element tensors can be converted to Python scalars"):
        float(torch.empty(0, device=device))
    with pytest.raises(RuntimeError, match="without overflow"):
        int(torch.tensor(1 + 2j, device=device))
    with pytest.raises(RuntimeError, match="without overflow"):
        float(torch.tensor(1 + 2j, device=device))

    with pytest.raises(TypeError):
        torch.equal(torch.tensor([1.0], device=device), np.array([1.0], dtype=np.float32))

    a32 = torch.tensor([1.0], dtype=torch.float32, device=device)
    a64 = torch.tensor([1.0], dtype=torch.float64, device=device)
    with pytest.raises(RuntimeError, match="did not match"):
        torch.isclose(a32, a64)
    with pytest.raises(RuntimeError, match="did not match"):
        torch.allclose(a32, a64)

    ia = torch.tensor([1, 2], dtype=torch.int64, device=device)
    ib = torch.tensor([1, 3], dtype=torch.int64, device=device)
    assert torch.isclose(ia, ib).tolist() == [True, False]
    assert torch.allclose(ia, ib) is False
    assert torch.allclose(ia, ia.clone()) is True

    i32 = torch.tensor([1], dtype=torch.int32, device=device)
    i64 = torch.tensor([1], dtype=torch.int64, device=device)
    with pytest.raises(RuntimeError, match="did not match"):
        torch.isclose(i32, i64)
    with pytest.raises(RuntimeError, match="did not match"):
        torch.allclose(i32, i64)


def test_array_priority_and_cross_device_equal():
    assert torch.Tensor.__array_priority__ == 1000
    assert torch.tensor([1.0]).__array_priority__ == 1000
    out = np.add(torch.tensor([1.0, 2.0]), np.array([1.0, 1.0], dtype=np.float32))
    assert isinstance(out, torch.Tensor)
    assert out.tolist() == [2.0, 3.0]

    if torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="Expected all tensors to be on the same device"):
            torch.equal(torch.tensor([1.0], device="cuda"), torch.tensor([1.0], device="cpu"))


def test_numpy_bridge_zero_copy_strides_and_guards():
    x = torch.tensor([1.0, 2.0, 3.0])
    a = x.numpy()
    assert a.__array_interface__["data"][0] == x.data_ptr()
    assert a.flags.writeable is True
    a[0] = 9.0
    assert x.tolist() == [9.0, 2.0, 3.0]

    y = torch.arange(6.0).reshape(2, 3).t()
    ny = y.numpy()
    assert ny.flags.c_contiguous is False
    assert list(ny.strides) == [4, 12]
    assert ny.__array_interface__["data"][0] == y.data_ptr()
    ny[0, 0] = 77.0
    assert y.tolist() == [[77.0, 3.0], [1.0, 4.0], [2.0, 5.0]]

    vs = torch.arange(6.0)[1::2]
    nv = vs.numpy()
    assert list(nv.strides) == [8]
    assert nv.__array_interface__["data"][0] == vs.data_ptr()

    rg = torch.tensor([1.0, 2.0], requires_grad=True)
    with pytest.raises(RuntimeError, match=r"Can't call numpy\(\) on Tensor that requires grad"):
        rg.numpy()
    n_rg = rg.numpy(force=True)
    assert n_rg.tolist() == [1.0, 2.0]
    assert n_rg.__array_interface__["data"][0] == rg.data_ptr()

    if torch.cuda.is_available():
        cu = torch.tensor([1.0, 2.0], device="cuda")
        with pytest.raises(TypeError, match="can't convert cuda:0 device type tensor to numpy"):
            cu.numpy()

    with pytest.raises(TypeError, match="Got unsupported ScalarType BFloat16"):
        torch.tensor([1.5, 2.5], dtype=torch.bfloat16).numpy()

    arr = np.arange(6.0, dtype=np.float32).reshape(2, 3).T
    tfn = torch.from_numpy(arr)
    assert list(tfn.stride()) == [1, 3]
    assert tfn.data_ptr() == arr.__array_interface__["data"][0]
    tfn[0, 0] = 42.0
    assert float(arr[0, 0]) == 42.0

    fa = np.asfortranarray(np.arange(6.0, dtype=np.float32).reshape(2, 3))
    ft = torch.from_numpy(fa)
    assert list(ft.stride()) == [1, 2]
    assert ft.data_ptr() == fa.__array_interface__["data"][0]

    b3 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    ba = np.lib.stride_tricks.as_strided(b3, shape=(2, 3), strides=(0, 4))
    bt = torch.from_numpy(ba)
    assert list(bt.stride()) == [0, 1]
    assert bt.data_ptr() == ba.__array_interface__["data"][0]

    ro = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    ro.flags.writeable = False
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        rt = torch.from_numpy(ro)
    assert rt.data_ptr() == ro.__array_interface__["data"][0]
    assert any(issubclass(m.category, UserWarning) for m in w)

    with pytest.raises(ValueError, match="negative"):
        torch.from_numpy(np.arange(4.0, dtype=np.float32)[::-1])
    with pytest.raises(ValueError, match="byte order"):
        torch.from_numpy(np.array([1, 2], dtype=">i4"))
    with pytest.raises(TypeError, match="expected np.ndarray"):
        torch.from_numpy([1, 2])
    with pytest.raises(TypeError):
        torch.from_numpy(np.array([1.0], dtype=np.float32), device="cpu")

    na = np.arange(3.0, dtype=np.float32)
    at = torch.as_tensor(na)
    assert at.data_ptr() == na.__array_interface__["data"][0]
    at[0] = 8.0
    assert float(na[0]) == 8.0

    naa = np.arange(3.0, dtype=np.float32)
    aa = torch.asarray(naa)
    assert aa.data_ptr() == naa.__array_interface__["data"][0]

    nn = np.arange(6.0, dtype=np.float32).reshape(2, 3).T
    assert list(torch.as_tensor(nn).stride()) == [1, 3]
    assert list(torch.tensor(nn).stride()) == [1, 3]
    bc_np = np.broadcast_to(np.arange(3.0, dtype=np.float32), (2, 3))
    assert list(torch.tensor(bc_np).stride()) == [3, 1]
    with pytest.raises(ValueError, match="negative"):
        torch.tensor(np.arange(4.0, dtype=np.float32)[::-1])


def test_shallow_deep_copy_and_dlpack_contracts():
    base = torch.arange(6.0)
    view = base[1::2]
    trans = base.reshape(2, 3).t()

    cc = copy.copy(base)
    assert cc is not base
    assert cc.data_ptr() == base.data_ptr()

    cv = copy.copy(view)
    assert cv.data_ptr() == view.data_ptr()
    assert list(cv.stride()) == [2]
    assert cv.storage_offset() == 1

    xrg = torch.tensor([1.0, 2.0], requires_grad=True)
    xnonleaf = xrg * 2
    cnonleaf = copy.copy(xnonleaf)
    assert cnonleaf.requires_grad is True
    assert cnonleaf.data_ptr() == xnonleaf.data_ptr()

    dv = copy.deepcopy(view)
    assert list(dv.stride()) == [2]
    assert dv.storage_offset() == 1
    assert dv.data_ptr() != view.data_ptr()
    assert dv.tolist() == view.tolist()

    dt = copy.deepcopy(trans)
    assert list(dt.stride()) == [1, 3]
    assert dt.data_ptr() != trans.data_ptr()

    dbase = torch.arange(6.0)
    dview = dbase[1:]
    dpair = copy.deepcopy([dbase, dview])
    assert dpair[0].data_ptr() == dpair[1].data_ptr() - dpair[1].storage_offset() * dpair[1].element_size()

    d = torch.tensor([1.0, 2.0, 3.0])
    r = torch.from_dlpack(d)
    assert r.requires_grad is False
    assert r.is_leaf is True
    assert r.data_ptr() == d.data_ptr()

    with torch.no_grad():
        rng = torch.from_dlpack(d)
    assert rng.requires_grad is False
    assert rng.is_leaf is True

    npr = np.array([1.0, 2.0], dtype=np.float32)
    npr.flags.writeable = False
    z1 = torch.from_dlpack(npr)
    assert z1.data_ptr() == npr.__array_interface__["data"][0]
    assert z1.requires_grad is False
    z2 = torch.from_dlpack(npr, copy=False)
    assert z2.data_ptr() == npr.__array_interface__["data"][0]
    assert z2.tolist() == [1.0, 2.0]

    npc = np.arange(6.0, dtype=np.float32).reshape(2, 3).T
    cp = torch.from_dlpack(npc)
    assert list(cp.stride()) == [1, 3]
    assert cp.data_ptr() == npc.__array_interface__["data"][0]

    xc = torch.arange(6.0).reshape(2, 3).t()
    dc = torch.from_dlpack(xc, copy=True)
    assert list(dc.stride()) == [1, 3]
    assert dc.data_ptr() != xc.data_ptr()

    dev_enum, dev_id = d.__dlpack_device__()
    assert type(dev_enum).__name__ == "DLDeviceType"
    assert [int(dev_enum), int(dev_id)] == [1, 0]
    assert type(d.__dlpack__(dl_device=(1, 0))).__name__ == "PyCapsule"
    if torch.cuda.is_available():
        assert type(d.__dlpack__(dl_device=(2, 0))).__name__ == "PyCapsule"


def test_tensor_printing_and_set_printoptions():
    try:
        torch.set_printoptions(profile="default")
        assert repr(torch.tensor([1.5, 2.5, 3.5])) == "tensor([1.5000, 2.5000, 3.5000])"
        assert str(torch.tensor([1.5, 2.5])) == "tensor([1.5000, 2.5000])"
        assert repr(torch.tensor([1, 2, 3])) == "tensor([1, 2, 3])"
        assert repr(torch.tensor([True, False])) == "tensor([ True, False])"
        assert repr(torch.tensor([1 + 2j, 3 - 4j])) == "tensor([1.+2.j, 3.-4.j])"
        assert repr(torch.tensor([1 + 2j, 100 - 400j])) == "tensor([  1.+2.j, 100.-400.j])"
        assert repr(torch.tensor([1.5, 2.5], dtype=torch.bfloat16)) == "tensor([1.5000, 2.5000], dtype=torch.bfloat16)"
        assert repr(torch.tensor([1.5, 2.5], dtype=torch.float16)) == "tensor([1.5000, 2.5000], dtype=torch.float16)"
        assert repr(torch.tensor([1, 2], dtype=torch.uint8)) == "tensor([1, 2], dtype=torch.uint8)"
        assert repr(torch.tensor(1.5)) == "tensor(1.5000)"
        assert repr(torch.tensor(7)) == "tensor(7)"
        assert repr(torch.empty(0)) == "tensor([])"
        assert repr(torch.empty((2, 0, 3))) == "tensor([], size=(2, 0, 3))"
        assert repr(torch.arange(6.0).reshape(2, 3)) == "tensor([[0., 1., 2.],\n        [3., 4., 5.]])"
        assert repr(torch.arange(6.0).reshape(2, 3).t()) == (
            "tensor([[0., 3.],\n        [1., 4.],\n        [2., 5.]])"
        )
        assert repr(torch.tensor([1.2, 2.3], requires_grad=True)) == (
            "tensor([1.2000, 2.3000], requires_grad=True)"
        )
        assert "grad_fn=<" in repr(torch.tensor([1.2, 2.3], requires_grad=True) * 2.0)
        leaf = torch.tensor([1.2, 2.3], requires_grad=True)
        non_leaf = leaf * 2.0
        assert "grad_fn=<" in repr(non_leaf)
        non_leaf.sum().backward()
        assert leaf.grad.tolist() == [2.0, 2.0]

        if torch.cuda.is_available():
            assert repr(torch.tensor([1.0, 2.0, 3.0], device="cuda")) == (
                "tensor([1., 2., 3.], device='cuda:0')"
            )

        t_sample = torch.tensor([1.234567, 2.0, 3.0])
        torch.set_printoptions(precision=2)
        assert repr(t_sample) == "tensor([1.23, 2.00, 3.00])"

        torch.set_printoptions(precision=0)
        assert repr(t_sample) == "tensor([1, 2, 3])"

        for bad_prec in (-1, "x"):
            torch.set_printoptions(precision=bad_prec)
            with pytest.raises(ValueError, match="Format specifier missing precision"):
                repr(t_sample)
            torch.set_printoptions(profile="default")

        torch.set_printoptions(threshold=10, edgeitems=2, sci_mode=False)
        assert repr(torch.arange(20.0)) == "tensor([ 0.,  1.,  ..., 18., 19.])"

        torch.set_printoptions(profile="default", sci_mode=True)
        assert repr(torch.tensor([1.234567, 2.0])) == "tensor([1.2346e+00, 2.0000e+00])"

        torch.set_printoptions(profile="default", linewidth=20, sci_mode=False)
        assert repr(t_sample) == "tensor([1.2346,\n        2.0000,\n        3.0000])"

        torch.set_printoptions(profile="short")
        assert repr(t_sample) == "tensor([1.23, 2.00, 3.00])"
    finally:
        torch.set_printoptions(profile="default")
