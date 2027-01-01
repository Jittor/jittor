"""Torch 2.11 regressions for overlapping views, checkpoint storage and LKJ."""
import io
import pickle
from collections import Counter, OrderedDict, defaultdict, deque
from types import SimpleNamespace

import jittor as jt
import numpy as np
import pytest
import torch

from _helpers.common import device_flags_for, get_all_device_types
from _rng_init_support import preserve_random_streams
from test_serialization_pickle_copy_ckpt_rebuild import _archive, _call, _literal, _tensor


@pytest.fixture(params=[d for d in get_all_device_types() if d in ("cpu", "cuda")])
def device(request):
    with jt.flag_scope(**device_flags_for(request.param), backend_fallback="error"):
        yield request.param


@pytest.mark.parametrize("expand", [True, False])
def test_zero_stride_writes(device, expand):
    if expand:
        base = torch.tensor([[1.], [2.]], device=device)
        view = base.expand(2, 3)
    else:
        base = torch.arange(4., device=device)
        view = base.as_strided((2, 3), (0, 1))
    before = base.clone()
    version = base._version
    view[0, 1] = 7.
    assert base._version == version + 1
    assert base.flatten().tolist() == ([7., 2.] if expand else [0., 7., 2., 3.])
    view[0, 1] = torch.tensor(5., device=device)
    assert base.flatten().tolist() == ([5., 2.] if expand else [0., 5., 2., 3.])
    view[view == 5] = 11.
    assert base.flatten().tolist() == ([11., 2.] if expand else [0., 11., 2., 3.])
    # Only one of the aliases is selected. Other entries must not undo it.
    mask = torch.tensor([[False, True, False], [False, False, False]], device=device)
    assert view.masked_fill_(mask, 13.) is view
    assert base.flatten().tolist() == ([13., 2.] if expand else [0., 13., 2., 3.])
    assert view.fill_(5.) is view
    assert base.flatten().tolist() == ([5., 5.] if expand else [5., 5., 5., 3.])
    assert before.flatten().tolist() == ([1., 2.] if expand else [0., 1., 2., 3.])
    with pytest.raises(RuntimeError, match="single memory"):
        view.copy_(torch.ones(2, 3, device=device))
    with pytest.raises(RuntimeError, match="single memory"):
        view.add_(1.)
    row = torch.tensor([7., 8., 9.], device=device)
    if expand:
        with pytest.raises(RuntimeError, match="single memory"):
            view[0] = row
        assert base.tolist() == [[5.], [5.]]
    else:
        view[0] = row
        assert base.tolist() == [7., 8., 9., 3.]


def test_positive_stride_overlap_and_alias_guards(device):
    base = torch.arange(6., device=device)
    view = base.as_strided((3, 2), (1, 1))
    view[0, 0] = 42.
    assert base.tolist() == [42., 1., 2., 3., 4., 5.]
    view[0] = torch.tensor([9., 8.], device=device)
    assert base.tolist() == [9., 8., 2., 3., 4., 5.]
    view[view == 2] = 55.
    assert base.tolist() == [9., 8., 55., 3., 4., 5.]
    assert view.copy_(torch.zeros(3, 2, device=device)) is view
    assert base.tolist() == [0., 0., 0., 0., 4., 5.]
    view.fill_(6.)
    assert base.tolist() == [6., 6., 6., 6., 4., 5.]
    view[:] = 0.
    assert base.tolist() == [0., 0., 0., 0., 4., 5.]
    assert view.add_(1.) is view
    assert not base.requires_grad
    if device == "cpu":
        assert base.tolist() == [1., 2., 2., 1., 4., 5.]
    with pytest.raises(RuntimeError, match="overlap|single memory"):
        base[1:].copy_(base[:-1])
    root = base[:4].view(2, 2)
    with pytest.raises(RuntimeError, match="overlap|single memory"):
        root.copy_(root.T)


def test_overlap_offset_and_gradients(device):
    leaf = torch.arange(9., device=device, requires_grad=True)
    with pytest.raises(RuntimeError, match="leaf"):
        leaf.as_strided((3, 2), (1, 1), 2).fill_(0.)
    base = leaf * 1.
    view = base.as_strided((3, 2), (1, 1), 2)
    view.masked_fill_(view == 3., 42.)
    assert base.tolist() == [0., 1., 2., 42., 4., 5., 6., 7., 8.]
    base.sum().backward()
    assert leaf.grad.tolist() == [1., 1., 1., 0., 1., 1., 1., 1., 1.]


def test_unfold_validation_before_dispatch(device):
    x = torch.arange(12., device=device).reshape(3, 4)
    assert x.device.type == device
    assert x.unfold(0, 2, 1).tolist()[1][3] == [7., 11.]
    with pytest.raises(RuntimeError, match="maximum size for tensor at dimension 0 is 3 but size is 5"):
        x.unfold(0, 5, 1)
    # A malformed dynamic shape previously poisoned the next CUDA operations.
    assert x[0, 0].item() == 0.
    assert torch.arange(4., device=device).tolist() == [0., 1., 2., 3.]
    for dim in (-5, 5):
        with pytest.raises(IndexError, match=f"Dimension out of range .*got {dim}"):
            x.unfold(dim, 2, 1)
    with pytest.raises(RuntimeError, match="size is -1 but must be >= 0"):
        x.unfold(1, -1, 1)
    scalar = torch.tensor(3., device=device)
    with pytest.raises(IndexError, match="Dimension out of range"):
        scalar.unfold(1, 1, 1)
    for t in (scalar, x):
        for step in (0, -1):
            with pytest.raises(RuntimeError, match=f"step is {step} but must be > 0"):
                t.unfold(0, 1, step)
        for args in ((True, 1, 1), (0, 1.5, 1), (0, 1, False)):
            with pytest.raises(TypeError):
                t.unfold(*args)


def test_unfold_layout_and_write_through(device):
    x = torch.arange(12., device=device).reshape(3, 4)
    cube = torch.arange(24., device=device).reshape(2, 3, 4)
    scalar = torch.tensor(3., device=device)
    for source, args, size, stride, contiguous in (
        (x, (-1, 2, 1), (3, 3, 2), (4, 1, 1), False),
        (x, (0, 2, 1), (2, 4, 2), (4, 1, 4), False),
        (x.unfold(0, 2, 1), (1, 2, 1), (2, 3, 2, 2), (4, 1, 4, 1), False),
        (x.t(), (0, 2, 1), (3, 3, 2), (1, 4, 1), False),
        (cube, (2, 2, 2), (2, 3, 2, 2), (12, 4, 2, 1), True),
        (x, (0, 0, 1), (4, 4, 0), (4, 1, 4), True),
        (x, (0, 2, 5), (1, 4, 2), (20, 1, 4), False),
        (scalar, (0, 1, 1), (1,), (1,), True),
        (scalar, (-1, 0, 1), (0,), (1,), True),
        (x[1:], (1, 2, 1), (2, 3, 2), (4, 1, 1), False),
    ):
        view = source.unfold(*args)
        assert tuple(view.shape) == size and view.stride() == stride
        assert view.device.type == device and view.is_contiguous() == contiguous
        assert view._base is not None and view.storage_offset() == source.storage_offset()
        if view.numel():
            assert view.data_ptr() == source.data_ptr()
    windows = x.unfold(1, 2, 1)
    windows[0, 0, 1] = 77.
    assert x[0, 1].item() == windows[0, 1, 0].item() == 77.
    x[1, 2] = 99.
    assert windows[1, 1, 1].item() == 99.
    leaf = torch.arange(5., device=device, requires_grad=True)
    leaf.unfold(0, 3, 1).sum().backward()
    assert leaf.grad.tolist() == [1., 2., 3., 2., 1.]


class MyDict(dict):
    pass


class Box:
    def __init__(self, t, tag):
        self.t, self.tag = t, tag


class Slots:
    __slots__ = ("t",)


def test_portable_object_graph():
    base = torch.arange(24., dtype=torch.float32)
    view = base[3:15:2]
    slots = Slots()
    slots.t = view
    ordered = OrderedDict(x=view)
    ordered._metadata = {"version": 3}
    payload = dict(base=base, view=view, box=Box(view, 7), slots=slots,
                   nested=SimpleNamespace(items=[{"t": view}]), queue=deque([view], maxlen=4),
                   custom=MyDict(x=view), counts=Counter(a=2, b=1),
                   defaults=defaultdict(list, a=view), ordered=ordered)
    buf = io.BytesIO()
    torch.save(payload, buf)
    assert payload["box"].t is view and slots.t is view
    buf.seek(0)
    with pytest.raises(pickle.UnpicklingError):
        torch.load(buf)
    buf.seek(0)
    out = torch.load(buf, weights_only=False, map_location="cpu")
    assert type(out["custom"]) is MyDict
    assert type(out["counts"]) is Counter and out["counts"] == Counter(a=2, b=1)
    assert type(out["defaults"]) is defaultdict and out["defaults"].default_factory is list
    assert out["defaults"]["missing"] == []
    assert type(out["ordered"]) is OrderedDict and out["ordered"]._metadata == {"version": 3}
    assert out["box"].tag == 7 and out["queue"].maxlen == 4
    out["base"][3] = 101.
    for t in (out["view"], out["box"].t, out["queue"][0], out["slots"].t,
              out["nested"].items[0]["t"], out["custom"]["x"], out["defaults"]["a"],
              out["ordered"]["x"]):
        assert t is out["view"]
        assert t.stride() == (2,) and t.storage_offset() == 3
        assert t.untyped_storage().nbytes() == 96 and t[0].item() == 101.
    assert base[3].item() == 3.


def test_object_only_view_and_cross_load():
    view = torch.arange(24.)[3:15:2]
    buf = io.BytesIO()
    torch.save(Box(view, "only"), buf)
    buf.seek(0)
    t = torch.load(buf, weights_only=False).t
    assert (t.stride(), t.storage_offset(), t.untyped_storage().nbytes()) == ((2,), 3, 96)
    record = _tensor("Float", 0, 24, (6,), (2,), 3)
    custom = _call(f"{__name__}.MyDict") + _literal("x") + record + b"s"
    archive = _archive({"custom": custom}, [np.arange(24, dtype="<f4").tobytes()])
    with pytest.raises(pickle.UnpicklingError):
        torch.load(archive)
    archive.seek(0)
    loaded = torch.load(archive, weights_only=False)["custom"]
    assert type(loaded) is MyDict and loaded["x"].tolist() == view.tolist()


def _uint_record(data, offset, size, stride):
    # PyTorch 2.11 records the byte length in the persistent ID and supplies
    # the dtype separately after the backward hooks in _rebuild_tensor_v3.
    pid = (b"(" + _literal("storage") + b"ctorch.storage\nUntypedStorage\n"
           + _literal("0") + _literal("cpu") + _literal(data.nbytes) + b"tQ")
    return _call("torch._utils._rebuild_tensor_v3", pid, _literal(offset),
                 _literal(size), _literal(stride), _literal(False),
                 _call("collections.OrderedDict"), f"ctorch\n{data.dtype.name}\n".encode())


@pytest.mark.parametrize("name,storage_type", [
    ("complex64", "ComplexFloat"), ("complex128", "ComplexDouble"),
    ("uint16", None), ("uint32", None), ("uint64", None), ("float32", "Float"),
])
def test_archive_dtypes(name, storage_type):
    data = np.arange(6).astype(name)
    if name.startswith("complex"):
        data.imag = np.arange(6) + 1
    elif name.startswith("uint"):
        data[3] = np.iinfo(name).max

    def record(offset, size, stride):
        if storage_type is None:
            return _uint_record(data, offset, size, stride)
        return _tensor(storage_type, 0, data.size, size, stride, offset)

    records = {"base": record(0, (6,), (1,)), "view": record(1, (3,), (2,))}
    raw = data.astype(data.dtype.newbyteorder("<")).tobytes()
    for kw in ({}, {"weights_only": False}):
        result = torch.load(_archive(records, [raw]), **kw)
        t = result["view"]
        assert t.dtype == getattr(torch, name) and tuple(t.shape) == (3,)
        assert t.stride() == (2,) and t.storage_offset() == 1
        assert t.untyped_storage().nbytes() == data.nbytes
        assert t.untyped_storage().data_ptr() == result["base"].untyped_storage().data_ptr()
        np.testing.assert_array_equal(t.numpy(), data[1::2])
    if storage_type is None:
        bad = _archive({"view": record(1, (4,), (2,))}, [raw])
        with pytest.raises(pickle.UnpicklingError, match="holds 6 elements"):
            torch.load(bad)


def test_lkj_moments_and_seed(device):
    with preserve_random_streams():
        for eta in (0.5, 1., 2.):
            dist = torch.distributions.LKJCholesky(3, torch.tensor(eta, device=device))
            assert dist.support is torch.distributions.constraints.corr_cholesky
            assert dist.support.event_dim == 2
            torch.manual_seed(0)
            sample = dist.sample((16000,))
            assert sample.device.type == device
            x = sample.cpu().numpy() ** 2
            observed = [x[:, 1, 1].mean(), x[:, 2, 1].mean(), x[:, 2, 2].mean()]
            expected = [(eta + 0.5) / (eta + 1), 3 / (4 * eta + 6), eta / (eta + 1.5)]
            np.testing.assert_allclose(observed, expected, atol=0.012, rtol=0)
        control = torch.tensor([[1., 0., 0.], [.3, .9, 0.], [.2, .5, .8]], device=device)
        dist = torch.distributions.LKJCholesky(3, torch.tensor(1., device=device), validate_args=False)
        assert dist.log_prob(control).item() == pytest.approx(-1.70167303, abs=1e-6)
        torch.manual_seed(0)
        a = dist.sample((4,))
        assert dist.support.check(a).all().item()
        torch.manual_seed(0)
        b = dist.sample((4,))
        np.testing.assert_array_equal(a.cpu().numpy(), b.cpu().numpy())
        for dim in (2, 4, 5):
            conc = torch.tensor([0.5, 2.], device=device)
            draws = torch.distributions.LKJCholesky(dim, conc).sample((2048,))
            arr = draws.cpu().numpy()
            diagonal = np.diagonal(arr, axis1=-2, axis2=-1)
            assert (diagonal > 0).all() and (diagonal[..., 0] == 1).all()
            np.testing.assert_allclose((arr ** 2).sum(-1), 1., atol=1e-5)
            determinants = (diagonal.prod(-1) ** 2).mean(0)
            assert determinants[0] < determinants[1]
