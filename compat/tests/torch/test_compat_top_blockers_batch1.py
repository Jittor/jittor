"""Targeted CPU and CUDA regressions for Batch 1 Top-100 compatibility fixes."""

import io
import math
import pickle
import zipfile

import numpy as np
import pytest
import torch


DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


def test_strided_shard_and_placement_exports():
    from torch.distributed.tensor.placement_types import (
        Placement,
        Shard,
        _StridedShard,
    )

    s = _StridedShard(dim=1, split_factor=4)
    assert isinstance(s, _StridedShard)
    assert isinstance(s, Shard)
    assert isinstance(s, Placement)
    assert s.dim == 1
    assert s.split_factor == 4
    assert s == _StridedShard(1, split_factor=4)
    assert s != _StridedShard(1, split_factor=2)
    assert "split_factor" in repr(s) or "sf=4" in repr(s)
    assert pickle.loads(pickle.dumps(s)) == s
    with pytest.raises(ValueError):
        _StridedShard(0, split_factor=0)


def test_mps_serialization_c_dynamo_optim_autograd_version_surfaces():
    # #2 torch.backends.mps.is_built
    assert torch.backends.mps.is_built() is False
    assert torch.backends.mps.is_available() is False

    # #4 torch.serialization._is_zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a.txt", "hello")
    buf.seek(0)
    assert torch.serialization._is_zipfile(buf) is True
    assert buf.tell() == 0
    non_zip = io.BytesIO(b"not a zip archive")
    assert torch.serialization._is_zipfile(non_zip) is False
    assert non_zip.tell() == 0

    # #6 torch.TensorType
    assert torch.TensorType is torch._C.TensorType
    assert isinstance(torch.TensorType.get(), torch.TensorType)

    # #8 & #95 torch.multiprocessing sharing strategies & StorageWeakRef
    strategies = torch.multiprocessing.get_all_sharing_strategies()
    assert "file_descriptor" in strategies and "file_system" in strategies
    prev = torch.multiprocessing.get_sharing_strategy()
    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
        assert torch.multiprocessing.get_sharing_strategy() == "file_system"
        with pytest.raises(ValueError):
            torch.multiprocessing.set_sharing_strategy("invalid_strategy")
    finally:
        torch.multiprocessing.set_sharing_strategy(prev)

    from torch.multiprocessing.reductions import StorageWeakRef

    t = torch.zeros(4)
    ref = StorageWeakRef(t)
    assert ref.expired() is False
    assert ref == StorageWeakRef(t)

    # #10 & #57 torch._dynamo
    backends = torch._dynamo.list_backends()
    assert isinstance(backends, list) and "eager" in backends
    assert torch._dynamo.maybe_mark_dynamic(t, 0) is None

    # #11 torch.optim.optimizer.StateDict
    from torch.optim.optimizer import StateDict

    assert StateDict is not None

    # #30 torch._C._is_tracing
    assert torch._C._is_tracing() is False

    # #36-#37 torch.torch_version.TorchVersion
    import torch.torch_version as tv
    from torch.torch_version import TorchVersion

    assert torch.torch_version is tv
    v = TorchVersion("2.11.0")
    assert v >= (2, 1)
    assert v >= "2.2.0"
    assert not (v < "2.2.0")
    assert v.base_version == "2.11.0"

    # #39-#40 torch.futures.Future generic & collect_all/wait_all
    ann = torch.futures.Future[torch.Tensor]
    assert ann is not None
    f1 = torch.futures.Future()
    f2 = torch.futures.Future()
    f1.set_result(10)
    f2.set_result(20)
    collected = torch.futures.collect_all([f1, f2])
    assert [f.wait() for f in collected.wait()] == [10, 20]
    assert torch.futures.wait_all([f1, f2]) == [10, 20]
    chained = f1.then(lambda f: f.wait() + 5)
    assert chained.wait() == 15

    # #42 torch.autograd.set_grad_enabled
    assert torch.autograd.set_grad_enabled is torch.set_grad_enabled
    with torch.autograd.set_grad_enabled(False):
        assert not torch.is_grad_enabled()
    assert torch.is_grad_enabled()

    # #53 Distribution.set_default_validate_args
    orig_validate = torch.distributions.Distribution._validate_args
    try:
        torch.distributions.Distribution.set_default_validate_args(True)
        assert torch.distributions.Distribution._validate_args is True
        torch.distributions.Distribution.set_default_validate_args(False)
        assert torch.distributions.Distribution._validate_args is False
    finally:
        torch.distributions.Distribution.set_default_validate_args(orig_validate)

    # #60 torch._ops.OpOverload.overloadpacket
    assert hasattr(torch._ops.OpOverload, "overloadpacket")
    pkt = torch.ops.aten.add
    ov = pkt.Tensor
    assert ov.overloadpacket is pkt


@pytest.mark.parametrize("device", DEVICES)
def test_dlpack_roundtrip(device):
    from torch.utils.dlpack import DLDeviceType, from_dlpack, to_dlpack

    assert DLDeviceType.kDLCPU == 1
    assert DLDeviceType.kDLCUDA == 2
    x = torch.tensor([[1.5, 2.5], [3.5, 4.5]], dtype=torch.float32, device=device)
    cap = to_dlpack(x)
    y = from_dlpack(cap)
    assert isinstance(y, torch.Tensor)
    assert y.device.type == device
    assert y.dtype == x.dtype
    assert tuple(y.shape) == (2, 2)
    np.testing.assert_allclose(y.cpu().numpy(), x.cpu().numpy())

    # Top-level torch.from_dlpack with __dlpack__ producer
    z = torch.from_dlpack(x)
    assert isinstance(z, torch.Tensor)
    assert z.device.type == device
    np.testing.assert_allclose(z.cpu().numpy(), x.cpu().numpy())

    if device == "cpu":
        arr = np.arange(6, dtype=np.int64).reshape(2, 3)
        t = torch.from_dlpack(arr)
        assert t.dtype == torch.int64
        np.testing.assert_array_equal(t.numpy(), arr)


@pytest.mark.parametrize("device", DEVICES)
def test_full_dtype_inference_and_asarray_and_layout(device):
    # #12 torch.full dtype inference
    t_int = torch.full((2, 3), 5, device=device)
    assert t_int.dtype == torch.int64
    assert t_int.device.type == device
    np.testing.assert_array_equal(t_int.cpu().numpy(), np.full((2, 3), 5, dtype=np.int64))

    t_bool = torch.full((2,), False, device=device)
    assert t_bool.dtype == torch.bool
    np.testing.assert_array_equal(t_bool.cpu().numpy(), np.array([False, False]))

    t_float = torch.full((2,), 3.5, device=device)
    assert t_float.dtype == torch.get_default_dtype()
    np.testing.assert_allclose(t_float.cpu().numpy(), np.array([3.5, 3.5], dtype=np.float32))

    t_explicit = torch.full((2,), 5, dtype=torch.float16, device=device)
    assert t_explicit.dtype == torch.float16

    # #28 torch.asarray
    base = torch.tensor([1.0, 2.0, 3.0], device=device)
    aliased = torch.asarray(base, copy=False)
    assert aliased is base
    copied = torch.asarray(base, copy=True)
    assert copied is not base
    np.testing.assert_allclose(copied.cpu().numpy(), base.cpu().numpy())
    with pytest.raises(ValueError):
        torch.asarray(base, dtype=torch.float64, copy=False)

    # #35 Tensor.layout is a torch.layout instance
    assert isinstance(base.layout, torch.layout)
    assert type(base.layout) is torch.layout
    assert base.layout is torch.strided
    assert str(base.layout) == "torch.strided"

    # #27 Tensor.numpy(force=True)
    g = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
    arr = g.numpy(force=True)
    assert isinstance(arr, np.ndarray)
    np.testing.assert_allclose(arr, np.array([1.0, 2.0], dtype=np.float32))


@pytest.mark.parametrize("device", DEVICES)
def test_shape_functional_and_math_ops(device):
    # #18-#21 torch.broadcast_tensors & torch.functional
    import torch.functional as TF

    assert torch.functional is TF
    a = torch.arange(3, dtype=torch.float32, device=device).reshape(3, 1)
    b = torch.arange(2, dtype=torch.float32, device=device).reshape(1, 2)
    ba, bb = torch.broadcast_tensors(a, b)
    assert tuple(ba.shape) == (3, 2) and tuple(bb.shape) == (3, 2)
    np.testing.assert_allclose(ba.cpu().numpy(), np.array([[0, 0], [1, 1], [2, 2]], dtype=np.float32))
    np.testing.assert_allclose(bb.cpu().numpy(), np.array([[0, 1], [0, 1], [0, 1]], dtype=np.float32))
    assert TF.einsum("ij,jk->ik", ba, torch.ones((2, 4), device=device)).shape == (3, 4)
    assert TF.tensordot(ba, bb, dims=([1], [1])).shape == (3, 3)

    # #44-#45 torch.rot90 & torch.flipud
    m = torch.tensor([[0.0, 1.0], [2.0, 3.0]], device=device, requires_grad=True)
    r1 = torch.rot90(m, 1, (0, 1))
    r2 = torch.rot90(m, 2, (0, 1))
    r3 = torch.rot90(m, 3, (0, 1))
    r4 = torch.rot90(m, -1, (0, 1))
    np.testing.assert_allclose(r1.cpu().numpy(), np.array([[1, 3], [0, 2]], dtype=np.float32))
    np.testing.assert_allclose(r2.cpu().numpy(), np.array([[3, 2], [1, 0]], dtype=np.float32))
    np.testing.assert_allclose(r3.cpu().numpy(), np.array([[2, 0], [3, 1]], dtype=np.float32))
    np.testing.assert_allclose(r4.cpu().numpy(), np.array([[2, 0], [3, 1]], dtype=np.float32))
    np.testing.assert_allclose(torch.flipud(m).cpu().numpy(), np.array([[2, 3], [0, 1]], dtype=np.float32))
    # Autograd through rot90 and flipud
    (r1 * torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)).sum().backward()
    np.testing.assert_allclose(m.grad.cpu().numpy(), np.array([[3.0, 1.0], [4.0, 2.0]], dtype=np.float32))

    # #29 torch.sqrt with out= and integer promotion
    x_int = torch.tensor([1, 4, 9, 16], dtype=torch.int64, device=device)
    s_int = torch.sqrt(x_int)
    assert s_int.dtype == torch.float32
    np.testing.assert_allclose(s_int.cpu().numpy(), np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    out = torch.empty((4,), dtype=torch.float32, device=device)
    ret = torch.sqrt(torch.tensor([4.0, 9.0, 16.0, 25.0], device=device), out=out)
    assert ret is out
    np.testing.assert_allclose(out.cpu().numpy(), np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float32))

    # #32 torch.logdet (float32 uses native CUDA slogdet without requiring CuPy)
    linalg_dtype = torch.float32 if device == "cuda" else torch.float64
    spd = torch.tensor([[4.0, 1.0], [1.0, 3.0]], dtype=linalg_dtype, device=device)
    np.testing.assert_allclose(torch.logdet(spd).cpu().numpy(), math.log(11.0), rtol=1e-5, atol=1e-5)
    singular = torch.tensor([[1.0, 2.0], [2.0, 4.0]], dtype=linalg_dtype, device=device)
    assert np.isneginf(torch.logdet(singular).cpu().numpy())
    neg_det = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=linalg_dtype, device=device)
    assert np.isnan(torch.logdet(neg_det).cpu().numpy())

    # #63 torch.linalg.cholesky_ex
    L, info = torch.linalg.cholesky_ex(spd)
    assert info.dtype == torch.int32 and int(info.item()) == 0
    np.testing.assert_allclose((L @ L.T).cpu().numpy(), spd.cpu().numpy(), rtol=1e-5, atol=1e-5)
    U, info_u = torch.linalg.cholesky_ex(spd, upper=True)
    assert int(info_u.item()) == 0
    np.testing.assert_allclose((U.T @ U).cpu().numpy(), spd.cpu().numpy(), rtol=1e-5, atol=1e-5)

    # #54 torch.i0 (float32 + float64 across small & large |x|)
    pts = np.array([0.0, 0.5, 1.0, -2.5, 5.0, 10.0, 18.0, 25.0], dtype=np.float64)
    ref = np.array([
        1.0,
        1.0634833707413238,
        1.2660658777520084,
        3.289839144050123,
        27.23987182360445,
        2815.716628466255,
        6218412.420781004,
        5774560606.466313,
    ], dtype=np.float64)
    got64 = torch.i0(torch.tensor(pts, dtype=torch.float64, device=device))
    np.testing.assert_allclose(got64.cpu().numpy(), ref, rtol=1e-11, atol=1e-12)
    got32 = torch.i0(torch.tensor(pts.astype(np.float32), dtype=torch.float32, device=device))
    np.testing.assert_allclose(got32.cpu().numpy(), ref.astype(np.float32), rtol=1e-5, atol=1e-6)

    # #55 addcmul_ / addcdiv_ (both modern and legacy 4-arg forms)
    x = torch.ones((2, 2), device=device)
    t1 = torch.full((2, 2), 2.0, device=device)
    t2 = torch.full((2, 2), 3.0, device=device)
    x.addcmul_(0.5, t1, t2)
    np.testing.assert_allclose(x.cpu().numpy(), np.full((2, 2), 4.0, dtype=np.float32))
    x.addcmul_(t1, t2, value=-0.5)
    np.testing.assert_allclose(x.cpu().numpy(), np.full((2, 2), 1.0, dtype=np.float32))
    x.addcdiv_(2.0, t2, t1)
    np.testing.assert_allclose(x.cpu().numpy(), np.full((2, 2), 4.0, dtype=np.float32))

    # #56 Tensor.cumsum_
    c = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=device)
    ret_c = c.cumsum_(dim=1)
    assert ret_c is c
    np.testing.assert_allclose(c.cpu().numpy(), np.array([[1.0, 3.0, 6.0], [4.0, 9.0, 15.0]], dtype=np.float32))

    # #96 Tensor.scatter_(..., value=...)
    dst = torch.zeros((2, 4), dtype=torch.float32, device=device)
    idx = torch.tensor([[1, 3], [0, 2]], dtype=torch.int64, device=device)
    dst.scatter_(dim=-1, index=idx, value=7.0)
    np.testing.assert_allclose(
        dst.cpu().numpy(),
        np.array([[0.0, 7.0, 0.0, 7.0], [7.0, 0.0, 7.0, 0.0]], dtype=np.float32),
    )

    # #22 Tensor.__setitem__ with numpy bool/int arrays and bool lists
    arr_t = torch.zeros((4,), dtype=torch.float32, device=device)
    arr_t[np.array([True, False, True, False])] = 2.0
    assert not arr_t.requires_grad
    np.testing.assert_allclose(arr_t.cpu().numpy(), np.array([2.0, 0.0, 2.0, 0.0], dtype=np.float32))
    arr_t[[False, True, False, True]] = 5.0
    np.testing.assert_allclose(arr_t.cpu().numpy(), np.array([2.0, 5.0, 2.0, 5.0], dtype=np.float32))
    arr_t[np.array([0, 3], dtype=np.int64)] = 9.0
    np.testing.assert_allclose(arr_t.cpu().numpy(), np.array([9.0, 5.0, 2.0, 9.0], dtype=np.float32))


@pytest.mark.parametrize("device", DEVICES)
def test_fft_rfftn_and_irfftn(device):
    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    x = torch.tensor(arr, device=device)
    spec = torch.fft.rfftn(x, dim=(-2, -1))
    ref = np.fft.rfftn(arr, axes=(-2, -1))
    assert tuple(spec.shape) == ref.shape
    np.testing.assert_allclose(spec.cpu().numpy(), ref, rtol=1e-4, atol=1e-4)
    rec = torch.fft.irfftn(spec, s=(3, 4), dim=(-2, -1))
    np.testing.assert_allclose(rec.cpu().numpy(), arr, rtol=1e-4, atol=1e-4)
    import jittor.fft as _jt_fft
    _jt_fft._dft_mat_cache.clear()


@pytest.mark.parametrize("device", DEVICES)
def test_nn_modules_and_hooks(device):
    # #7 BCELoss(reduction=...)
    probs = torch.tensor([0.2, 0.8, 0.5], dtype=torch.float32, device=device, requires_grad=True)
    targets = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float32, device=device)
    loss_none = torch.nn.BCELoss(reduction="none")(probs, targets)
    assert tuple(loss_none.shape) == (3,)
    loss_sum = torch.nn.BCELoss(reduction="sum")(probs, targets)
    loss_mean = torch.nn.BCELoss(reduction="mean")(probs, targets)
    np.testing.assert_allclose(loss_sum.cpu().numpy(), loss_none.sum().cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(loss_mean.cpu().numpy(), loss_none.mean().cpu().numpy(), rtol=1e-5, atol=1e-6)
    loss_mean.backward()
    assert probs.grad is not None

    # #13 Embedding.from_pretrained (preserves dtype & freeze)
    w64 = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64, device=device)
    emb_frozen = torch.nn.Embedding.from_pretrained(w64, freeze=True)
    assert emb_frozen.weight.dtype == torch.float64
    assert emb_frozen.weight.requires_grad is False
    emb_train = torch.nn.Embedding.from_pretrained(w64, freeze=False)
    assert emb_train.weight.requires_grad is True
    out = emb_train(torch.tensor([2, 0], dtype=torch.int64, device=device))
    np.testing.assert_allclose(out.cpu().numpy(), np.array([[5.0, 6.0], [1.0, 2.0]]))

    # #16 LazyModuleMixin
    from torch.nn.modules.lazy import LazyModuleMixin

    lazy = torch.nn.LazyLinear(4)
    assert isinstance(lazy, LazyModuleMixin)
    assert lazy.has_uninitialized_params() is True

    # #38 CosineSimilarity
    cos = torch.nn.CosineSimilarity(dim=1, eps=1e-8)
    u = torch.tensor([[1.0, 0.0], [1.0, 1.0]], device=device)
    v = torch.tensor([[0.0, 1.0], [2.0, 2.0]], device=device)
    np.testing.assert_allclose(cos(u, v).cpu().numpy(), np.array([0.0, 1.0], dtype=np.float32), rtol=1e-5, atol=1e-6)

    # #43 nn.Buffer (persistent & non-persistent registration)
    class BufMod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.keep = torch.nn.Buffer(torch.ones(2, device=device), persistent=True)
            self.temp = torch.nn.Buffer(torch.zeros(2, device=device), persistent=False)

    bm = BufMod()
    assert isinstance(bm.keep, torch.nn.Buffer)
    assert isinstance(bm.keep, torch.Tensor)
    assert not isinstance(bm.keep, torch.nn.Parameter)
    assert set(dict(bm.named_buffers()).keys()) == {"keep", "temp"}
    assert dict(bm.named_parameters()) == {}
    sd = bm.state_dict()
    assert "keep" in sd and "temp" not in sd

    # #52 F.tanh
    inp = torch.tensor([-1.0, 0.0, 1.0], device=device)
    np.testing.assert_allclose(
        torch.nn.functional.tanh(inp).cpu().numpy(),
        np.tanh(np.array([-1.0, 0.0, 1.0], dtype=np.float32)),
        rtol=1e-5, atol=1e-6,
    )

    # #77 nn.Unflatten, #80 _NormBase, #81/#88 dropout._DropoutNd
    unf = torch.nn.Unflatten(1, (2, 3))
    assert tuple(unf(torch.zeros((4, 6), device=device)).shape) == (4, 2, 3)
    from torch.nn.modules.batchnorm import _NormBase
    from torch.nn.modules.dropout import _DropoutNd

    assert issubclass(torch.nn.BatchNorm2d, _NormBase)
    assert issubclass(torch.nn.Dropout, _DropoutNd)

    # #98 nn.ELU(alpha=..., inplace=True)
    elu = torch.nn.ELU(alpha=1.5, inplace=True)
    assert elu.alpha == 1.5 and elu.inplace is True
    e_in = torch.tensor([-1.0, 0.0, 2.0], device=device)
    np.testing.assert_allclose(
        elu(e_in).cpu().numpy(),
        np.array([1.5 * (math.exp(-1.0) - 1.0), 0.0, 2.0], dtype=np.float32),
        rtol=1e-5, atol=1e-6,
    )

    # #58-#59 global forward & forward_pre hooks
    from torch.nn.modules.module import (
        register_module_forward_hook,
        register_module_forward_pre_hook,
    )

    events = []
    linear = torch.nn.Linear(3, 2).to(device=device)
    h_pre = register_module_forward_pre_hook(lambda m, args: events.append(("pre", type(m).__name__)))
    h_post = register_module_forward_hook(lambda m, args, out: events.append(("post", tuple(out.shape))))
    try:
        y = linear(torch.ones((1, 3), device=device))
        assert tuple(y.shape) == (1, 2)
        assert ("pre", "Linear") in events
        assert ("post", (1, 2)) in events
    finally:
        h_pre.remove()
        h_post.remove()
    events.clear()
    _ = linear(torch.ones((1, 3), device=device))
    assert events == []


def test_testing_checkpoint_and_dataloader_utils():
    # #15 torch.testing.assert_allclose
    a = torch.tensor([1.0, float("nan"), 2.0])
    b = torch.tensor([1.0 + 1e-6, float("nan"), 2.0])
    torch.testing.assert_allclose(a, b)
    with pytest.raises(AssertionError):
        torch.testing.assert_allclose(torch.tensor([1.0]), torch.tensor([2.0]))

    # #25-#26 torch.utils.checkpoint.{get,set}_device_states
    from torch.utils.checkpoint import get_device_states, set_device_states

    devs, states = get_device_states(torch.zeros(2))
    assert devs == [] and states == []
    if torch.cuda.is_available():
        cuda_t = torch.zeros(2, device="cuda")
        devs, states = get_device_states(cuda_t)
        assert len(devs) == 1 and len(states) == 1
        r1 = torch.randn(4, device="cuda")
        set_device_states(devs, states)
        r2 = torch.randn(4, device="cuda")
        np.testing.assert_allclose(r1.cpu().numpy(), r2.cpu().numpy())

    # #49-#51 torch.utils.data._utils.fetch & check_worker_number_rationality
    from torch.utils.data._utils.fetch import (
        _BaseDatasetFetcher,
        _IterableDatasetFetcher,
        _MapDatasetFetcher,
    )

    assert issubclass(_MapDatasetFetcher, _BaseDatasetFetcher)
    assert issubclass(_IterableDatasetFetcher, _BaseDatasetFetcher)
    fetcher = _MapDatasetFetcher([10, 20, 30], auto_collation=True, collate_fn=list, drop_last=False)
    assert fetcher.fetch([0, 2]) == [10, 30]
    loader = torch.utils.data.DataLoader([1, 2, 3], batch_size=2)
    assert loader.check_worker_number_rationality() is None
