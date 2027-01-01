"""CPU view, indexing, NumPy and storage contracts checked against PyTorch 2.11."""
import inspect

import numpy as np
import pytest
import torch


def _error(kind, message, fn):
    with pytest.raises(kind) as exc:
        fn()
    assert type(exc.value) is kind
    assert str(exc.value) == message


@pytest.mark.parametrize("name,arg,expected", [
    ("add_", 1., [2, 4, 5, 5]),
    ("sub_", 1., [0, 0, 1, 3]),
    ("mul_", 2., [2, 8, 12, 8]),
    ("div_", 2., [.5, .5, .75, 2]),
    ("pow_", 2., [1, 16, 81, 16]),
    ("clamp_", (0., 3.), [1, 2, 3, 3]),
    ("neg_", (), [-1, 2, 3, -4]),
    ("sigmoid_", (), [.7310586, .7069874, .7216326, .9820138]),
    ("sqrt_", (), [1, 1.1892071, 1.316074, 2]),
    ("reciprocal_", (), [1, 2, 3, .25]),
    ("log_", (), [0, -.3665129, .09404784, 1.3862944]),
    ("tanh_", (), [.7615942, .746068, .75950944, .9993293]),
    ("exp_", (), [2.7182817, 1618.1781, 528491328., 54.59815]),
    ("abs_", (), [1, 2, 3, 4]),
    ("sub_", [[0., 1.], [2., 3.], [4., 5.]], [1, -1, -4, -1]),
    ("mul_", [[1., 2.], [3., 4.], [5., 6.]], [1, 12, 60, 24]),
    ("mul_", [[2., 3.]], [2, 12, 18, 12]),
])
def test_repeated_writes(name, arg, expected):
    base = torch.arange(7., device="cpu")
    view = base.as_strided((3, 2), (1, 1), 1)
    version = base._version
    if isinstance(arg, list):
        arg = torch.tensor(arg)
    args = arg if isinstance(arg, tuple) else (arg,)
    assert getattr(view, name)(*args) is view
    assert base._version == version + 1
    np.testing.assert_allclose(base.tolist(), [0, *expected, 5, 6], rtol=3e-6)
    assert not base.requires_grad


def test_overlap_with_holes_and_three_visits():
    base = torch.arange(1., 12.)
    view = base.as_strided((3, 3), (2, 2), 1)
    view.sub_(torch.arange(1., 10.).reshape(3, 3), alpha=2)
    assert base.tolist() == [1, 0, 3, -8, 5, -24, 7, -20, 9, -8, 11]
    ints = torch.arange(1, 12)
    ints.as_strided((3, 3), (2, 2), 1).bitwise_left_shift_(1)
    assert ints.tolist() == [1, 4, 3, 16, 5, 48, 7, 32, 9, 20, 11]
    leaf = torch.arange(1., 7., requires_grad=True)
    with pytest.raises(RuntimeError, match="leaf"):
        leaf.as_strided((3, 2), (1, 1)).mul_(2.)


def test_overlapping_view_backward():
    leaf = torch.arange(1., 7., requires_grad=True)
    base = leaf * 1.
    rhs = torch.arange(1., 7.).reshape(3, 2).requires_grad_()
    base.as_strided((3, 2), (1, 1)).mul_(rhs)
    assert base.tolist() == [1, 12, 60, 24, 5, 6]
    base.sum().backward()
    assert leaf.grad.tolist() == [1, 3, 5, 6, 1, 1]
    assert rhs.grad.tolist() == [[1, 2], [2, 3], [3, 4]]
    leaf = torch.arange(1., 7., requires_grad=True)
    base = leaf * 1.
    base.as_strided((3, 2), (1, 1)).sigmoid_()
    base.sum().backward()
    expected = [x * (1 - x) for x in base.tolist()[:4]]
    np.testing.assert_allclose(leaf.grad.tolist(), [*expected, 1, 1], atol=1e-6)


def test_power_exponent_reads_final_storage_on_backward():
    base = torch.arange(1., 7.)
    exponent = torch.full((3, 2), 2., requires_grad=True)
    base.as_strided((3, 2), (1, 1)).pow_(exponent)
    base.sum().backward()
    original = np.array([[1., 2.], [2., 3.], [3., 4.]])
    updated = np.array([[1., 16.], [16., 81.], [81., 16.]])
    np.testing.assert_allclose(exponent.grad.tolist(), updated * np.log(original), rtol=1e-6)


def test_remaining_overlap_inplace_ops():
    bool_rhs = torch.tensor([[True, False], [False, True], [True, True]])
    for name, expected in (
        ("logical_and_", [True, False, True, False]),
        ("logical_or_", [True, False, True, True]),
        ("logical_xor_", [False, False, True, True]),
    ):
        base = torch.tensor([True, False, True, False])
        view = base.as_strided((3, 2), (1, 1))
        assert getattr(view, name)(bool_rhs) is view
        assert base.tolist() == expected
    base = torch.tensor([True, False, True, False])
    view = base.as_strided((3, 2), (1, 1))
    assert view.logical_not_() is view
    assert base.tolist() == [False, False, True, True]

    base = torch.arange(1., 7.)
    view = base.as_strided((3, 2), (1, 1))
    view.lerp_(torch.arange(7., 13.).reshape(3, 2), .5)
    assert base.tolist() == [4., 7., 8.75, 8., 5., 6.]
    base = torch.arange(1., 7.)
    view = base.as_strided((3, 2), (1, 1))
    view.addcmul_(torch.ones(3, 2), torch.arange(1., 7.).reshape(3, 2))
    assert base.tolist() == [2., 7., 12., 10., 5., 6.]
    base = torch.arange(1., 7.)
    view = base.as_strided((3, 2), (1, 1))
    view.addcdiv_(torch.ones(3, 2), torch.arange(1., 7.).reshape(3, 2))
    np.testing.assert_allclose(base.tolist(), [2., 2.8333333, 3.45, 4.1666665, 5., 6.])


def test_overlap_guard_fast_contiguous_check():
    assert torch.arange(6.).is_contiguous()
    assert not torch.arange(6.).as_strided((3, 2), (1, 1)).is_contiguous()
    assert not torch.arange(4.).as_strided((2, 3), (0, 1)).is_contiguous()


def test_contiguous_inplace_skips_overlap_walk(monkeypatch):
    method_api = pytest.importorskip("jittor.compat.torch.installers.tensor.method_api")

    def unexpected_overlap_walk(_):
        raise AssertionError("contiguous tensor entered overlap walk")

    monkeypatch.setattr(method_api, "_overlapping_view", unexpected_overlap_walk)
    tensor = torch.ones(3)
    tensor.add_(1.)
    tensor.mul_(2.)
    tensor.neg_()
    assert tensor.tolist() == [-4., -4., -4.]


def test_bitwise_overlap():
    base = torch.zeros(4, dtype=torch.bool)
    view = base.as_strided((3, 2), (1, 1))
    rhs = torch.tensor([[False, True], [True, False], [False, False]])
    assert view.bitwise_or_(rhs) is view
    assert base.tolist() == [False, True, False, False]
    view.bitwise_xor_(True)
    assert base.tolist() == [True, True, False, True]
    base = torch.arange(1, 7)
    base.as_strided((3, 2), (1, 1)).bitwise_not_()
    assert base.tolist() == [-2, 2, 3, -5, 5, 6]


def test_overlap_advanced_assignment():
    base = torch.arange(1., 7.)
    view = base.as_strided((3, 2), (1, 1))
    view[[0, 1]] = 5.
    assert base.tolist() == [5, 5, 5, 4, 5, 6]
    base = torch.arange(1., 7.)
    view = base.as_strided((3, 2), (1, 1))
    mask = torch.tensor([[False, True], [True, False], [False, True]])
    view[mask] = torch.tensor([3., 4., 5.])
    assert base.tolist() == [1, 4, 3, 5, 5, 6]
    view[torch.tensor([1, 0])] = torch.tensor([[8., 7.], [6., 5.]])
    assert base.tolist() == [6, 5, 7, 5, 5, 6]


@pytest.mark.parametrize("expand", [True, False])
def test_zero_stride_write_guard(expand):
    base = torch.zeros(4)
    view = base[:3].expand(2, 3) if expand else base.as_strided((2, 3), (0, 1))
    message = ("unsupported operation: more than one element of the written-to tensor "
               "refers to a single memory location. Please clone() the tensor before "
               "performing the operation.")
    for op in (view.add_, view.sub_, view.mul_, view.div_, view.pow_):
        _error(RuntimeError, message, lambda: op(1.))
    _error(RuntimeError, message, view.neg_)
    _error(RuntimeError, message, view.sigmoid_)
    bits = torch.ones(1, dtype=torch.int32).expand(2)
    _error(RuntimeError, message, lambda: bits.bitwise_and_(1))
    assert base.tolist() == [0] * 4
    view.fill_(5.)
    assert base.tolist() == [5, 5, 5, 0]


def test_contains_and_index_errors():
    big = torch.tensor([1, 2, 3])
    for dim, key in enumerate((torch.tensor([1, 2]), torch.tensor([[1, 2]]))):
        _error(RuntimeError, "The size of tensor a (2) must match the size of tensor b (3) "
               f"at non-singleton dimension {dim}", lambda: key in big)
    assert torch.tensor([2]) in big
    t = torch.zeros(2)
    for idx in (5, -3):
        message = f"index {idx} is out of bounds for dimension 0 with size 2"
        _error(IndexError, message, lambda: t[idx])
        _error(IndexError, message, lambda: t.__setitem__(idx, 1.))
    for value in ("x", [1, 2], (1, 2), {}):
        _error(TypeError, f"can't assign a {type(value).__name__} to a torch.FloatTensor",
               lambda: t.__setitem__(0, value))
    _error(TypeError, "can't assign a list to a torch.LongTensor", lambda: big.__setitem__(0, []))
    _error(RuntimeError, "expand(torch.FloatTensor{[2]}, size=[]): the number of sizes provided "
           "(0) must be greater or equal to the number of dimensions in the tensor (1)",
           lambda: t.__setitem__(0, torch.tensor([1., 2.])))
    _error(RuntimeError, "The expanded size of the tensor (2) must match the existing size (3) at "
           "non-singleton dimension 0.  Target sizes: [2].  Tensor sizes: [3]",
           lambda: t.__setitem__(slice(None), torch.ones(3)))
    assert t.__setitem__(0, 1.5) is None
    assert t.tolist() == [1.5, 0.]


def test_negative_strides_rejected_before_bounds_check():
    base = torch.arange(5.)
    msg = "as_strided: Negative strides are not supported at the moment, got strides: "
    for offset in (None, 2):
        _error(RuntimeError, msg + "[-1]", lambda: base.as_strided((3,), (-1,), offset))
        _error(RuntimeError, msg + "[-1]", lambda: torch.as_strided(base, (3,), (-1,), offset))
    _error(RuntimeError, msg + "[2, -1]", lambda: base.as_strided((1, 2), (2, -1), 2))
    view = base.as_strided((3,), (1,), 2)
    view[0] = 99.
    assert base.tolist() == [0, 1, 99, 3, 4]


def test_numpy_protocol():
    t = torch.tensor([1., 2.])
    arr = np.ones(2, dtype=np.float32)
    for result, values in [
        (np.equal(t, arr), [1, 0]), (np.less(t, arr), [0, 0]),
        (np.logical_and(t >= 0, arr), [1, 1]),
        (np.isnan(torch.tensor([1., float("nan")])), [0, 1]),
        (t.__array_wrap__(np.array([True, False])), [1, 0]),
    ]:
        assert result.dtype == torch.uint8
        assert result.tolist() == values
    assert np.negative(t).dtype == torch.float32
    assert np.negative(t).tolist() == [-1., -2.]
    assert str(inspect.signature(torch.Tensor.__array__)) == "(self, dtype=None)"
    for copy in (True, False):
        _error(TypeError, "Tensor.__array__() got an unexpected keyword argument 'copy'",
               lambda: t.__array__(copy=copy))
    assert np.asarray(t, dtype=np.float64).tolist() == [1., 2.]


@pytest.mark.parametrize("name", ["sum", "mean", "prod"])
def test_reduction_out(name):
    t = torch.tensor([1., 2.])
    for fn in (lambda: getattr(np, name)(t), lambda: getattr(np, name)(t, out=torch.empty(())),
               lambda: getattr(t, name)(out=None), lambda: getattr(t, name)(out=torch.empty(()))):
        with pytest.raises(TypeError, match=rf"^{name}\(\) received an invalid combination.*out="):
            fn()
    out = torch.empty(())
    op = getattr(torch, name)
    if name == "mean":
        assert op(t, out=out) is out
        assert out.item() == 1.5
    else:
        with pytest.raises(TypeError):
            op(t, out=out)
    assert op(t, dim=0, out=out) is out
    assert out.item() == {"mean": 1.5, "sum": 3., "prod": 2.}[name]


def test_numpy_conversion_errors():
    meta = torch.empty(2, device="meta")
    _error(NotImplementedError, "Cannot copy out of meta tensor; no data!", lambda: meta.numpy(force=True))
    with pytest.raises(TypeError, match="can't convert meta"):
        meta.numpy()
    for dtype in (np.longdouble, np.object_):
        _error(TypeError, f"can't convert np.ndarray of type numpy.{dtype.__name__}. "
               "The only supported types are: float64, float32, float16, complex64, complex128, "
               "int64, int32, int16, int8, uint64, uint32, uint16, uint8, and bool.",
               lambda: torch.from_numpy(np.array([1], dtype=dtype)))
    _error(TypeError, "expected np.ndarray (got numpy.float32)", lambda: torch.from_numpy(np.float32(1.)))


def test_storage_copy_and_assignment():
    storage = torch.UntypedStorage(8)
    typed = torch.FloatStorage(2)
    for dst, src, name in [(storage, torch.arange(8, dtype=torch.uint8), "Tensor"),
                           (typed, torch.tensor([1., 2.]), "Tensor"), (storage, 3, "int"),
                           (typed, 3, "int")]:
        _error(TypeError, f"copy_(): argument 'src' (position 1) must be torch.Storage, not {name}",
               lambda: dst.copy_(src))
    assert storage.copy_(torch.UntypedStorage(8).fill_(0)) is storage
    for value, name in [(torch.UntypedStorage(8), "torch.storage.UntypedStorage"),
                        (typed, "torch.storage.TypedStorage"), (torch.arange(3, dtype=torch.uint8), "Tensor"),
                        ([1, 2, 3], "list"), ((1, 2, 3), "tuple"), (1.5, "float")]:
        _error(RuntimeError, f"can only set storage content with a int types, but got {name} instead",
               lambda: storage.__setitem__(slice(1, 4), value))
    assert storage.tolist() == [0] * 8
    storage[0] = 5
    storage[1:4] = 6
    assert storage.tolist() == [5, 6, 6, 6, 0, 0, 0, 0]
    _error(TypeError, "can't assign a list to a torch.FloatTensor", lambda: typed.__setitem__(0, [1]))
    with pytest.raises(RuntimeError, match="cannot set item with value type"):
        typed[0] = storage
    typed[:] = torch.tensor([3., 2.])
    assert typed.tolist() == [3., 2.]
    with pytest.raises(TypeError, match=r"set_\(\) received an invalid combination"):
        torch.zeros(2).set_("invalid")
    with pytest.raises(RuntimeError, match="negative number: 18446744073709551615"):
        storage.resize_(-1)
