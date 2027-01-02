"""Direct ATen packet and overload contracts checked against PyTorch 2.11."""
import numpy as np
import pytest
import torch


aten = torch.ops.aten


def check(tensor, expected):
    np.testing.assert_allclose(tensor.tolist(), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("options", [
    {}, {"dtype": torch.float32}, {"dtype": torch.float64},
    {"device": torch.device("cpu"), "layout": torch.strided, "memory_format": torch.preserve_format},
])
def test_to_copy_owns_storage_and_keeps_gradients(options):
    x = torch.tensor([1., 2., 3.], requires_grad=True)
    y = aten._to_copy.default(x, **options)
    assert y is not x and y.data_ptr() != x.data_ptr()
    assert y.dtype == options.get("dtype", x.dtype)
    y.sum().backward()
    check(x.grad, [1., 1., 1.])
    version = x._version
    with torch.no_grad():
        y[0] = 99
    check(x, [1., 2., 3.])
    check(y, [99., 2., 3.])
    assert x._version == version


def test_to_and_clone_alias_controls():
    x = torch.tensor([1., 2., 3.])
    assert aten.to.dtype(x, torch.float32) is x
    assert aten.to.dtype(x, torch.float32, False, True) is not x
    assert aten.to.prim_dtype(x, 7).dtype == torch.float64
    assert aten.to.prim_Device(x, "cpu", 6).dtype == torch.float32
    check(aten.to.prim_other(x), [1., 2., 3.])
    check(aten.to(x, torch.float64), [1., 2., 3.])
    assert aten.to.other(x, x.double()).dtype == torch.float64
    for op in (aten.clone, aten._to_copy):
        assert op.default(x).data_ptr() != x.data_ptr()
        dest = torch.full((3,), 42.)
        assert op.out(x, out=dest) is dest
        check(dest, [1., 2., 3.])


@pytest.mark.parametrize("names,expected", [
    ("fill_", "Scalar Tensor"),
    ("add_", "Tensor Scalar t"),
    ("sub_", "Tensor Scalar"),
    ("mul_", "Tensor Scalar t"),
    ("copy_", "default Tensor int float"),
    ("to", "device dtype other dtype_layout prim_Device prim_dtype prim_other"),
    ("any", "default dim dims out dims_out all_out dimname dimname_out str int float bool"),
    ("index_select gather", "default out dimname dimname_out"),
    ("ones_like gelu silu native_layer_norm native_batch_norm zero native_dropout", "default out"),
    ("layer_norm batch_norm dropout_ group_norm rms_norm", "default"),
    ("embedding_bag", "default padding_idx"),
])
def test_overloads_and_dir(names, expected):
    for name in names.split():
        packet = getattr(aten, name)
        assert name in dir(aten)
        assert packet.overloads() == expected.split()
        for overload in expected.split():
            handle = getattr(packet, overload)
            assert handle.overloadpacket is packet
            assert handle is getattr(packet, overload)
            assert overload in dir(packet)
        if "default" not in expected.split():
            assert "default" not in dir(packet)
            with pytest.raises(AttributeError):
                packet.default


def test_cpu_registration_distinguishes_composites():
    for op in (aten.fill_.Scalar, aten.native_layer_norm.default):
        assert op.has_kernel_for_dispatch_key("CPU")
    for op in (aten.add.Scalar, aten.mm.dtype, aten.view.dtype):
        assert not op.has_kernel_for_dispatch_key("CPU")


def test_mutating_overloads_and_packets():
    x = torch.tensor([1., 2., 3.])
    for fn, value, expected in [
        (aten.fill_.Scalar, 7., [7.] * 3), (aten.fill_.Tensor, torch.tensor(4.), [4.] * 3),
        (aten.add_.Tensor, x, [2., 4., 6.]), (aten.add_.Scalar, 1, [2., 3., 4.]),
        (aten.copy_.int, 7, [7.] * 3), (aten.copy_.float, 0.5, [0.5] * 3),
        (aten.copy_.Tensor, x + 1, [2., 3., 4.]), (aten.fill_, 2, [2.] * 3),
        (aten.add_, x, [2., 4., 6.]), (aten.copy_, 4, [4.] * 3),
    ]:
        z = x.clone()
        assert fn(z, value) is z
        check(z, expected)
    check(x, [1., 2., 3.])
    check(aten.zero(x), [0.] * 3)
    assert aten.dropout_.default(x, 0., True) is x


def test_scalar_overloads():
    assert type(aten.add.default(1, 2)) is int
    assert aten.add.default(1, 2) == 3
    assert isinstance(aten.add(1, 2), torch.Tensor)
    assert aten.add(1, 2).item() == 3
    assert aten.remainder.default(5, 3) == 2
    assert aten.eq.default(1, 2) is False
    assert aten.pow.Scalar_Scalar(2., 3.) == 8.
    assert aten.any.str("abc") is True
    assert aten.any.int([0, 0]) is False


@pytest.mark.parametrize("packet", [False, True])
def test_single_output_writeback(packet):
    x = torch.tensor([1., 2., 3.])
    m = torch.tensor([[0., 1., 2.], [3., 4., 5.]])
    mask = torch.tensor([True, False, True])
    idx = torch.tensor([[0, 1], [1, 0]])
    probs = np.exp([0., 1., 2.])
    probs /= probs.sum()
    for op, args, expected in [
        (aten.relu.out, (torch.tensor([-1., 2.]),), [0., 2.]),
        (aten.softmax.int_out, (m, 1), [probs, probs]),
        (aten.log_softmax.int_out, (m, 1), np.log([probs, probs])),
        (aten.norm.out, (m, 2, [0]), np.sqrt([9., 17., 29.])),
        (aten.max.unary_out, (m,), 5.),
        (aten.min.unary_out, (torch.tensor([[5., 3.], [9., 7.]]),), 3.),
        (aten.clamp.out, (x, 1.5, 2.5), [1.5, 2., 2.5]),
        (aten.fill.Scalar_out, (x, 5.), [5., 5., 5.]),
        (aten.masked_fill.Scalar_out, (x, mask, 0.), [0., 2., 0.]),
        (aten.addmm.out, (torch.tensor([1., 2.]), torch.tensor([[1., 2.], [3., 4.]]),
                          torch.tensor([[5., 6.], [7., 8.]])), [[20., 24.], [44., 52.]]),
        (aten.scatter.value_out, (m, 1, idx, 9.), [[9., 9., 2.], [9., 9., 5.]]),
        (aten.lerp.Scalar_out, (x, torch.tensor([4., 5., 6.]), 0.5), [2.5, 3.5, 4.5]),
        (aten.argmax.out, (m, 1), [2, 2]),
        (aten.amax.out, (m, [0]), [3., 4., 5.]),
        (aten.add.out, (x, x), [2., 4., 6.]),
        (aten.sum.out, (m,), 15.),
        (aten.where.self_out, (mask, x, torch.full_like(x, 9.)), [1., 9., 3.]),
        (aten.index_select.out, (m, 1, torch.tensor([0, 2])), [[0., 2.], [3., 5.]]),
        (aten.gather.out, (m, 1, idx), [[0., 1.], [4., 3.]]),
        (aten.ones_like.out, (m,), [[1.] * 3] * 2),
    ]:
        dtype = torch.int64 if op is aten.argmax.out else torch.float32
        shape = {aten.addmm.out: (2,), aten.ones_like.out: (2, 2)}.get(op, np.shape(expected))
        dest = torch.full(shape, 42, dtype=dtype)
        fn = op.overloadpacket if packet else op
        assert fn(*args, out=dest) is dest, op
        assert tuple(dest.shape) == np.shape(expected), op
        check(dest, expected)
    check(x, [1., 2., 3.])
    check(m, [[0., 1., 2.], [3., 4., 5.]])


def test_invalid_out_does_not_mutate_destination():
    x = torch.tensor([-1., 2.])
    with pytest.raises(RuntimeError):
        aten.relu.out(x, out=torch.empty(2, device="meta"))
    for src, dest in [
        (x, torch.full((2,), 42., dtype=torch.float64)),
        (x, torch.full((2,), 42., requires_grad=True)),
        (x.clone().requires_grad_(), torch.full((2,), 42.)),
    ]:
        with pytest.raises(RuntimeError):
            aten.clamp.out(src, 0., out=dest)
        check(dest, [42., 42.])


def test_functional_and_native_outputs():
    x = torch.tensor([0., 1., -1.])
    check(aten.gelu.default(x), [0., .84134475, -.15865525])
    check(aten.silu.default(x), [0., .73105858, -.26894142])
    m = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
    args = (m, [3], None, None, 1e-5)
    y, mean, rstd = aten.native_layer_norm.default(*args)
    scale = (2 / 3 + 1e-5) ** -.5
    check(y, [[-scale, 0., scale]] * 2)
    check(mean, [[2.], [5.]])
    check(rstd, [[scale]] * 2)
    check(aten.layer_norm.default(*args), y.tolist())
    buffers = [torch.empty_like(v) for v in (y, mean, rstd)]
    outputs = aten.native_layer_norm.out(*args, out0=buffers[0], out1=buffers[1], out2=buffers[2])
    for actual, buf, ref in zip(outputs, buffers, (y, mean, rstd)):
        assert actual is buf
        check(buf, ref.tolist())
    bn = (torch.tensor([[[1., 2.], [3., 4.]]]), torch.ones(2), torch.zeros(2), None, None, True, .1, 1e-5)
    y, mean, rstd = aten.native_batch_norm.default(*bn)
    check(y, [[[-.99998, .99998]] * 2])
    check(mean, [1.5, 3.5])
    check(rstd, [1.99996] * 2)
    check(aten.batch_norm.default(*bn, False), y.tolist())
    check(aten.group_norm.default(torch.ones(1, 2, 2), 1, None, None, 1e-5), [[[0., 0.]] * 2])
    check(aten.rms_norm.default(torch.ones(2, 3), [3], None, 1e-5), [[.999995] * 3] * 2)
    for probability in (0., 1.):
        y, mask = aten.native_dropout.default(x, probability, True)
        assert mask.dtype == torch.bool
        check(mask, [not probability] * 3)
        check(y, [0., 0., 0.] if probability else x.tolist())


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_embedding_bag_outputs(mode):
    weight = torch.arange(10., dtype=torch.float32).reshape(5, 2)
    y, mapping, sizes, aux = aten.embedding_bag.default(
        weight, torch.tensor([2, 1, 3]), torch.tensor([0, 2]), False, mode)
    check(y, [[[6., 8.], [6., 7.]], [[3., 4.], [6., 7.]], [[4., 5.], [6., 7.]]][mode])
    check(mapping, [] if mode == 0 else [0, 0, 1])
    check(sizes, [0, 0] if mode == 0 else [2, 1])
    check(aux, [[2, 2], [3, 3]] if mode == 2 else sizes.tolist())


def test_namespace_and_schema_validation(tmp_path):
    x = torch.tensor([1., 2., 3.])
    for name in ("unique", "is_tensor"):
        assert not hasattr(aten, name)
        with pytest.raises(AttributeError):
            getattr(aten, name)(x)
    path = tmp_path / "should-not-exist.pt"
    for invalid in (
        lambda: aten.tensor([1., 2.]), lambda: aten.add.Scalar(x, x),
        lambda: aten.split.default(x, 2), lambda: aten.to.device(x, torch.device("cpu")),
        lambda: aten.save(x, str(path)), lambda: aten.relu.default(x, out=x),
        lambda: aten.fill_.Scalar(x, x), lambda: aten.add.Tensor(x, x, 2),
        lambda: aten.eq.Tensor(x, 1), lambda: aten.pow.Tensor_Tensor(x, 2),
        lambda: aten.gelu.default(x, "tanh"), lambda: aten._to_copy.default(x, dtype="float32"),
    ):
        with pytest.raises(RuntimeError):
            invalid()
    assert not path.exists()
    check(x, [1., 2., 3.])
    assert [v.tolist() for v in aten.split.default(x, [1, 2])] == [[1.], [2., 3.]]


def test_direct_calls_intercepted_once_per_overload():
    from torch.utils._python_dispatch import TorchDispatchMode

    calls = []

    class Record(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            calls.append(func)
            return func(*args, **(kwargs or {}))

    x = torch.tensor([1., 2.])
    z = x.clone()
    dest = torch.empty_like(x)
    with Record():
        aten.fill_(z, 2.)
        aten.relu.out(z, out=dest)
        copied = aten._to_copy.default(z)
        aten.add_(z, x)
        aten.gelu.default(x)
    assert calls == [aten.fill_.Scalar, aten.relu.out, aten._to_copy.default, aten.add_.Tensor, aten.gelu.default]
    check(dest, [2., 2.])
    check(copied, [2., 2.])
    check(z, [3., 4.])


@pytest.mark.parametrize("name,overload,extra", [
    ("relu", "out", ()), ("softmax", "int_out", (0,)), ("log_softmax", "int_out", (0,)),
    ("fill", "Scalar_out", (2.,)), ("clone", "out", ()), ("_to_copy", "out", ()),
])
def test_generated_out_autograd_error_is_deferred(name, overload, extra):
    x = torch.tensor([-1., 2.], requires_grad=True)
    dest = torch.empty(0)
    op = getattr(getattr(aten, name), overload)
    assert op(x, *extra, out=dest) is dest
    assert dest.requires_grad
    with pytest.raises(RuntimeError, match="derivative for aten::" + name):
        dest.sum().backward()
    with pytest.raises(RuntimeError):
        op(x.detach(), *extra, out=torch.empty(2, requires_grad=True))



def test_aten_unbind_overloads_semantics_and_autograd():
    from torch.utils._python_dispatch import TorchDispatchMode

    assert hasattr(aten, "unbind")
    assert aten.unbind.overloads() == ["int", "Dimname"]
    assert aten.unbind.int.has_kernel_for_dispatch_key("CPU") is False
    assert aten.unbind.int.has_kernel_for_dispatch_key("CompositeExplicitAutograd") is True
    assert aten.unbind.Dimname.has_kernel_for_dispatch_key("CPU") is False
    assert aten.unbind.Dimname.has_kernel_for_dispatch_key("CompositeImplicitAutograd") is True

    x = torch.arange(6., dtype=torch.float32).reshape(2, 3)
    # torch.unbind returns tuple whereas aten.unbind returns list (Tensor(a)[]).
    assert isinstance(torch.unbind(x), tuple)
    u0 = aten.unbind(x)
    assert isinstance(u0, list) and len(u0) == 2
    check(u0[0], [0., 1., 2.])
    check(u0[1], [3., 4., 5.])

    u1 = aten.unbind.int(x, 1)
    assert isinstance(u1, list) and len(u1) == 3
    assert [t.tolist() for t in u1] == [[0., 3.], [1., 4.], [2., 5.]]

    u_neg = aten.unbind(x, -1)
    assert isinstance(u_neg, list) and [t.tolist() for t in u_neg] == [[0., 3.], [1., 4.], [2., 5.]]

    u_kw = aten.unbind(x, dim=1)
    assert isinstance(u_kw, list) and [t.tolist() for t in u_kw] == [[0., 3.], [1., 4.], [2., 5.]]

    u_self_kw = aten.unbind.int(self=x, dim=-1)
    assert isinstance(u_self_kw, list) and [t.tolist() for t in u_self_kw] == [[0., 3.], [1., 4.], [2., 5.]]

    empty = torch.empty((0, 3), dtype=torch.float32)
    u_empty = aten.unbind(empty, 0)
    assert isinstance(u_empty, list) and u_empty == []

    for bad_idx in (
        lambda: aten.unbind(torch.tensor(1.0), 0),
        lambda: aten.unbind(x, 5),
        lambda: aten.unbind(x, -3),
    ):
        with pytest.raises(IndexError):
            bad_idx()

    for bad_rt in (
        lambda: aten.unbind.int(x, 1.5),
        lambda: aten.unbind.int(x, "N"),
        lambda: aten.unbind(x, out=[]),
        lambda: aten.unbind.int(x, out=[]),
    ):
        with pytest.raises(RuntimeError):
            bad_rt()

    with pytest.raises(RuntimeError, match="Name 'N' not found"):
        aten.unbind.Dimname(x, "N")
    with pytest.raises(RuntimeError, match="Name 'N' not found"):
        aten.unbind(x, "N")

    # Autograd through aten.unbind / aten.unbind.int
    leaf = torch.arange(6., dtype=torch.float32).reshape(2, 3).detach().requires_grad_(True)
    parts = aten.unbind(leaf, 0)
    loss = (parts[0] * 2.0 + parts[1] * 3.0).sum()
    loss.backward()
    check(leaf.grad, [[2., 2., 2.], [3., 3., 3.]])

    # TorchDispatchMode intercepts packet calls once under aten.unbind.int
    seen = []

    class Record(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen.append(func)
            return func(*args, **(kwargs or {}))

    with Record():
        out = aten.unbind(x, 1)
    assert seen == [aten.unbind.int]
    assert isinstance(out, list) and len(out) == 3
