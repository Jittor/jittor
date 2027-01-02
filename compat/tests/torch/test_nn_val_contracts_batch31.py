"""CPU validation contracts from PyTorch 2.11, issues #19543–#19547."""

import math

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F


@pytest.mark.parametrize("dtype,label", [
    (torch.uint8, "Byte"), (torch.int8, "Char"), (torch.int16, "Short"),
    (torch.int32, "Int"), (torch.int64, "Long"),
])
@pytest.mark.parametrize("training", [False, True])
def test_integer_rrelu(dtype, label, training):
    x = torch.tensor([2, 1], dtype=dtype)
    kernel = "rrelu_with_noise_out_cpu" if training else "leaky_relu_cpu"
    module = nn.RReLU(.25, .25).train(training)
    for call in (lambda: F.rrelu(x, training=training), lambda: module(x),
                 lambda: F.rrelu_(x, training=training)):
        with pytest.raises(NotImplementedError) as error:
            call()
        assert str(error.value) == f'"{kernel}" not implemented for \'{label}\''
    assert x.tolist() == [2, 1]


def test_rrelu_default_and_related_activations():
    values = torch.tensor([-2., 1.])
    assert F.rrelu(values, .25, .25).tolist() == [-.5, 1.]
    for fn, kernel in ((F.rrelu, "leaky_relu"), (F.leaky_relu, "leaky_relu"),
                       (nn.LeakyReLU(), "leaky_relu"), (F.elu, "elu")):
        with pytest.raises(NotImplementedError, match=f'"{kernel}_cpu" not implemented for \'Long\''):
            fn(values.long())


def test_flip_positional_axes_and_sequences():
    x = torch.arange(24).reshape(2, 3, 4)
    a = np.arange(24).reshape(2, 3, 4)
    for dims in ((1,), (-1,), (0, 1), (0, 2)):
        expected = np.flip(a, dims).tolist()
        for result in (x.flip(*dims), x.flip(dims), x.flip(list(dims)), x.flip(dims=dims),
                       torch.flip(x, dims), torch.flip(x, dims=list(dims))):
            assert result.tolist() == expected
    assert x.transpose(0, 1).flip(0).tolist() == a.transpose(1, 0, 2)[::-1].tolist()
    assert x.reshape(2, 3, 2, 2).flip(2, 3).tolist() == a.reshape(2, 3, 2, 2)[:, :, ::-1, ::-1].tolist()
    assert tuple(torch.empty(0, 3).flip(0).shape) == (0, 3)
    assert torch.tensor(5.).flip(0).tolist() == 5.


def test_flip_argument_errors():
    x = torch.zeros(2, 3, 4)
    for invalid in (0.5, True, None):
        with pytest.raises(TypeError) as error:
            x.flip(invalid)
        assert str(error.value) == (
            f"flip(): argument 'dims' (position 1) must be tuple of ints, not {type(invalid).__name__}"
        )
    with pytest.raises(TypeError) as error:
        torch.flip(x, 0)
    assert str(error.value) == "flip(): argument 'dims' (position 2) must be tuple of ints, not int"
    for flip in (x.flip, lambda *a, **kw: torch.flip(x, *a, **kw)):
        with pytest.raises(TypeError) as error:
            flip(dims=0)
        assert str(error.value) == "flip(): argument 'dims' must be tuple of ints, not int"
        with pytest.raises(TypeError) as error:
            flip()
        assert str(error.value) == 'flip() missing 1 required positional arguments: "dims"'
        with pytest.raises(TypeError, match="multiple values for argument 'dims'"):
            flip((0,), dims=[1])
        with pytest.raises(RuntimeError, match="dim 0 appears multiple times"):
            flip((0, -3))
    for axis in (3, -4):
        with pytest.raises(IndexError) as error:
            x.flip(axis)
        assert str(error.value) == f"Dimension out of range (expected to be in range of [-3, 2], but got {axis})"


@pytest.mark.parametrize("dim,ranks", [(1, (2, 3)), (2, (4,)), (3, (5,))])
def test_batchnorm_native_execute_identity(dim, ranks):
    import jittor as jt

    cls = getattr(nn, f"BatchNorm{dim}d")
    assert cls.execute is jt.nn.BatchNorm.execute
    assert cls._expected_input_ranks == ranks
    lazy = getattr(nn, f"LazyBatchNorm{dim}d")()
    lazy(torch.ones((2, 3) + (1,) * dim))
    assert type(lazy) is cls
    assert type(lazy).execute is jt.nn.BatchNorm.execute
    assert lazy._expected_input_ranks == ranks


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("train,track", [(True, True), (False, False), (False, True)])
def test_batchnorm_warm_calls(dim, train, track):
    module = getattr(nn, f"BatchNorm{dim}d")(3, track_running_stats=track).train(train)
    shape = (2, 3) + (1,) * dim
    x = torch.arange(6, dtype=torch.float32).reshape(shape)
    expected = np.arange(6).reshape(shape)
    if train or not track:
        expected = (expected - expected.mean(axis=0)) / math.sqrt(2.25 + 1e-5)
    else:
        expected = expected / math.sqrt(1 + 1e-5)
    for _ in range(3):
        np.testing.assert_allclose(module(x).detach().numpy(), expected, atol=1e-6)
    wrong = torch.ones(2, 2, 2, 3).permute(0, 3, 1, 2) if dim != 2 else torch.ones(2, 3, 2)
    with pytest.raises(ValueError, match="expected .*D input"):
        module(wrong)
    if track:
        assert module.num_batches_tracked.item() == (3 if train else 0)
    if train or not track:
        with pytest.raises(ValueError) as error:
            module(x[:1])
        assert str(error.value) == (
            "Expected more than 1 value per channel when training, "
            f"got input size torch.Size({list(x[:1].shape)})"
        )
        if track:
            assert module.num_batches_tracked.item() == 4
    else:
        np.testing.assert_allclose(module(x[:1]).detach().numpy(), expected[:1], atol=1e-6)


def test_batchnorm_native_channels_last_dispatch(monkeypatch):
    import jittor as jt
    from jittor.nn.modules import normalization

    if jt.compiler.has_acl:
        pytest.skip("ACL dispatches through BatchNorm.execute")

    class Layer(nn.BatchNorm2d):
        _expected_input_ranks = (4,)

    class TupleCall(nn.Module):
        # The tuple-based shortcut is enabled only inside a parent module.
        def forward(self, x):
            return jt.core._module_call(layer, (x,), {})

    def unexpected_fallback(*args):
        pytest.fail("eligible channels-last inference fell back to Python")

    x = torch.arange(48, dtype=torch.float32).reshape(2, 2, 4, 3).permute(0, 3, 1, 2)
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        layer = Layer(3).eval()
        expected = layer(x).numpy().copy()
        # The normal versioned cache deliberately defers to Python. Supply
        # the native reader's legacy layout only on this isolated module.
        buffers = (layer.weight, layer.bias, layer.running_mean, layer.running_var)
        key = tuple(v.var_ptr for v in buffers) + (layer.eps,)
        scale = layer.weight / torch.sqrt(layer.running_var + layer.eps)
        shift = layer.bias - layer.running_mean * scale
        layer.running_var._jittor_batch_norm_eval_coefficients = (key, scale, shift)
        monkeypatch.setattr(normalization, "_batch_norm_eval", unexpected_fallback)
        layer.track_running_stats = False  # Stored coefficients remain usable.
        for module in (layer, TupleCall()):
            for _ in range(3):
                np.testing.assert_allclose(module(x).numpy(), expected, atol=1e-6)
            # Mutate a subclass only. A stale cached mask would accept x.
            Layer._expected_input_ranks = (5,)
            with pytest.raises(ValueError, match="expected 5D input"):
                module(x)
            Layer._expected_input_ranks = (4,)
            np.testing.assert_allclose(module(x).numpy(), expected, atol=1e-6)


@pytest.mark.parametrize("rank,invalid,expected", [
    (1, (1, 4), "2D or 3D"), (2, (2, 3, 5), "4D"), (3, (2, 4, 6), "5D"),
])
def test_batchnorm_bad_rank(rank, invalid, expected):
    eager = getattr(nn, f"BatchNorm{rank}d")
    lazy = getattr(nn, f"LazyBatchNorm{rank}d")
    for ndim in invalid:
        x = torch.ones((4,) if ndim == 1 else (2, 4) + (1,) * (ndim - 2))
        # Without a channel dimension PyTorch lazy inference itself fails.
        for layer in ([eager(4), lazy()] if ndim >= 2 else [eager(4)]):
            with pytest.raises(ValueError) as error:
                layer(x)
            assert str(error.value) == f"expected {expected} input (got {ndim}D input)"
            assert layer.num_batches_tracked.item() == 0
            assert layer.running_mean.tolist() == [0.] * 4


@pytest.mark.parametrize("cls", [nn.LazyBatchNorm1d, nn.LazyBatchNorm2d, nn.LazyBatchNorm3d])
def test_lazy_batchnorm_missing_channel(cls):
    module = cls()
    with pytest.raises(IndexError, match="tuple index out of range"):
        module(torch.ones(4))
    assert module.has_uninitialized_params()


@pytest.mark.parametrize("rank,shape", [
    (1, (1, 4)), (1, (1, 4, 1)), (2, (1, 4, 1, 1)), (3, (1, 4, 1, 1, 1)),
])
@pytest.mark.parametrize("lazy", [False, True])
def test_batchnorm_single_value(rank, shape, lazy):
    layer = getattr(nn, f"{'Lazy' if lazy else ''}BatchNorm{rank}d")
    args = () if lazy else (4,)
    x = torch.ones(shape)
    for training, track in ((True, True), (True, False), (False, False)):
        module = layer(*args, track_running_stats=track).train(training)
        with pytest.raises(ValueError) as error:
            module(x)
        assert str(error.value) == (
            f"Expected more than 1 value per channel when training, got input size torch.Size({list(shape)})"
        )
        if track:
            assert module.num_batches_tracked.item() == 1
            assert module.running_mean.tolist() == [0.] * 4
            assert module.running_var.tolist() == [1.] * 4
    out = layer(*args).eval()(x)
    np.testing.assert_allclose(out.detach().numpy(), np.ones(shape) / math.sqrt(1.00001), rtol=1e-5)
    module = layer(*args, track_running_stats=False).eval()
    valid = (2, 4) + shape[2:] if len(shape) == 2 else shape[:-1] + (2,)
    y = module(torch.ones(valid))
    assert tuple(y.shape) == valid
    assert type(module) is getattr(nn, f"BatchNorm{rank}d")
    np.testing.assert_allclose(y.detach().numpy(), np.zeros(valid), atol=1e-6)
    with pytest.raises(ValueError, match="more than 1 value per channel"):
        module(x)


@pytest.mark.parametrize("first,second,label", [
    (torch.complex64, torch.complex64, "ComplexFloat"),
    (torch.int64, torch.complex64, "ComplexFloat"),
    (torch.complex128, torch.float32, "ComplexDouble"),
    (torch.float64, torch.complex64, "ComplexDouble"),
])
def test_cosine_complex_common_dtype(first, second, label):
    for fn in (torch.cosine_similarity, F.cosine_similarity, nn.CosineSimilarity()):
        with pytest.raises(RuntimeError) as error:
            fn(torch.ones(1, 2, dtype=first), torch.ones(1, 2, dtype=second))
        assert str(error.value) == f"expected common dtype to be floating point, yet common dtype is {label}"


@pytest.mark.parametrize("start", [0, 1])
def test_normalize_cross_shape_overlap_preserves_storage(start):
    values = [[3., 4.], [1., 0.], [0., 1.]]
    base = torch.tensor(values)
    out = base[start:start + 1]
    with pytest.raises(RuntimeError, match="some elements of the input tensor and the written-to tensor"):
        F.normalize(base[:2], out=out)
    assert base.tolist() == values


def test_bilinear_dtype_and_bias():
    x = torch.tensor([[1., 2.]])
    w = torch.ones(1, 2, 2)
    b = torch.ones(1)
    assert F.bilinear(x, x, w, b).tolist() == [[10.]]
    for index in range(4):
        args = [x, x, w, b]
        args[index] = args[index].double()
        labels = ["float"] * 4
        labels[index] = "double"
        if index == 0:
            args.pop()
        with pytest.raises(RuntimeError) as error:
            F.bilinear(*args)
        fields = [f"{key}: {label}" for key, label in zip(("input1", "input2", "weight", "bias"), labels)]
        assert str(error.value) == "All tensors must have the same dtype, got " + ", ".join(fields[:len(args)])
    with pytest.raises(TypeError) as error:
        F.bilinear(x, x, w, [1., 2.])
    assert str(error.value) == "bilinear(): argument 'bias' (position 4) must be Tensor, not list"
    with pytest.raises(TypeError) as error:
        F.bilinear(x, x, w, bias=1)
    assert str(error.value) == "bilinear(): argument 'bias' must be Tensor, not int"


@pytest.fixture(params=["functional", "method", "inplace"])
def fill(request):
    if request.param == "functional":
        return torch.masked_fill
    if request.param == "method":
        return lambda x, mask, value: x.masked_fill(mask, value)
    return lambda x, mask, value: x.masked_fill_(mask, value)


@pytest.mark.parametrize("dtype,value,label", [
    (torch.int8, 1+2j, "int8_t"), (torch.float32, 1+2j, "float"),
    (torch.complex64, 1e42, "c10::complex<float>"),
    (torch.complex64, 1+1e42j, "c10::complex<float>"),
    (torch.int8, 300., "int8_t"), (torch.int8, -129, "int8_t"), (torch.int8, 127.1, "int8_t"),
    (torch.uint8, -3., "uint8_t"), (torch.uint8, 256, "uint8_t"),
    (torch.int16, 32768, "int16_t"), (torch.int32, 2**31, "int"),
    (torch.int64, 2**63, "int64_t"), (torch.float16, 1e20, "c10::Half"),
    (torch.float16, -65505., "c10::Half"), (torch.float32, 1e42, "float"),
])
def test_masked_fill_overflow(fill, dtype, value, label):
    x = torch.zeros(2, dtype=dtype)
    with pytest.raises(RuntimeError) as error:
        fill(x, torch.tensor([True, False]), value)
    assert str(error.value) == f"value cannot be converted to type {label} without overflow"
    assert x.tolist() == [0, 0]


def test_masked_fill_value_tensor(fill):
    mask = torch.tensor([True, True])
    x = torch.zeros(2, dtype=torch.int8)
    for value in (torch.tensor([2.7, 9.]), torch.ones(1), torch.ones(1, 1)):
        with pytest.raises(RuntimeError) as error:
            fill(x, mask, value)
        assert str(error.value) == (
            "masked_fill_ only supports a 0-dimensional value tensor, "
            f"but got tensor with {value.ndim} dimension(s)."
        )
    with pytest.raises(RuntimeError, match="int8_t without overflow"):
        fill(x, mask, torch.tensor(300.))
    with pytest.raises(RuntimeError, match="int8_t without overflow"):
        fill(x, mask, torch.tensor(1+2j))
    assert x.tolist() == [0, 0]
    assert fill(x, mask, torch.tensor(-1.5)).tolist() == [-1, -1]


def test_masked_fill_expanded_view_rejects_before_write():
    base = torch.zeros(1, dtype=torch.int8)
    expanded = base.expand(2)
    mask = torch.tensor([True, True])
    with pytest.raises(RuntimeError, match="int8_t without overflow"):
        expanded.masked_fill_(mask, 300.)
    with pytest.raises(RuntimeError, match="0-dimensional value tensor"):
        expanded.masked_fill_(mask, torch.ones(1))
    assert base.tolist() == [0]


@pytest.mark.parametrize("dtype,value,expected", [
    (torch.int8, 2+0j, 2), (torch.uint8, np.int64(-3), 253),
    (torch.bool, 1.5, True), (torch.bool, 2j, True), (torch.complex64, 2+3j, 2+3j),
    (torch.int8, 127, 127), (torch.int8, -128., -128), (torch.int64, 1.7, 1),
    (torch.uint8, -3, 253), (torch.uint8, 255., 255),
    (torch.float16, 65504., 65504.), (torch.float16, -math.inf, -math.inf),
])
def test_masked_fill_valid_limits(fill, dtype, value, expected):
    x = torch.zeros(2, dtype=dtype)
    result = fill(x, torch.tensor([True, False]), value)
    assert result.dtype == dtype
    assert result.tolist() == [expected, 0]


@pytest.mark.parametrize("dtype,label", [
    (torch.uint8, "unsigned char"), (torch.int8, "signed char"),
    (torch.float32, "float"), (torch.int64, "long int"),
])
def test_masked_fill_mask_before_overflow(fill, dtype, label):
    base = torch.tensor([1, 2, 3], dtype=torch.int8)
    mask = torch.tensor([1, 0], dtype=dtype)
    for value in (7, 300., torch.tensor(300.)):
        with pytest.raises(RuntimeError) as error:
            fill(base[:2], mask, value)
        assert str(error.value) == f"masked_fill_ only supports boolean masks, but got mask with dtype {label}"
    assert base.tolist() == [1, 2, 3]


@pytest.mark.parametrize("dtype,scalar,expected", [
    (torch.bool, 1j, True), (torch.bool, -1.5, True),
    (torch.int8, 2+0j, 2), (torch.float32, 2+0j, 2.),
    (torch.int32, True, 1), (torch.float32, True, 1.),
])
def test_masked_fill_scalar_tensor_conversion(fill, dtype, scalar, expected, monkeypatch):
    x = torch.zeros(2, dtype=dtype)
    mask = torch.tensor([True, False])
    value = torch.tensor(scalar)
    with monkeypatch.context() as patch:
        if isinstance(scalar, bool):
            patch.setattr(torch.Tensor, "item", lambda self: pytest.fail("bool fill read storage"))
        y = fill(x, mask, value)
    assert y.dtype == dtype
    assert y.tolist() == [expected, 0]


def test_masked_fill_meta_scalar(fill):
    x = torch.zeros(2, device="meta", dtype=torch.int8)
    mask = torch.ones(2, device="meta", dtype=torch.bool)
    y = fill(x, mask, torch.tensor(2., device="meta"))
    assert y.device.type == "meta" and y.dtype == torch.int8 and tuple(y.shape) == (2,)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_masked_fill_value_grad(fill, dtype):
    x = torch.zeros(3)
    value = torch.tensor(2., dtype=dtype, requires_grad=True)
    y = fill(x, torch.tensor([True, False, True]), value)
    assert y.tolist() == [2., 0., 2.]
    assert torch.autograd.grad(y.sum(), value)[0].item() == 2.


@pytest.mark.parametrize("cls", [nn.BatchNorm1d, nn.SyncBatchNorm])
def test_batchnorm_eval_uses_buffer_presence(cls):
    x = torch.ones(1, 3)
    tracked = cls(3).eval()
    tracked.track_running_stats = False
    np.testing.assert_allclose(tracked(x).detach().numpy(), np.ones((1, 3)) / math.sqrt(1.00001))
    assert tracked.num_batches_tracked.item() == 0
    untracked = cls(3, track_running_stats=False).eval()
    untracked.track_running_stats = True
    with pytest.raises(ValueError, match="more than 1 value per channel"):
        untracked(x)
    tracked.running_mean = None
    with pytest.raises(RuntimeError, match="running_mean must be defined in evaluation mode"):
        tracked(x)
    tracked.running_var = None
    with pytest.raises(ValueError, match="more than 1 value per channel"):
        tracked(x)


@pytest.mark.parametrize("cls", [nn.BatchNorm1d, nn.SyncBatchNorm])
def test_batchnorm_count_order(cls):
    layer = cls(3, momentum=None)
    with pytest.raises(ValueError, match="expected .*D input"):
        layer(torch.ones(3))
    assert layer.num_batches_tracked.item() == 0
    with pytest.raises(RuntimeError, match="running_mean should contain 2 elements not 3"):
        layer(torch.ones(2, 2))
    assert layer.num_batches_tracked.item() == 1
    with pytest.raises(ValueError, match="more than 1 value per channel"):
        layer(torch.ones(1, 3))
    assert layer.num_batches_tracked.item() == 2
    layer(torch.ones(2, 3))
    assert layer.num_batches_tracked.item() == 3
    np.testing.assert_allclose(layer.running_mean.numpy(), [1/3] * 3, rtol=1e-6)


def test_sync_batchnorm_zero_channels():
    layer = nn.SyncBatchNorm(3)
    for train in (True, False):
        with pytest.raises(ValueError, match="SyncBatchNorm number of input channels should be non-zero"):
            layer.train(train)(torch.ones(2, 0))
    assert layer.num_batches_tracked.item() == 0


def test_standard_batchnorm_instance_sync_uses_global_population(monkeypatch):
    import jittor as jt

    monkeypatch.setattr(jt.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(jt.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(jt.distributed, "all_reduce", lambda value, op, group: value * 2)
    layer = nn.BatchNorm2d(3)
    layer.sync = True
    for shape in ((2, 3, 2, 2), (1, 3, 1, 1)):
        output = layer(torch.ones(shape))
        assert tuple(output.shape) == shape
        np.testing.assert_allclose(output.detach().numpy(), np.zeros(shape), atol=1e-6)
    assert layer.num_batches_tracked.item() == 2


def test_batchnorm_native_sync_uses_global_population(monkeypatch):
    import jittor as jt

    # Model two identical ranks with one local observation per channel.
    monkeypatch.setattr(jt.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(jt.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(jt.distributed, "all_reduce", lambda value, op, group: value * 2)
    layer = nn.SyncBatchNorm(3)
    assert layer(torch.ones(1, 3)).tolist() == [[0., 0., 0.]]
    assert layer.num_batches_tracked.item() == 1


@pytest.mark.parametrize("start", [0, 6])
def test_normalize_nondense_out_resize(start):
    base = torch.arange(1., 13.)
    x, out = base[:6].reshape(2, 3), base[start::2]
    expected = np.arange(1., 7.).reshape(2, 3)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    with pytest.warns(UserWarning, match="resized"):
        assert F.normalize(x, out=out) is out
    assert tuple(out.stride()) == (3, 1)
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-6)
    storage = np.arange(1., 13.)
    storage[start:start + 6] = expected.ravel()
    np.testing.assert_allclose(base.numpy(), storage, rtol=1e-6)


def test_normalize_strided_input_and_exact_alias():
    base = torch.arange(1., 13.)
    x = base[::2].reshape(2, 3)
    out = base[1:7].reshape(2, 3)
    expected = np.arange(1., 13., 2).reshape(2, 3)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    assert F.normalize(x, out=out) is out
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-6)
    assert F.normalize(out, out=out) is out
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-6)


@pytest.mark.parametrize("requires_grad", ["src", "dst"])
def test_normalize_grad_error_before_overlap(requires_grad):
    base = torch.arange(1., 13.)
    x, out = base[:6].reshape(2, 3), base[1:4]
    (x if requires_grad == "src" else out).requires_grad_()
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        F.normalize(x, out=out)
    assert base.tolist() == list(range(1, 13))


def test_flip_trailing_boolean_axis():
    x = torch.arange(6).reshape(2, 3)
    for y in (x.flip(0, True), x.flip(1, False), x.flip((0, True)), torch.flip(x, [0, True])):
        assert y.tolist() == [[5, 4, 3], [2, 1, 0]]
    with pytest.raises(TypeError, match="not bool"):
        x.flip(True)
    with pytest.raises(TypeError, match="bool at pos 0"):
        x.flip((True, 0))


@pytest.mark.parametrize("dtype", [torch.bool, torch.int8, torch.uint8, torch.float16, torch.float32])
@pytest.mark.parametrize("flag", [False, True])
def test_masked_fill_numpy_bool_scalar(dtype, flag):
    mask = torch.tensor([True, False])
    value = np.bool_(flag)
    base = torch.zeros(2, dtype=dtype)
    expected = torch.tensor([flag, False], dtype=dtype)
    out_fn = torch.masked_fill(base, mask, value)
    out_m = base.masked_fill(mask, value)
    out_ip = base.clone()
    out_ip.masked_fill_(mask, value)
    for out in (out_fn, out_m, out_ip):
        assert out.dtype == dtype
        assert torch.equal(out, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(0, 3), (2, 0), (2, 3, 0)])
@pytest.mark.parametrize("training", [True, False])
def test_batchnorm_empty_input_preserves_dtype_and_affine_grads(dtype, shape, training):
    bn = torch.nn.BatchNorm1d(3)
    bn.train(training)
    x = torch.empty(shape, dtype=dtype, requires_grad=True)
    y = bn(x)
    assert y.dtype == dtype
    assert tuple(y.shape) == shape
    gw, gb = torch.autograd.grad(y.sum(), (bn.weight, bn.bias))
    assert tuple(gw.shape) == (3,) and tuple(gb.shape) == (3,)
    assert torch.all(gw == 0) and torch.all(gb == 0)
