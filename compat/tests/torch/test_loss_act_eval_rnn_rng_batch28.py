"""PyTorch 2.11 contracts for #19250, #19251 and #19254–19256."""

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return request.param


@pytest.mark.parametrize("kind,options,packed", [
    ("RNN", {}, False), ("GRU", {}, False), ("LSTM", {}, False),
    ("RNN", dict(bidirectional=True, num_layers=2), False),
    ("LSTM", dict(bidirectional=True, num_layers=2), False),
    ("LSTM", dict(proj_size=2), False), ("LSTM", dict(bidirectional=True), True),
])
def test_eval_backward(device, kind, options, packed):
    module = getattr(nn, kind)(3, 5, **options).to(device).eval()
    x = torch.randn(3, 2, 3, device=device, requires_grad=True)
    inputs = nn.utils.rnn.pack_padded_sequence(x, [3, 2]) if packed else x
    out, _ = module(inputs)
    y = out.data if packed else out
    loss = (y * y).sum()
    assert np.isfinite(loss.item())
    module.train()  # Backward follows the mode of the saved forward.
    grad, = torch.autograd.grad(loss, y, retain_graph=True)
    assert grad.device == y.device and torch.equal(grad, 2 * y)
    if device == "cuda":
        message = "cudnn RNN backward can only be called in training mode"
        with pytest.raises(RuntimeError, match=message):
            torch.autograd.grad(loss, x)
        module.eval()
        second, _ = module(inputs)
        second = second.data if packed else second
        with pytest.raises(RuntimeError, match=message):
            second.sum().backward()
        module.train()
    else:
        loss.backward()
        assert x.grad is not None
    if not options:
        y, _ = module(x)
        (y * y).sum().backward()
        assert x.grad is not None and np.isfinite(x.grad.abs().sum().item())


def test_weighted_losses():
    weight = torch.tensor([1., 2., 3.])
    pos = torch.tensor([2., 3., 4.])
    bce = nn.BCELoss(weight=weight)
    logits = nn.BCEWithLogitsLoss(weight=weight, pos_weight=pos)
    nll = nn.NLLLoss(weight=weight)
    for module in (bce, logits, nll):
        keys = ["weight", "pos_weight"] if module is logits else ["weight"]
        assert module.reduction == "mean"
        assert module.weight is weight
        assert not list(module.named_parameters())
        assert list(dict(module.named_buffers())) == keys
        assert list(module.state_dict()) == keys
        empty = type(module)()
        assert empty.weight is None and empty.reduction == "mean"
        assert not empty.state_dict()
    assert nn.BCEWithLogitsLoss().pos_weight is None
    assert bce(torch.tensor([[.2, .8, .5]]), torch.tensor([[0., 1., 1.]])).item() == pytest.approx(.916291)
    assert nll.ignore_index == -100
    lp = torch.log_softmax(torch.tensor([[2., .5, -1.], [.1, 1.2, .3]]), dim=1)
    labels = torch.tensor([0, 2])
    assert nll(lp, labels).item() == pytest.approx(1.150501)
    nll.load_state_dict({"weight": torch.tensor([4., 5., 6.])})
    assert nll.weight.tolist() == [4., 5., 6.]
    assert nll(lp, labels).item() == pytest.approx(-(4 * lp[0, 0].item() + 6 * lp[1, 2].item()) / 10)
    for cls in (nn.BCELoss, nn.BCEWithLogitsLoss, nn.NLLLoss):
        assert cls(size_average=False).reduction == "sum"
        assert cls(reduce=False).reduction == "none"


def test_functional_loss_attributes():
    for cls, defaults, options in [
        (nn.HuberLoss, dict(delta=1.), dict(delta=.7)),
        (nn.SmoothL1Loss, dict(beta=1.), dict(beta=.7)),
        (nn.MarginRankingLoss, dict(margin=0.), dict(margin=.5, reduction="sum")),
        (nn.CosineEmbeddingLoss, dict(margin=0.), dict(margin=.3)),
        (nn.GaussianNLLLoss, dict(full=False, eps=1e-6), dict(full=True, eps=1e-5)),
        (nn.PoissonNLLLoss, dict(log_input=True, full=False, eps=1e-8), dict(log_input=False, full=True)),
    ]:
        for kwargs in ({}, options):
            module = cls(**kwargs)
            for key, value in {"reduction": "mean", **defaults, **kwargs}.items():
                assert getattr(module, key) == value
    smooth = nn.SmoothL1Loss(size_average=False)
    x, y = torch.tensor([0., 1.]), torch.tensor([1., 3.])
    assert smooth.reduction == "sum" and smooth(x, y).item() == pytest.approx(2.)
    smooth.reduction = "mean"
    assert smooth(x, y).item() == pytest.approx(1.)


_ACTIVATIONS = [
    ("relu", "ReLU", ()), ("relu6", "ReLU6", ()),
    ("leaky_relu", "LeakyReLU", (.1,)), ("elu", "ELU", (1.,)),
    ("rrelu", "RReLU", (.1, .3)), ("silu", "SiLU", ()), ("mish", "Mish", ()),
    ("hardsigmoid", "Hardsigmoid", ()), ("hardswish", "Hardswish", ()),
    ("threshold", "Threshold", (0., 0.)), ("hardtanh", "Hardtanh", (-.5, .5)),
    ("celu", "CELU", ()), ("selu", "SELU", ()),
]


@pytest.mark.parametrize("name,cls,args", _ACTIVATIONS)
def test_activation_inplace(device, name, cls, args):
    x = torch.tensor([-.5, .5, 2.], device=device, requires_grad=True)
    fn = getattr(F, name)
    reference = fn(x, *args)
    expected = reference.detach().cpu().numpy()
    grad, = torch.autograd.grad(reference.sum(), x)
    expected_grad = grad.cpu().numpy()
    module = getattr(nn, cls)(*args, inplace=True).eval()
    assert module.inplace
    assert getattr(nn.modules.activation, cls) is getattr(nn, cls)
    for apply in (lambda t: fn(t, *args, inplace=True), module):
        with pytest.raises(RuntimeError, match="leaf"):
            apply(x)
        z = x * 1.
        alias = z.detach()
        assert apply(z) is z
        np.testing.assert_allclose(z.detach().cpu().numpy(), expected, atol=2e-6)
        np.testing.assert_allclose(alias.cpu().numpy(), expected, atol=2e-6)
        actual_grad, = torch.autograd.grad(z.sum(), x)
        np.testing.assert_allclose(actual_grad.cpu().numpy(), expected_grad, atol=2e-6)
        z = x * 1.
        saved = z * z
        y = apply(z)
        with pytest.raises(RuntimeError, match="inplace|in-place|version"):
            (saved.sum() + y.sum()).backward()


@pytest.mark.parametrize("name,cls,args", _ACTIVATIONS)
def test_activation_dtype(device, name, cls, args):
    module = getattr(nn, cls)(*args)
    for fn in (lambda t: getattr(F, name)(t, *args), module):
        error = RuntimeError if name in ("relu", "relu6", "hardtanh") else NotImplementedError
        with pytest.raises(error, match="[Bb]ool"):
            fn(torch.tensor([True, False], device=device))
        c = torch.tensor([1+2j, -3+0j, -1j], dtype=torch.complex64, device=device)
        if name == "silu":
            y = fn(c)
            assert y.dtype == c.dtype and y.device == c.device
            a = c.cpu().numpy()
            np.testing.assert_allclose(y.cpu().numpy(), a / (1 + np.exp(-a)), atol=2e-6)
            with pytest.raises(RuntimeError, match="complex"):
                fn(c.requires_grad_(True))
        else:
            with pytest.raises(NotImplementedError, match="[Cc]omplex"):
                fn(c)


def test_relu_aliases_and_threshold(device):
    from torch.nn.modules.activation import Threshold
    assert Threshold is nn.Threshold
    for fn in (torch.relu, torch.relu_, F.relu_, lambda t: t.relu(), lambda t: t.relu_(),
               nn.ReLU(True), nn.ReLU6(True)):
        with pytest.raises(RuntimeError, match="[Bb]ool"):
            fn(torch.tensor([True, False], device=device))
        with pytest.raises(NotImplementedError, match="complex"):
            fn(torch.tensor([1j], dtype=torch.complex64, device=device))


@pytest.mark.parametrize("bounds", [(), (10,), (0, 10)])
def test_random_integer_generator(bounds):
    def sample(seed):
        g = torch.Generator().manual_seed(seed)
        before, global_before = g.get_state(), torch.get_rng_state()
        t = torch.zeros(64)
        assert t.random_(*bounds, generator=g) is t
        values = t.numpy().copy()
        assert not torch.equal(before, g.get_state())
        assert torch.equal(global_before, torch.get_rng_state())
        if bounds:
            assert values.min() >= 0 and values.max() < 10
        return values
    np.testing.assert_array_equal(sample(0), sample(0))
    assert not np.array_equal(sample(0), sample(1))


@pytest.mark.parametrize("name,args,dtype", [
    ("rand", (4,), torch.float32), ("randn", (4,), torch.float64),
    ("randint", (0, 100, (4,)), torch.int64), ("randperm", (8,), torch.int64),
])
def test_generator_factory_out(name, args, dtype):
    g = torch.Generator().manual_seed(19)
    state = g.get_state()
    buf = torch.full((8 if name == "randperm" else 4,), -1, dtype=dtype)
    fn = getattr(torch, name)
    assert fn(*args, generator=g, out=buf) is buf
    assert not np.all(buf.numpy() == -1)
    assert not torch.equal(state, g.get_state())
    g.set_state(state)
    assert torch.equal(fn(*args, dtype=dtype, generator=g), buf)


@pytest.mark.parametrize("name,args", [
    ("trunc_normal_", ()), ("orthogonal_", ()), ("sparse_", (.5,)), ("kaiming_normal_", ()),
])
def test_init_streams(name, args):
    init = getattr(nn.init, name)
    def draw(g=None):
        t = torch.zeros(8, 8)
        assert init(t, *args, generator=g) is t
        return t.numpy().copy()
    with pytest.raises(TypeError):
        draw("bad")
    np_before = np.random.get_state()
    torch.manual_seed(123)
    before = torch.get_rng_state()
    a = draw()
    assert not torch.equal(before, torch.get_rng_state())
    torch.manual_seed(123)
    np.testing.assert_array_equal(a, draw())
    g = torch.Generator().manual_seed(456)
    before, private = torch.get_rng_state(), g.get_state()
    b = draw(g)
    after = g.get_state()
    assert not torch.equal(private, after)
    assert torch.equal(before, torch.get_rng_state()) == (name != "sparse_")
    assert not np.array_equal(b, draw(g))
    assert not torch.equal(after, g.get_state())
    torch.set_rng_state(before)
    g.set_state(private)
    np.testing.assert_array_equal(b, draw(g))
    np_after = np.random.get_state()
    np.testing.assert_array_equal(np_before[1], np_after[1])
    assert np_before[2:] == np_after[2:]
    if name == "sparse_":
        assert np.all((b == 0).sum(axis=0) == 4)
    if name == "orthogonal_":
        np.testing.assert_allclose(b @ b.T, np.eye(8), atol=1e-5)
    if name == "trunc_normal_":
        assert np.max(np.abs(b)) <= 2


@pytest.mark.parametrize("name,args", [
    ("orthogonal_", ()), ("sparse_", (.5,)), ("trunc_normal_", ()),
])
def test_device_initializers(device, name, args):
    init = getattr(nn.init, name)
    sample = torch.empty(4, 8, device=device)
    g = torch.Generator(device=device).manual_seed(42)
    before = g.get_state()
    init(sample, *args, generator=g)
    assert sample.device.type == device
    values = sample.cpu().numpy()
    assert not torch.equal(before, g.get_state())
    if name == "orthogonal_":
        np.testing.assert_allclose(values @ values.T, np.eye(4), atol=1e-5)
    elif name == "sparse_":
        assert np.all((values == 0).sum(axis=0) == 2)
    else:
        assert np.max(np.abs(values)) <= 2


def test_cuda_rng_validation():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    state = torch.cuda.get_rng_state(0)
    for index, error in [(-1, RuntimeError), (99, IndexError), ("cuda:99", IndexError)]:
        with pytest.raises(error):
            torch.cuda.get_rng_state(index)
        with pytest.raises(error):
            torch.cuda.set_rng_state(state, index)
    for index in (0, "cuda:0", torch.device("cuda:0"), "cpu", torch.device("cpu")):
        torch.cuda.set_rng_state(state, index)
        assert torch.equal(state, torch.cuda.get_rng_state(index))
    cuda_gen = torch.Generator(device="cuda").manual_seed(73)
    buf = torch.empty(32, device="cuda")
    assert torch.rand(32, generator=cuda_gen, out=buf) is buf
    assert buf.device.type == "cuda"
    assert buf.random_(10, generator=cuda_gen) is buf
    assert np.all(buf.cpu().numpy() < 10)
    g = torch.Generator()
    with pytest.raises(RuntimeError, match="cuda"):
        nn.init.trunc_normal_(torch.zeros(8, device="cuda"), generator=g)
    with pytest.raises(RuntimeError, match="cuda"):
        torch.rand(4, device="cuda", generator=g)


def test_dropout2d(device):
    x = torch.ones(16, 16, 4, 5, device=device)
    assert F.dropout2d(x, training=False) is x
    for fn in (F.dropout2d, nn.Dropout2d()):
        y = fn(x)
        assert y is not x
        a = y.cpu().numpy()
        assert set(np.unique(a)) == {0., 2.}
        assert np.all(a == a[:, :, :1, :1])
    assert F.dropout2d(x, training=True, inplace=True) is x
    assert set(np.unique(x.cpu().numpy())) == {0., 2.}
    for dims, ranks in [(2, (2, 3, 5)), (3, (3, 6))]:
        for rank in ranks:
            for fn in (getattr(F, f"dropout{dims}d"), getattr(nn, f"Dropout{dims}d")()):
                t = torch.ones((2,) * rank, device=device)
                with pytest.warns(UserWarning):
                    assert fn(t).shape == t.shape
    for fn, rank in [(F.dropout1d, 2), (F.dropout3d, 4)]:
        t = torch.ones((2,) * rank, device=device)
        assert fn(t, training=False) is not t
    with pytest.raises(RuntimeError):
        F.dropout1d(x)
    with pytest.warns(UserWarning), pytest.raises(RuntimeError):
        F.dropout2d(torch.ones(4, device=device))


@pytest.mark.parametrize("fn,cls,rank", [
    ("dropout", "Dropout", 4), ("dropout1d", "Dropout1d", 3),
    ("dropout2d", "Dropout2d", 4), ("dropout3d", "Dropout3d", 5),
    ("alpha_dropout", "AlphaDropout", 4),
])
def test_dropout_validation(device, fn, cls, rank):
    functional, module = getattr(F, fn), getattr(nn, cls)
    x = torch.ones((2,) * rank, device=device)
    for p, error in [("0.5", TypeError), (float("nan"), RuntimeError), (-.1, ValueError), (2., ValueError)]:
        with pytest.raises(error):
            functional(x, p=p)
        if isinstance(p, float) and np.isnan(p):
            layer = module(p)
            with pytest.raises(error):
                layer(x)
        else:
            with pytest.raises(error):
                module(p)
    for dtype in (torch.int64, torch.bool):
        t = torch.ones(x.shape, dtype=dtype, device=device)
        error = NotImplementedError if device == "cuda" and fn == "dropout" else RuntimeError
        with pytest.raises(error):
            functional(t, training=True)
        with pytest.raises(error):
            module()(t)
    empty = torch.empty((0,) + (2,) * (rank - 1), device=device)
    assert functional(empty, training=True) is empty
    assert module()(empty) is empty


def test_bce_logits_positional_arguments():
    x = torch.zeros(2)
    t = torch.ones(2)
    loss = nn.BCEWithLogitsLoss(None, False)
    assert loss.reduction == "sum"
    assert loss(x, t).item() == pytest.approx(1.38629436)
    pos = torch.tensor([1., 2.])
    weighted = nn.BCEWithLogitsLoss(None, None, None, "sum", pos)
    assert weighted.pos_weight is pos
    assert weighted(x, t).item() == pytest.approx(3 * np.log(2.))


@pytest.mark.parametrize("name", ["rand", "randn"])
def test_generator_out_rejection_is_atomic(device, name):
    p = nn.Parameter(torch.ones(4, device=device))
    g = torch.Generator(device=device).manual_seed(3)
    before, version = p.detach().clone(), p._version
    state = g.get_state()
    with torch.no_grad(), pytest.raises(RuntimeError):
        getattr(torch, name)(4, generator=g, out=p)
    assert p.requires_grad and p._version == version
    assert torch.equal(p, before)
    assert torch.equal(g.get_state(), state)


@pytest.mark.parametrize("name,args", [
    ("zeros", (4,)), ("ones", (4,)), ("full", ((4,), 3.)),
    ("randint", (10, (4,))), ("randperm", (4,)),
])
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("leaf", [False, True])
def test_factory_out_no_grad_history(name, args, explicit, leaf):
    x = nn.Parameter(torch.ones(4))
    out = x if leaf else x * 2.
    options = {"requires_grad": False} if explicit else {}
    if name.startswith("rand"):
        g = torch.Generator().manual_seed(23)
        before = g.get_state()
        options["generator"] = g
    with torch.no_grad():
        result = getattr(torch, name)(*args, out=out, **options)
    assert result is out and out._version == 1
    assert out.is_leaf == leaf and out.requires_grad == (not leaf)
    if name.startswith("rand"):
        assert not torch.equal(before, g.get_state())
        g.set_state(before)
    expected = getattr(torch, name)(*args, dtype=out.dtype, **options)
    assert torch.equal(out, expected)
    if not leaf:
        grad, = torch.autograd.grad(out.sum(), x)
        assert torch.equal(grad, torch.full_like(x, 2.))


@pytest.mark.parametrize("name", [
    "silu", "mish", "hardsigmoid", "hardswish", "elu", "celu", "selu", "leaky_relu", "rrelu",
])
def test_integer_activation_rejection(device, name):
    x = torch.tensor([-2, 3], dtype=torch.int64, device=device)
    version = x._version
    for inplace in (False, True):
        with pytest.raises(NotImplementedError):
            getattr(F, name)(x, inplace=inplace)
        assert x.dtype == torch.int64 and x._version == version and x.tolist() == [-2, 3]


@pytest.mark.parametrize("name", ["elu", "celu", "selu"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_activation_alias(device, dtype, name):
    x = torch.tensor([-3., 3.], dtype=dtype, device=device, requires_grad=True)
    z = x * 1.
    alias, version = z.detach(), z._version
    y = getattr(F, name)(z, inplace=True)
    assert y is z and y.dtype == alias.dtype == dtype
    assert alias._version == z._version == version + 1
    assert torch.equal(y, alias)
    expected = [-1.67057, 3.1521] if name == "selu" else [-.95021, 3.]
    np.testing.assert_allclose(alias.float().cpu().numpy(), expected, rtol=.005)
    grad, = torch.autograd.grad(y.sum(), x)
    assert grad.dtype == dtype


@pytest.mark.parametrize("name,expected", [("hardswish", [0., 1.]), ("hardsigmoid", [0., 0.])])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("inplace", [False, True])
def test_hard_activation_saturation_grad(device, name, expected, dtype, inplace):
    x = torch.tensor([-3., 3.], dtype=dtype, device=device, requires_grad=True)
    y = getattr(F, name)(x * 1., inplace=inplace)
    grad, = torch.autograd.grad(y.sum(), x)
    assert grad.dtype == dtype and grad.float().tolist() == expected


def _record_dispatch(events, *, override=None):
    from torch.utils._python_dispatch import TorchDispatchMode

    class Recorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            events.append(func)
            if func is override:
                return args[0]
            return func(*args, **(kwargs or {}))

    return Recorder()


@pytest.mark.parametrize("name", ["relu", "silu"])
@pytest.mark.parametrize("inplace", [False, True])
def test_activation_dispatch(device, name, inplace):
    x = torch.tensor([-1., 2.], device=device)
    fn = getattr(F, name)
    expected = fn(x)
    events = []
    with _record_dispatch(events):
        y = fn(x, inplace=inplace)
    packet = getattr(torch.ops.aten, name + "_" if inplace else name)
    assert events == [packet.default]
    assert (y is x) == inplace
    assert torch.equal(y, expected)


@pytest.mark.parametrize("name", ["relu", "silu"])
@pytest.mark.parametrize("override", [False, True])
def test_inplace_dispatch_autograd(device, name, override):
    fn = getattr(F, name)
    op = getattr(torch.ops.aten, name + "_").default
    events = []
    replacement = op if override else None
    x = torch.tensor([-1., 2.], device=device, requires_grad=True)
    for target in (x, x[:1]):
        with _record_dispatch(events, override=replacement), pytest.raises(RuntimeError, match="leaf"):
            fn(target, inplace=True)
        assert not events and target._version == 0

    z = x * 1.
    saved = z * z
    with _record_dispatch(events, override=replacement):
        result = fn(z, inplace=True)
    assert result is z and events.count(op) == 1
    assert z._version == 1
    assert torch.equal(z, x if override else fn(x))
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        (saved.sum() + result.sum()).backward()


@pytest.mark.parametrize("name,forward,derivative", [
    ("relu", [0., 2.], [0., 1.]),
    ("silu", [-0.26894143, 1.76159416], [0.07232949, 1.09078425]),
])
@pytest.mark.parametrize("override", [False, True], ids=["redispatch", "skip"])
def test_inplace_dispatch_backward(device, name, forward, derivative, override):
    # PyTorch 2.11 attaches the activation derivative even when the handler
    # leaves the input unchanged. Use a fresh graph without a saved z*z.
    x = torch.tensor([-1., 2.], device=device, requires_grad=True)
    z = x * 1.
    alias = z.detach()
    op = getattr(torch.ops.aten, name + "_").default
    events = []
    with _record_dispatch(events, override=op if override else None):
        y = getattr(F, name)(z, inplace=True)
    assert y is z and events.count(op) == 1
    assert z._version == alias._version == 1
    assert torch.equal(y, alias)
    np.testing.assert_allclose(alias.cpu().numpy(), [-1., 2.] if override else forward, atol=1e-6)
    grad, = torch.autograd.grad(y.sum(), x)
    np.testing.assert_allclose(grad.cpu().numpy(), derivative, atol=1e-6)


@pytest.mark.parametrize("name", ["rand", "randn"])
def test_generator_factory_dispatch(device, name):
    fn = getattr(torch, name)
    g = torch.Generator(device=device).manual_seed(7)
    before = g.get_state()
    events = []
    with _record_dispatch(events):
        sample = fn(4, 4, device=device, generator=g)
    assert events == [getattr(torch.ops.aten, name).generator]
    assert not torch.equal(before, g.get_state())
    g.set_state(before)
    assert torch.equal(sample, fn(4, 4, device=device, generator=g))


@pytest.mark.parametrize("name,private", [
    ("dropout2d", False), ("trunc_normal_", False), ("orthogonal_", False), ("sparse_", False),
    ("trunc_normal_", True), ("orthogonal_", True), ("sparse_", True),
])
def test_random_ops_transparent_dispatch(device, name, private):
    dropout = name == "dropout2d"
    fn = nn.Dropout2d() if dropout else getattr(nn.init, name)
    x = torch.ones((8, 8, 2, 2) if dropout else (8, 8), device=device)
    args = (.5,) if name == "sparse_" else ()
    options = {}
    if private:
        g = torch.Generator(device=device).manual_seed(17)
        before = g.get_state()
        options["generator"] = g
    events = []
    with _record_dispatch(events):
        y = fn(x, *args, **options)
    if private:
        assert not torch.equal(before, g.get_state())
    assert events and y.device == x.device and y.dtype == x.dtype
    assert (y is x) != dropout
    assert np.isfinite(y.cpu().numpy()).all()


@pytest.mark.parametrize("private", [False, True])
def test_zero_one_reseed_and_snapshot(private):
    generator = torch.Generator() if private else None
    rng = generator if private else torch
    get_state = generator.get_state if private else torch.get_rng_state
    restore = generator.set_state if private else torch.set_rng_state
    draws = []
    for seed in (0, 1):
        rng.manual_seed(seed)
        first = torch.rand(16, generator=generator)
        snapshot = get_state()
        second = torch.rand(16, generator=generator)
        restore(snapshot)
        assert torch.equal(second, torch.rand(16, generator=generator))
        rng.manual_seed(seed)
        assert rng.initial_seed() == seed
        assert torch.equal(first, torch.rand(16, generator=generator))
        draws.append(first)
    assert not torch.equal(*draws)
