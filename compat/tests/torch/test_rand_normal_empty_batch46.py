"""Regressions for Batch 46 random & factory contracts (#19594, #19596, #19597, #19604)."""

import pytest
import torch

from _helpers.capability import require_accelerator


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request):
    if request.param == "cuda":
        require_accelerator("cuda")
    return request.param


def test_bernoulli_scalar_p_and_public_string_dtype_contract(device):
    for bad_call in (
        lambda: torch.rand((4,), dtype="float32", device=device),
        lambda: torch.randn((4,), dtype="float32", device=device),
        lambda: torch.full((4,), 1, dtype="int64", device=device),
    ):
        with pytest.raises(TypeError):
            bad_call()

    x4 = torch.full((4,), 0.5, device=device)
    gen = torch.Generator(device=device).manual_seed(3)

    for out in (
        torch.bernoulli(x4, 0.5),
        torch.bernoulli(input=x4, p=0.5),
        torch.bernoulli(x4),
        torch.bernoulli(x4, 0.5, generator=gen),
        torch.bernoulli(x4, generator=gen),
        torch.bernoulli(x4, torch.tensor(0.5, device=device)),
        x4.bernoulli(0.5),
        x4.bernoulli(p=0.5),
        x4.bernoulli(),
        x4.bernoulli(0.5, generator=gen),
        x4.bernoulli(torch.tensor(0.5, device=device)),
    ):
        assert out.dtype is torch.float32 and tuple(out.shape) == (4,)
        assert out.device.type == device
        assert set(out.cpu().tolist()) <= {0.0, 1.0}

    assert torch.bernoulli(torch.zeros(4, device=device), 1.0).cpu().tolist() == [1.0] * 4
    assert torch.bernoulli(torch.ones(4, device=device), 0.0).cpu().tolist() == [0.0] * 4

    for dt in (torch.float64, torch.int64, torch.bool):
        src = torch.zeros(8, dtype=dt, device=device)
        drawn = torch.bernoulli(src, 0.375)
        assert drawn.dtype is dt and tuple(drawn.shape) == (8,) and drawn.device.type == device
        clone = src.clone()
        assert clone.bernoulli_(0.5) is clone
        assert clone.dtype is dt and tuple(clone.shape) == (8,)

    t = x4.clone()
    assert t.bernoulli_(0.5) is t and t.dtype is torch.float32
    assert t.bernoulli_() is t
    assert t.bernoulli_(torch.full((4,), 0.25, device=device)) is t
    assert t.bernoulli_(0.5, generator=gen) is t

    out_f = torch.full((4,), -1.0, device=device)
    assert torch.bernoulli(x4, out=out_f) is out_f
    assert set(out_f.cpu().tolist()) <= {0.0, 1.0}
    out_i = torch.full((4,), -1, dtype=torch.int64, device=device)
    assert torch.bernoulli(x4, out=out_i) is out_i
    assert out_i.dtype is torch.int64 and set(out_i.cpu().tolist()) <= {0, 1}

    p_vec = torch.full((4,), 0.25, device=device)
    p_rg = torch.tensor(0.5, device=device, requires_grad=True)
    for bad in (
        lambda: torch.bernoulli(x4, p=None),
        lambda: torch.bernoulli(x4, None),
        lambda: torch.bernoulli(x4, p_vec),
        lambda: torch.bernoulli(x4, p_rg),
        lambda: torch.bernoulli(x4, 0.5, out=out_f),
        lambda: x4.bernoulli(p=None),
        lambda: x4.bernoulli(None),
        lambda: x4.bernoulli(p_vec),
        lambda: x4.bernoulli(p_rg),
    ):
        with pytest.raises(TypeError):
            bad()

    assert torch.full((2, 3), 5, device=device).dtype is torch.int64
    assert torch.full((2, 3), True, device=device).dtype is torch.bool
    assert torch.full((2, 3), 1 + 2j, device=device).dtype is torch.complex64


@pytest.mark.parametrize(
    "dt_name,aten_name",
    [
        ("int64", "Long"),
        ("int32", "Int"),
        ("int16", "Short"),
        ("int8", "Char"),
        ("uint8", "Byte"),
        ("bool", "Bool"),
    ],
)
def test_rand_and_randn_reject_integral_and_bool_dtypes(device, dt_name, aten_name):
    dt = getattr(torch, dt_name)
    like = torch.zeros((2, 2), dtype=dt, device=device)
    out = torch.zeros((2,), dtype=dt, device=device)
    gen = torch.Generator(device=device).manual_seed(11)
    state_before = gen.get_state().cpu().tolist()
    normal_kernel = f"normal_kernel_{device}"

    for uniform_call in (
        lambda: torch.rand(2, dtype=dt, device=device),
        lambda: torch.rand(2, dtype=dt, device=device, generator=gen),
        lambda: torch.rand_like(like),
        lambda: torch.rand(2, out=out),
    ):
        with pytest.raises(NotImplementedError, match=f'"check_uniform_bounds" not implemented for \'{aten_name}\''):
            uniform_call()

    for normal_call in (
        lambda: torch.randn(2, dtype=dt, device=device),
        lambda: torch.randn(2, dtype=dt, device=device, generator=gen),
        lambda: torch.randn_like(like),
        lambda: torch.randn(2, out=out),
    ):
        with pytest.raises(NotImplementedError, match=f'"{normal_kernel}" not implemented for \'{aten_name}\''):
            normal_call()

    assert gen.get_state().cpu().tolist() == state_before


def test_rand_randn_supported_dtypes_and_randint_bool_contract(device):
    with pytest.raises(RuntimeError, match="negative dimension"):
        torch.rand(-1, dtype=torch.int64, device=device)

    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.complex64, torch.complex128):
        r1 = torch.rand(3, dtype=dt, device=device)
        r2 = torch.randn(3, dtype=dt, device=device)
        assert r1.dtype is dt and r2.dtype is dt
        assert torch.rand_like(r1).dtype is dt and torch.randn_like(r2).dtype is dt

    b02 = torch.randint(0, 2, (16,), dtype=torch.bool, device=device)
    assert b02.dtype is torch.bool and tuple(b02.shape) == (16,)
    assert all(isinstance(v, bool) for v in b02.cpu().tolist())
    assert torch.randint(2, (8,), dtype=bool, device=device).dtype is torch.bool
    assert torch.randint(0, 1, (4,), dtype=torch.bool, device=device).cpu().tolist() == [False] * 4
    assert torch.randint(1, 2, (4,), dtype=torch.bool, device=device).cpu().tolist() == [True] * 4

    out_b = torch.zeros(6, dtype=torch.bool, device=device)
    assert torch.randint(1, 2, (6,), dtype=torch.bool, out=out_b) is out_b
    assert out_b.cpu().tolist() == [True] * 6
    out_b2 = torch.ones(6, dtype=torch.bool, device=device)
    assert torch.randint(0, 1, (6,), out=out_b2) is out_b2
    assert out_b2.cpu().tolist() == [False] * 6

    with pytest.raises(RuntimeError, match="to - 1 is out of bounds for bool"):
        torch.randint(0, 3, (4,), dtype=torch.bool, device=device)
    with pytest.raises(RuntimeError, match="to - 1 is out of bounds for bool"):
        torch.randint(0, 3, (4,), out=out_b)
    with pytest.raises(RuntimeError, match="from is out of bounds for bool"):
        torch.randint(-1, 2, (4,), dtype=torch.bool, device=device)
    with pytest.raises(RuntimeError, match="from is out of bounds for bool"):
        torch.randint_like(out_b, -1, 2)
    with pytest.raises(RuntimeError, match="from=2 >= to=2"):
        torch.randint(2, 2, (4,), dtype=torch.bool, device=device)


def test_normal_0d_singleton_broadcast_and_grad(device):
    m0 = torch.tensor(1.75, device=device)
    s0 = torch.tensor(0.0, device=device)
    gen = torch.Generator(device=device).manual_seed(7)

    for res, expected_shape, exact in (
        (torch.normal(m0, s0), (), 1.75),
        (torch.normal(m0, 0.0), (), 1.75),
        (torch.normal(1.75, s0), (), 1.75),
        (torch.normal(m0), (), None),
        (torch.normal(mean=m0, std=s0), (), 1.75),
        (torch.normal(m0, s0, generator=gen), (), 1.75),
        (torch.normal(torch.tensor([1.75], device=device), torch.tensor([0.0], device=device)), (1,), 1.75),
        (torch.normal(torch.full((1, 1), 1.75, device=device), 0.0), (1, 1), 1.75),
        (torch.normal(m0, torch.zeros((2, 3), device=device)), (2, 3), 1.75),
        (torch.normal(torch.full((2, 1), 1.75, device=device), torch.zeros((1, 3), device=device)), (2, 3), 1.75),
        (torch.normal(m0, torch.zeros((2, 3), device=device), generator=gen), (2, 3), 1.75),
        (torch.normal(1.75, 0.0, size=(), device=device), (), 1.75),
        (torch.normal(1.75, 0.0, (), device=device), (), 1.75),
    ):
        assert res.dtype is torch.float32 and tuple(res.shape) == expected_shape
        assert res.device.type == device
        if exact is not None:
            assert torch.allclose(res.cpu(), torch.full(expected_shape, exact))

    for dt in (torch.float64, torch.float16, torch.bfloat16):
        t = torch.tensor(1.5, dtype=dt, device=device)
        assert torch.normal(t, 0.5).dtype is dt

    out0 = torch.empty((), device=device)
    assert torch.normal(m0, s0, out=out0) is out0 and float(out0.cpu()) == 1.75

    mean_rg = torch.tensor(1.0, device=device, requires_grad=True)
    y = torch.normal(mean_rg, 2.0)
    assert tuple(y.shape) == () and y.requires_grad
    y.backward()
    assert mean_rg.grad is not None and tuple(mean_rg.grad.shape) == ()

    with pytest.raises(RuntimeError, match="must match the size"):
        torch.normal(torch.zeros(2, device=device), torch.ones(3, device=device))
    with pytest.raises(NotImplementedError, match=f'"normal_kernel_{device}" not implemented for \'Long\''):
        torch.normal(torch.tensor(1, dtype=torch.int64, device=device), 2.0)


def test_empty_and_factory_out_requires_grad_contract(device):
    for no_grad in (True, False):
        for target_shape in ((4,), (5,)):
            out = torch.ones((4,), device=device, requires_grad=True)
            with torch.set_grad_enabled(not no_grad):
                with pytest.raises(RuntimeError, match="^cannot resize variables that require grad$"):
                    torch.empty(target_shape, out=out)
            assert out.requires_grad is True and tuple(out.shape) == (4,)

    value_factories = (
        ("zeros", lambda o: torch.zeros((4,), out=o)),
        ("ones", lambda o: torch.ones((4,), out=o)),
        ("full", lambda o: torch.full((4,), 2.0, out=o)),
        ("rand", lambda o: torch.rand((4,), out=o)),
        ("randint", lambda o: torch.randint(0, 2, (4,), out=o)),
    )
    for name, call in value_factories:
        out_ng = torch.ones((4,), device=device, requires_grad=True)
        with torch.no_grad():
            res = call(out_ng)
        assert res is out_ng and out_ng.requires_grad is False

        out_g = torch.ones((4,), device=device, requires_grad=True)
        expected = (
            rf"^aten::{name}\(\): functions with out=\.\.\. arguments don't support "
            r"automatic differentiation, but one of the arguments requires grad\.$"
        )
        with pytest.raises(RuntimeError, match=expected):
            call(out_g)
        assert out_g.requires_grad is True

    plain = torch.ones((4,), device=device)
    with torch.no_grad():
        res_plain = torch.empty((4,), out=plain)
    assert res_plain is plain and plain.requires_grad is False


def test_r1_review_regressions_dtype_none_out_randint_like_bernoulli_and_normal(device):
    # [P1 #1] Explicit dtype=None with out= preserves out's dtype & precision.
    out_c64 = torch.zeros((32,), dtype=torch.complex64, device=device)
    assert torch.rand((32,), dtype=None, out=out_c64) is out_c64
    assert out_c64.dtype is torch.complex64 and bool((out_c64.imag != 0).any())

    out_f64 = torch.zeros((64,), dtype=torch.float64, device=device)
    assert torch.randn((64,), dtype=None, out=out_f64) is out_f64
    assert out_f64.dtype is torch.float64
    assert bool((out_f64 != out_f64.to(torch.float32).to(torch.float64)).any())

    out_norm_f64 = torch.zeros((64,), dtype=torch.float64, device=device)
    assert torch.normal(0.0, 1.0, (64,), dtype=None, out=out_norm_f64) is out_norm_f64
    assert bool((out_norm_f64 != out_norm_f64.to(torch.float32).to(torch.float64)).any())

    out_i8 = torch.zeros((64,), dtype=torch.int8, device=device)
    assert torch.randint(-50, 50, (64,), dtype=None, out=out_i8) is out_i8
    assert out_i8.dtype is torch.int8
    assert int(out_i8.min()) < 0 and int(out_i8.max()) > 1

    # [P1 #2] Keyword torch.normal(mean=m0) defaults std=1.0 for tensor mean.
    m0 = torch.tensor(1.5, device=device)
    m2 = torch.tensor([1.5, -2.5], device=device)
    gen = torch.Generator(device=device).manual_seed(5)
    for drawn, expected_shape in (
        (torch.normal(mean=m0), ()),
        (torch.normal(mean=m2), (2,)),
        (torch.normal(mean=m0, generator=gen), ()),
    ):
        assert drawn.dtype is torch.float32 and tuple(drawn.shape) == expected_shape
        assert drawn.device.type == device

    # [P2 #3] randint_like(bool_tensor, ..., dtype=torch.int64) draws in target dtype without clamping to {0, 1}.
    bool_ref = torch.zeros((256,), dtype=torch.bool, device=device)
    ri = torch.randint_like(bool_ref, -10, 10, dtype=torch.int64)
    assert ri.dtype is torch.int64 and ri.device.type == device and not ri.requires_grad
    vals = ri.cpu().tolist()
    assert min(vals) < 0 and max(vals) > 1

    # [P2 #4] torch.bernoulli(non_floating_tensor) (no scalar p) raises clean error without C++ JIT/curand failure.
    expected_exc = RuntimeError if device == "cuda" else NotImplementedError
    for bad_dt in (torch.int64, torch.int32, torch.bool, torch.complex64):
        bad_in = torch.zeros((4,), dtype=bad_dt, device=device)
        with pytest.raises(expected_exc):
            torch.bernoulli(bad_in)
        with pytest.raises(expected_exc):
            torch.bernoulli(bad_in, generator=gen)

    # [P2 #5] torch.normal(plain_tensor, subclass_tensor) dispatches __torch_function__.
    seen = []

    class SubTensor(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            seen.append((func, tuple(types)))
            return "sub_dispatched"

    plain = torch.ones((2,), device=device)
    sub = torch.ones((2,), device=device).as_subclass(SubTensor)
    assert torch.normal(plain, sub) == "sub_dispatched"
    assert torch.normal(sub, plain) == "sub_dispatched"
    assert torch.normal(mean=plain, std=sub) == "sub_dispatched"
    assert len(seen) == 3 and all(fn is torch.normal and SubTensor in tps for fn, tps in seen)
