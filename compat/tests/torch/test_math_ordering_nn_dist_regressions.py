"""CPU + CUDA regression tests for numerical math/comparisons, scalar/empty/shape
alignment, NN layers/padding/losses, distributions, serialization, and Subset
indexing (#18476-#18480)."""

import io
import math

import jittor as jt
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from _helpers.capability import require_accelerator


class _SharedWrapperTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, inner):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            inner.shape,
            strides=inner.stride(),
            dtype=inner.dtype,
            device=inner.device,
            requires_grad=inner.requires_grad,
        )

    def __init__(self, inner):
        self.inner = inner

    def __tensor_flatten__(self):
        return ["inner"], None

    @classmethod
    def __tensor_unflatten__(cls, inner_tensors, ctx, outer_size, outer_stride):
        return cls(inner_tensors["inner"])


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request):
    dev = request.param
    if dev == "cuda":
        require_accelerator("cuda")
        with jt.flag_scope(use_cuda=1, backend_fallback="error"):
            yield dev
    else:
        with jt.flag_scope(backend_fallback="error"):
            yield dev


def test_logaddexp_and_logcumsumexp_forward_and_backward(device):
    for dtype in (torch.float16, torch.bfloat16):
        ah = torch.tensor([1.0, 2.0], dtype=dtype, device=device, requires_grad=True)
        bh = torch.tensor([1.0, 3.0], dtype=dtype, device=device, requires_grad=True)
        yh = torch.logaddexp(ah, bh)
        assert yh.dtype == dtype
        yh.sum().backward()
        assert ah.grad.dtype == dtype and bh.grad.dtype == dtype
        assert math.isclose(ah.grad[0].float().item(), 0.5, abs_tol=2e-2)
        assert math.isclose(bh.grad[0].float().item(), 0.5, abs_tol=2e-2)

        xh = torch.tensor([1.0, 1.0, 2.0], dtype=dtype, device=device, requires_grad=True)
        lceh = torch.logcumsumexp(xh, dim=0)
        assert lceh.dtype == dtype
        lceh.sum().backward()
        assert xh.grad.dtype == dtype

    for dtype in (torch.float32, torch.float64):
        x = torch.tensor([0.0, 200.0], dtype=dtype, device=device)
        out = torch.logcumsumexp(x, dim=0).cpu().tolist()
        assert math.isclose(out[0], 0.0, abs_tol=1e-4)
        assert math.isclose(out[1], 200.0, abs_tol=1e-4)

        ninf = torch.tensor([float("-inf")], dtype=dtype, device=device, requires_grad=True)
        ninf2 = torch.tensor([float("-inf")], dtype=dtype, device=device, requires_grad=True)
        lae_ninf = torch.logaddexp(ninf, ninf2)
        assert math.isinf(lae_ninf.item()) and lae_ninf.item() < 0
        lae_ninf.sum().backward()
        assert math.isnan(ninf.grad.item()) and math.isnan(ninf2.grad.item())

        pinf = torch.tensor([float("inf")], dtype=dtype, device=device, requires_grad=True)
        pinf2 = torch.tensor([float("inf")], dtype=dtype, device=device, requires_grad=True)
        lae_pinf = torch.logaddexp(pinf, pinf2)
        assert math.isinf(lae_pinf.item()) and lae_pinf.item() > 0
        lae_pinf.sum().backward()
        assert math.isnan(pinf.grad.item()) and math.isnan(pinf2.grad.item())

        a = torch.tensor([2.0], dtype=dtype, device=device, requires_grad=True)
        b = torch.tensor([2.0], dtype=dtype, device=device, requires_grad=True)
        y = torch.logaddexp(a, b)
        assert math.isclose(y.item(), 2.0 + math.log(2.0), rel_tol=1e-5, abs_tol=1e-5)
        y.sum().backward()
        assert math.isclose(a.grad.item(), 0.5, abs_tol=1e-5)
        assert math.isclose(b.grad.item(), 0.5, abs_tol=1e-5)

        a_mix = torch.tensor([float("-inf"), float("inf")], dtype=dtype, device=device, requires_grad=True)
        b_mix = torch.tensor([1.0, 1.0], dtype=dtype, device=device, requires_grad=True)
        y_mix = torch.logaddexp(a_mix, b_mix)
        y_mix.sum().backward()
        assert a_mix.grad.cpu().tolist() == [0.0, 1.0]
        assert b_mix.grad.cpu().tolist() == [1.0, 0.0]

        eq = torch.tensor([2.0, 2.0, 2.0], dtype=dtype, device=device, requires_grad=True)
        lce = torch.logcumsumexp(eq, dim=0)
        lce.sum().backward()
        expected_grad = [1.0 + 0.5 + 1.0 / 3.0, 0.5 + 1.0 / 3.0, 1.0 / 3.0]
        for actual_g, exp_g in zip(eq.grad.cpu().tolist(), expected_grad):
            assert math.isclose(actual_g, exp_g, rel_tol=1e-4, abs_tol=1e-4)

        inf_seq = torch.tensor([float("-inf"), float("-inf"), 1.0], dtype=dtype, device=device, requires_grad=True)
        lce_inf = torch.logcumsumexp(inf_seq, dim=0)
        lce_inf.sum().backward()
        ig = inf_seq.grad.cpu().tolist()
        assert math.isnan(ig[0]) and math.isnan(ig[1])
        assert math.isclose(ig[2], 1.0, abs_tol=1e-5)


def test_nan_to_num_and_isclose_allclose(device):
    x = torch.tensor([100.0, -100.0, float("inf"), -float("inf")], device=device)
    y = torch.nan_to_num(x, posinf=10.0, neginf=-10.0).cpu().tolist()
    assert y == [100.0, -100.0, 10.0, -10.0]

    # Single-pass replacement: nan=+inf must not be re-replaced by posinf=-inf.
    chained = torch.tensor([float("nan"), float("inf"), float("-inf"), 1.0], device=device)
    res = torch.nan_to_num(chained, nan=float("inf"), posinf=float("-inf"), neginf=5.0).cpu().tolist()
    assert math.isinf(res[0]) and res[0] > 0
    assert math.isinf(res[1]) and res[1] < 0
    assert res[2] == 5.0
    assert res[3] == 1.0

    # Complex inputs replaced component-wise.
    for cdtype in (torch.complex64, torch.complex128):
        z = torch.tensor([complex(float("nan"), float("inf")), complex(float("-inf"), 2.0)],
                         dtype=cdtype, device=device)
        zc = torch.nan_to_num(z, nan=1.0, posinf=2.0, neginf=-3.0).cpu().tolist()
        assert zc == [complex(1.0, 2.0), complex(-3.0, 2.0)]

    a = torch.tensor([float("inf"), 1.0], device=device)
    b = torch.tensor([float("inf"), float("inf")], device=device)
    assert torch.isclose(a, b).cpu().tolist() == [True, False]
    assert torch.allclose(b, b)


def test_hypot_atan2_copysign_heaviside_xlogy(device):
    # hypot: overflow prevention, inf+nan == inf, and Torch int64+float32 -> float32
    h = torch.hypot(
        torch.tensor([3e20], dtype=torch.float32, device=device),
        torch.tensor([4e20], dtype=torch.float32, device=device),
    ).item()
    assert math.isfinite(h) and math.isclose(h / 1e20, 5.0, rel_tol=1e-3)
    for dtype in (torch.float32, torch.float64):
        hi = torch.hypot(
            torch.tensor([float("inf"), float("nan"), float("nan")], dtype=dtype, device=device),
            torch.tensor([float("nan"), float("-inf"), 1.0], dtype=dtype, device=device),
        ).cpu().tolist()
        assert math.isinf(hi[0]) and hi[0] > 0
        assert math.isinf(hi[1]) and hi[1] > 0
        assert math.isnan(hi[2])

    # atan2: tiny y at x=0, gradient at (y=2, x=0), signed-zero quadrants, infinities,
    # mixed int64+float32, keyword (input=, other=), and default_dtype=float64 for all-int
    atan_mix = torch.atan2(
        torch.tensor([1], dtype=torch.int64, device=device),
        torch.tensor([1.0], dtype=torch.float32, device=device),
    )
    assert atan_mix.dtype == torch.float32
    assert math.isclose(atan_mix.item(), math.pi / 4.0, abs_tol=1e-5)

    atan_kw = torch.atan2(
        input=torch.tensor([1], dtype=torch.int64, device=device),
        other=torch.tensor([1.0], dtype=torch.float32, device=device),
    )
    assert atan_kw.dtype == torch.float32
    assert math.isclose(atan_kw.item(), math.pi / 4.0, abs_tol=1e-5)

    prev_default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        i_a = torch.tensor([1], dtype=torch.int64, device=device)
        i_b = torch.tensor([1], dtype=torch.int64, device=device)
        assert torch.atan2(i_a, i_b).dtype == torch.float64
        assert torch.atan2(input=i_a, other=i_b).dtype == torch.float64
        assert torch.copysign(input=i_a, other=torch.tensor([-1], dtype=torch.int64, device=device)).dtype == torch.float64
        assert torch.hypot(input=torch.tensor([3], dtype=torch.int64, device=device),
                           other=torch.tensor([4], dtype=torch.int64, device=device)).dtype == torch.float64
    finally:
        torch.set_default_dtype(prev_default)

    for dtype in (torch.float32, torch.float64):
        ang = torch.atan2(
            torch.tensor([1e-31], dtype=dtype, device=device),
            torch.tensor([0.0], dtype=dtype, device=device),
        ).item()
        assert math.isclose(ang, math.pi / 2.0, abs_tol=1e-4)

        yt = torch.tensor([2.0], dtype=dtype, device=device, requires_grad=True)
        xt = torch.tensor([0.0], dtype=dtype, device=device, requires_grad=True)
        at = torch.atan2(yt, xt)
        assert math.isclose(at.item(), math.pi / 2.0, abs_tol=1e-5)
        at.sum().backward()
        assert math.isclose(yt.grad.item(), 0.0, abs_tol=1e-5)
        assert math.isclose(xt.grad.item(), -0.5, abs_tol=1e-5)

        sz_y = torch.tensor([0.0, -0.0, 0.0, -0.0], dtype=dtype, device=device)
        sz_x = torch.tensor([-0.0, -0.0, 0.0, 0.0], dtype=dtype, device=device)
        sz_out = torch.atan2(sz_y, sz_x).cpu().tolist()
        assert math.isclose(sz_out[0], math.pi, abs_tol=1e-5)
        assert math.isclose(sz_out[1], -math.pi, abs_tol=1e-5)
        assert sz_out[2] == 0.0 and not math.copysign(1.0, sz_out[2]) < 0
        assert sz_out[3] == 0.0 and math.copysign(1.0, sz_out[3]) < 0

        inf_y = torch.tensor([float("inf"), float("inf"), float("-inf"), float("-inf")], dtype=dtype, device=device)
        inf_x = torch.tensor([float("inf"), float("-inf"), float("inf"), float("-inf")], dtype=dtype, device=device)
        inf_out = torch.atan2(inf_y, inf_x).cpu().tolist()
        assert math.isclose(inf_out[0], math.pi / 4.0, abs_tol=1e-5)
        assert math.isclose(inf_out[1], 3.0 * math.pi / 4.0, abs_tol=1e-5)
        assert math.isclose(inf_out[2], -math.pi / 4.0, abs_tol=1e-5)
        assert math.isclose(inf_out[3], -3.0 * math.pi / 4.0, abs_tol=1e-5)

    # copysign: -0.0, -nan, promote-before-abs, and int64+float32 -> float32
    neg_nan = math.copysign(float("nan"), -1.0)
    cs = torch.copysign(
        torch.tensor([2.0, 2.0, 2.0], device=device),
        torch.tensor([-0.0, 0.0, neg_nan], device=device),
    ).cpu().tolist()
    assert cs == [-2.0, 2.0, -2.0]
    cs_promo = torch.copysign(
        torch.tensor([2, -3], dtype=torch.int32, device=device),
        torch.tensor([-0.0, 1.0], dtype=torch.float64, device=device),
    )
    assert cs_promo.dtype == torch.float64
    assert cs_promo.cpu().tolist() == [-2.0, 3.0]
    cs_i64_f32 = torch.copysign(
        torch.tensor([2, -3], dtype=torch.int64, device=device),
        torch.tensor([-0.0, 1.0], dtype=torch.float32, device=device),
    )
    assert cs_i64_f32.dtype == torch.float32
    assert cs_i64_f32.cpu().tolist() == [-2.0, 3.0]

    # out= contract for copysign, atan2, hypot: kwargs, resize, dtype castability, autograd, device
    a_out = torch.tensor([3.0, -4.0], dtype=torch.float32, device=device)
    b_out = torch.tensor([4.0, 3.0], dtype=torch.float32, device=device)
    expected_out = {
        "copysign": (torch.copysign, [3.0, 4.0]),
        "atan2": (torch.atan2, [math.atan2(3.0, 4.0), math.atan2(-4.0, 3.0)]),
        "hypot": (torch.hypot, [5.0, 5.0]),
    }
    for _name, (op_fn, exp_vals) in expected_out.items():
        # Valid out= with resize from empty and keyword arguments; device must not drift to CPU
        dst = torch.empty((0,), dtype=torch.float32, device=device)
        ret = op_fn(input=a_out, other=b_out, out=dst)
        assert ret is dst
        assert dst.device == a_out.device
        assert tuple(dst.shape) == (2,)
        for got, exp in zip(dst.cpu().tolist(), exp_vals):
            assert math.isclose(got, exp, abs_tol=1e-5)

        # Under explicit CPU default flags (use_cuda=0), resizing CUDA out= must stay on CUDA
        if device == "cuda":
            dst_cuda_empty = torch.empty((0,), dtype=torch.float32, device="cuda")
            with jt.flag_scope(use_cuda=0):
                ret_c = op_fn(input=a_out, other=b_out, out=dst_cuda_empty)
            assert ret_c is dst_cuda_empty
            assert dst_cuda_empty.device == a_out.device
            assert tuple(dst_cuda_empty.shape) == (2,)
            for got, exp in zip(dst_cuda_empty.cpu().tolist(), exp_vals):
                assert math.isclose(got, exp, abs_tol=1e-5)

        # Sliced out= whose storage has enough capacity keeps storage & offset and writes into base
        base_out = torch.zeros((4,), dtype=torch.float32, device=device)
        sliced_dst = base_out[1:2]
        ret_sl = op_fn(input=a_out, other=b_out, out=sliced_dst)
        assert ret_sl is sliced_dst
        assert sliced_dst.device == a_out.device
        assert tuple(sliced_dst.shape) == (2,)
        assert int(sliced_dst.storage_offset()) == 1
        base_vals = base_out.cpu().tolist()
        assert base_vals[0] == 0.0 and base_vals[3] == 0.0
        for got, exp in zip(base_vals[1:3], exp_vals):
            assert math.isclose(got, exp, abs_tol=1e-5)

        # Sliced out= exceeding storage capacity detaches and resizes cleanly without mutating base
        base_small = torch.zeros((4,), dtype=torch.float32, device=device)
        tail_dst = base_small[3:4]
        ret_tail = op_fn(input=a_out, other=b_out, out=tail_dst)
        assert ret_tail is tail_dst
        assert tail_dst.device == a_out.device
        assert tuple(tail_dst.shape) == (2,)
        for got, exp in zip(tail_dst.cpu().tolist(), exp_vals):
            assert math.isclose(got, exp, abs_tol=1e-5)
        assert base_small.cpu().tolist() == [0.0, 0.0, 0.0, 0.0]

        # Offset detached carrier: dst = carrier[1:2] has offset 2, carrier has offset 1 -> writes base[2:4]
        base_off = torch.zeros((6,), dtype=torch.float32, device=device)
        carrier_off = base_off[1:5].detach()
        dst_off = carrier_off[1:2]
        ret_off = op_fn(input=a_out, other=b_out, out=dst_off)
        assert ret_off is dst_off
        assert dst_off.device == a_out.device
        assert tuple(dst_off.shape) == (2,)
        assert int(dst_off.storage_offset()) == 2
        off_vals = base_off.cpu().tolist()
        assert off_vals[:2] == [0.0, 0.0] and off_vals[4:] == [0.0, 0.0]
        for got, exp in zip(off_vals[2:4], exp_vals):
            assert math.isclose(got, exp, abs_tol=1e-5)

        # .data replacement on base orphans dst; resize_ must NOT reattach dst to base's new allocation
        base_rep = torch.zeros((6,), dtype=torch.float32, device=device)
        dst_rep = base_rep[1:2]
        base_rep.data = torch.full((6,), 9.0, dtype=torch.float32, device=device)
        ret_rep = op_fn(input=a_out, other=b_out, out=dst_rep)
        assert ret_rep is dst_rep
        assert dst_rep.device == a_out.device
        assert tuple(dst_rep.shape) == (2,)
        for got, exp in zip(dst_rep.cpu().tolist(), exp_vals):
            assert math.isclose(got, exp, abs_tol=1e-5)
        assert base_rep.cpu().tolist() == [9.0] * 6
        assert dst_rep.untyped_storage().data_ptr() != base_rep.untyped_storage().data_ptr()

        # Empty and non-empty slices of carrier after grandparent .data replacement write carrier, not base
        for sl in (slice(1, 1), slice(1, 2)):
            base_gp = torch.zeros((6,), dtype=torch.float32, device=device)
            carrier_gp = base_gp[1:5]
            base_gp.data = torch.full((6,), 9.0, dtype=torch.float32, device=device)
            dst_gp = carrier_gp[sl]
            ret_gp = op_fn(input=a_out, other=b_out, out=dst_gp)
            assert ret_gp is dst_gp
            assert dst_gp.device == a_out.device
            assert tuple(dst_gp.shape) == (2,)
            c_vals = carrier_gp.cpu().tolist()
            assert c_vals[0] == 0.0 and c_vals[3] == 0.0
            for got, exp in zip(c_vals[1:3], exp_vals):
                assert math.isclose(got, exp, abs_tol=1e-5)
            assert base_gp.cpu().tolist() == [9.0] * 6

        # Valid float32 -> float64 widening out=
        dst64 = torch.empty((2,), dtype=torch.float64, device=device)
        ret64 = op_fn(input=a_out, other=b_out, out=dst64)
        assert ret64 is dst64
        assert dst64.device == a_out.device
        assert dst64.dtype == torch.float64

        # Float -> int64 out= must raise RuntimeError without mutating out
        bad_int = torch.tensor([7, 8, 9], dtype=torch.int64, device=device)
        with pytest.raises(RuntimeError):
            op_fn(input=a_out, other=b_out, out=bad_int)
        assert tuple(bad_int.shape) == (3,)
        assert bad_int.cpu().tolist() == [7, 8, 9]

        # Autograd guard: requires_grad input or out rejected under grad mode
        a_rg = torch.tensor([3.0, -4.0], dtype=torch.float32, device=device, requires_grad=True)
        dst_no_rg = torch.zeros((2,), dtype=torch.float32, device=device)
        with pytest.raises(RuntimeError):
            op_fn(a_rg, b_out, out=dst_no_rg)
        assert dst_no_rg.cpu().tolist() == [0.0, 0.0]

        dst_rg = torch.zeros((2,), dtype=torch.float32, device=device, requires_grad=True)
        with pytest.raises(RuntimeError):
            op_fn(a_out, b_out, out=dst_rg)
        assert dst_rg.cpu().tolist() == [0.0, 0.0]

        with torch.no_grad():
            ret_ng = op_fn(a_rg, b_out, out=dst_rg)
            assert ret_ng is dst_rg

        # Device mismatch rejected without mutating out
        if device == "cuda":
            cpu_dst = torch.tensor([11.0, 12.0, 13.0], dtype=torch.float32, device="cpu")
            with pytest.raises(RuntimeError):
                op_fn(a_out, b_out, out=cpu_dst)
            assert tuple(cpu_dst.shape) == (3,)
            assert cpu_dst.tolist() == [11.0, 12.0, 13.0]

            cuda_dst = torch.tensor([11.0, 12.0, 13.0], dtype=torch.float32, device="cuda")
            with pytest.raises(RuntimeError):
                op_fn(a_out.cpu(), b_out.cpu(), out=cuda_dst)
            assert tuple(cuda_dst.shape) == (3,)
            assert cuda_dst.cpu().tolist() == [11.0, 12.0, 13.0]

    # heaviside: values, NaN -> 0.0 (PyTorch CPU contract), dtype check
    hv = torch.heaviside(
        torch.tensor([-1.0, 1.0, 0.0, float("nan")], device=device),
        torch.tensor([float("inf"), float("nan"), 3.0, 5.0], device=device),
    ).cpu().tolist()
    assert hv == [0.0, 1.0, 3.0, 0.0]
    with pytest.raises(RuntimeError):
        torch.heaviside(
            torch.tensor([1.0], dtype=torch.float32, device=device),
            torch.tensor([1.0], dtype=torch.float64, device=device),
        )

    # xlogy: forward edge cases + exact gradient at x=0, y=2
    xl = torch.xlogy(
        torch.tensor([0.0, 0.0], device=device),
        torch.tensor([float("nan"), 0.0], device=device),
    ).cpu().tolist()
    assert math.isnan(xl[0]) and xl[1] == 0.0

    x0 = torch.tensor([0.0, 2.0], device=device, requires_grad=True)
    y0 = torch.tensor([2.0, 3.0], device=device, requires_grad=True)
    xl_out = torch.xlogy(x0, y0)
    assert math.isclose(xl_out[0].item(), 0.0, abs_tol=1e-6)
    assert math.isclose(xl_out[1].item(), 2.0 * math.log(3.0), rel_tol=1e-5)
    xl_out.sum().backward()
    assert math.isclose(x0.grad[0].item(), math.log(2.0), rel_tol=1e-5)
    assert math.isclose(x0.grad[1].item(), math.log(3.0), rel_tol=1e-5)
    assert math.isclose(y0.grad[0].item(), 0.0, abs_tol=1e-6)
    assert math.isclose(y0.grad[1].item(), 2.0 / 3.0, rel_tol=1e-5)


def test_pdist_forward_backward_and_edge_cases(device):
    for fn in (torch.pdist, F.pdist):
        pts = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0]], device=device, requires_grad=True)
        pd0 = fn(pts, p=0)
        assert pd0.cpu().tolist() == [1.0, 2.0, 1.0]
        pd0.sum().backward()
        assert pts.grad is not None
        assert pts.grad.cpu().tolist() == [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]

        # Duplicate rows must produce finite zero gradients for p=2 and p=0.5
        for p_val in (2.0, 0.5):
            dup = torch.tensor([[1.0, 2.0], [1.0, 2.0], [4.0, 6.0]], device=device, requires_grad=True)
            res = fn(dup, p=p_val)
            res.sum().backward()
            assert torch.isfinite(dup.grad).all().item()

        # Zero features
        zf = torch.empty((3, 0), device=device, requires_grad=True)
        zf_out = fn(zf, p=2.0)
        assert tuple(zf_out.shape) == (3,)
        assert zf_out.cpu().tolist() == [0.0, 0.0, 0.0]
        zf_out.sum().backward()
        assert tuple(zf.grad.shape) == (3, 0)

        # Single row
        one = torch.tensor([[1.0, 2.0]], device=device, requires_grad=True)
        one_out = fn(one, p=2.0)
        assert tuple(one_out.shape) == (0,)
        one_out.sum().backward()
        assert one.grad.cpu().tolist() == [[0.0, 0.0]]

        with pytest.raises(RuntimeError):
            fn(torch.ones(3, device=device))
        with pytest.raises(RuntimeError):
            fn(torch.ones(2, 3, device=device), p=-1.0)
        with pytest.raises(RuntimeError):
            fn(torch.ones(2, 3, device=device), p=float("nan"))


def test_cumprod_isin_empty_clamp_hstack_block_diag(device):
    cp = torch.cumprod(torch.tensor([1.5, 1.5], device=device), dim=0, dtype=torch.int64)
    assert cp.cpu().tolist() == [1, 1]

    el = torch.tensor([1, 4], device=device)
    cand = torch.tensor([[4, 5], [1, 2]], device=device)
    ins = torch.isin(el, cand)
    assert tuple(ins.shape) == (2,)
    assert ins.cpu().tolist() == [True, True]

    # Empty clamp preserves autograd edges and Torch result_type (float32 + int64 -> float32)
    x_empty = torch.empty((0, 1), dtype=torch.float32, device=device, requires_grad=True)
    min_b = torch.ones((1, 3), dtype=torch.float32, device=device, requires_grad=True)
    cl = torch.clamp(x_empty, min=min_b)
    assert tuple(cl.shape) == (0, 3)
    assert cl.device.type == device
    cl.sum().backward()
    assert x_empty.grad is not None and tuple(x_empty.grad.shape) == (0, 1)
    assert min_b.grad is not None and tuple(min_b.grad.shape) == (1, 3)
    assert min_b.grad.cpu().tolist() == [[0.0, 0.0, 0.0]]

    cl_mix_empty = torch.clamp(
        torch.empty((0, 1), dtype=torch.float32, device=device),
        min=torch.ones((1, 3), dtype=torch.int64, device=device),
    )
    cl_mix_nonempty = torch.clamp(
        torch.ones((2, 1), dtype=torch.float32, device=device),
        min=torch.ones((1, 3), dtype=torch.int64, device=device),
    )
    assert cl_mix_empty.dtype == torch.float32
    assert cl_mix_nonempty.dtype == torch.float32

    x_same = torch.empty((0, 3), device=device, requires_grad=True)
    min_same = torch.empty((0, 3), device=device, requires_grad=True)
    max_same = torch.empty((0, 3), device=device, requires_grad=True)
    cl_same = torch.clamp(x_same, min=min_same, max=max_same)
    assert tuple(cl_same.shape) == (0, 3)
    cl_same.sum().backward()
    assert x_same.grad is not None and tuple(x_same.grad.shape) == (0, 3)
    assert min_same.grad is not None and tuple(min_same.grad.shape) == (0, 3)
    assert max_same.grad is not None and tuple(max_same.grad.shape) == (0, 3)

    # hstack: first tensor selects axis (0 if 1D else 1), pre-casts to Torch result_type,
    # and preserves zero-grad anchor for empty 1D inputs
    hs_axis0 = torch.hstack((
        torch.empty(0, device=device),
        torch.ones(2, 3, device=device),
        torch.ones(2, 3, device=device) * 2,
    ))
    assert tuple(hs_axis0.shape) == (4, 3)
    hs_axis1 = torch.hstack((
        torch.ones(2, 3, device=device),
        torch.empty(0, device=device),
        torch.ones(2, 3, device=device) * 2,
    ))
    assert tuple(hs_axis1.shape) == (2, 6)

    hs_empty = torch.empty(0, dtype=torch.float64, device=device, requires_grad=True)
    hs_dense = torch.ones(2, 3, dtype=torch.float32, device=device, requires_grad=True)
    hs = torch.hstack((hs_empty, hs_dense))
    assert tuple(hs.shape) == (2, 3) and hs.dtype == torch.float64
    hs.sum().backward()
    assert hs_empty.grad is not None and tuple(hs_empty.grad.shape) == (0,)
    assert hs_dense.grad is not None and tuple(hs_dense.grad.shape) == (2, 3)

    # Pre-concat cast preserves wide int64 precision across int32 + int64 inputs
    hs_i64 = torch.hstack((
        torch.empty(0, dtype=torch.int64, device=device),
        torch.tensor([[1]], dtype=torch.int32, device=device),
        torch.tensor([[2]], dtype=torch.int32, device=device),
    ))
    assert hs_i64.dtype == torch.int64 and tuple(hs_i64.shape) == (2, 1)

    # All-empty (0,) + (0,) and 2-D 0-length-along-concat-axis preserve autograd edges
    e1 = torch.empty((0,), dtype=torch.float32, device=device, requires_grad=True)
    e2 = torch.empty((0,), dtype=torch.float32, device=device, requires_grad=True)
    hs_all_empty = torch.hstack((e1, e2))
    assert tuple(hs_all_empty.shape) == (0,)
    hs_all_empty.sum().backward()
    assert e1.grad is not None and tuple(e1.grad.shape) == (0,)
    assert e2.grad is not None and tuple(e2.grad.shape) == (0,)

    m_empty = torch.empty((2, 0), dtype=torch.float32, device=device, requires_grad=True)
    m_dense = torch.ones((2, 3), dtype=torch.float32, device=device, requires_grad=True)
    hs_2d_mix = torch.hstack((m_empty, m_dense))
    assert tuple(hs_2d_mix.shape) == (2, 3)
    hs_2d_mix.sum().backward()
    assert m_empty.grad is not None and tuple(m_empty.grad.shape) == (2, 0)
    assert m_dense.grad is not None and m_dense.grad.cpu().tolist() == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]

    m_e1 = torch.empty((2, 0), dtype=torch.float32, device=device, requires_grad=True)
    m_e2 = torch.empty((2, 0), dtype=torch.float32, device=device, requires_grad=True)
    hs_2d_empty = torch.hstack((m_e1, m_e2))
    assert tuple(hs_2d_empty.shape) == (2, 0)
    hs_2d_empty.sum().backward()
    assert m_e1.grad is not None and tuple(m_e1.grad.shape) == (2, 0)
    assert m_e2.grad is not None and tuple(m_e2.grad.shape) == (2, 0)

    if device == "cuda":
        with pytest.raises(RuntimeError):
            torch.hstack((torch.empty(0, device="cpu"), torch.ones(2, 3, device="cuda")))

    bd = torch.block_diag(
        torch.empty((0, 1), dtype=torch.int32, device=device),
        torch.empty((0, 2), dtype=torch.float64, device=device),
    )
    assert tuple(bd.shape) == (0, 3)
    assert bd.dtype == torch.float64


def test_searchsorted_bucketize_unique_and_scalar_ordering(device):
    from jittor.ops.search import _BACKEND_SEARCHSORTED, _searchsorted_acl

    # Explicitly assert CUDA fast path vs JIT path dispatch
    probe_f32_b = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32, device=device)
    probe_f32_k = torch.tensor([float("nan"), 0.5], dtype=torch.float32, device=device)
    probe_f64_b = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64, device=device)
    probe_f64_k = torch.tensor([float("nan"), 0.5], dtype=torch.float64, device=device)
    fast_f32 = _BACKEND_SEARCHSORTED(probe_f32_b, probe_f32_k, False, False)
    fast_f64 = _BACKEND_SEARCHSORTED(probe_f64_b, probe_f64_k, False, False)
    if device == "cuda":
        assert fast_f32 is not None and fast_f32.cpu().tolist() == [3, 1]
        assert fast_f64 is None  # float64 routes to JIT kernel
    else:
        assert fast_f32 is None and fast_f64 is None

    # Directly verify ACL binary-search helper matches PyTorch on boundaries containing NaN
    acl_b = torch.tensor([0.0, float("nan"), 2.0], dtype=torch.float32, device=device)
    acl_q = torch.tensor([float("nan"), -1.0, 0.0, 1.0, 2.0, 3.0], dtype=torch.float32, device=device)
    assert _searchsorted_acl.__wrapped__(acl_b, acl_q, False, "int64", None).cpu().tolist() == [3, 2, 2, 2, 2, 3]
    assert _searchsorted_acl.__wrapped__(acl_b, acl_q, True, "int64", None).cpu().tolist() == [3, 2, 2, 2, 3, 3]

    # Empty boundaries on float32, float64 (JIT), bfloat16, int64
    for dt in (torch.float32, torch.float64, torch.bfloat16, torch.int64):
        empty_b = torch.empty(0, dtype=dt, device=device)
        q = torch.tensor([1, 2], dtype=dt, device=device)
        res = torch.searchsorted(empty_b, q)
        assert tuple(res.shape) == (2,)
        assert res.dtype == torch.int64
        assert res.device.type == device
        assert res.cpu().tolist() == [0, 0]

        res_i32 = torch.searchsorted(empty_b, q, out_int32=True)
        assert res_i32.dtype == torch.int32
        assert res_i32.cpu().tolist() == [0, 0]

        out_buf = torch.full((1,), -5, dtype=torch.int64, device=device)
        ret_out = torch.searchsorted(empty_b, q, out=out_buf)
        assert ret_out is out_buf
        assert tuple(out_buf.shape) == (2,)
        assert out_buf.cpu().tolist() == [0, 0]

    # 2D empty boundaries (2, 0) with non-empty query (2, 3)
    b2_empty = torch.empty((2, 0), dtype=torch.float64, device=device)
    q2 = torch.ones((2, 3), dtype=torch.float64, device=device)
    r2 = torch.searchsorted(b2_empty, q2)
    assert tuple(r2.shape) == (2, 3)
    assert r2.device.type == device
    assert r2.cpu().tolist() == [[0, 0, 0], [0, 0, 0]]

    # Torch result_type promotion: int64 + float32 compares in float32 (16777217 -> 16777216.0f)
    big_b = torch.tensor([16777216, 16777217], dtype=torch.int64, device=device)
    big_q = torch.tensor([16777216.0], dtype=torch.float32, device=device)
    assert torch.searchsorted(big_b, big_q, right=True).cpu().tolist() == [2]
    assert torch.bucketize(big_q, big_b, right=True).cpu().tolist() == [2]

    int_bounds = torch.tensor([0, 1, 2], dtype=torch.int64, device=device)
    assert torch.searchsorted(int_bounds, 0.5).item() == 1
    assert torch.searchsorted(int_bounds, torch.tensor([0.5, 1.5], dtype=torch.float32, device=device)).cpu().tolist() == [1, 2]
    assert torch.bucketize(0.5, int_bounds).item() == 1
    assert torch.bucketize(torch.tensor([0.5, 1.5], dtype=torch.float32, device=device), int_bounds).cpu().tolist() == [1, 2]

    # NaN in query and in boundaries across CUDA fast (fp16/bf16/fp32) & float64 JIT
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        bounds = torch.tensor([0.0, 1.0, 2.0], device=device, dtype=dtype)
        keys = torch.tensor([float("nan"), 0.5], device=device, dtype=dtype)
        assert torch.searchsorted(bounds, keys).cpu().tolist() == [3, 1]
        assert torch.searchsorted(bounds, keys, right=True).cpu().tolist() == [3, 1]
        assert torch.bucketize(keys, bounds).cpu().tolist() == [3, 1]
        assert torch.bucketize(keys, bounds, right=True).cpu().tolist() == [3, 1]

        b_nan = torch.tensor([0.0, float("nan"), 2.0], device=device, dtype=dtype)
        q_nan = torch.tensor([float("nan"), -1.0, 0.0, 1.0, 2.0, 3.0], device=device, dtype=dtype)
        assert torch.searchsorted(b_nan, q_nan, right=False).cpu().tolist() == [3, 2, 2, 2, 2, 3]
        assert torch.searchsorted(b_nan, q_nan, right=True).cpu().tolist() == [3, 2, 2, 2, 3, 3]
        assert torch.bucketize(q_nan, b_nan, right=False).cpu().tolist() == [3, 2, 2, 2, 2, 3]
        assert torch.bucketize(q_nan, b_nan, right=True).cpu().tolist() == [3, 2, 2, 2, 3, 3]

    # Scalar query & bucketize out validation / resizing
    bounds = torch.tensor([0.0, 1.0, 2.0], device=device)
    s_out = torch.tensor(-1, dtype=torch.int64, device=device)
    s_res = torch.searchsorted(bounds, 0.5, out=s_out)
    assert s_res is s_out
    assert tuple(s_res.shape) == ()
    assert s_res.dtype == torch.int64
    assert s_res.device.type == device
    assert s_res.item() == 1

    b_res = torch.bucketize(0.5, bounds)
    assert tuple(b_res.shape) == () and b_res.dtype == torch.int64 and b_res.device.type == device
    assert b_res.item() == 1

    b_keys = torch.tensor([-1.0, 0.5, 2.0], device=device)
    for as_i32 in (False, True):
        dt = torch.int32 if as_i32 else torch.int64
        buf = torch.empty((0,), device=device, dtype=dt)
        ans = torch.bucketize(b_keys, bounds, out_int32=as_i32, out=buf)
        assert ans is buf
        assert buf.dtype == dt and tuple(buf.shape) == (3,)
        assert buf.cpu().tolist() == [0, 1, 2]
        wrong_dt = torch.int64 if as_i32 else torch.int32
        with pytest.raises(RuntimeError):
            torch.bucketize(b_keys, bounds, out_int32=as_i32, out=torch.empty((3,), device=device, dtype=wrong_dt))

    # unique_consecutive inverse shape & Tensor.unique int64 indices/counts
    _, inv = torch.unique_consecutive(torch.tensor([[1, 1], [2, 2]], device=device), return_inverse=True)
    assert tuple(inv.shape) == (2, 2)
    assert inv.cpu().tolist() == [[0, 0], [1, 1]]

    _, u_inv, u_cnt = torch.tensor([3, 3, 1], device=device).unique(return_inverse=True, return_counts=True)
    assert u_inv.dtype == torch.int64 and u_cnt.dtype == torch.int64

    # Scalar scans and ordering + out dtype/device validation before resize
    s = torch.tensor(7.0, device=device)
    cs = torch.cumsum(s, dim=0)
    assert tuple(cs.shape) == () and math.isclose(float(cs.item()), 7.0, abs_tol=1e-5)

    so = torch.sort(s)
    assert tuple(so.values.shape) == () and tuple(so.indices.shape) == () and int(so.indices.item()) == 0
    ao = torch.argsort(s)
    assert tuple(ao.shape) == () and int(ao.item()) == 0

    for k in (0, 1):
        tk = torch.topk(s, k)
        assert tuple(tk.values.shape) == () and tuple(tk.indices.shape) == ()
        assert math.isclose(float(tk.values.item()), 7.0, abs_tol=1e-5)
        assert int(tk.indices.item()) == 0
        assert tk.indices.device.type == device
    out_v = torch.empty((2,), device=device)
    out_i = torch.empty((2,), dtype=torch.int64, device=device)
    tk_out = torch.topk(s, 1, out=(out_v, out_i))
    assert tk_out.values is out_v and tk_out.indices is out_i
    assert tuple(out_v.shape) == () and tuple(out_i.shape) == ()
    with pytest.raises(IndexError):
        torch.topk(s, 1, dim=1)
    with pytest.raises(RuntimeError):
        torch.topk(s, 2)

    # Empty & non-empty topk out-of-range k, type validation, and autograd chain
    empty_2d = torch.zeros((0, 4), device=device, requires_grad=True)
    tk_e = torch.topk(empty_2d, 2, dim=-1)
    assert tuple(tk_e.values.shape) == (0, 2) and tuple(tk_e.indices.shape) == (0, 2)
    assert tk_e.values.requires_grad
    g_empty, = torch.autograd.grad(tk_e.values.sum(), empty_2d)
    assert tuple(g_empty.shape) == (0, 4)

    x_zero_k = torch.ones((3, 4), device=device, requires_grad=True)
    tk_zero_k = torch.topk(x_zero_k, 0, dim=-1)
    assert tuple(tk_zero_k.values.shape) == (3, 0) and tk_zero_k.values.requires_grad
    g_zero_k, = torch.autograd.grad(tk_zero_k.values.sum(), x_zero_k)
    assert tuple(g_zero_k.shape) == (3, 4)
    assert g_zero_k.detach().cpu().tolist() == [[0.0] * 4] * 3

    with pytest.raises(RuntimeError, match="selected index k out of range"):
        torch.topk(empty_2d, 5, dim=-1)
    with pytest.raises(RuntimeError, match="selected index k out of range"):
        torch.topk(empty_2d, -1, dim=-1)
    with pytest.raises(RuntimeError, match="selected index k out of range"):
        torch.topk(torch.ones((3, 4), device=device), 5, dim=-1)
    for bad_k in (True, 1.9, "1"):
        with pytest.raises(TypeError):
            torch.topk(torch.ones((3, 4), device=device), bad_k)

    # 0-D softmax & log_softmax forward and backward parity with PyTorch
    s_grad = torch.tensor(2.0, device=device, requires_grad=True)
    sm = F.softmax(s_grad, dim=0)
    lsm = F.log_softmax(s_grad, dim=0)
    assert tuple(sm.shape) == () and math.isclose(float(sm.item()), 1.0, abs_tol=1e-6)
    assert tuple(lsm.shape) == () and math.isclose(float(lsm.item()), 0.0, abs_tol=1e-6)
    gs, = torch.autograd.grad(sm, s_grad, retain_graph=True)
    gls, = torch.autograd.grad(lsm, s_grad)
    assert math.isclose(float(gs.item()), 0.0, abs_tol=1e-6)
    assert math.isclose(float(gls.item()), 0.0, abs_tol=1e-6)
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        sb = torch.tensor(bad_val, device=device, requires_grad=True)
        sm_b = F.softmax(sb, dim=0)
        lsm_b = F.log_softmax(sb, dim=0)
        assert math.isnan(float(sm_b.item()))
        assert math.isnan(float(lsm_b.item()))
        gs_b, = torch.autograd.grad(sm_b, sb, retain_graph=True)
        gls_b, = torch.autograd.grad(lsm_b, sb)
        assert math.isnan(float(gs_b.item()))
        assert math.isnan(float(gls_b.item()))

    # Sequential slicing returns a callable Sequential and missing string keys raise KeyError
    from collections import OrderedDict
    seq = nn.Sequential(OrderedDict([
        ("a", nn.Linear(4, 4).to(device)),
        ("b", nn.ReLU()),
        ("c", nn.Linear(4, 2).to(device)),
    ]))
    sub = seq[:2]
    assert isinstance(sub, nn.Sequential)
    x_seq = torch.randn((3, 4), device=device)
    assert tuple(sub(x_seq).shape) == (3, 4)
    with pytest.raises(KeyError):
        _ = seq["missing"]

    # Ordering out validation rejects wrong index dtype without mutating values buffer
    bad_v = torch.full((2,), -9.0, dtype=torch.float32, device=device)
    bad_i = torch.empty((2,), dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError):
        torch.sort(s, out=(bad_v, bad_i))
    assert tuple(bad_v.shape) == (2,)
    with pytest.raises(RuntimeError):
        torch.topk(s, 1, out=(bad_v, bad_i))
    assert tuple(bad_v.shape) == (2,)
    with pytest.raises(RuntimeError):
        torch.median(s, dim=0, out=(bad_v, bad_i))
    assert tuple(bad_v.shape) == (2,)
    if device == "cuda":
        with pytest.raises(RuntimeError):
            torch.topk(s, 1, out=(torch.empty((), device="cpu"), torch.empty((), dtype=torch.int64, device="cuda")))

    for d in (0, -1):
        md_v = torch.empty((2,), device=device)
        md_i = torch.empty((2,), dtype=torch.int64, device=device)
        md = torch.median(s, dim=d, out=(md_v, md_i))
        assert md.values is md_v and md.indices is md_i
        assert tuple(md_v.shape) == () and tuple(md_i.shape) == () and int(md_i.item()) == 0


def test_nn_layers_padding_and_losses(device):
    bil = nn.Bilinear(4, 5, 2).to(device)
    out = bil(torch.ones(2, 3, 4, device=device), torch.ones(2, 3, 5, device=device))
    assert tuple(out.shape) == (2, 3, 2)

    px = torch.tensor([[[1.0, 2.0, 3.0, 4.0, 5.0]]], device=device)
    pout = nn.AdaptiveAvgPool1d(3)(px).cpu().tolist()
    assert pout == [[[1.5, 3.0, 4.5]]]

    # InstanceNorm2d running stats, eval numerics, and gradients
    inorm = nn.InstanceNorm2d(2, eps=1e-5, momentum=0.5, affine=True, track_running_stats=True).to(device)
    inorm.train()
    x_tr = torch.tensor(
        [[[[1.0, 3.0], [5.0, 7.0]], [[2.0, 4.0], [6.0, 8.0]]]],
        device=device,
        requires_grad=True,
    )
    y_tr = inorm(x_tr)
    assert tuple(y_tr.shape) == (1, 2, 2, 2)
    y_tr.pow(2).sum().backward()
    assert x_tr.grad is not None and torch.isfinite(x_tr.grad).all().item()
    assert inorm.weight.grad is not None and torch.isfinite(inorm.weight.grad).all().item()
    assert inorm.bias.grad is not None and torch.isfinite(inorm.bias.grad).all().item()
    assert int(inorm.num_batches_tracked.item()) == 0
    rm = inorm.running_mean.cpu().tolist()
    rv = inorm.running_var.cpu().tolist()
    assert math.isclose(rm[0], 2.0, abs_tol=1e-4) and math.isclose(rm[1], 2.5, abs_tol=1e-4)
    expected_rv = 0.5 * 1.0 + 0.5 * (20.0 / 3.0)
    assert math.isclose(rv[0], expected_rv, abs_tol=1e-4) and math.isclose(rv[1], expected_rv, abs_tol=1e-4)

    inorm.eval()
    x_ev = torch.ones((1, 2, 2, 2), device=device, requires_grad=True)
    y_ev = inorm(x_ev)
    exp0 = (1.0 - rm[0]) / math.sqrt(rv[0] + 1e-5)
    exp1 = (1.0 - rm[1]) / math.sqrt(rv[1] + 1e-5)
    assert math.isclose(y_ev[0, 0, 0, 0].item(), exp0, abs_tol=1e-4)
    assert math.isclose(y_ev[0, 1, 0, 0].item(), exp1, abs_tol=1e-4)
    y_ev.sum().backward()
    assert x_ev.grad is not None and torch.isfinite(x_ev.grad).all().item()

    padded = F.pad(torch.tensor([[1.0, 2.0, 3.0]], device=device), (1, 1), mode="reflect", value=None)
    assert padded.cpu().tolist() == [[2.0, 1.0, 2.0, 3.0, 2.0]]

    seqs = [torch.tensor([11, 12], device=device), torch.tensor([21], device=device)]
    pseq = nn.utils.rnn.pad_sequence(seqs, batch_first=True)
    assert not pseq.is_floating_point() and pseq.dtype == torch.int64
    assert pseq.cpu().tolist() == [[11, 12], [21, 0]]

    lp = torch.tensor([0.25, 0.5, 0.25], device=device).log()
    nll = F.nll_loss(lp, torch.tensor(1, dtype=torch.long, device=device))
    assert math.isclose(float(nll.item()), -math.log(0.5), abs_tol=1e-5)

    # margin_ranking_loss: preserve NaN in forward AND tie gradient
    mx = torch.tensor([float("nan"), 1.0], device=device, requires_grad=True)
    ml = F.margin_ranking_loss(
        mx,
        torch.tensor([1.0, 1.0], device=device),
        torch.tensor([1.0, 1.0], device=device),
        reduction="none",
    )
    ml_vals = ml.cpu().tolist()
    assert math.isnan(ml_vals[0]) and ml_vals[1] == 0.0
    ml.sum().backward()
    assert math.isclose(float(mx.grad[1].item()), -1.0, abs_tol=1e-5)


def test_distributions_shapes_entropy_boundaries_and_grads(device):
    D = torch.distributions
    ind = D.Independent(
        D.Normal(torch.zeros(2, 3, device=device), torch.ones(2, 3, device=device)), 1
    )
    assert tuple(ind.batch_shape) == (2,) and tuple(ind.event_shape) == (3,)

    nent = D.Normal(torch.zeros(2, 3, device=device), torch.ones(1, device=device)).entropy()
    assert tuple(nent.shape) == (2, 3)

    gent = D.Geometric(probs=torch.tensor([0.25, 0.5], device=device)).entropy().cpu().tolist()
    assert math.isclose(gent[0], 2.24934, abs_tol=1e-3)
    assert math.isclose(gent[1], 1.38629, abs_tol=1e-3)

    # Beta/Gamma/Dirichlet endpoint forward AND interior parameter gradients at conc=1
    assert D.Beta(torch.tensor(1.0, device=device), torch.tensor(1.0, device=device)).log_prob(
        torch.tensor([0.0, 1.0], device=device)
    ).cpu().tolist() == [0.0, 0.0]
    a_p = torch.tensor(1.0, device=device, requires_grad=True)
    b_p = torch.tensor(1.0, device=device, requires_grad=True)
    D.Beta(a_p, b_p).log_prob(torch.tensor(0.25, device=device)).backward()
    assert math.isclose(a_p.grad.item(), math.log(0.25) + 1.0, abs_tol=1e-4)
    assert math.isclose(b_p.grad.item(), math.log(0.75) + 1.0, abs_tol=1e-4)

    assert D.Gamma(torch.tensor(1.0, device=device), torch.tensor(1.0, device=device)).log_prob(
        torch.tensor([0.0], device=device)
    ).cpu().tolist() == [0.0]
    c_p = torch.tensor(1.0, device=device, requires_grad=True)
    r_p = torch.tensor(1.0, device=device, requires_grad=True)
    D.Gamma(c_p, r_p).log_prob(torch.tensor(0.5, device=device)).backward()
    assert math.isclose(c_p.grad.item(), math.log(0.5) + 0.5772156649, abs_tol=1e-4)
    assert math.isclose(r_p.grad.item(), 0.5, abs_tol=1e-4)

    d_lp = D.Dirichlet(torch.tensor([1.0, 1.0], device=device)).log_prob(
        torch.tensor([0.0, 1.0], device=device)
    ).item()
    assert math.isclose(float(d_lp), 0.0, abs_tol=1e-5)
    d_p = torch.tensor([1.0, 1.0], device=device, requires_grad=True)
    D.Dirichlet(d_p).log_prob(torch.tensor([0.25, 0.75], device=device)).backward()
    assert math.isclose(d_p.grad[0].item(), math.log(0.25) + 1.0, abs_tol=1e-4)
    assert math.isclose(d_p.grad[1].item(), math.log(0.75) + 1.0, abs_tol=1e-4)

    # RelaxedBernoulli: upper bound < 1 AND small positive probs (< eps) keep value & grad
    rb_hi = D.RelaxedBernoulli(
        torch.tensor(1.0, device=device), logits=torch.tensor([1000.0], device=device)
    ).rsample((4,))
    assert bool((rb_hi < 1).all().item())

    small_logits = torch.tensor([-20.0], device=device, requires_grad=True)
    rb_lo = D.RelaxedBernoulli(torch.tensor(1.0, device=device), logits=small_logits).rsample((8,))
    assert bool((rb_lo > 0).all().item())
    assert bool((rb_lo < 1e-7).any().item())
    rb_lo.sum().backward()
    assert small_logits.grad is not None and math.isfinite(small_logits.grad.item())
    assert small_logits.grad.item() > 0.0

    p64 = torch.tensor([1e-9], dtype=torch.float64, device=device)
    bp = D.Binomial(total_count=1, probs=p64).log_prob(torch.ones_like(p64)).exp().item()
    assert bp < 1e-8 and math.isclose(bp * 1e9, 1.0, rel_tol=1e-3)


def test_torch_load_callable_map_location_storage_and_subset_list_index(device):
    # 1. Standalone 0-D scalar round-trip with callable map_location
    buf_sc = io.BytesIO()
    torch.save(torch.tensor(42.0, device=device), buf_sc)
    buf_sc.seek(0)
    sc_loaded = torch.load(
        buf_sc,
        map_location=lambda s, _: s.cuda() if device == "cuda" else s.cpu(),
        weights_only=True,
    )
    assert tuple(sc_loaded.shape) == ()
    assert sc_loaded.device.type == device
    assert math.isclose(sc_loaded.item(), 42.0, abs_tol=1e-5)

    # 2. Shared storage across plain views, repeated object references, zero-stride views,
    #    empty views (preserving stride & offset), and wrapper subclass inner tensors.
    base = torch.arange(6, dtype=torch.float32, device=device)
    zero_stride = base.as_strided((3, 2), (0, 1), 1)
    empty_view = base.as_strided((0, 3), (6, 1), 2)
    wrap = _SharedWrapperTensor(base[1:4])
    payload = {
        "full": base,
        "dup": base,
        "slice": base[1:4],
        "mat": base.reshape((2, 3)),
        "zero_stride": zero_stride,
        "empty_view": empty_view,
        "wrap": wrap,
        "wrap_dup": wrap,
    }
    buf = io.BytesIO()
    torch.save(payload, buf)
    buf.seek(0)
    seen = []

    def relocate(storage, location):
        seen.append((storage.nbytes(), storage.device.type, location))
        return storage.cuda() if device == "cuda" else storage.cpu()

    with torch.serialization.safe_globals([_SharedWrapperTensor]):
        loaded = torch.load(buf, map_location=relocate, weights_only=True)
    assert len(seen) == 1
    assert seen[0][0] == 24
    assert seen[0][1] == "cpu"
    assert seen[0][2].startswith("cuda" if device == "cuda" else "cpu")

    assert loaded["full"] is loaded["dup"]
    assert loaded["wrap"] is loaded["wrap_dup"]
    assert loaded["full"].device.type == device
    assert loaded["slice"].device.type == device
    assert loaded["mat"].device.type == device
    assert loaded["wrap"].inner.device.type == device
    assert tuple(loaded["full"].shape) == (6,)
    assert tuple(loaded["slice"].shape) == (3,)
    assert tuple(loaded["mat"].shape) == (2, 3)
    assert loaded["mat"].dtype == torch.float32
    assert loaded["slice"].cpu().tolist() == [1.0, 2.0, 3.0]
    assert loaded["mat"].cpu().tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]

    # Zero-stride view preserves zero stride, values, and shared allocation
    assert tuple(loaded["zero_stride"].shape) == (3, 2)
    assert tuple(loaded["zero_stride"].stride()) == (0, 1)
    assert loaded["zero_stride"].cpu().tolist() == [[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]]

    # Empty view preserves shape, stride, and storage_offset
    assert tuple(loaded["empty_view"].shape) == (0, 3)
    assert tuple(loaded["empty_view"].stride()) == (6, 1)
    assert int(loaded["empty_view"].storage_offset()) == 2

    # Shared underlying storage allocation across all views and wrapper inner tensor
    base_ptr = loaded["full"].untyped_storage().data_ptr()
    assert loaded["slice"].untyped_storage().data_ptr() == base_ptr
    assert loaded["mat"].untyped_storage().data_ptr() == base_ptr
    assert loaded["zero_stride"].untyped_storage().data_ptr() == base_ptr
    assert loaded["wrap"].inner.untyped_storage().data_ptr() == base_ptr

    # 3. Transposed carrier storage returned from map_location preserves physical byte order
    mat_orig = torch.arange(6, dtype=torch.float32, device=device).reshape((2, 3))
    buf_tr = io.BytesIO()
    torch.save(mat_orig, buf_tr)
    buf_tr.seek(0)
    carrier = torch.arange(6, dtype=torch.float32, device=device).reshape((2, 3))
    carrier_t = carrier.t()

    rebuilt_tr = torch.load(
        buf_tr,
        map_location=lambda _s, _l: carrier_t.untyped_storage(),
        weights_only=True,
    )
    assert tuple(rebuilt_tr.shape) == (2, 3)
    assert rebuilt_tr.dtype == torch.float32
    assert rebuilt_tr.device.type == device
    assert rebuilt_tr.cpu().tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert rebuilt_tr.untyped_storage().data_ptr() == carrier.untyped_storage().data_ptr()

    # 4. Returning a uint8 byte storage rebuilds original tensor shape & dtype
    buf2 = io.BytesIO()
    torch.save(mat_orig, buf2)
    buf2.seek(0)

    def relocate_flat_bytes(storage, location):
        flat_u8 = storage._var.reshape((-1,)).view(torch.uint8)
        target_u8 = flat_u8.cuda() if device == "cuda" else flat_u8.cpu()
        return target_u8.untyped_storage()

    rebuilt = torch.load(buf2, map_location=relocate_flat_bytes, weights_only=True)
    assert tuple(rebuilt.shape) == (2, 3)
    assert rebuilt.dtype == torch.float32
    assert rebuilt.device.type == device
    assert rebuilt.cpu().tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]

    # 5. Single-occurrence empty view preserves full underlying storage nbytes, stride, offset
    buf_single = io.BytesIO()
    torch.save(base.as_strided((0, 3), (6, 1), 2), buf_single)
    buf_single.seek(0)
    single_seen = []

    def relocate_single(storage, location):
        single_seen.append(storage.nbytes())
        return storage.cuda() if device == "cuda" else storage.cpu()

    single_loaded = torch.load(buf_single, map_location=relocate_single, weights_only=True)
    assert single_seen == [24]
    assert tuple(single_loaded.shape) == (0, 3)
    assert tuple(single_loaded.stride()) == (6, 1)
    assert int(single_loaded.storage_offset()) == 2

    # 6. Non-contiguous strided slice + its zero-stride expand stay real shared views (no copy)
    base12 = torch.arange(12, dtype=torch.float32, device=device)
    sub12 = base12.reshape((3, 4))[:, 1:3]
    exp12 = sub12.unsqueeze(0).expand(2, 3, 2)
    buf12 = io.BytesIO()
    torch.save({"base": base12, "sub": sub12, "exp": exp12}, buf12)
    buf12.seek(0)
    loaded12 = torch.load(
        buf12,
        map_location=lambda s, _: s.cuda() if device == "cuda" else s.cpu(),
        weights_only=True,
    )
    assert loaded12["sub"].cpu().tolist() == [[1.0, 2.0], [5.0, 6.0], [9.0, 10.0]]
    assert tuple(loaded12["sub"].stride()) == (4, 1)
    assert int(loaded12["sub"].storage_offset()) == 1
    assert tuple(loaded12["exp"].stride()) == (0, 4, 1)
    assert loaded12["sub"].untyped_storage().data_ptr() == loaded12["base"].untyped_storage().data_ptr()
    assert loaded12["exp"].untyped_storage().data_ptr() == loaded12["base"].untyped_storage().data_ptr()
    # Mutate base in place -> visible through both strided slice and zero-stride expand
    loaded12["base"][5] = 999.0
    assert loaded12["sub"][1, 0].item() == 999.0
    assert loaded12["exp"][0, 1, 0].item() == 999.0
    assert loaded12["exp"][1, 1, 0].item() == 999.0

    # 7. String & dict map_location preserve wrapper inner identity with outer tensor
    v_shared = torch.arange(4, dtype=torch.float32, device=device)
    buf_w = io.BytesIO()
    torch.save({"v": v_shared, "w": _SharedWrapperTensor(v_shared)}, buf_w)
    for ml in ("cpu", {str(v_shared.device): "cpu"}):
        buf_w.seek(0)
        with torch.serialization.safe_globals([_SharedWrapperTensor]):
            lw = torch.load(buf_w, map_location=ml, weights_only=True)
        assert lw["w"].inner is lw["v"]
        assert lw["v"].device.type == "cpu"

    # 8. Non-divisible strided slices ((6, 4) and large outer step (54, 4)) preserve shared allocation
    base_step = torch.arange(12, dtype=torch.float32, device=device)
    sub_step = base_step.reshape((2, 6))[:, 1::4]
    buf_step = io.BytesIO()
    torch.save({"base": base_step, "sub": sub_step}, buf_step)
    buf_step.seek(0)
    loaded_step = torch.load(
        buf_step,
        map_location=lambda s, _: s.cuda() if device == "cuda" else s.cpu(),
        weights_only=True,
    )
    assert loaded_step["sub"].cpu().tolist() == [[1.0, 5.0], [7.0, 11.0]]
    assert tuple(loaded_step["sub"].stride()) == (6, 4)
    assert int(loaded_step["sub"].storage_offset()) == 1
    assert loaded_step["sub"].untyped_storage().data_ptr() == loaded_step["base"].untyped_storage().data_ptr()
    loaded_step["base"][5] = 555.0
    assert loaded_step["sub"][0, 1].item() == 555.0
    loaded_step["sub"][1, 0] = 777.0
    assert loaded_step["base"][7].item() == 777.0

    # Large outer step > 8: stride (54, 4), offset 1 on len 60 (grid row width 6, steps (9, 4))
    base60 = torch.arange(60, dtype=torch.float32, device=device)
    sub60 = base60.reshape((10, 6))[::9, 1::4]
    buf60 = io.BytesIO()
    torch.save({"base": base60, "sub": sub60}, buf60)
    buf60.seek(0)
    loaded60 = torch.load(
        buf60,
        map_location=lambda s, _: s.cuda() if device == "cuda" else s.cpu(),
        weights_only=True,
    )
    assert loaded60["sub"].cpu().tolist() == [[1.0, 5.0], [55.0, 59.0]]
    assert tuple(loaded60["sub"].stride()) == (54, 4)
    assert int(loaded60["sub"].storage_offset()) == 1
    assert loaded60["sub"].untyped_storage().data_ptr() == loaded60["base"].untyped_storage().data_ptr()
    loaded60["base"][55] = 888.0
    assert loaded60["sub"][1, 0].item() == 888.0
    loaded60["sub"][1, 0] = 999.0
    assert loaded60["base"][55].item() == 999.0

    # High-rank stepped slice (7-D, stride (360, ..., 360, 240)): GCD-pruned DP finds g=(120,)*7
    base361 = torch.arange(361, dtype=torch.float32, device=device)
    sub361 = base361[::120].view(4, 1, 1, 1, 1, 1, 1)[::3, ::3, ::3, ::3, ::3, ::3, ::2]
    buf361 = io.BytesIO()
    torch.save({"base": base361, "sub": sub361}, buf361)
    buf361.seek(0)
    loaded361 = torch.load(
        buf361,
        map_location=lambda s, _: s.cuda() if device == "cuda" else s.cpu(),
        weights_only=True,
    )
    assert tuple(loaded361["sub"].shape) == (2, 1, 1, 1, 1, 1, 1)
    assert tuple(loaded361["sub"].stride()) == (360, 360, 360, 360, 360, 360, 240)
    assert int(loaded361["sub"].storage_offset()) == 0
    assert loaded361["sub"].untyped_storage().data_ptr() == loaded361["base"].untyped_storage().data_ptr()
    loaded361["base"][360] = 1234.0
    assert loaded361["sub"][1, 0, 0, 0, 0, 0, 0].item() == 1234.0
    loaded361["sub"][1, 0, 0, 0, 0, 0, 0] = 4321.0
    assert loaded361["base"][360].item() == 4321.0

    # 9. Dtype-reinterpreted single view (float32 -> uint8) round-trips with and without map_location
    f32_one = torch.tensor([1.0], dtype=torch.float32, device=device)
    u8_view = f32_one.view(torch.uint8)
    expected_u8 = [0, 0, 128, 63]
    buf_u8 = io.BytesIO()
    torch.save(u8_view, buf_u8)
    for ml in (None, "cpu", lambda s, _: s.cuda() if device == "cuda" else s.cpu()):
        buf_u8.seek(0)
        loaded_u8 = torch.load(buf_u8, map_location=ml, weights_only=True)
        assert loaded_u8.dtype == torch.uint8
        assert tuple(loaded_u8.shape) == (4,)
        assert tuple(loaded_u8.stride()) == (1,)
        assert int(loaded_u8.storage_offset()) == 0
        assert loaded_u8.cpu().tolist() == expected_u8
    buf_u8_pair = io.BytesIO()
    torch.save({"f32": f32_one, "u8": u8_view}, buf_u8_pair)
    buf_u8_pair.seek(0)
    loaded_u8_pair = torch.load(
        buf_u8_pair,
        map_location=lambda s, _: s.cuda() if device == "cuda" else s.cpu(),
        weights_only=True,
    )
    assert loaded_u8_pair["u8"].cpu().tolist() == expected_u8
    assert loaded_u8_pair["u8"].untyped_storage().data_ptr() == loaded_u8_pair["f32"].untyped_storage().data_ptr()

    # 10. map_location="meta" on a saved view returns meta tensor with shape/stride/offset & memo
    sl_meta = torch.arange(4, device=device)[1:3]
    buf_meta_single = io.BytesIO()
    torch.save(sl_meta, buf_meta_single)
    for ml in ("meta", {str(sl_meta.device): "meta"}):
        buf_meta_single.seek(0)
        loaded_meta = torch.load(buf_meta_single, map_location=ml, weights_only=True)
        assert loaded_meta.device.type == "meta"
        assert tuple(loaded_meta.shape) == (2,)
        assert tuple(loaded_meta.stride()) == (1,)
        assert int(loaded_meta.storage_offset()) == 1
    buf_meta_dup = io.BytesIO()
    torch.save({"a": sl_meta, "b": sl_meta}, buf_meta_dup)
    buf_meta_dup.seek(0)
    loaded_meta_dup = torch.load(buf_meta_dup, map_location="meta", weights_only=True)
    assert loaded_meta_dup["a"] is loaded_meta_dup["b"]
    assert loaded_meta_dup["a"].device.type == "meta"
    assert int(loaded_meta_dup["a"].storage_offset()) == 1

    # 11. Nonzero-offset live carrier after .data replacement round-trips from allocation origin 0
    base_d = torch.arange(6, dtype=torch.float32, device=device)
    carrier_d = base_d[1:5]
    sub_pre_d = carrier_d[1:2]
    base_d.data = torch.full((6,), 9.0, dtype=torch.float32, device=device)
    sub_post_d = carrier_d[1:2]

    # _Storage.cpu() / .to() preserve full flat storage from offset 0 (all 6 floats = 24 bytes)
    for moved_st in (carrier_d.untyped_storage().cpu(), carrier_d.untyped_storage().to("cpu")):
        assert moved_st.device.type == "cpu"
        assert moved_st.nbytes() == 24
        assert moved_st._var.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]

    # Saving carrier alone and subviews alone
    for single_t, exp_vals, exp_off in (
        (carrier_d, [1.0, 2.0, 3.0, 4.0], 1),
        (sub_pre_d, [2.0], 2),
        (sub_post_d, [2.0], 2),
    ):
        buf_s = io.BytesIO()
        torch.save(single_t, buf_s)
        for ml in (None, "cpu", lambda s, _: s.cuda() if device == "cuda" else s.cpu()):
            buf_s.seek(0)
            loaded_s = torch.load(buf_s, map_location=ml, weights_only=True)
            assert loaded_s.cpu().tolist() == exp_vals
            assert int(loaded_s.storage_offset()) == exp_off

    # Saving base, carrier, and subviews together keeps carrier/sub shared & base independent
    buf_all_d = io.BytesIO()
    torch.save(
        {"base": base_d, "carrier": carrier_d, "sub_pre": sub_pre_d, "sub_post": sub_post_d},
        buf_all_d,
    )
    for ml in (None, "cpu", lambda s, _: s.cuda() if device == "cuda" else s.cpu()):
        buf_all_d.seek(0)
        ld = torch.load(buf_all_d, map_location=ml, weights_only=True)
        assert ld["base"].cpu().tolist() == [9.0] * 6
        assert ld["carrier"].cpu().tolist() == [1.0, 2.0, 3.0, 4.0]
        assert ld["sub_pre"].cpu().tolist() == [2.0]
        assert ld["sub_post"].cpu().tolist() == [2.0]
        assert int(ld["carrier"].storage_offset()) == 1
        assert int(ld["sub_pre"].storage_offset()) == 2
        assert int(ld["sub_post"].storage_offset()) == 2
        c_ptr = ld["carrier"].untyped_storage().data_ptr()
        assert ld["sub_pre"].untyped_storage().data_ptr() == c_ptr
        assert ld["sub_post"].untyped_storage().data_ptr() == c_ptr
        assert ld["base"].untyped_storage().data_ptr() != c_ptr
        ld["carrier"][1] = 123.0
        assert ld["sub_pre"][0].item() == 123.0
        assert ld["sub_post"][0].item() == 123.0
        assert ld["base"].cpu().tolist() == [9.0] * 6
        ld["sub_pre"][0] = 321.0
        assert ld["carrier"][1].item() == 321.0
        assert ld["sub_post"][0].item() == 321.0

    # 12. Materialized logical transpose view (non-physical) keeps its own transposed values
    root_lt = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    with jt.flag_scope(transpose_storage_view=0):
        t_lt = jt.transpose(root_lt, (1, 0))
    buf_lt_one = io.BytesIO()
    torch.save(t_lt, buf_lt_one)
    for ml in (None, "cpu", lambda s, _: s.cuda() if device == "cuda" else s.cpu()):
        buf_lt_one.seek(0)
        loaded_lt = torch.load(buf_lt_one, map_location=ml, weights_only=True)
        assert loaded_lt.cpu().tolist() == [[1.0, 3.0], [2.0, 4.0]]
    buf_lt_pair = io.BytesIO()
    torch.save({"root": root_lt, "t": t_lt}, buf_lt_pair)
    for ml in (None, "cpu", lambda s, _: s.cuda() if device == "cuda" else s.cpu()):
        buf_lt_pair.seek(0)
        loaded_lt_pair = torch.load(buf_lt_pair, map_location=ml, weights_only=True)
        assert loaded_lt_pair["root"].cpu().tolist() == [[1.0, 2.0], [3.0, 4.0]]
        assert loaded_lt_pair["t"].cpu().tolist() == [[1.0, 3.0], [2.0, 4.0]]

    # 13. Mixed-dtype shared storage with unaligned byte length (5 bytes shared by uint8 and int32)
    import sys as _sys
    b_mix = torch.arange(8, dtype=torch.uint8, device=device)
    v32_mix = b_mix.view(torch.int32)[:1]
    v8_mix = b_mix[:5]
    b_mix.data = torch.zeros(8, dtype=torch.uint8, device=device)
    exp_i32 = int(v32_mix.item())
    buf_mix = io.BytesIO()
    torch.save({"v32": v32_mix, "v8": v8_mix}, buf_mix)
    for ml in (None, "cpu", lambda s, _: s.cuda() if device == "cuda" else s.cpu()):
        buf_mix.seek(0)
        lm = torch.load(buf_mix, map_location=ml, weights_only=True)
        assert lm["v32"].dtype == torch.int32
        assert lm["v8"].dtype == torch.uint8
        assert int(lm["v32"].item()) == exp_i32
        assert lm["v8"].cpu().tolist() == [0, 1, 2, 3, 4]
        assert lm["v32"].untyped_storage().data_ptr() == lm["v8"].untyped_storage().data_ptr()
        lm["v8"][0] = 99
        exp_after_b0 = int.from_bytes(bytes([99, 1, 2, 3]), _sys.byteorder, signed=True)
        assert int(lm["v32"].item()) == exp_after_b0
        lm["v32"][0] = int.from_bytes(bytes([4, 3, 2, 1]), _sys.byteorder, signed=True)
        assert lm["v8"].cpu().tolist() == [4, 3, 2, 1, 4]

    # 13b. Mixed-dtype unaligned shared storage with uint32 (5-byte uint8 carrier -> uint32 prefix)
    b_u32 = torch.tensor([0x04030201, 0x08070605], dtype=torch.uint32, device=device)
    u32_slice = b_u32[:1].detach()
    u8_slice = b_u32.view(torch.uint8)[:5].detach()
    exp_u32 = int(u32_slice.item())
    exp_u8 = u8_slice.cpu().tolist()
    buf_u32 = io.BytesIO()
    torch.save({"u32": u32_slice, "u8": u8_slice}, buf_u32)
    for ml in (None, "cpu", lambda s, _: s.cuda() if device == "cuda" else s.cpu()):
        buf_u32.seek(0)
        lu = torch.load(buf_u32, map_location=ml, weights_only=True)
        assert lu["u32"].dtype == torch.uint32
        assert lu["u8"].dtype == torch.uint8
        assert int(lu["u32"].item()) == exp_u32
        assert lu["u8"].cpu().tolist() == exp_u8
        assert lu["u32"].untyped_storage().data_ptr() == lu["u8"].untyped_storage().data_ptr()
        lu["u8"][0] = 0xAA
        exp_after_u8 = int.from_bytes(bytes([0xAA, exp_u8[1], exp_u8[2], exp_u8[3]]), _sys.byteorder, signed=False)
        assert int(lu["u32"].item()) == exp_after_u8
        lu["u32"][0] = int.from_bytes(bytes([0x44, 0x33, 0x22, 0x11]), _sys.byteorder, signed=False)
        assert lu["u8"].cpu().tolist() == [0x44, 0x33, 0x22, 0x11, exp_u8[4]]

    # 14. Nonzero-offset flat storage alias inherits storage_version_token for autograd checks
    base_ver = torch.arange(6, dtype=torch.float32, device=device)
    carrier_ver = base_ver[1:5].detach().requires_grad_(True)
    loss_ver = (carrier_ver * carrier_ver).sum()
    buf_ver = io.BytesIO()
    torch.save(carrier_ver.detach(), buf_ver)
    buf_ver.seek(0)
    alias_ver = torch.load(
        buf_ver,
        map_location=lambda _s, _l: carrier_ver.untyped_storage(),
        weights_only=True,
    )
    with torch.no_grad():
        alias_ver.copy_(torch.full((4,), 99.0, dtype=torch.float32, device=device))
    with pytest.raises(RuntimeError):
        loss_ver.backward()

    # 8. Subset list indexing and __getitems__ batch delegation
    ds = torch.tensor([10, 20, 30, 40], device=device)
    sub = torch.utils.data.Subset(ds, [3, 0, 2])
    assert sub[[0, 2]].cpu().tolist() == [40, 30]
    assert [int(v.item()) for v in sub.__getitems__([0, 2])] == [40, 30]

    class _BatchDS(torch.utils.data.Dataset):
        def __init__(self):
            self.calls = []
        def __len__(self):
            return 5
        def __getitem__(self, i):
            return i * 10
        def __getitems__(self, idxs):
            self.calls.append(list(idxs))
            return [i * 100 for i in idxs]

    bds = _BatchDS()
    bsub = torch.utils.data.Subset(bds, [4, 1, 3])
    assert bsub.__getitems__([0, 2]) == [400, 300]
    assert bds.calls == [[4, 3]]
