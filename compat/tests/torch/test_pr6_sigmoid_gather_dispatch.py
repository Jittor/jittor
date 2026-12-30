import cProfile
from _helpers.child_process import run_python_child
"""Regression tests for 16f sigmoid NaN/eager parity and fast torch.gather dispatch."""

import numpy as np
import pytest
import jittor as jt
import torch
from jittor._runtime.dispatch import override_kernel


def _has_nvidia_cuda():
    return (
        torch.cuda.is_available()
        and getattr(jt.compiler, "has_cuda", False)
        and not getattr(jt.compiler, "has_rocm", False)
        and not getattr(jt.compiler, "has_acl", False)
    )


def _ready(t):
    t.sync()
    return t


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_sigmoid_nan_and_extremes_cpu_and_cuda(dtype):
    specials = np.array(
        [float("nan"), float("-inf"), float("inf"), -0.0, 0.0, -1000.0, -100.0, 100.0, 1000.0],
        dtype=np.float32,
    )
    x_cpu = torch.tensor(specials, dtype=dtype, device="cpu")
    y_cpu = torch.sigmoid(x_cpu).float().numpy()
    assert np.isnan(y_cpu[0]), f"CPU {dtype} sigmoid(NaN) got {y_cpu[0]}"
    np.testing.assert_array_equal(
        y_cpu[1:], np.array([0.0, 1.0, 0.5, 0.5, 0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    )

    if not _has_nvidia_cuda():
        return

    with torch.no_grad():
        x_gpu = _ready(torch.tensor(specials, dtype=dtype, device="cuda"))
        y_eager = torch.sigmoid(x_gpu)
        assert y_eager.is_finished
        y_lazy = torch.sigmoid(x_gpu + 0.0)
        assert not y_lazy.is_finished
        y_fused = torch.sigmoid(x_gpu * 1.0) + 0.0
        for label, out in (("eager", y_eager), ("lazy", y_lazy), ("fused", y_fused)):
            arr = out.float().cpu().numpy()
            assert np.isnan(arr[0]), f"CUDA {dtype} {label} sigmoid(NaN) got {arr[0]}"
            np.testing.assert_array_equal(
                arr[1:], np.array([0.0, 1.0, 0.5, 0.5, 0.0, 0.0, 1.0, 1.0], dtype=np.float32),
                err_msg=f"CUDA {dtype} {label} mismatch",
            )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_sigmoid_over_cutoff_lazy_shortcut_and_override(dtype):
    if not _has_nvidia_cuda():
        pytest.skip("requires NVIDIA CUDA")
    n = (1 << 21) + 17
    x = _ready(torch.linspace(-6.0, 6.0, n, dtype=dtype, device="cuda"))
    with torch.no_grad():
        y = torch.sigmoid(x)
        assert not y.is_finished, "over-cutoff sigmoid must stay lazy for fusion"
        assert y.dtype == dtype and y.device.type == "cuda"
        ref = (1.0 / (1.0 + np.exp(-x[:64].float().cpu().numpy()))).astype(np.float32)
        np.testing.assert_allclose(y[:64].float().cpu().numpy(), ref, rtol=1e-2, atol=1e-2)

    xg = _ready(torch.randn((64, 64), dtype=dtype, device="cuda")).detach().clone().requires_grad_(True)
    yg = torch.sigmoid(xg)
    assert yg.requires_grad
    (gx,) = torch.autograd.grad(yg.square().sum(), xg)
    yf = yg.detach().float().cpu().numpy()
    expected = (2.0 * yf * yf * (1.0 - yf)).astype(np.float32)
    np.testing.assert_allclose(gx.float().cpu().numpy(), expected, rtol=2e-2, atol=2e-2)

    seen = []
    def custom_sig(v):
        seen.append(v.numel())
        return v * 0.0 + 0.25

    with override_kernel("tensor.sigmoid", "cuda", custom_sig):
        with torch.no_grad():
            r_small = torch.sigmoid(_ready(torch.zeros((16,), dtype=dtype, device="cuda")))
            r_over = torch.sigmoid(x)
            assert seen == [16, n]
            np.testing.assert_allclose(r_small.float().cpu().numpy(), 0.25, atol=1e-2)
            np.testing.assert_allclose(r_over[:8].float().cpu().numpy(), 0.25, atol=1e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int64])
def test_torch_gather_fast_dispatch_parity_and_guards(dtype):
    if not _has_nvidia_cuda():
        pytest.skip("requires NVIDIA CUDA")
    if dtype == torch.int64:
        x = _ready(torch.arange(256 * 64, dtype=torch.int64, device="cuda").reshape(256, 64))
    else:
        x = _ready(torch.randn((256, 64), dtype=dtype, device="cuda"))
    idx = _ready(torch.randint(0, 64, (256, 16), dtype=torch.int64, device="cuda"))

    with torch.no_grad():
        out = torch.gather(x, 1, idx)
        assert out.is_finished, f"expected direct-exec gather for {dtype}"
        prof = cProfile.Profile()
        out_fast = prof.runcall(torch.gather, x, 1, idx)
        py_frames = [
            (e.code.co_filename, e.code.co_name, e.callcount)
            for e in prof.getstats()
            if not isinstance(e.code, str)
        ]
        assert py_frames == [], f"torch.gather executed Python frames instead of pure C++: {py_frames}"
        assert out_fast.is_finished
        assert out.dtype == dtype and out.device.type == "cuda"
        ref = np.take_along_axis(x.float().cpu().numpy(), idx.cpu().numpy(), axis=1)
        np.testing.assert_allclose(out.float().cpu().numpy(), ref, rtol=0, atol=0)

        out_neg = torch.gather(x, -1, idx)
        assert out_neg.is_finished
        np.testing.assert_allclose(out_neg.float().cpu().numpy(), ref, rtol=0, atol=0)

        empty_idx = _ready(torch.empty((256, 0), dtype=torch.int64, device="cuda"))
        out_empty = torch.gather(x, 1, empty_idx)
        assert tuple(out_empty.shape) == (256, 0) and out_empty.dtype == dtype

        idx_s = _ready(torch.randint(0, 64, (256, 32), dtype=torch.int64, device="cuda"))[:, ::2]
        out_nc = torch.gather(x, 1, idx_s)
        ref_nc = np.take_along_axis(x.float().cpu().numpy(), idx_s.cpu().numpy(), axis=1)
        np.testing.assert_allclose(out_nc.float().cpu().numpy(), ref_nc, rtol=0, atol=0)


def test_torch_gather_autograd_override_device_ctx_and_strict_bounds():
    if not _has_nvidia_cuda():
        pytest.skip("requires NVIDIA CUDA")
    x = _ready(torch.randn((32, 16), dtype=torch.bfloat16, device="cuda")).detach().clone().requires_grad_(True)
    idx = _ready(torch.randint(0, 16, (32, 8), dtype=torch.int64, device="cuda"))
    y = torch.gather(x, 1, idx)
    assert y.requires_grad
    (gx,) = torch.autograd.grad(y.square().sum(), x)
    x_np = x.detach().float().cpu().numpy()
    idx_np = idx.cpu().numpy()
    ref_gx = np.zeros_like(x_np)
    for r in range(32):
        for c in range(8):
            k = idx_np[r, c]
            ref_gx[r, k] += 2.0 * x_np[r, k]
    np.testing.assert_allclose(gx.float().cpu().numpy(), ref_gx, rtol=2e-2, atol=2e-2)

    xf = _ready(torch.randn((16, 16), dtype=torch.float32, device="cuda"))
    idxf = _ready(torch.randint(0, 16, (16, 4), dtype=torch.int64, device="cuda"))
    with torch.no_grad():
        assert torch.gather(xf, 1, idxf).is_finished
        seen = []
        def custom_gather(inp, dim, index):
            seen.append((tuple(inp.shape), dim, tuple(index.shape)))
            return torch.zeros(index.shape, dtype=inp.dtype, device=inp.device)
        with override_kernel("tensor.gather", "cuda", custom_gather):
            r = torch.gather(xf, 1, idxf)
            assert seen == [((16, 16), 1, (16, 4))]
            np.testing.assert_array_equal(r.cpu().numpy(), np.zeros((16, 4), dtype=np.float32))
        _ = torch.gather(xf, 1, idxf)
        r2 = torch.gather(xf, 1, idxf)
        assert r2.is_finished

    with torch.no_grad(), torch.device("cpu"):
        r_ctx = torch.gather(xf, 1, idxf)
        ref = np.take_along_axis(xf.cpu().numpy(), idxf.cpu().numpy(), axis=1)
        np.testing.assert_allclose(r_ctx.cpu().numpy(), ref, rtol=0, atol=0)

    x3 = _ready(torch.randn((4, 8, 16), dtype=torch.float32, device="cuda"))
    idx3 = _ready(torch.randint(0, 16, (4, 8, 6), dtype=torch.int64, device="cuda"))
    with torch.no_grad():
        y3 = torch.gather(x3, 2, idx3)
        ref3 = np.take_along_axis(x3.cpu().numpy(), idx3.cpu().numpy(), axis=2)
        np.testing.assert_allclose(y3.cpu().numpy(), ref3, rtol=0, atol=0)

    # Run CUDA out-of-bounds gather check in a child process because a GPU
    # strict-bounds trap intentionally marks the process CUDA context sticky.
    oob_code = (
        "import torch, jittor as jt\n"
        "bad_idx = torch.tensor([[-1, 0]], dtype=torch.int64, device='cuda'); bad_idx.sync()\n"
        "small_x = torch.randn((1, 4), dtype=torch.float32, device='cuda'); small_x.sync()\n"
        "with torch.no_grad():\n"
        "    try:\n"
        "        out_bad = torch.gather(small_x, 1, bad_idx)\n"
        "        out_bad.sync()\n"
        "        jt.sync_all(True)\n"
        "    except IndexError:\n"
        "        raise SystemExit(0)\n"
        "raise SystemExit(2)\n"
    )
    res = run_python_child(["-c", oob_code], text=True, check=False, merge_stderr=True)
    assert res.returncode == 0, f"expected IndexError (rc=0), got rc={res.returncode}\n{res.stdout}"


def test_lazy_sigmoid_respects_live_var_dispatch_monkeypatches():
    """Lazy CUDA sigmoid must observe live jittor._core.var._try_dispatch and _native_sigmoid."""
    if not _has_nvidia_cuda():
        pytest.skip("requires NVIDIA CUDA")
    import jittor._core.var as jt_var

    x = torch.randn((32, 32), dtype=torch.float32, device="cuda", requires_grad=True)
    jt.sync([x], True)
    expected = 1.0 / (1.0 + np.exp(-x.detach().cpu().numpy()))

    orig_try = jt_var._try_dispatch
    orig_native = jt_var._native_sigmoid
    hits = []
    try:
        def spy_try(op_name, *args, **kwargs):
            if op_name == "tensor.sigmoid":
                hits.append("try_dispatch")
                return args[0] * 0.0 + 3.5
            return orig_try(op_name, *args, **kwargs)

        jt_var._try_dispatch = spy_try
        y1 = torch.sigmoid(x)
        np.testing.assert_allclose(y1.detach().cpu().numpy(), 3.5, atol=1e-6)
        assert hits == ["try_dispatch"]
    finally:
        jt_var._try_dispatch = orig_try

    hits.clear()
    try:
        def spy_native(inp):
            hits.append("native_sigmoid")
            return orig_native(inp) + 2.0

        jt_var._native_sigmoid = spy_native
        y2 = torch.sigmoid(x)
        np.testing.assert_allclose(y2.detach().cpu().numpy(), expected + 2.0, atol=1e-5, rtol=1e-5)
        assert hits == ["native_sigmoid"]
    finally:
        jt_var._native_sigmoid = orig_native

    # Restored path matches exact forward & backward
    y3 = torch.sigmoid(x)
    np.testing.assert_allclose(y3.detach().cpu().numpy(), expected, atol=1e-5, rtol=1e-5)
    gx, = torch.autograd.grad(y3.sum(), (x,))
    np.testing.assert_allclose(gx.detach().cpu().numpy(), expected * (1.0 - expected), atol=1e-5, rtol=1e-5)
