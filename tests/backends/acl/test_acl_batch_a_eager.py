"""Forward + backward parity tests for Batch A strict-eager ACL optimizations."""

import unittest
import numpy as np
import jittor as jt
from jittor import nn


def _require_acl():
    if not getattr(jt.compiler, "has_acl", False):
        raise unittest.SkipTest("ACL backend not built")


class TestACLBatchAEager(unittest.TestCase):
    def tearDown(self):
        jt.fft._interleaved_dft_cache.clear()
        jt.gc()
    def test_bf16_gelu_tanh_fwd_bwd(self):
        _require_acl()
        rng = np.random.default_rng(101)
        x_np = rng.standard_normal((8, 64)).astype(np.float32)
        with jt.flag_scope(use_cuda=0):
            xc = jt.array(x_np).cast("bfloat16").float32()
            yc = nn.gelu(xc, approximate="tanh")
            gc = jt.grad(yc.sum(), xc).numpy()
            yc_np = yc.numpy()
        with jt.flag_scope(use_cuda=1):
            xa = jt.array(x_np).cast("bfloat16")
            ya = nn.gelu(xa, approximate="tanh")
            ga = jt.grad(ya.sum(), xa).float32().numpy()
            ya_np = ya.float32().numpy()
        np.testing.assert_allclose(ya_np, yc_np, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(ga, gc, rtol=2e-2, atol=2e-2)

    def test_strided_slice_backward_and_setitem(self):
        _require_acl()
        rng = np.random.default_rng(102)
        for dt, atol in (("float32", 1e-5), ("bfloat16", 2e-2), ("float16", 1e-2)):
            x_np = rng.standard_normal((4, 8, 3, 6, 16)).astype(np.float32)
            # qkv[:, :, 0/1/2] slice backward + strided step=2 slice backward
            with jt.flag_scope(use_cuda=0):
                xc = jt.array(x_np).cast(dt).float32() if dt != "float32" else jt.array(x_np)
                loss_c = (xc[:, :, 0] * 1.5).sum() + (xc[:, :, 2] * -0.5).sum() + (xc[:, ::2, 1, 1::2, :] * 2.0).sum()
                gc = jt.grad(loss_c, xc).numpy()
            with jt.flag_scope(use_cuda=1):
                xa = jt.array(x_np).cast(dt)
                loss_a = (xa[:, :, 0] * 1.5).sum() + (xa[:, :, 2] * -0.5).sum() + (xa[:, ::2, 1, 1::2, :] * 2.0).sum()
                ga = jt.grad(loss_a, xa).float32().numpy()
            np.testing.assert_allclose(ga, gc, rtol=atol, atol=atol)

    def test_patchify_conv2d_matmul_fwd_bwd(self):
        _require_acl()
        rng = np.random.default_rng(103)
        x_np = rng.standard_normal((2, 3, 32, 32)).astype(np.float32)
        w_np = rng.standard_normal((16, 3, 16, 16)).astype(np.float32) * 0.1
        b_np = rng.standard_normal((16,)).astype(np.float32) * 0.1
        for dt, atol in (("float32", 1e-4), ("bfloat16", 3e-2), ("float16", 2e-2)):
            for with_bias in (True, False):
                with jt.flag_scope(use_cuda=0):
                    xc = jt.array(x_np).cast(dt).float32() if dt != "float32" else jt.array(x_np)
                    wc = jt.array(w_np).cast(dt).float32() if dt != "float32" else jt.array(w_np)
                    bc = (jt.array(b_np).cast(dt).float32() if dt != "float32" else jt.array(b_np)) if with_bias else None
                    yc = nn.conv2d(xc, wc, bc, stride=16, padding=0)
                    params_c = [xc, wc, bc] if with_bias else [xc, wc]
                    grads_c = [g.numpy() for g in jt.grad((yc * yc).mean(), params_c)]
                    yc_np = yc.numpy()
                with jt.flag_scope(use_cuda=1):
                    xa = jt.array(x_np).cast(dt)
                    wa = jt.array(w_np).cast(dt)
                    ba = jt.array(b_np).cast(dt) if with_bias else None
                    ya = nn.conv2d(xa, wa, ba, stride=16, padding=0)
                    params_a = [xa, wa, ba] if with_bias else [xa, wa]
                    grads_a = [g.float32().numpy() for g in jt.grad((ya * ya).mean(), params_a)]
                    ya_np = ya.float32().numpy()
                np.testing.assert_allclose(ya_np, yc_np, rtol=atol, atol=atol)
                for ga, gc in zip(grads_a, grads_c):
                    np.testing.assert_allclose(ga, gc, rtol=atol, atol=atol)

    def test_complex64_real_imag_and_fft_roundtrip(self):
        _require_acl()
        rng = np.random.default_rng(104)
        x_np = rng.standard_normal((4, 16, 64)).astype(np.float32)
        with jt.flag_scope(use_cuda=1):
            x = jt.array(x_np)
            spec = jt.fft.rfft(x, dim=-1)
            re_np = spec.real.numpy()
            im_np = spec.imag.numpy()
            ref = np.fft.rfft(x_np, axis=-1)
            np.testing.assert_allclose(re_np, ref.real, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(im_np, ref.imag, rtol=1e-4, atol=1e-4)
            back = jt.fft.irfft(spec, n=64, dim=-1).numpy()
            np.testing.assert_allclose(back, x_np, rtol=1e-4, atol=1e-4)
            # Also check odd n and norm="ortho" and autograd through rfft+irfft
            x_odd = jt.array(x_np[..., :33])
            spec_o = jt.fft.rfft(x_odd, dim=-1, norm="ortho")
            back_o = jt.fft.irfft(spec_o, n=33, dim=-1, norm="ortho")
            np.testing.assert_allclose(back_o.numpy(), x_np[..., :33], rtol=1e-4, atol=1e-4)
            gx = jt.grad((back_o * 2.0).sum(), x_odd).numpy()
            np.testing.assert_allclose(gx, np.full_like(x_np[..., :33], 2.0), rtol=1e-3, atol=1e-3)
            # Also check c2c fft/ifft
            c_in = jt.nn.view_as_complex(jt.array(rng.standard_normal((4, 32, 2)).astype(np.float32)))
            c_out = jt.fft.ifft(jt.fft.fft(c_in, dim=-1), dim=-1)
            np.testing.assert_allclose(c_out.real.numpy(), c_in.real.numpy(), rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(c_out.imag.numpy(), c_in.imag.numpy(), rtol=1e-4, atol=1e-4)
