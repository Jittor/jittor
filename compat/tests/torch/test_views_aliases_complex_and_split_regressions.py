"""Regression tests for in-place view mutations, complex views, and pending dim=0 split (#19143, #19129)."""

import unittest
from _helpers.child_process import run_python_child
import numpy as np
import jittor as jt
import jittor._runtime.dispatch as _dispatch
import torch


def _available_devices():
    devs = ["cpu"]
    if jt.has_cuda:
        devs.append("cuda")
    return devs


class TestViewsAliasesComplexAndSplitRegressions(unittest.TestCase):
    # ---- #19143 part 1: in-place view mutations (t_, transpose_, squeeze_, unsqueeze_) ----
    def test_19143_inplace_view_mutations_and_autograd(self):
        for dev in _available_devices():
            with self.subTest(device=dev):
                # 2D t_() preserves identity & data_ptr, updates shape/stride, bumps _version
                y = torch.arange(6, device=dev, dtype=torch.float32).reshape(2, 3)
                ptr0 = y.data_ptr()
                v0 = y._version
                ret = y.t_()
                self.assertIs(ret, y)
                self.assertEqual(list(y.shape), [3, 2])
                self.assertEqual(list(y.stride()), [1, 3])
                self.assertEqual(y.data_ptr(), ptr0)
                self.assertEqual(y._version, v0 + 1)
                np.testing.assert_allclose(y.cpu().numpy(), [[0, 3], [1, 4], [2, 5]])

                # t_() on 0D, 1D, and >2D error
                y1 = torch.arange(3, device=dev, dtype=torch.float32)
                self.assertIs(y1.t_(), y1)
                self.assertEqual(list(y1.shape), [3])
                y0 = torch.tensor(5.0, device=dev)
                self.assertIs(y0.t_(), y0)
                self.assertEqual(list(y0.shape), [])
                with self.assertRaisesRegex(RuntimeError, r"t_\(\) expects a tensor with <= 2 dimensions"):
                    torch.zeros((2, 3, 4), device=dev).t_()

                # squeeze_() all dims, specific dim, tuple dims, non-1 no-op, and 0D collapse
                ys = torch.arange(6, device=dev, dtype=torch.float32).reshape(1, 2, 1, 3)
                ptrs = ys.data_ptr()
                rs = ys.squeeze_()
                self.assertIs(rs, ys)
                self.assertEqual(list(ys.shape), [2, 3])
                self.assertEqual(list(ys.stride()), [3, 1])
                self.assertEqual(ys.data_ptr(), ptrs)

                ys2 = torch.arange(6, device=dev, dtype=torch.float32).reshape(1, 2, 1, 3)
                ys2.squeeze_(0)
                self.assertEqual(list(ys2.shape), [2, 1, 3])
                ys2.squeeze_(0)  # non-1 dim is a no-op
                self.assertEqual(list(ys2.shape), [2, 1, 3])
                ys2.squeeze_((1,))
                self.assertEqual(list(ys2.shape), [2, 3])

                ys0 = torch.tensor([7.0], device=dev)
                ys0.squeeze_()
                self.assertEqual(list(ys0.shape), [])
                self.assertEqual(ys0.ndim, 0)
                ys0.unsqueeze_(0)
                self.assertEqual(list(ys0.shape), [1])
                self.assertEqual(ys0.ndim, 1)

                # unsqueeze_() & transpose_() preserve storage & bump version
                yu = torch.arange(6, device=dev, dtype=torch.float32).reshape(2, 3)
                ptru = yu.data_ptr()
                vu = yu._version
                self.assertIs(yu.unsqueeze_(1), yu)
                self.assertEqual(list(yu.shape), [2, 1, 3])
                self.assertEqual(yu.data_ptr(), ptru)
                self.assertEqual(yu._version, vu + 1)

                self.assertIs(yu.transpose_(0, 2), yu)
                self.assertEqual(list(yu.shape), [3, 1, 2])
                self.assertEqual(list(yu.stride()), [1, 3, 3])
                self.assertEqual(yu.data_ptr(), ptru)
                self.assertEqual(yu._version, vu + 2)

                # Mutating a view does NOT mutate the base's shape, shares version & storage
                base = torch.arange(6, device=dev, dtype=torch.float32).reshape(2, 3)
                sub = base.view(2, 3)
                bv0 = base._version
                sub.t_()
                self.assertEqual(list(sub.shape), [3, 2])
                self.assertEqual(list(base.shape), [2, 3])
                self.assertEqual(sub.data_ptr(), base.data_ptr())
                self.assertEqual(base._version, bv0 + 1)
                self.assertEqual(sub._version, bv0 + 1)
                sub[0, 1] = 99.0
                self.assertAlmostEqual(float(base[1, 0].item()), 99.0)

                # Non-leaf root mutation preserves pre-existing child views in BOTH directions + autograd
                xr = torch.arange(6., device=dev).reshape(2, 3).detach().requires_grad_(True)
                hr = xr * 2
                old_c = hr[0]
                hr.t_()
                new_c = hr[:, 0]
                old_c.mul_(3)
                np.testing.assert_allclose(old_c.detach().cpu().numpy(), [0, 6, 12])
                np.testing.assert_allclose(new_c.detach().cpu().numpy(), [0, 6, 12])
                hr.sum().backward()
                np.testing.assert_allclose(xr.grad.cpu().numpy(), [[6, 6, 6], [2, 2, 2]])

                # Reverse direction: write through new child, observe via pre-existing child
                xr2 = torch.arange(6., device=dev).reshape(2, 3).detach().requires_grad_(True)
                hr2 = xr2 * 2
                old_c2 = hr2[0]
                hr2.t_()
                new_c2 = hr2[:, 0]
                new_c2.mul_(5)
                np.testing.assert_allclose(old_c2.detach().cpu().numpy(), [0, 10, 20])
                old_c2.sum().backward()
                np.testing.assert_allclose(xr2.grad.cpu().numpy(), [[10, 10, 10], [0, 0, 0]])

                # Chained root mutations (unsqueeze_ -> transpose_ -> squeeze_) preserve old child
                xr3 = torch.arange(6., device=dev).reshape(2, 3).detach().requires_grad_(True)
                hr3 = xr3 * 2
                old_c3 = hr3[1]
                hr3.unsqueeze_(0)
                hr3.transpose_(1, 2)
                hr3.squeeze_(0)
                new_c3 = hr3[:, 1]
                old_c3.mul_(4)
                np.testing.assert_allclose(new_c3.detach().cpu().numpy(), [24, 32, 40])
                hr3.sum().backward()
                np.testing.assert_allclose(xr3.grad.cpu().numpy(), [[2, 2, 2], [8, 8, 8]])

                # Autograd: leaf guard + view-of-leaf guard leave shape & version unchanged
                leaf = torch.arange(6, device=dev, dtype=torch.float32).reshape(2, 3).detach().requires_grad_(True)
                lv0 = leaf._version
                with self.assertRaises(RuntimeError):
                    leaf.t_()
                self.assertEqual(list(leaf.shape), [2, 3])
                self.assertEqual(leaf._version, lv0)

                leaf1d = torch.arange(3, device=dev, dtype=torch.float32, requires_grad=True)
                with self.assertRaises(RuntimeError):
                    leaf1d.t_()

                vleaf = leaf[:]
                for fn in (
                    lambda t: t.t_(),
                    lambda t: t.transpose_(0, 1),
                    lambda t: t.squeeze_(),
                    lambda t: t.unsqueeze_(0),
                ):
                    with self.assertRaises(RuntimeError):
                        fn(vleaf)
                self.assertEqual(list(vleaf.shape), [2, 3])
                self.assertEqual(leaf._version, lv0)

                # Legal leaf mutation inside no_grad() stays a trainable leaf + preserves hook
                ng_leaf = torch.ones(2, 3, device=dev, requires_grad=True)
                ng_calls = []
                ng_leaf.register_hook(lambda g: (ng_calls.append(list(g.shape)), g * 5)[1])
                with torch.no_grad():
                    ng_leaf.t_()
                self.assertEqual(list(ng_leaf.shape), [3, 2])
                self.assertTrue(ng_leaf.is_leaf)
                self.assertTrue(ng_leaf.requires_grad)
                (ng_leaf * 2).sum().backward()
                self.assertEqual(ng_calls, [[3, 2]])
                np.testing.assert_allclose(ng_leaf.grad.cpu().numpy(), np.full((3, 2), 10.0))

                # Gradient hooks before & after root t_() fire once each with pre-mutation shape + removal
                xh = torch.arange(6., device=dev).reshape(2, 3).detach().requires_grad_(True)
                hh = xh * 2
                hlog = []
                hh.register_hook(lambda g: (hlog.append(("before", list(g.shape))), g * 3)[1])
                hh.t_()
                hh.register_hook(lambda g: (hlog.append(("after", list(g.shape))), g * 5)[1])
                hh.sum().backward()
                self.assertEqual(hlog, [("before", [2, 3]), ("after", [2, 3])])
                np.testing.assert_allclose(xh.grad.cpu().numpy(), np.full((2, 3), 30.0))

                xh2 = torch.arange(6., device=dev).reshape(2, 3).detach().requires_grad_(True)
                hh2 = xh2 * 2
                rem = hh2.register_hook(lambda g: g * 99)
                hh2.t_()
                rem.remove()
                hh2.sum().backward()
                np.testing.assert_allclose(xh2.grad.cpu().numpy(), np.full((2, 3), 2.0))

                # Autograd: saved-for-backward in-place metadata modification detected
                x2 = torch.arange(6, device=dev, dtype=torch.float32).reshape(2, 3).detach().requires_grad_(True)
                h2 = x2 * 2.0
                z2 = h2 * h2
                h2.t_()
                with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
                    z2.sum().backward()

                # Inference-mode guard outside inference_mode
                with torch.inference_mode():
                    inf = torch.arange(6, device=dev, dtype=torch.float32).reshape(2, 3)
                with self.assertRaisesRegex(RuntimeError, "inference tensor"):
                    inf.t_()

    # ---- #19143 parts 2 & 3: complex .real/.imag shared views & conj/is_conj/resolve_conj ----
    def test_19143_complex_real_imag_views_and_conj(self):
        for dev in _available_devices():
            for float_dt, cplx_dt, np_cplx, elem_bytes in (
                (torch.float32, torch.complex64, np.complex64, 4),
                (torch.float64, torch.complex128, np.complex128, 8),
            ):
                with self.subTest(device=dev, dtype=str(cplx_dt)):
                    re = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=dev, dtype=float_dt)
                    im = torch.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], device=dev, dtype=float_dt)
                    c = torch.complex(re, im)

                    # Contiguous complex .real / .imag share storage with stride * 2
                    self.assertEqual(list(c.real.stride()), [6, 2])
                    self.assertEqual(list(c.imag.stride()), [6, 2])
                    self.assertEqual(c.real.data_ptr(), c.data_ptr())
                    self.assertEqual(c.imag.data_ptr(), c.data_ptr() + elem_bytes)

                    # Non-contiguous transposed complex preserves strided .real/.imag views
                    ct = c.t()
                    self.assertEqual(list(ct.real.stride()), [2, 6])
                    self.assertEqual(list(ct.imag.stride()), [2, 6])
                    self.assertEqual(ct.real.data_ptr(), c.data_ptr())
                    self.assertEqual(ct.imag.data_ptr(), c.data_ptr() + elem_bytes)

                    # In-place writes through .real and .imag mutate c and bump _version
                    vc0 = c._version
                    c.real[0, 1] = 99.0
                    c.imag[1, 2] = -77.0
                    self.assertEqual(c._version, vc0 + 2)
                    out_np = c.cpu().numpy()
                    self.assertAlmostEqual(float(out_np[0, 1].real), 99.0)
                    self.assertAlmostEqual(float(out_np[1, 2].imag), -77.0)

                    # Property setters copy through into c and preserve untouched component gradients
                    xc = torch.complex(
                        torch.tensor([1.0, 2.0], device=dev, dtype=float_dt),
                        torch.tensor([3.0, 4.0], device=dev, dtype=float_dt),
                    ).detach().requires_grad_(True)
                    hc = xc.clone()
                    v_re = torch.tensor([7.0, 8.0], device=dev, dtype=float_dt, requires_grad=True)
                    hc.real = v_re
                    (hc.real + hc.imag).sum().backward()
                    np.testing.assert_allclose(xc.grad.cpu().numpy(), np.array([0 + 1j, 0 + 1j], dtype=np_cplx))
                    np.testing.assert_allclose(v_re.grad.cpu().numpy(), [1.0, 1.0])

                    xc2 = torch.complex(
                        torch.tensor([1.0, 2.0], device=dev, dtype=float_dt),
                        torch.tensor([3.0, 4.0], device=dev, dtype=float_dt),
                    ).detach().requires_grad_(True)
                    hc2 = xc2.clone()
                    hc2.real.mul_(3.0)
                    (hc2.real + hc2.imag).sum().backward()
                    np.testing.assert_allclose(xc2.grad.cpu().numpy(), np.array([3 + 1j, 3 + 1j], dtype=np_cplx))

                    # Storage-sharing conj() / is_conj() / resolve_conj() / is_neg() / resolve_neg()
                    cc = torch.complex(
                        torch.tensor([1.0, 2.0], device=dev, dtype=float_dt),
                        torch.tensor([3.0, 4.0], device=dev, dtype=float_dt),
                    )
                    self.assertFalse(cc.is_conj())
                    self.assertFalse(torch.is_conj(cc))
                    cj = cc.conj()
                    self.assertTrue(cj.is_conj())
                    self.assertTrue(torch.is_conj(cj))
                    self.assertEqual(cj.data_ptr(), cc.data_ptr())
                    self.assertFalse(cj.conj().is_conj())
                    self.assertEqual(cj.conj().data_ptr(), cc.data_ptr())
                    self.assertTrue(cj.detach().is_conj())
                    self.assertEqual(cj.detach().data_ptr(), cc.data_ptr())
                    self.assertTrue(cj[:].is_conj())
                    self.assertEqual(cj[:].data_ptr(), cc.data_ptr())
                    self.assertFalse(cj.clone().is_conj())
                    self.assertFalse(cj.real.is_neg())
                    self.assertTrue(cj.imag.is_neg())
                    self.assertTrue(torch.is_neg(cj.imag))
                    self.assertEqual(cj.real.data_ptr(), cc.data_ptr())
                    self.assertEqual(cj.imag.data_ptr(), cc.data_ptr() + elem_bytes)

                    # view_as_real rejects unresolved conjugates; repr() still works
                    with self.assertRaises(RuntimeError):
                        torch.view_as_real(cj)
                    self.assertIsInstance(repr(cj), str)

                    rc = torch.resolve_conj(cj)
                    self.assertFalse(rc.is_conj())
                    np.testing.assert_allclose(rc.cpu().numpy(), np.array([1 - 3j, 2 - 4j], dtype=np_cplx))
                    np.testing.assert_allclose(cj.imag.resolve_neg().cpu().numpy(), [-3.0, -4.0])
                    self.assertIs(torch.resolve_conj(cc), cc)
                    self.assertIs(cc.resolve_conj(), cc)

                    # Write-through on conjugated view & detached conjugated view
                    cj.imag.add_(1.0)
                    np.testing.assert_allclose(cc.cpu().numpy(), np.array([1 + 2j, 2 + 3j], dtype=np_cplx))
                    np.testing.assert_allclose(cj.resolve_conj().cpu().numpy(), np.array([1 - 2j, 2 - 3j], dtype=np_cplx))
                    self.assertEqual(cc._version, 1)
                    self.assertEqual(cj._version, 1)

                    cd = cj.detach()
                    cd.imag.add_(1.0)
                    np.testing.assert_allclose(cc.cpu().numpy(), np.array([1 + 1j, 2 + 2j], dtype=np_cplx))
                    self.assertEqual(cc._version, 2)
                    self.assertEqual(cd._version, 2)

                    # Autograd through conjugated component assignment y.imag = v
                    c4 = torch.complex(
                        torch.tensor([1.0, 2.0], device=dev, dtype=float_dt),
                        torch.tensor([3.0, 4.0], device=dev, dtype=float_dt),
                    ).detach().requires_grad_(True)
                    h4 = c4.clone()
                    y4 = h4.conj()
                    v4 = torch.tensor([10.0, 20.0], device=dev, dtype=float_dt, requires_grad=True)
                    y4.imag = v4
                    np.testing.assert_allclose(h4.detach().cpu().numpy(), np.array([1 - 10j, 2 - 20j], dtype=np_cplx))
                    (h4.real + 2.0 * h4.imag).sum().backward()
                    np.testing.assert_allclose(c4.grad.cpu().numpy(), np.array([1 + 0j, 1 + 0j], dtype=np_cplx))
                    np.testing.assert_allclose(v4.grad.cpu().numpy(), [-2.0, -2.0])

                    # Conjugation on transposed view & subclass propagation
                    class SubComplex(torch.Tensor):
                        pass

                    c2d = torch.complex(re, im)
                    ct2 = c2d.conj().t()
                    self.assertTrue(ct2.is_conj())
                    self.assertEqual(ct2.data_ptr(), c2d.data_ptr())
                    self.assertEqual(list(ct2.stride()), [1, 3])
                    self.assertEqual(list(ct2.imag.stride()), [2, 6])

                    sub = cc.as_subclass(SubComplex)
                    sub_c = sub.conj()
                    self.assertIsInstance(sub_c, SubComplex)
                    self.assertTrue(sub_c.is_conj())
                    self.assertEqual(sub_c.data_ptr(), sub.data_ptr())
                    self.assertTrue(sub_c.detach().is_conj())
                    self.assertTrue(sub_c[:].is_conj())

            # Real tensor conj preserves exact identity and leaf status
            with self.subTest(device=dev, dtype="real"):
                rf = torch.tensor([1.0, 2.0], device=dev, requires_grad=True)
                self.assertFalse(rf.is_conj())
                rfc = rf.conj()
                self.assertIs(rfc, rf)
                self.assertTrue(rfc.is_leaf)
                self.assertFalse(rfc.is_conj())
                self.assertIs(torch.resolve_conj(rf), rf)
                with self.assertRaises(RuntimeError):
                    rf.imag = torch.tensor([0.0, 0.0], device=dev)

        # BatchedVar under jt.vmap
        bx = torch.complex(
            torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
        )
        r_fn = jt.vmap(lambda a: torch.conj(a))(bx)
        r_meth = jt.vmap(lambda a: a.conj())(bx)
        r_res = jt.vmap(lambda a: torch.resolve_conj(torch.conj(a)))(bx)
        np.testing.assert_allclose(r_fn.resolve_conj().numpy(), np.conj(bx.numpy()))
        np.testing.assert_allclose(r_meth.resolve_conj().numpy(), np.conj(bx.numpy()))
        np.testing.assert_allclose(r_res.numpy(), np.conj(bx.numpy()))

    # ---- #19129: pending/unmaterialized dim=0 split aliasing, guards, and dispatch ----
    def test_19129_pending_dim0_split_shares_storage_views(self):
        for dev in _available_devices():
            with self.subTest(device=dev):
                # Pending (unmaterialized) tensor split along dim=0 via method, functional, and jt.split
                for mode in ("method", "functional", "jt"):
                    x = torch.arange(12, device=dev, dtype=torch.float32).reshape(6, 2) + 1.0
                    if mode == "method":
                        chunks = x.split(2, dim=0)
                    elif mode == "functional":
                        chunks = torch.split(x, 2, dim=0)
                    else:
                        chunks = jt.split(x, 2, dim=0)
                    self.assertEqual([c.storage_offset() for c in chunks], [0, 4, 8])
                    base_ptr = x.data_ptr()
                    self.assertEqual([c.data_ptr() - base_ptr for c in chunks], [0, 16, 32])
                    chunks[1][0, 1] = 777.0
                    self.assertAlmostEqual(float(x[2, 1].item()), 777.0)

                # Keyword split_size= and section list on pending tensor
                x2 = torch.arange(12, device=dev, dtype=torch.float32).reshape(6, 2) * 2.0
                c2 = x2.split(split_size=[1, 2, 3], dim=0)
                self.assertEqual([c.storage_offset() for c in c2], [0, 2, 6])
                base_ptr2 = x2.data_ptr()
                self.assertEqual([c.data_ptr() - base_ptr2 for c in c2], [0, 8, 24])

                # Empty tensor & zero-sized sections preserve offsets
                z0, z1, z2 = torch.arange(4., device=dev).split([2, 0, 2])
                self.assertEqual([list(z0.shape), list(z1.shape), list(z2.shape)], [[2], [0], [2]])
                self.assertEqual(z2.data_ptr() - z0.data_ptr(), 8)
                e0 = torch.empty((0, 2), device=dev).split(2, dim=0)
                self.assertEqual(len(e0), 1)
                self.assertEqual(list(e0[0].shape), [0, 2])

                # Negative split sections are rejected
                with self.assertRaises(ValueError):
                    torch.arange(6., device=dev).split([3, -1, 4])

                # Differentiable split outputs reject in-place mutation (multi-output view guard)
                a0 = torch.arange(6., device=dev, requires_grad=True)
                hs = a0 * 2.0
                s1, s2 = hs.split(3)
                with self.assertRaises(RuntimeError):
                    s1.mul_(3.0)
                with self.assertRaises(RuntimeError):
                    s1.t_()
                (s_one,) = hs.split(6)
                with self.assertRaises(RuntimeError):
                    s_one.mul_(3.0)

                # Autograd through pending dim=0 split chunks works cleanly
                x3 = torch.arange(12, device=dev, dtype=torch.float32).reshape(6, 2).detach().requires_grad_(True)
                h = x3 * 3.0
                p0, p1, p2 = h.split(2, dim=0)
                loss = (p0 * 1.0 + p1 * 2.0 + p2 * 4.0).sum()
                loss.backward()
                expected = np.array([[3, 3], [3, 3], [6, 6], [6, 6], [12, 12], [12, 12]], dtype=np.float32)
                np.testing.assert_allclose(x3.grad.cpu().numpy(), expected)

        # Registered tensor.split kernel is honored by Tensor.split and torch.split
        called = []
        def _custom_split(d, split_size, dim=0):
            called.append((tuple(d.shape), split_size, dim))
            return (d,)

        _dispatch.register_kernel("tensor.split", "cpu", _custom_split)
        try:
            tx = torch.arange(6.0)
            self.assertEqual(len(tx.split(2)), 1)
            self.assertEqual(len(torch.split(tx, 2)), 1)
            self.assertEqual(called, [((6,), 2, 0), ((6,), 2, 0)])
        finally:
            _dispatch.unregister_kernel("tensor.split", "cpu", _custom_split)


    def test_round3_cross_op_coherence_autograd_and_split_contracts(self):
        for dev in _available_devices():
            with self.subTest(device=dev):
                # Materialized conj + pre-existing imag view stay coherent after detached source write
                x = torch.complex(
                    torch.tensor([1.0, 2.0], device=dev),
                    torch.tensor([3.0, 4.0], device=dev),
                )
                y = x.conj()
                yi = y.imag
                _ = y.tolist()
                _ = yi.tolist()
                x.detach().imag.mul_(2.0)
                self.assertAlmostEqual(float(yi.sum().item()), -14.0, places=5)
                self.assertAlmostEqual(float(y.imag.sum().item()), -14.0, places=5)
                np.testing.assert_allclose(
                    (y + 1.0).cpu().numpy(),
                    np.array([2 - 6j, 3 - 8j], dtype=np.complex64),
                )
                y.imag.add_(1.0)
                np.testing.assert_allclose(
                    x.cpu().numpy(),
                    np.array([1 + 5j, 2 + 7j], dtype=np.complex64),
                )

                # Clone root + materialized conj + detached write + immediate tolist()
                xc_clone = x.clone()
                yc_clone = xc_clone.conj()
                _ = yc_clone.tolist()
                xc_clone.detach().imag.mul_(2.0)
                np.testing.assert_allclose(
                    np.array(yc_clone.tolist(), dtype=np.complex64),
                    np.conj(xc_clone.cpu().numpy()),
                )

                # Double conj across detach().requires_grad_() respects detach boundary & _base is None
                x2 = torch.complex(
                    torch.tensor([1.0, 2.0], device=dev),
                    torch.tensor([3.0, 4.0], device=dev),
                ).detach().requires_grad_(True)
                d2 = x2.conj().detach()
                self.assertIsNone(d2._base)
                y2 = d2.requires_grad_(True)
                z2 = y2.conj()
                self.assertFalse(z2.is_conj())
                self.assertEqual(z2.data_ptr(), x2.data_ptr())
                (z2.real + 2.0 * z2.imag).sum().backward()
                self.assertIsNone(x2.grad)
                np.testing.assert_allclose(
                    y2.grad.cpu().numpy(),
                    np.array([1 - 2j, 1 - 2j], dtype=np.complex64),
                )

                # Double conj preserves retain_grad & gradient hook on intermediate conj
                x3 = torch.complex(
                    torch.tensor([1.0, 2.0], device=dev),
                    torch.tensor([3.0, 4.0], device=dev),
                ).detach().requires_grad_(True)
                y3 = x3.conj()
                y3.retain_grad()
                hits = []
                y3.register_hook(lambda g: (hits.append(1), g * 3.0)[1])
                z3 = y3.conj()
                (z3.real + 2.0 * z3.imag).sum().backward()
                self.assertEqual(hits, [1])
                self.assertIsNotNone(y3.grad)
                np.testing.assert_allclose(
                    x3.grad.cpu().numpy(),
                    np.array([3 + 6j, 3 + 6j], dtype=np.complex64),
                )

                # Non-trainable root + detached trainable conj -> double conj keeps requires_grad
                x4 = torch.complex(
                    torch.tensor([1.0, 2.0], device=dev),
                    torch.tensor([3.0, 4.0], device=dev),
                )
                y4 = x4.conj().detach().requires_grad_(True)
                z4 = y4.conj()
                self.assertTrue(z4.requires_grad)
                (z4.real + 2.0 * z4.imag).sum().backward()
                np.testing.assert_allclose(
                    y4.grad.cpu().numpy(),
                    np.array([1 - 2j, 1 - 2j], dtype=np.complex64),
                )

                # Non-contiguous sliced conjugate: stride, is_contiguous, view() error, reshape() copy
                xnc = torch.complex(
                    torch.arange(6.0, device=dev).reshape(2, 3),
                    torch.ones(2, 3, device=dev),
                )
                ync = xnc[:, 1:].conj()
                self.assertEqual(list(ync.stride()), [3, 1])
                self.assertFalse(ync.is_contiguous())
                with self.assertRaises(RuntimeError):
                    ync.view(-1)
                rnc = ync.reshape(-1)
                self.assertFalse(rnc.is_conj())
                snap = xnc.clone().cpu().numpy()
                rnc.real.add_(2.0)
                np.testing.assert_allclose(xnc.cpu().numpy(), snap)

                # Leaf no_grad metadata mutation preserves pre-mutation graph branch gradients
                xl = torch.ones(2, 2, device=dev, requires_grad=True)
                w_before = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=dev)
                w_after = torch.tensor([[10.0, 20.0], [30.0, 40.0]], device=dev)
                before = (xl * w_before).sum()
                with torch.no_grad():
                    xl.t_()
                after = (xl * w_after).sum()
                (before + after).backward()
                np.testing.assert_allclose(xl.grad.cpu().numpy(), [[11.0, 22.0], [33.0, 44.0]])

                xl_only = torch.ones(2, 2, device=dev, requires_grad=True)
                before_only = (xl_only * 2.0).sum()
                with torch.no_grad():
                    xl_only.t_()
                before_only.backward()
                np.testing.assert_allclose(xl_only.grad.cpu().numpy(), [[2.0, 2.0], [2.0, 2.0]])

                # Non-leaf root no_grad t_() (square & incompatible non-square) & unsqueeze_()
                xn = torch.ones(2, 2, device=dev, requires_grad=True)
                hn = xn * 2.0
                with torch.no_grad():
                    hn.t_()
                (hn * w_before).sum().backward()
                np.testing.assert_allclose(xn.grad.cpu().numpy(), [[2.0, 4.0], [6.0, 8.0]])

                xn_u = torch.ones(2, 3, device=dev, requires_grad=True)
                hn_u = xn_u * 2.0
                with torch.no_grad():
                    hn_u.unsqueeze_(0)
                hn_u.sum().backward()
                np.testing.assert_allclose(xn_u.grad.cpu().numpy(), np.full((2, 3), 2.0))

                xn_bad = torch.ones(2, 3, device=dev, requires_grad=True)
                hn_bad = xn_bad * 2.0
                with torch.no_grad():
                    hn_bad.t_()
                with self.assertRaises(RuntimeError):
                    hn_bad.sum().backward()

                # Differentiable sliced view no_grad t_() and unsqueeze_() keep rebased history
                xv = torch.arange(6.0, device=dev).reshape(2, 3).detach().requires_grad_(True)
                hv = xv * 2.0
                vv = hv[:, :2]
                with torch.no_grad():
                    vv.t_()
                (vv * torch.arange(4.0, device=dev).reshape(2, 2)).sum().backward()
                np.testing.assert_allclose(xv.grad.cpu().numpy(), [[0.0, 4.0, 0.0], [2.0, 6.0, 0.0]])

                xv2 = torch.arange(6.0, device=dev).reshape(2, 3).detach().requires_grad_(True)
                hv2 = xv2 * 2.0
                vv2 = hv2[:, :2]
                with torch.no_grad():
                    vv2.unsqueeze_(0)
                (vv2 * torch.arange(4.0, device=dev).reshape(1, 2, 2)).sum().backward()
                np.testing.assert_allclose(xv2.grad.cpu().numpy(), [[0.0, 2.0, 0.0], [4.0, 6.0, 0.0]])

                # Zero-sized split sections, empty inputs, base/sibling invalidation, np.int64 sections
                xs = torch.arange(6.0, device=dev).reshape(2, 3).detach().requires_grad_(True)
                hs = xs * 2.0
                for split_fn in (
                    lambda t: t.split([1, 0, 1]),
                    lambda t: torch.split(t, [1, 0, 1]),
                    lambda t: jt.split(t, [1, 0, 1]),
                ):
                    sa, semp, sb = split_fn(hs)
                    with self.assertRaises(RuntimeError):
                        sa.mul_(3.0)
                    with self.assertRaises(RuntimeError):
                        semp.t_()

                e_in = torch.empty((0, 2), device=dev, requires_grad=True)
                (e_out,) = (e_in * 2.0).split(2, dim=0)
                with self.assertRaises(RuntimeError):
                    e_out.t_()

                xs_inv = torch.arange(6.0, device=dev).reshape(2, 3).detach().requires_grad_(True)
                hs_inv = xs_inv * 2.0
                a_inv, b_inv = hs_inv.split(1)
                v_inv = a_inv[:]
                hs_inv.mul_(3.0)
                for bad in (a_inv, v_inv):
                    with self.assertRaises(RuntimeError):
                        bad.sum().backward()

                xs_sib = torch.arange(6.0, device=dev).reshape(2, 3).detach().requires_grad_(True)
                hs_sib = xs_sib * 2.0
                a_sib, b_sib = hs_sib.split(1)
                with torch.no_grad():
                    b_sib.add_(1.0)
                with self.assertRaises(RuntimeError):
                    a_sib.sum().backward()

                p_np1, p_np2 = torch.arange(2.0, device=dev).split([np.int64(1), np.int64(1)])
                self.assertEqual([list(p_np1.shape), list(p_np2.shape)], [[1], [1]])

    def test_round4_conj_fastpaths_saved_versions_detached_boundaries_hooks_and_multi_output(self):
        for dev in _available_devices():
            with self.subTest(device=dev):
                def mkc(re, im, requires_grad=False):
                    t = torch.complex(
                        torch.tensor(re, dtype=torch.float32, device=dev),
                        torch.tensor(im, dtype=torch.float32, device=dev),
                    )
                    if requires_grad:
                        t = t.detach().requires_grad_(True)
                    return t

                # 1. Native indexing, split, chunk, unbind, arithmetic, cat/stack on stale conj & y.imag
                for fn in (
                    lambda y: y[0],
                    lambda y: y[:1],
                    lambda y: y.split(1)[0],
                    lambda y: torch.split(y, 1)[0],
                    lambda y: y.chunk(2)[0],
                    lambda y: y.unbind(0)[0],
                ):
                    x = mkc([1.0, 2.0], [3.0, 4.0])
                    y = x.conj()
                    _ = y.tolist()
                    x.detach().imag.mul_(2.0)
                    v = fn(y)
                    expected_v = (1.0 - 6.0j) if v.ndim == 0 else [1.0 - 6.0j]
                    self.assertEqual(v.tolist(), expected_v)
                    v.imag.add_(1.0)
                    self.assertEqual(x.tolist(), [1.0 + 5.0j, 2.0 + 8.0j])

                x = mkc([1.0, 2.0], [3.0, 4.0])
                y = x.conj()
                yi = y.imag
                _ = yi.tolist()
                x.detach().imag.mul_(2.0)
                self.assertAlmostEqual(yi[0].item(), -6.0)
                self.assertEqual(yi[:1].tolist(), [-6.0])
                self.assertEqual(yi.split(1)[0].tolist(), [-6.0])
                self.assertEqual((yi + 1.0).tolist(), [-5.0, -7.0])
                self.assertEqual(torch.cat([yi, yi]).tolist(), [-6.0, -8.0, -6.0, -8.0])
                self.assertEqual(torch.stack([yi, yi]).tolist(), [[-6.0, -8.0], [-6.0, -8.0]])
                self.assertEqual(torch.cat([y, y]).tolist(), [1.0 - 6.0j, 2.0 - 8.0j, 1.0 - 6.0j, 2.0 - 8.0j])

                xm = mkc([[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]])
                yc = xm.conj()
                self.assertIs(yc.contiguous(), yc)
                self.assertTrue(yc.contiguous().is_conj())
                yt = xm.t().conj()
                self.assertFalse(yt.is_contiguous())
                ytc = yt.contiguous()
                self.assertIsNot(ytc, yt)
                self.assertFalse(ytc.is_conj())
                self.assertTrue(ytc.is_contiguous())
                self.assertEqual(ytc.tolist(), [[1.0 - 5.0j, 3.0 - 7.0j], [2.0 - 6.0j, 4.0 - 8.0j]])

                # 2. Saved conjugated .real/.imag detect alias in-place writes (with or without refresh)
                for get_v, mutate in (
                    (lambda t: t.imag, lambda t: t.imag.mul_(2.0)),
                    (lambda t: t.imag, lambda t: t.detach().imag.mul_(2.0)),
                    (lambda t: t.conj().imag, lambda t: t.imag.mul_(2.0)),
                    (lambda t: t.conj().imag, lambda t: t.detach().imag.mul_(2.0)),
                    (lambda t: t.conj().imag, lambda t: t.conj().imag.add_(1.0)),
                    (lambda t: t.conj().conj().imag, lambda t: t.imag.mul_(2.0)),
                    (lambda t: t.conj().real, lambda t: t.real.mul_(2.0)),
                    (lambda t: t.conj().real, lambda t: t.detach().real.mul_(2.0)),
                    (lambda t: t.conj().real, lambda t: t.conj().real.add_(1.0)),
                ):
                    for do_refresh in (False, True):
                        xs = mkc([1.0, 2.0], [3.0, 4.0], requires_grad=True)
                        vs = get_v(xs)
                        loss = (vs * vs).sum()
                        with torch.no_grad():
                            mutate(xs)
                        if do_refresh:
                            _ = vs.tolist()
                        with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
                            loss.backward()

                # 3. Detached trainable conjugate provenance, _base, trainable-leaf guard, and refresh isolation
                for mk_v, expected_dgrad in (
                    (lambda d: d.conj(), [1.0 + 0.0j, 1.0 + 0.0j]),
                    (lambda d: d[:], [1.0 + 0.0j, 1.0 + 0.0j]),
                    (lambda d: d.imag, [0.0 + 1.0j, 0.0 + 1.0j]),
                    (lambda d: d[:][:], [1.0 + 0.0j, 1.0 + 0.0j]),
                    (lambda d: d.conj().imag, [0.0 - 1.0j, 0.0 - 1.0j]),
                ):
                    xd = mkc([1.0, 2.0], [3.0, 4.0], requires_grad=True)
                    d = xd.conj().detach().requires_grad_(True)
                    self.assertIsNone(d._base)
                    vd = mk_v(d)
                    self.assertIs(vd._base, d)
                    xd.detach().imag.mul_(2.0)
                    loss = vd.real.sum() if vd.is_complex() else vd.sum()
                    loss.backward()
                    self.assertIsNone(xd.grad)
                    self.assertIsNotNone(d.grad)
                    self.assertEqual(d.grad.tolist(), expected_dgrad)

                for get_v in (lambda d: d.imag, lambda d: d[:][:], lambda d: d.conj().imag):
                    xg = mkc([1.0, 2.0], [3.0, 4.0])
                    dg = xg.conj().detach().requires_grad_(True)
                    vg = get_v(dg)
                    self.assertIs(vg._base, dg)
                    with self.assertRaisesRegex(RuntimeError, "view of a leaf Variable"):
                        vg.mul_(3.0)
                    self.assertEqual(xg.tolist(), [1.0 + 3.0j, 2.0 + 4.0j])

                # Pre-refresh loss still accumulates into detached conjugate leaf after value refresh
                xr = mkc([1.0, 2.0], [3.0, 4.0], requires_grad=True)
                dr = xr.conj().detach().requires_grad_(True)
                loss_r = dr.real.sum()
                xr.detach().imag.mul_(2.0)
                self.assertEqual(dr.tolist(), [1.0 - 6.0j, 2.0 - 8.0j])
                loss_r.backward()
                self.assertIsNone(xr.grad)
                self.assertEqual(dr.grad.tolist(), [1.0 + 0.0j, 1.0 + 0.0j])

                # no_grad unsqueeze_() on detached conjugate keeps it a detached leaf
                xu = mkc([1.0, 2.0], [3.0, 4.0], requires_grad=True)
                du = xu.conj().detach().requires_grad_(True)
                wu = du.conj()
                with torch.no_grad():
                    du.unsqueeze_(0)
                self.assertIsNone(du._base)
                self.assertTrue(du.is_leaf)
                self.assertEqual(tuple(du.shape), (1, 2))
                xu.detach().imag.mul_(2.0)
                self.assertEqual(du.tolist(), [[1.0 - 6.0j, 2.0 - 8.0j]])
                du.real.sum().backward()
                self.assertIsNone(xu.grad)
                self.assertEqual(du.grad.tolist(), [[1.0 + 0.0j, 1.0 + 0.0j]])
                du.grad = None
                wu.real.sum().backward()
                self.assertIsNone(xu.grad)
                self.assertEqual(du.grad.tolist(), [[1.0 + 0.0j, 1.0 + 0.0j]])

                # 4. Leaf gradient hooks run once on merged pre- and post-mutation contributions
                pre_calls = []
                xh1 = torch.ones(2, 2, device=dev, requires_grad=True)
                xh1.register_hook(lambda g: (pre_calls.append(g.tolist()), g + 1.0)[1])
                before1 = (xh1 * 2.0).sum()
                with torch.no_grad():
                    xh1.t_()
                (before1 + (xh1 * 3.0).sum()).backward()
                self.assertEqual(len(pre_calls), 1)
                self.assertEqual(pre_calls[0], [[5.0, 5.0], [5.0, 5.0]])
                self.assertEqual(xh1.grad.tolist(), [[6.0, 6.0], [6.0, 6.0]])

                post_calls = []
                xh2 = torch.ones(2, 2, device=dev, requires_grad=True)
                before2 = (xh2 * 2.0).sum()
                with torch.no_grad():
                    xh2.t_()
                h_post = xh2.register_hook(lambda g: (post_calls.append(g.tolist()), g * 2.0)[1])
                (before2 + (xh2 * 3.0).sum()).backward()
                self.assertEqual(len(post_calls), 1)
                self.assertEqual(post_calls[0], [[5.0, 5.0], [5.0, 5.0]])
                self.assertEqual(xh2.grad.tolist(), [[10.0, 10.0], [10.0, 10.0]])
                h_post.remove()

                # 5. Repeated non-square transposes under no_grad() succeed when final shape matches
                for mut in (
                    lambda h: (h.t_(), h.t_()),
                    lambda h: (h.transpose_(0, 1), h.transpose_(0, 1)),
                ):
                    xt = torch.arange(6.0, device=dev).reshape(2, 3).detach().requires_grad_(True)
                    ht = xt * 2.0
                    with torch.no_grad():
                        mut(ht)
                    ht.sum().backward()
                    np.testing.assert_allclose(xt.grad.cpu().numpy(), [[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]])

                # 6. Metadata mutation on a multi-output split/chunk view invalidates subsequent use
                for split_fn in (lambda h: h.split(1), lambda h: h.chunk(2)):
                    for mut_fn in (lambda a: a.t_(), lambda a: a.unsqueeze_(0)):
                        xm2 = torch.arange(6.0, device=dev).reshape(2, 3).detach().requires_grad_(True)
                        hm2 = xm2 * 2.0
                        a2, b2 = split_fn(hm2)
                        with torch.no_grad():
                            mut_fn(a2)
                        for bad in (a2, b2):
                            with self.assertRaises(RuntimeError):
                                bad.sum().backward()

    def test_round5_detached_conj_lifetime_copy_grad_and_nonleaf_hooks(self):
        import gc

        for dev in _available_devices():
            with self.subTest(device=dev):
                def mkc(re, im, requires_grad=False):
                    t = torch.complex(
                        torch.tensor(re, dtype=torch.float32, device=dev),
                        torch.tensor(im, dtype=torch.float32, device=dev),
                    )
                    if requires_grad:
                        t = t.detach().requires_grad_(True)
                    return t

                # 1. Detached conjugate survives deletion of original Python root (and shares storage with surviving aliases)
                x = mkc([1.0, 2.0], [3.0, 4.0])
                other = x.detach()
                d = x.conj().detach()
                ptr = x.data_ptr()
                _ = d.tolist()
                del x
                gc.collect()
                self.assertIsNone(d._base)
                self.assertEqual(d.data_ptr(), ptr)
                self.assertTrue(d[:].is_conj())
                self.assertTrue(d.imag.is_neg())
                self.assertFalse(d.conj().is_conj())
                other.imag.mul_(2.0)
                self.assertEqual(d.tolist(), [1.0 - 6.0j, 2.0 - 8.0j])
                d.imag.add_(1.0)
                self.assertEqual(other.tolist(), [1.0 + 5.0j, 2.0 + 7.0j])

                # Two detached conjugates surviving deletion of common root stay mutually coherent
                x2 = mkc([1.0, 2.0], [3.0, 4.0])
                d1 = x2.conj().detach()
                d2 = x2.conj().detach()
                _ = d1.tolist()
                _ = d2.tolist()
                del x2
                gc.collect()
                d1.imag.add_(2.0)
                self.assertEqual(d2.tolist(), [1.0 - 1.0j, 2.0 - 2.0j])
                del d1, d2, d, other
                gc.collect()

                # Trainable detached conjugate + derived imag view after root deletion
                x3 = mkc([1.0, 2.0], [3.0, 4.0])
                other3 = x3.detach()
                d3 = x3.conj().detach().requires_grad_(True)
                vi3 = d3.imag
                _ = vi3.tolist()
                del x3
                gc.collect()
                other3.imag.mul_(2.0)
                (vi3 * vi3).sum().backward()
                self.assertEqual(d3.grad.tolist(), [0.0 - 12.0j, 0.0 - 16.0j])

                # Detached conjugate mutated via no_grad unsqueeze_(0) also survives root deletion
                x4 = mkc([1.0, 2.0], [3.0, 4.0])
                other4 = x4.detach()
                d4 = x4.conj().detach().requires_grad_(True)
                with torch.no_grad():
                    d4.unsqueeze_(0)
                del x4
                gc.collect()
                self.assertIsNone(d4._base)
                other4.imag.mul_(2.0)
                self.assertEqual(d4.tolist(), [[1.0 - 6.0j, 2.0 - 8.0j]])

                # 2. Differentiable copy_() into detached single/double conjugate (real & complex source)
                for make_d in (
                    lambda t: t.conj().detach(),
                    lambda t: t.conj().conj().detach(),
                ):
                    xc = mkc([1.0, 2.0], [3.0, 4.0])
                    dc = make_d(xc)
                    vr = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    dc.copy_(vr)
                    self.assertTrue(dc.requires_grad)
                    self.assertFalse(dc.is_leaf)
                    self.assertEqual(dc.tolist(), [6.0 + 0.0j, 7.0 + 0.0j])
                    dc.real.sum().backward()
                    self.assertIsNotNone(vr.grad)
                    np.testing.assert_allclose(vr.grad.cpu().numpy(), [1.0, 1.0])

                    xc2 = mkc([1.0, 2.0], [3.0, 4.0])
                    dc2 = make_d(xc2)
                    vc = mkc([6.0, 7.0], [8.0, 9.0], requires_grad=True)
                    dc2.copy_(vc)
                    self.assertTrue(dc2.requires_grad)
                    self.assertEqual(dc2.tolist(), [6.0 + 8.0j, 7.0 + 9.0j])
                    (dc2.real + 2.0 * dc2.imag).sum().backward()
                    self.assertIsNotNone(vc.grad)
                    self.assertEqual(vc.grad.tolist(), [1.0 + 2.0j, 1.0 + 2.0j])

                # Double-conjugated detached destination: d.real = v establishes differentiable CopySlices
                xd2 = mkc([1.0, 2.0], [3.0, 4.0])
                dd2 = xd2.conj().conj().detach()
                vd2 = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                dd2.real = vd2
                self.assertTrue(dd2.requires_grad)
                self.assertFalse(dd2.is_leaf)
                self.assertEqual(xd2.tolist(), [6.0 + 3.0j, 7.0 + 4.0j])
                dd2.real.sum().backward()
                self.assertIsNotNone(vd2.grad)
                np.testing.assert_allclose(vd2.grad.cpu().numpy(), [1.0, 1.0])

                # 3. Non-leaf hook registered between two no_grad() metadata mutations
                calls1 = []
                xh1 = torch.ones(2, 2, device=dev, requires_grad=True)
                h1 = xh1 * 2.0
                with torch.no_grad():
                    h1.t_()
                h1.register_hook(lambda g: (calls1.append(tuple(g.shape)), g * 3.0)[1])
                with torch.no_grad():
                    h1.t_()
                h1.sum().backward()
                self.assertEqual(calls1, [(2, 2)])
                np.testing.assert_allclose(xh1.grad.cpu().numpy(), [[6.0, 6.0], [6.0, 6.0]])

                # Branch created between the two no_grad() mutations merges into single hook call
                calls2 = []
                xh2 = torch.ones(2, 2, device=dev, requires_grad=True)
                h2 = xh2 * 2.0
                with torch.no_grad():
                    h2.t_()
                h2.register_hook(lambda g: (calls2.append(g.tolist()), g * 3.0)[1])
                before2 = h2.sum()
                with torch.no_grad():
                    h2.t_()
                (before2 + h2.sum()).backward()
                self.assertEqual(len(calls2), 1)
                self.assertEqual(calls2[0], [[2.0, 2.0], [2.0, 2.0]])
                np.testing.assert_allclose(xh2.grad.cpu().numpy(), [[12.0, 12.0], [12.0, 12.0]])

                # 4. Non-leaf hook registered after no_grad() unsqueeze_(0) receives original (2, 2) geometry
                shapes = []
                xh3 = torch.ones(2, 2, device=dev, requires_grad=True)
                h3 = xh3 * 2.0
                with torch.no_grad():
                    h3.unsqueeze_(0)
                h3.register_hook(lambda g: (shapes.append(tuple(g.shape)), g * 5.0)[1])
                h3.sum().backward()
                self.assertEqual(shapes, [(2, 2)])
                np.testing.assert_allclose(xh3.grad.cpu().numpy(), [[10.0, 10.0], [10.0, 10.0]])

    def test_round6_root_delete_before_meta_mut_chained_copy_and_capturing_hook_gc(self):
        import gc
        import weakref

        for dev in _available_devices():
            with self.subTest(device=dev):
                def mkc(re, im, requires_grad=False):
                    t = torch.complex(
                        torch.tensor(re, dtype=torch.float32, device=dev),
                        torch.tensor(im, dtype=torch.float32, device=dev),
                    )
                    if requires_grad:
                        t = t.detach().requires_grad_(True)
                    return t

                # 1a. Delete original root BEFORE no_grad() unsqueeze_(0) on detached conjugate
                x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                root_ref = weakref.ref(x)
                other = x.detach()
                d = x.conj().detach()
                ptr = x.data_ptr()
                _ = d.tolist()
                del x
                gc.collect()
                self.assertIsNotNone(root_ref())
                with torch.no_grad():
                    d.unsqueeze_(0)
                self.assertIsNotNone(root_ref())
                self.assertIsNone(d._base)
                self.assertEqual(d.data_ptr(), ptr)
                self.assertTrue(d[:].is_conj())
                self.assertTrue(d.imag.is_neg())
                other.imag.mul_(2.0)
                self.assertEqual(d.tolist(), [[1.0 - 6.0j, 2.0 - 8.0j]])
                d.imag.add_(1.0)
                self.assertEqual(other.tolist(), [1.0 + 5.0j, 2.0 + 7.0j])
                del d, other
                gc.collect()
                self.assertIsNone(root_ref())

                # 1b. Temporary complex source with no surviving original wrapper
                dt = torch.complex(
                    torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev),
                    torch.tensor([3.0, 4.0], dtype=torch.float32, device=dev),
                ).conj().detach()
                ptr_t = dt.data_ptr()
                with torch.no_grad():
                    dt.unsqueeze_(0)
                self.assertEqual(dt.data_ptr(), ptr_t)
                self.assertTrue(dt.is_conj())
                dt.imag.add_(1.0)
                self.assertEqual(dt.tolist(), [[1.0 - 2.0j, 2.0 - 3.0j]])

                # 2a. Differentiable copy_() followed by alias mutations (x.imag, x.detach().imag, d.detach().imag)
                for mut_alias in (
                    lambda xa, da: xa.imag.add_(1.0),
                    lambda xa, da: xa.detach().imag.add_(1.0),
                    lambda xa, da: da.detach().imag.add_(-1.0),
                ):
                    xa = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    da = xa.conj().detach()
                    va = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    da.copy_(va)
                    mut_alias(xa, da)
                    self.assertEqual(da.tolist(), [6.0 - 1.0j, 7.0 - 1.0j])
                    self.assertFalse(da.is_leaf)
                    da.real.sum().backward()
                    self.assertIsNotNone(va.grad)
                    np.testing.assert_allclose(va.grad.cpu().numpy(), [1.0, 1.0])

                # 2b. Successive differentiable partial copy_() on detached conjugate
                xb = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                db = xb.conj().detach()
                vb = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                wb = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                db.copy_(vb)
                db[:1].copy_(wb[:1])
                db.real.sum().backward()
                self.assertIsNotNone(vb.grad)
                self.assertIsNotNone(wb.grad)
                np.testing.assert_allclose(vb.grad.cpu().numpy(), [0.0, 1.0])
                np.testing.assert_allclose(wb.grad.cpu().numpy(), [1.0, 0.0])

                # 2c. Successive component setters on double-conjugated detached destination
                xc = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                dc = xc.conj().conj().detach()
                vc = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                wc = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                dc.real = vc
                dc.imag = wc
                (dc.real + 2.0 * dc.imag).sum().backward()
                self.assertIsNotNone(vc.grad)
                self.assertIsNotNone(wc.grad)
                np.testing.assert_allclose(vc.grad.cpu().numpy(), [1.0, 1.0])
                np.testing.assert_allclose(wc.grad.cpu().numpy(), [2.0, 2.0])

                # 3. Self-capturing non-leaf hook on discarded graphs after no_grad() metadata mutation
                jt.sync_all(True)
                gc.collect()
                base_live = jt.liveness_info()["lived_vars"]

                def make_discarded():
                    xh = torch.ones(2, 2, device=dev, requires_grad=True)
                    hh = xh * 2.0
                    with torch.no_grad():
                        hh.t_()
                    hh.register_hook(lambda g: g + hh * 0.0)
                    return weakref.ref(hh)

                refs = [make_discarded() for _ in range(10)]
                for _ in range(3):
                    jt.sync_all(True)
                    gc.collect()
                self.assertEqual(sum(r() is not None for r in refs), 0)
                self.assertEqual(jt.liveness_info()["lived_vars"] - base_live, 0)

                # Guard: genuinely live external consumer still invokes capturing hook even after `del h`
                x_live = torch.ones(2, 2, device=dev, requires_grad=True)
                h_live = x_live * 2.0
                with torch.no_grad():
                    h_live.t_()
                h_live.register_hook(lambda g, _h=h_live: g * 3.0 + _h * 0.0)
                loss_live = h_live.sum()
                del h_live
                gc.collect()
                loss_live.backward()
                np.testing.assert_allclose(x_live.grad.cpu().numpy(), [[6.0, 6.0], [6.0, 6.0]])

    def test_detached_conj_differentiable_writeback_isolation_and_history(self):
        for dev in _available_devices():
            with self.subTest(device=dev):
                def mkc(re, im):
                    return torch.complex(
                        torch.tensor(re, dtype=torch.float32, device=dev),
                        torch.tensor(im, dtype=torch.float32, device=dev),
                    )

                makers = [
                    ("ordinary", lambda x: x.detach()),
                    ("single_conj", lambda x: x.conj().detach()),
                    ("double_conj", lambda x: x.conj().conj().detach()),
                ]

                # 1. Detached writeback never alters trainable physical root x.
                for label, make_d in makers:
                    for op_name, op, exp_v in (
                        ("add_", lambda d, v: d.add_(v), [1.0, 1.0]),
                        ("mul_", lambda d, v: d.mul_(v), [1.0, 2.0]),
                        ("setitem", lambda d, v: d.__setitem__(0, v[0]), [1.0, 0.0]),
                        ("real.add_", lambda d, v: d.real.add_(v), [1.0, 1.0]),
                        ("copy_", lambda d, v: d.copy_(v), [1.0, 1.0]),
                        ("real.copy_", lambda d, v: d.real.copy_(v), [1.0, 1.0]),
                    ):
                        x = mkc([1.0, 2.0], [3.0, 4.0]).detach().requires_grad_(True)
                        d = make_d(x)
                        v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                        op(d, v)
                        self.assertTrue(x.is_leaf, f"{dev}/{label}/{op_name}")
                        x.real.sum().backward()
                        self.assertIsNotNone(x.grad)
                        np.testing.assert_allclose(x.grad.real.cpu().numpy(), [1.0, 1.0])
                        self.assertIsNone(v.grad, f"{dev}/{label}/{op_name}")
                        d.real.sum().backward()
                        self.assertIsNotNone(v.grad)
                        np.testing.assert_allclose(v.grad.cpu().numpy(), exp_v)

                # 2. Direct, sliced, indexed, and component differentiable mutations after copy_().
                for label, make_d in makers:
                    # d.mul_(2)
                    x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d = make_d(x)
                    v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d.copy_(v)
                    d.mul_(2.0)
                    d.real.sum().backward()
                    np.testing.assert_allclose(v.grad.cpu().numpy(), [2.0, 2.0])

                    # d.mul_(w) with both operands trainable
                    x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d = make_d(x)
                    v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    w = torch.tensor([2.0, 5.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d.copy_(v)
                    d.mul_(w)
                    d.real.sum().backward()
                    np.testing.assert_allclose(v.grad.cpu().numpy(), [2.0, 5.0])
                    np.testing.assert_allclose(w.grad.cpu().numpy(), [6.0, 7.0])

                    # d[:1].mul_(3)
                    x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d = make_d(x)
                    v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d.copy_(v)
                    d[:1].mul_(3.0)
                    d.real.sum().backward()
                    np.testing.assert_allclose(v.grad.cpu().numpy(), [3.0, 1.0])

                    # d[0] = 5.
                    x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d = make_d(x)
                    v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d.copy_(v)
                    d[0] = 5.0
                    d.real.sum().backward()
                    np.testing.assert_allclose(v.grad.cpu().numpy(), [0.0, 1.0])

                    # d[0] = w[0]
                    x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d = make_d(x)
                    v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    w = torch.tensor([2.0, 5.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d.copy_(v)
                    d[0] = w[0]
                    d.real.sum().backward()
                    np.testing.assert_allclose(v.grad.cpu().numpy(), [0.0, 1.0])
                    np.testing.assert_allclose(w.grad.cpu().numpy(), [1.0, 0.0])

                    # d.add_(w)
                    x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d = make_d(x)
                    v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    w = torch.tensor([2.0, 5.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d.copy_(v)
                    d.add_(w)
                    d.real.sum().backward()
                    np.testing.assert_allclose(v.grad.cpu().numpy(), [1.0, 1.0])
                    np.testing.assert_allclose(w.grad.cpu().numpy(), [1.0, 1.0])

                    # d.real = v; d.real.mul_(3)
                    x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d = make_d(x)
                    v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d.real = v
                    d.real.mul_(3.0)
                    d.real.sum().backward()
                    np.testing.assert_allclose(v.grad.cpu().numpy(), [3.0, 3.0])

                    # Pre-existing real view reflects d.copy_(v)
                    x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d = make_d(x)
                    r = d.real
                    v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d.copy_(v)
                    self.assertTrue(r.requires_grad)
                    r.sum().backward()
                    np.testing.assert_allclose(v.grad.cpu().numpy(), [1.0, 1.0])

                    # no_grad write keeps identity backward vs differentiable write
                    x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d = make_d(x)
                    v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d.copy_(v)
                    with torch.no_grad():
                        d.mul_(2.0)
                    d.real.sum().backward()
                    np.testing.assert_allclose(v.grad.cpu().numpy(), [1.0, 1.0])

                    # Saved-tensor in-place version check remains active
                    x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d = make_d(x)
                    v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d.copy_(v)
                    y = d.sin()
                    d.mul_(2.0)
                    with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
                        y.real.sum().backward()

                # Complex operand physical conjugate parity + Wirtinger gradients
                x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                d = x.conj().detach()
                vc = mkc([6.0, 7.0], [2.0, 5.0]).detach().requires_grad_(True)
                wc = mkc([2.0, 3.0], [1.0, 4.0]).detach().requires_grad_(True)
                d.copy_(vc)
                d.mul_(wc)
                d.real.sum().backward()
                self.assertEqual(d.tolist(), [10.0 + 10.0j, 1.0 + 43.0j])
                self.assertEqual(x.tolist(), [10.0 - 10.0j, 1.0 - 43.0j])
                self.assertEqual(vc.grad.tolist(), [2.0 - 1.0j, 3.0 - 4.0j])
                self.assertEqual(wc.grad.tolist(), [6.0 - 2.0j, 7.0 - 5.0j])

    def test_detached_conj_post_refresh_hooks_and_o1_alias_liveness(self):
        import gc

        for dev in _available_devices():
            with self.subTest(device=dev):
                def mkc(re, im):
                    return torch.complex(
                        torch.tensor(re, dtype=torch.float32, device=dev),
                        torch.tensor(im, dtype=torch.float32, device=dev),
                    )

                for label, make_d in (
                    ("single_conj", lambda x: x.conj().detach()),
                    ("double_conj", lambda x: x.conj().conj().detach()),
                ):
                    # Hook registered AFTER alias refresh merges pre- and post-refresh branches.
                    x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d = make_d(x)
                    v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d.copy_(v)
                    before = d.real.sum()
                    x.imag.add_(1.0)
                    _ = d.tolist()
                    calls = []
                    d.register_hook(lambda g: calls.append(g.tolist()) or g * 3.0)
                    (before + d.real.sum()).backward()
                    self.assertEqual(calls, [[2.0 + 0.0j, 2.0 + 0.0j]], f"{dev}/{label}")
                    np.testing.assert_allclose(v.grad.cpu().numpy(), [6.0, 6.0])

                    # no_grad unsqueeze_(0) + alias refresh + post-refresh hook preserves origin geometry.
                    x2 = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d2 = make_d(x2)
                    v2 = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d2.copy_(v2)
                    with torch.no_grad():
                        d2.unsqueeze_(0)
                    x2.imag.add_(1.0)
                    _ = d2.tolist()
                    calls2 = []
                    d2.register_hook(lambda g: calls2.append((tuple(g.shape), g.tolist())) or g * 3.0)
                    d2.real.sum().backward()
                    self.assertEqual(calls2, [((2,), [1.0 + 0.0j, 1.0 + 0.0j])], f"{dev}/{label}")
                    np.testing.assert_allclose(v2.grad.cpu().numpy(), [3.0, 3.0])

                del x, d, v, before, calls, x2, d2, v2, calls2

                # Capturing-hook cyclic GC after alias refresh leaks 0 live Vars.
                gc.collect()
                jt.sync_all(True)
                hook_base_live = jt.liveness_info()["lived_vars"]

                def make_refreshed_capturing_hook():
                    xh = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    dh = xh.conj().detach()
                    vh = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    dh.copy_(vh)
                    xh.imag.add_(1.0)
                    _ = dh.tolist()
                    dh.register_hook(lambda g, _d=dh: g * 3.0 + _d * 0.0)

                make_refreshed_capturing_hook()
                for _ in range(3):
                    gc.collect()
                    jt.sync_all(True)
                self.assertEqual(jt.liveness_info()["lived_vars"], hook_base_live, f"{dev} capturing-hook GC leak")

                # O(1) synchronized liveness across repeated alias updates (direct root & sibling).
                for mode in ("direct", "sibling"):
                    gc.collect()
                    jt.sync_all(True)
                    base_live = jt.liveness_info()["lived_vars"]

                    def run_alias_loop():
                        xl = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                        dl = xl.conj().detach()
                        sib = xl.conj().detach() if mode == "sibling" else None
                        vl = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                        dl.copy_(vl)
                        counts = []
                        with torch.no_grad():
                            for step in range(51):
                                if step in (0, 10, 30, 50):
                                    gc.collect()
                                    jt.sync_all(True)
                                    counts.append(jt.liveness_info()["lived_vars"] - base_live)
                                if mode == "direct":
                                    xl.imag.add_(1.0)
                                else:
                                    sib.imag.add_(1.0)
                                _ = dl.tolist()
                        self.assertEqual(counts[1], counts[2], f"{dev}/{mode}: {counts}")
                        self.assertEqual(counts[2], counts[3], f"{dev}/{mode}: {counts}")
                        dl.real.sum().backward()
                        np.testing.assert_allclose(vl.grad.cpu().numpy(), [1.0, 1.0])

                    run_alias_loop()
                    gc.collect()
                    jt.sync_all(True)
                    self.assertEqual(jt.liveness_info()["lived_vars"], base_live, f"{dev}/{mode} teardown leak")

    def test_detached_conj_materialized_children_versions_and_successive_copies(self):
        for dev in _available_devices():
            with self.subTest(device=dev):
                def mkc(re, im):
                    return torch.complex(
                        torch.tensor(re, dtype=torch.float32, device=dev),
                        torch.tensor(im, dtype=torch.float32, device=dev),
                    )

                makers = [
                    ("ordinary", lambda x: x.detach()),
                    ("single_conj", lambda x: x.conj().detach()),
                    ("double_conj", lambda x: x.conj().conj().detach()),
                ]

                for label, make_d in makers:
                    # 1. Materialized .real, .imag, slice, and .conj() children stay coherent
                    #    immediately after parent differentiable copy_(), including under no_grad().
                    x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d = make_d(x)
                    r = d.real
                    im = d.imag
                    sl = d[:1]
                    dc = d.conj()
                    _ = r.tolist()
                    _ = im.tolist()
                    _ = sl.tolist()
                    _ = dc.tolist()
                    v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d.copy_(v)
                    with torch.no_grad():
                        self.assertEqual(r.tolist(), [6.0, 7.0], f"{dev}/{label}")
                        self.assertEqual(r[0].item(), 6.0, f"{dev}/{label}")
                        self.assertEqual(r.sum().item(), 13.0, f"{dev}/{label}")
                        self.assertEqual((r * r).sum().item(), 85.0, f"{dev}/{label}")
                        np.testing.assert_allclose(r.detach().cpu().numpy(), [6.0, 7.0])
                        self.assertEqual(im.tolist(), [0.0, 0.0], f"{dev}/{label}")
                        self.assertEqual(sl.tolist(), [6.0 + 0.0j], f"{dev}/{label}")
                        self.assertEqual(dc.tolist(), [6.0 - 0.0j, 7.0 - 0.0j], f"{dev}/{label}")

                    # 2. Differentiable mutation followed by a second mutation while retaining an
                    #    older child (both materialized and unmaterialized before the second write).
                    for materialize_child in (True, False):
                        x2 = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                        d2 = make_d(x2)
                        v2 = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                        w2 = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                        d2.copy_(v2)
                        r2 = d2.real
                        sl2 = d2[:1]
                        if materialize_child:
                            _ = r2.tolist()
                            _ = sl2.tolist()
                        d2.mul_(w2)
                        self.assertEqual(r2.tolist(), [48.0, 63.0], f"{dev}/{label}/mat={materialize_child}")
                        self.assertEqual(d2.real.tolist(), [48.0, 63.0])
                        self.assertEqual(sl2.tolist(), [48.0 + 0.0j])
                        r2.sum().backward()
                        np.testing.assert_allclose(v2.grad.cpu().numpy(), [8.0, 9.0])
                        np.testing.assert_allclose(w2.grad.cpu().numpy(), [6.0, 7.0])

                    # 3. Exact +1 shared logical version increment per public mutation.
                    x3 = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d3 = make_d(x3)
                    v3 = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    self.assertEqual((x3._version, d3._version), (0, 0), f"{dev}/{label}")
                    d3.copy_(v3)
                    self.assertEqual((x3._version, d3._version), (1, 1), f"{dev}/{label}")
                    d3.mul_(2.0)
                    self.assertEqual((x3._version, d3._version), (2, 2), f"{dev}/{label}")
                    d3.mul_(v3)
                    self.assertEqual((x3._version, d3._version), (3, 3), f"{dev}/{label}")
                    d3[0] = v3[0]
                    self.assertEqual((x3._version, d3._version), (4, 4), f"{dev}/{label}")
                    d3[:1].add_(v3[:1])
                    self.assertEqual((x3._version, d3._version), (5, 5), f"{dev}/{label}")
                    d3.real.copy_(v3)
                    self.assertEqual((x3._version, d3._version), (6, 6), f"{dev}/{label}")

                    # 4. Successive full differentiable copies preserve an explicit zero-gradient
                    #    edge to the overwritten source without reconnecting physical root x.
                    x4 = mkc([1.0, 2.0], [3.0, 4.0]).detach().requires_grad_(True)
                    d4 = make_d(x4)
                    v4 = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    w4 = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d4.copy_(v4)
                    r4 = d4.real
                    _ = r4.tolist()
                    d4.copy_(w4)
                    self.assertEqual(r4.tolist(), [8.0, 9.0], f"{dev}/{label}")
                    self.assertTrue(x4.is_leaf, f"{dev}/{label}")
                    gv, gw = torch.autograd.grad(r4.sum(), (v4, w4), retain_graph=True)
                    np.testing.assert_allclose(gv.cpu().numpy(), [0.0, 0.0])
                    np.testing.assert_allclose(gw.cpu().numpy(), [1.0, 1.0])
                    d4.real.sum().backward()
                    self.assertIsNotNone(v4.grad)
                    self.assertIsNotNone(w4.grad)
                    np.testing.assert_allclose(v4.grad.cpu().numpy(), [0.0, 0.0])
                    np.testing.assert_allclose(w4.grad.cpu().numpy(), [1.0, 1.0])
                    self.assertIsNone(x4.grad)
                    x4.real.sum().backward()
                    np.testing.assert_allclose(x4.grad.real.cpu().numpy(), [1.0, 1.0])

                # 5. Autograd-disconnected dtype views also advance _version by exactly +1.
                xdt = torch.tensor([1, 2], dtype=torch.int32, device=dev)
                dt = xdt.view(torch.float32)
                self.assertEqual((xdt._version, dt._version), (0, 0))
                dt.add_(1.0)
                self.assertEqual((xdt._version, dt._version), (1, 1))

                xdt2 = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                dt2 = xdt2.view(torch.int32)
                self.assertEqual((xdt2._version, dt2._version), (0, 0))
                dt2.add_(1)
                self.assertEqual((xdt2._version, dt2._version), (1, 1))
                self.assertTrue(xdt2.is_leaf)

    def test_preexisting_hooks_across_mutations_and_empty_conj_versions(self):
        for dev in _available_devices():
            with self.subTest(device=dev):
                def mkc(re, im):
                    return torch.complex(
                        torch.tensor(re, dtype=torch.float32, device=dev),
                        torch.tensor(im, dtype=torch.float32, device=dev),
                    )

                makers = [
                    ("ordinary", lambda x: x.detach()),
                    ("single_conj", lambda x: x.conj().detach()),
                    ("double_conj", lambda x: x.conj().conj().detach()),
                ]

                for label, make_d in makers:
                    # 1. Pre-existing hook between two differentiable copies fires once on the
                    #    overwritten destination and does not scale the replacement source grad.
                    x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d = make_d(x)
                    v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    w = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d.copy_(v)
                    hits = []
                    d.register_hook(lambda g: hits.append(g.tolist()) or g * 3.0)
                    d.copy_(w)
                    d.real.sum().backward()
                    self.assertEqual(hits, [[0.0 + 0.0j, 0.0 + 0.0j]], f"{dev}/{label}")
                    np.testing.assert_allclose(v.grad.cpu().numpy(), [0.0, 0.0])
                    np.testing.assert_allclose(w.grad.cpu().numpy(), [1.0, 1.0])

                    # 2. Removing the pre-existing hook after overwrite suppresses it cleanly.
                    x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d = make_d(x)
                    v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    w = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d.copy_(v)
                    hits = []
                    handle = d.register_hook(lambda g: hits.append(1) or g * 3.0)
                    d.copy_(w)
                    handle.remove()
                    d.real.sum().backward()
                    self.assertEqual(hits, [], f"{dev}/{label}")
                    np.testing.assert_allclose(v.grad.cpu().numpy(), [0.0, 0.0])
                    np.testing.assert_allclose(w.grad.cpu().numpy(), [1.0, 1.0])

                    # 3. Pre-existing hook + mul_(2) + post-mutation hook fire on their own nodes.
                    x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d = make_d(x)
                    v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d.copy_(v)
                    c1, c2 = [], []
                    d.register_hook(lambda g: c1.append(g.tolist()) or g * 3.0)
                    d.mul_(2.0)
                    d.register_hook(lambda g: c2.append(g.tolist()) or g * 5.0)
                    d.real.sum().backward()
                    self.assertEqual(c2, [[1.0 + 0.0j, 1.0 + 0.0j]], f"{dev}/{label}")
                    self.assertEqual(c1, [[10.0 + 0.0j, 10.0 + 0.0j]], f"{dev}/{label}")
                    np.testing.assert_allclose(v.grad.cpu().numpy(), [30.0, 30.0])

                    # 4. Pre-existing hook across add_(w) and sliced copy_(w[:1]).
                    x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d = make_d(x)
                    v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    w = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d.copy_(v)
                    hits = []
                    d.register_hook(lambda g: hits.append(g.tolist()) or g * 3.0)
                    d.add_(w)
                    d.real.sum().backward()
                    self.assertEqual(hits, [[1.0 + 0.0j, 1.0 + 0.0j]], f"{dev}/{label}")
                    np.testing.assert_allclose(v.grad.cpu().numpy(), [3.0, 3.0])
                    np.testing.assert_allclose(w.grad.cpu().numpy(), [1.0, 1.0])

                    x = mkc([1.0, 2.0], [3.0, 4.0]).detach()
                    d = make_d(x)
                    v = torch.tensor([6.0, 7.0], dtype=torch.float32, device=dev, requires_grad=True)
                    w = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                    d.copy_(v)
                    hits = []
                    d.register_hook(lambda g: hits.append(g.tolist()) or g * 3.0)
                    d[:1].copy_(w[:1])
                    d.real.sum().backward()
                    self.assertEqual(hits, [[0.0 + 0.0j, 1.0 + 0.0j]], f"{dev}/{label}")
                    np.testing.assert_allclose(v.grad.cpu().numpy(), [0.0, 3.0])
                    np.testing.assert_allclose(w.grad.cpu().numpy(), [1.0, 0.0])

                    # 5. Empty detached conjugate destinations increment both logical _version
                    #    and native _saved_storage_version() by exactly +1.
                    for op_name, op in (
                        ("copy_", lambda dst, src: dst.copy_(src)),
                        ("mul_", lambda dst, src: dst.mul_(src)),
                        ("real.copy_", lambda dst, src: dst.real.copy_(src)),
                        ("add_1", lambda dst, src: dst.add_(1.0)),
                    ):
                        xe = torch.empty((0, 2), dtype=torch.complex64, device=dev)
                        de = make_d(xe)
                        ve = torch.ones((0, 2), dtype=torch.float32, device=dev, requires_grad=True)
                        sv_x0 = xe._saved_storage_version()[2]
                        sv_d0 = de._saved_storage_version()[2]
                        self.assertEqual((xe._version, de._version), (0, 0))
                        op(de, ve)
                        self.assertEqual((xe._version, de._version), (1, 1), f"{dev}/{label}/{op_name}")
                        if label != "ordinary":
                            self.assertEqual(xe._saved_storage_version()[2] - sv_x0, 1, f"{dev}/{label}/{op_name}")
                            self.assertEqual(de._saved_storage_version()[2] - sv_d0, 1, f"{dev}/{label}/{op_name}")

                # 6. Ordinary non-leaf root hooks across mul_, sliced copy_, and unrelated sibling write.
                xo = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                ao = xo * 2.0
                c1, c2 = [], []
                ao.register_hook(lambda g: c1.append(g.tolist()) or g * 3.0)
                ao.mul_(3.0)
                ao.register_hook(lambda g: c2.append(g.tolist()) or g * 5.0)
                ao.sum().backward()
                self.assertEqual(c2, [[1.0, 1.0]])
                self.assertEqual(c1, [[15.0, 15.0]])
                np.testing.assert_allclose(xo.grad.cpu().numpy(), [90.0, 90.0])

                xo2 = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                wo2 = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                ao2 = xo2 * 2.0
                c_sl = []
                ao2.register_hook(lambda g: c_sl.append(g.tolist()) or g * 3.0)
                ao2[:1].copy_(wo2[:1])
                ao2.sum().backward()
                self.assertEqual(c_sl, [[0.0, 1.0]])
                np.testing.assert_allclose(xo2.grad.cpu().numpy(), [0.0, 6.0])
                np.testing.assert_allclose(wo2.grad.cpu().numpy(), [1.0, 0.0])

                # Sibling view hook stays on the pre-mutation edge and never transfers onto
                # a refreshed autograd edge after base mutations (PyTorch 2.11 oracle parity).
                xs = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                as_ = xs * 2.0
                sl = as_[:1]
                c_sib = []
                sl.register_hook(lambda g: c_sib.append(g.tolist()) or g * 5.0)
                as_[1] = 9.0
                sl.sum().backward()
                self.assertEqual(c_sib, [])
                np.testing.assert_allclose(xs.grad.cpu().numpy(), [2.0, 0.0])

                # Pre-mutation + post-mutation branches: hook fires once on pre-mutation edge only.
                for mut_name, mut_fn, exp_grad in (
                    ("setitem", lambda h: h.__setitem__(1, 9.0), [12.0, 0.0]),
                    ("mul_2", lambda h: h.mul_(2.0), [14.0, 0.0]),
                    ("add_1", lambda h: h.add_(1.0), [12.0, 0.0]),
                ):
                    xb = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                    hb = xb * 2.0
                    slb = hb[:1]
                    hits_b = []
                    slb.register_hook(lambda g: hits_b.append(g.tolist()) or g * 5.0)
                    before = slb.sum()
                    mut_fn(hb)
                    (before + slb.sum()).backward()
                    self.assertEqual(hits_b, [[1.0]], f"{dev}/{mut_name}")
                    np.testing.assert_allclose(xb.grad.cpu().numpy(), exp_grad)

                # Sibling view hook must not scale replacement source grad on slice copy_().
                xc = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                wc = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                hc = xc * 2.0
                slc = hc[:1]
                hits_c = []
                slc.register_hook(lambda g: hits_c.append(g.tolist()) or g * 5.0)
                hc[:1].copy_(wc[:1])
                slc.sum().backward()
                self.assertEqual(hits_c, [])
                np.testing.assert_allclose(xc.grad.cpu().numpy(), [0.0, 0.0])
                np.testing.assert_allclose(wc.grad.cpu().numpy(), [1.0, 0.0])

                # Mixed grad-mode t_() followed by no_grad() unsqueeze_(0): no hook, identity hook,
                # and removed hook all produce identical weighted gradients, including non-square.
                w_mix = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=torch.float32, device=dev)
                for hook_mode in ("none", "identity", "removed"):
                    xm_h = torch.ones(2, 2, dtype=torch.float32, device=dev, requires_grad=True)
                    hm = xm_h * 2.0
                    if hook_mode == "identity":
                        hm.register_hook(lambda g: g)
                    elif hook_mode == "removed":
                        handle = hm.register_hook(lambda g: g)
                        handle.remove()
                    hm.t_()
                    with torch.no_grad():
                        hm.unsqueeze_(0)
                    (hm * w_mix).sum().backward()
                    np.testing.assert_allclose(xm_h.grad.cpu().numpy(), [[2.0, 6.0], [4.0, 8.0]])

                # Mixed grad-mode t_() + no_grad unsqueeze_(0) with hooks before & after.
                xm_ba = torch.ones(2, 2, dtype=torch.float32, device=dev, requires_grad=True)
                hm_ba = xm_ba * 2.0
                mix_log = []
                hm_ba.register_hook(lambda g: mix_log.append(("before", list(g.shape))) or g * 3.0)
                hm_ba.t_()
                with torch.no_grad():
                    hm_ba.unsqueeze_(0)
                hm_ba.register_hook(lambda g: mix_log.append(("after", list(g.shape))) or g * 5.0)
                (hm_ba * w_mix).sum().backward()
                self.assertEqual(mix_log, [("before", [2, 2]), ("after", [2, 2])])
                np.testing.assert_allclose(xm_ba.grad.cpu().numpy(), [[30.0, 90.0], [60.0, 120.0]])

                # Non-square (2, 3) mixed grad-mode t_() + no_grad unsqueeze_(0) with identity hook.
                x_ns = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                h_ns = x_ns * 2.0
                h_ns.register_hook(lambda g: g)
                h_ns.t_()
                with torch.no_grad():
                    h_ns.unsqueeze_(0)
                w_ns = torch.arange(1.0, 7.0, dtype=torch.float32, device=dev).reshape(1, 3, 2)
                (h_ns * w_ns).sum().backward()
                np.testing.assert_allclose(x_ns.grad.cpu().numpy(), [[2.0, 6.0, 10.0], [4.0, 8.0, 12.0]])

                # Deep capturing-hook GC across 64, 65, and 100 grad-mode transposes (no fixed cutoff),
                # plus mixed grad-mode + no_grad metadata chain and a live external-consumer control.
                import gc
                import weakref
                for n_steps in (64, 65, 100):
                    jt.sync_all(True)
                    gc.collect()
                    base_live = jt.liveness_info()["lived_vars"]

                    def make_deep_discarded(steps):
                        xd = torch.ones(2, 2, dtype=torch.float32, device=dev, requires_grad=True)
                        hd = xd * 2.0
                        hd.register_hook(lambda g: g + hd * 0.0)
                        for _ in range(steps):
                            hd.t_()
                        return weakref.ref(hd)

                    refs = [make_deep_discarded(n_steps) for _ in range(4)]
                    for _ in range(4):
                        jt.sync_all(True)
                        gc.collect()
                    self.assertEqual(sum(r() is not None for r in refs), 0, f"{dev}/n={n_steps}")
                    self.assertEqual(jt.liveness_info()["lived_vars"] - base_live, 0, f"{dev}/n={n_steps}")

                # Mixed grad-mode t_() + no_grad unsqueeze_(0) capturing-hook GC also leaks 0 Vars.
                jt.sync_all(True)
                gc.collect()
                mix_base = jt.liveness_info()["lived_vars"]

                def make_mixed_discarded():
                    xd = torch.ones(2, 2, dtype=torch.float32, device=dev, requires_grad=True)
                    hd = xd * 2.0
                    hd.register_hook(lambda g: g + hd * 0.0)
                    hd.t_()
                    with torch.no_grad():
                        hd.unsqueeze_(0)
                    return weakref.ref(hd)

                mix_refs = [make_mixed_discarded() for _ in range(4)]
                for _ in range(4):
                    jt.sync_all(True)
                    gc.collect()
                self.assertEqual(sum(r() is not None for r in mix_refs), 0, f"{dev}/mixed_gc")
                self.assertEqual(jt.liveness_info()["lived_vars"] - mix_base, 0, f"{dev}/mixed_gc")

                # Live external consumer still invokes capturing hook after 70 grad-mode transposes,
                # and collects cleanly to 0 live Vars once the loss is dropped.
                jt.sync_all(True)
                gc.collect()
                ext_base = jt.liveness_info()["lived_vars"]

                def run_live_ext():
                    x_ext = torch.ones(2, 2, dtype=torch.float32, device=dev, requires_grad=True)
                    h_ext = x_ext * 2.0
                    h_ext.register_hook(lambda g, _h=h_ext: g * 3.0 + _h * 0.0)
                    for _ in range(70):
                        h_ext.t_()
                    loss_ext = h_ext.sum()
                    del h_ext
                    gc.collect()
                    loss_ext.backward()
                    np.testing.assert_allclose(x_ext.grad.cpu().numpy(), [[6.0, 6.0], [6.0, 6.0]])

                run_live_ext()
                for _ in range(3):
                    jt.sync_all(True)
                    gc.collect()
                self.assertEqual(jt.liveness_info()["lived_vars"] - ext_base, 0, f"{dev}/ext_gc")

        # 7. Meta detached conjugate also increments logical and native versions by exactly +1.
        xm = torch.empty((2,), dtype=torch.complex64, device="meta")
        dm = xm.conj().detach()
        vm = torch.ones((2,), dtype=torch.float32, device="meta", requires_grad=True)
        sv_m0 = xm._saved_storage_version()[2]
        dm.add_(vm)
        self.assertEqual((xm._version, dm._version), (1, 1))
        self.assertEqual(xm._saved_storage_version()[2] - sv_m0, 1)

    def test_round11_differentiable_view_hooks_meta_nograd_value_mut_and_gc(self):
        import gc
        import weakref

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                # 1. Non-commuting hooks across grad-mode metadata ops on a non-square sliced view.
                for op_name, mutate in [
                    ("t_", lambda y: y.t_()),
                    ("transpose_", lambda y: y.transpose_(0, 1)),
                    ("unsqueeze_", lambda y: y.unsqueeze_(0)),
                    ("squeeze_", lambda y: y.squeeze_(0)),
                ]:
                    x = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                    h = x * 2.0
                    y = h[:1]
                    hits = []
                    y.register_hook(lambda g, _h=hits: _h.append(("before", tuple(g.shape))) or g * 3.0)
                    mutate(y)
                    y.register_hook(lambda g, _h=hits: _h.append(("after", tuple(g.shape))) or g + 1.0)
                    y.sum().backward()
                    self.assertEqual(hits, [("before", (1, 3)), ("after", (1, 3))], f"{dev}/{op_name}")
                    np.testing.assert_allclose(
                        x.grad.cpu().numpy(), [[8.0, 8.0, 8.0], [0.0, 0.0, 0.0]],
                        err_msg=f"{dev}/{op_name}",
                    )

                # Removing pre-mutation hook keeps post-mutation hook on original shape.
                x = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                h = x * 2.0
                y = h[:1]
                hits = []
                hd1 = y.register_hook(lambda g: hits.append(("h1", tuple(g.shape))) or g * 3.0)
                y.t_()
                y.register_hook(lambda g: hits.append(("h2", tuple(g.shape))) or g + 1.0)
                hd1.remove()
                y.sum().backward()
                self.assertEqual(hits, [("h2", (1, 3))], f"{dev}/remove_handle")
                np.testing.assert_allclose(x.grad.cpu().numpy(), [[4.0, 4.0, 4.0], [0.0, 0.0, 0.0]])

                # Both root hook and view hook across view.t_().
                x = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                h = x * 2.0
                y = h[:1]
                hits = []
                h.register_hook(lambda g: hits.append(("h", tuple(g.shape))) or g * 2.0)
                y.register_hook(lambda g: hits.append(("y1", tuple(g.shape))) or g * 3.0)
                y.t_()
                y.register_hook(lambda g: hits.append(("y2", tuple(g.shape))) or g + 1.0)
                y.sum().backward()
                self.assertEqual(hits, [("y1", (1, 3)), ("y2", (1, 3)), ("h", (2, 3))])
                np.testing.assert_allclose(x.grad.cpu().numpy(), [[16.0, 16.0, 16.0], [0.0, 0.0, 0.0]])

                # 2. Base mutations under no_grad() rebase hooked views and chained views.
                for name, mutate_base in [
                    ("setitem", lambda h: h.__setitem__(1, 9.0)),
                    ("add_", lambda h: h.add_(1.0)),
                    ("mul_", lambda h: h.mul_(2.0)),
                    ("copy_", lambda h: h.copy_(torch.tensor([3.0, 4.0], device=dev))),
                ]:
                    x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                    h = x * 2.0
                    sl = h[:1]
                    hits = []
                    sl.register_hook(lambda g, _h=hits: _h.append(g.detach().cpu().tolist()) or g * 5.0)
                    before = sl.sum()
                    with torch.no_grad():
                        mutate_base(h)
                    (before + sl.sum()).backward()
                    self.assertEqual(hits, [[1.0]], f"{dev}/ng_with_before/{name}")
                    np.testing.assert_allclose(x.grad.cpu().numpy(), [12.0, 0.0], err_msg=f"{dev}/ng_with_before/{name}")

                    x2 = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                    h2 = x2 * 2.0
                    sl2 = h2[:1]
                    hits2 = []
                    sl2.register_hook(lambda g, _h=hits2: _h.append(g.detach().cpu().tolist()) or g * 5.0)
                    with torch.no_grad():
                        mutate_base(h2)
                    sl2.sum().backward()
                    self.assertEqual(hits2, [], f"{dev}/ng_no_before/{name}")
                    np.testing.assert_allclose(x2.grad.cpu().numpy(), [2.0, 0.0], err_msg=f"{dev}/ng_no_before/{name}")

                # Root hook survives no_grad base mutation while child view hook rebases away.
                x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                h = x * 2.0
                sl = h[:1]
                hits = []
                h.register_hook(lambda g: hits.append(("h", g.detach().cpu().tolist())) or g * 3.0)
                sl.register_hook(lambda g: hits.append(("sl", g.detach().cpu().tolist())) or g * 5.0)
                with torch.no_grad():
                    h.mul_(2.0)
                sl.sum().backward()
                self.assertEqual(hits, [("h", [1.0, 0.0])])
                np.testing.assert_allclose(x.grad.cpu().numpy(), [6.0, 0.0])

                # Chained view z = y[:, :2] rebases past hooked intermediate view y after no_grad base write.
                x = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                h = x * 2.0
                y = h[:1]
                z = y[:, :2]
                hits = []
                y.register_hook(lambda g: hits.append(("y", tuple(g.shape))) or g * 5.0)
                with torch.no_grad():
                    h[1] = 9.0
                z.sum().backward()
                self.assertEqual(hits, [])
                np.testing.assert_allclose(x.grad.cpu().numpy(), [[2.0, 2.0, 0.0], [0.0, 0.0, 0.0]])

                # 3. Value mutations through the hooked view itself bypass view hooks, keep root hooks & pre-mut edges.
                for name, mutate_view, exp_grad_no_before, exp_grad_with_before in [
                    ("add_", lambda sl: sl.add_(1.0), [2.0, 0.0], [12.0, 0.0]),
                    ("mul_", lambda sl: sl.mul_(2.0), [4.0, 0.0], [14.0, 0.0]),
                    ("neg_", lambda sl: sl.neg_(), [-2.0, 0.0], [8.0, 0.0]),
                    ("clamp_", lambda sl: sl.clamp_(0.0, 5.0), [2.0, 0.0], [12.0, 0.0]),
                    ("relu_", lambda sl: torch.nn.functional.relu(sl, inplace=True), [2.0, 0.0], [12.0, 0.0]),
                    ("sub_", lambda sl: sl.sub_(1.0), [2.0, 0.0], [12.0, 0.0]),
                    ("div_", lambda sl: sl.div_(2.0), [1.0, 0.0], [11.0, 0.0]),
                    ("square_", lambda sl: sl.square_(), [8.0, 0.0], [18.0, 0.0]),
                ]:
                    x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                    h = x * 2.0
                    sl = h[:1]
                    hits = []
                    sl.register_hook(lambda g, _h=hits: _h.append(g.detach().cpu().tolist()) or g * 5.0)
                    mutate_view(sl)
                    sl.sum().backward()
                    self.assertEqual(hits, [], f"{dev}/self_mut/{name}")
                    np.testing.assert_allclose(x.grad.cpu().numpy(), exp_grad_no_before, err_msg=f"{dev}/self_mut/{name}")

                    x2 = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                    h2 = x2 * 2.0
                    sl2 = h2[:1]
                    hits2 = []
                    sl2.register_hook(lambda g, _h=hits2: _h.append(g.detach().cpu().tolist()) or g * 5.0)
                    before2 = sl2.sum()
                    mutate_view(sl2)
                    (before2 + sl2.sum()).backward()
                    self.assertEqual(hits2, [[1.0]], f"{dev}/self_mut_before/{name}")
                    np.testing.assert_allclose(x2.grad.cpu().numpy(), exp_grad_with_before, err_msg=f"{dev}/self_mut_before/{name}")

                # Self-aliasing explicit RHS (`sl.add_(sl)`, `sl[0] = sl[0] * 3`) still fires hook on explicit RHS only.
                x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                h = x * 2.0
                sl = h[:1]
                hits = []
                sl.register_hook(lambda g: hits.append(g.detach().cpu().tolist()) or g * 5.0)
                sl.add_(sl)
                sl.sum().backward()
                self.assertEqual(hits, [[1.0]])
                np.testing.assert_allclose(x.grad.cpu().numpy(), [12.0, 0.0])

                x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                h = x * 2.0
                sl = h[:1]
                hits = []
                sl.register_hook(lambda g: hits.append(g.detach().cpu().tolist()) or g * 5.0)
                sl[0] = sl[0] * 3.0
                sl.sum().backward()
                self.assertEqual(hits, [[3.0]])
                np.testing.assert_allclose(x.grad.cpu().numpy(), [30.0, 0.0])

                # copy_, zero_, fill_, setitem bypass view hook while firing root hook with zero grad.
                for name, mutate_view in [
                    ("copy_", lambda sl, w: sl.copy_(w)),
                    ("zero_", lambda sl, w: sl.zero_()),
                    ("fill_", lambda sl, w: sl.fill_(5.0)),
                    ("setitem", lambda sl, w: sl.__setitem__(0, w[0])),
                ]:
                    x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                    w = torch.tensor([3.0], dtype=torch.float32, device=dev, requires_grad=True)
                    h = x * 2.0
                    sl = h[:1]
                    hits = []
                    h.register_hook(lambda g, _h=hits: _h.append(("h", g.detach().cpu().tolist())) or g + 1.0)
                    sl.register_hook(lambda g, _h=hits: _h.append(("sl", g.detach().cpu().tolist())) or g + 10.0)
                    mutate_view(sl, w)
                    sl.sum().backward()
                    self.assertEqual(hits, [("h", [0.0, 0.0])], f"{dev}/overwrite/{name}")
                    np.testing.assert_allclose(x.grad.cpu().numpy(), [2.0, 2.0], err_msg=f"{dev}/overwrite/{name}")

                # Post-mutation hook attaches to rebased view while pre-mutation hook stays on pre-mutation consumer.
                x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                h = x * 2.0
                sl = h[:1]
                hits = []
                sl.register_hook(lambda g: hits.append(("sl1", g.detach().cpu().tolist())) or g * 5.0)
                b = sl.sum()
                sl.mul_(2.0)
                sl.register_hook(lambda g: hits.append(("sl2", g.detach().cpu().tolist())) or g + 3.0)
                (b + sl.sum()).backward()
                self.assertEqual(sorted(hits), [("sl1", [1.0]), ("sl2", [1.0])])
                np.testing.assert_allclose(x.grad.cpu().numpy(), [26.0, 0.0])

                # Chained view z.mul_(7) bypasses both y and z hooks while invoking root h hook.
                x = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                h = x * 2.0
                y = h[:1]
                z = y[:, :2]
                hits = []
                h.register_hook(lambda g: hits.append(("h", tuple(g.shape))) or g * 2.0)
                y.register_hook(lambda g: hits.append(("y", tuple(g.shape))) or g * 3.0)
                z.register_hook(lambda g: hits.append(("z", tuple(g.shape))) or g * 5.0)
                z.mul_(7.0)
                z.sum().backward()
                self.assertEqual(hits, [("h", (2, 3))])
                np.testing.assert_allclose(x.grad.cpu().numpy(), [[28.0, 28.0, 0.0], [0.0, 0.0, 0.0]])

                # View metadata op followed by view value op preserves pre-value hooks for b only.
                x = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                h = x * 2.0
                y = h[:1]
                hits = []
                y.register_hook(lambda g: hits.append(("y1", tuple(g.shape))) or g * 3.0)
                y.t_()
                y.register_hook(lambda g: hits.append(("y2", tuple(g.shape))) or g + 1.0)
                b = y.sum()
                y.mul_(2.0)
                (b + y.sum()).backward()
                self.assertEqual(hits, [("y1", (1, 3)), ("y2", (1, 3))])
                np.testing.assert_allclose(x.grad.cpu().numpy(), [[12.0, 12.0, 12.0], [0.0, 0.0, 0.0]])

                # no_grad value mutation through the hooked view itself rebases on next grad use.
                x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                h = x * 2.0
                sl = h[:1]
                hits = []
                sl.register_hook(lambda g: hits.append(g.detach().cpu().tolist()) or g * 5.0)
                b = sl.sum()
                with torch.no_grad():
                    sl.add_(1.0)
                (b + sl.sum()).backward()
                self.assertEqual(hits, [[1.0]])
                np.testing.assert_allclose(x.grad.cpu().numpy(), [12.0, 0.0])

                # Detached non-leaf root hook fires while child view hook is bypassed on child.mul_(2).
                x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                v = torch.tensor([3.0, 4.0], dtype=torch.float32, device=dev, requires_grad=True)
                d = x.detach()
                d.copy_(v)
                sl = d[:1]
                hits = []
                d.register_hook(lambda g: hits.append(("d", g.detach().cpu().tolist())) or g * 3.0)
                sl.register_hook(lambda g: hits.append(("sl", g.detach().cpu().tolist())) or g * 5.0)
                sl.mul_(2.0)
                sl.sum().backward()
                self.assertEqual(hits, [("d", [2.0, 0.0])])
                self.assertIsNone(x.grad)
                np.testing.assert_allclose(v.grad.cpu().numpy(), [6.0, 0.0])

                # 4. Capturing-hook GC on metadata-mutated sliced views leaks 0 Python tensors & 0 native Vars.
                for n_steps in (1, 10, 65):
                    jt.sync_all(True)
                    gc.collect()
                    base_live = jt.liveness_info()["lived_vars"]

                    def make_sliced_discarded(steps):
                        xd = torch.ones(2, 2, dtype=torch.float32, device=dev, requires_grad=True)
                        hd = (xd * 2.0)[:]
                        hd.register_hook(lambda g: g + hd * 0.0)
                        for _ in range(steps):
                            hd.t_()
                        return weakref.ref(hd)

                    refs = [make_sliced_discarded(n_steps) for _ in range(4)]
                    for _ in range(4):
                        jt.sync_all(True)
                        gc.collect()
                    self.assertEqual(sum(r() is not None for r in refs), 0, f"{dev}/sliced_gc/n={n_steps}")
                    self.assertEqual(jt.liveness_info()["lived_vars"] - base_live, 0, f"{dev}/sliced_gc/n={n_steps}")

                # Live external consumer on sliced view keeps capturing hook alive across transposes & frees after.
                jt.sync_all(True)
                gc.collect()
                ext_base = jt.liveness_info()["lived_vars"]

                def run_sliced_ext():
                    x_ext = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                    y_ext = (x_ext * 2.0)[:1]
                    y_ext.register_hook(lambda g, _y=y_ext: g * 3.0 + _y.sum() * 0.0)
                    for _ in range(15):
                        y_ext.t_()
                    loss_ext = y_ext.sum()
                    del y_ext
                    gc.collect()
                    loss_ext.backward()
                    np.testing.assert_allclose(x_ext.grad.cpu().numpy(), [[6.0, 6.0, 6.0], [0.0, 0.0, 0.0]])

                run_sliced_ext()
                for _ in range(3):
                    jt.sync_all(True)
                    gc.collect()
                self.assertEqual(jt.liveness_info()["lived_vars"] - ext_base, 0, f"{dev}/sliced_ext_gc")

    def test_round12_indexed_write_hook_timing_and_pow_inplace(self):
        import gc
        import math
        import weakref

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            with self.subTest(device=dev):
                # 1. Indexed mutations on/under a hooked view preserve lazy-rebase hook timing
                #    until history is observed (`grad_fn` / grad-mode consumer).
                for name, mutate in [
                    ("setitem_scalar", lambda h, y, w: y.__setitem__(0, w[0])),
                    ("child_copy_0", lambda h, y, w: y[0].copy_(w[0])),
                    ("child_copy_slice", lambda h, y, w: y[:1].copy_(w[:1])),
                ]:
                    # Immediate hook registration after indexed write attaches to pre-rebase edge.
                    x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                    w = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                    h = x * 2.0
                    y = h[:1]
                    calls = []
                    y.register_hook(lambda g, _c=calls: _c.append(("old", g.detach().cpu().tolist())) or g * 5.0)
                    before = y.sum()
                    mutate(h, y, w)
                    y.register_hook(lambda g, _c=calls: _c.append(("new", g.detach().cpu().tolist())) or g + 3.0)
                    (before + y.sum()).backward()
                    self.assertEqual(calls, [("old", [1.0]), ("new", [5.0])], f"{dev}/imm/{name}")
                    np.testing.assert_allclose(x.grad.cpu().numpy(), [16.0, 0.0], err_msg=f"{dev}/imm/{name}")
                    np.testing.assert_allclose(w.grad.cpu().numpy(), [1.0, 0.0], err_msg=f"{dev}/imm/{name}")

                    # Intervening `y.grad_fn` observes the rebase so new hook attaches to rebased edge.
                    x2 = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                    w2 = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                    h2 = x2 * 2.0
                    y2 = h2[:1]
                    calls2 = []
                    y2.register_hook(lambda g, _c=calls2: _c.append(("old", g.detach().cpu().tolist())) or g * 5.0)
                    before2 = y2.sum()
                    mutate(h2, y2, w2)
                    _ = y2.grad_fn
                    y2.register_hook(lambda g, _c=calls2: _c.append(("new", g.detach().cpu().tolist())) or g + 3.0)
                    (before2 + y2.sum()).backward()
                    self.assertEqual(sorted(calls2), [("new", [1.0]), ("old", [1.0])], f"{dev}/obs/{name}")
                    np.testing.assert_allclose(x2.grad.cpu().numpy(), [10.0, 0.0], err_msg=f"{dev}/obs/{name}")
                    np.testing.assert_allclose(w2.grad.cpu().numpy(), [4.0, 0.0], err_msg=f"{dev}/obs/{name}")

                # Explicit self-aliasing RHS (`y[0] = y[0] * 3`) + immediate hook registration.
                for with_before, exp_old, exp_new, exp_x in [
                    (True, [4.0], [20.0], [46.0, 0.0]),
                    (False, [3.0], [15.0], [36.0, 0.0]),
                ]:
                    x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                    h = x * 2.0
                    y = h[:1]
                    calls = []
                    y.register_hook(lambda g, _c=calls: _c.append(("old", g.detach().cpu().tolist())) or g * 5.0)
                    before = y.sum() if with_before else None
                    y[0] = y[0] * 3.0
                    y.register_hook(lambda g, _c=calls: _c.append(("new", g.detach().cpu().tolist())) or g + 3.0)
                    loss = (before + y.sum()) if with_before else y.sum()
                    loss.backward()
                    self.assertEqual(calls, [("old", exp_old), ("new", exp_new)], f"{dev}/self_rhs/{with_before}")
                    np.testing.assert_allclose(x.grad.cpu().numpy(), exp_x, err_msg=f"{dev}/self_rhs/{with_before}")

                # Grad-mode base mutation + immediate sibling hook registration vs observed rebase.
                x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                h = x * 2.0
                y = h[:1]
                calls = []
                y.register_hook(lambda g: calls.append(("old", g.detach().cpu().tolist())) or g * 5.0)
                before = y.sum()
                h[1] = 9.0
                y.register_hook(lambda g: calls.append(("new", g.detach().cpu().tolist())) or g + 3.0)
                (before + y.sum()).backward()
                self.assertEqual(calls, [("old", [1.0]), ("new", [5.0])])
                np.testing.assert_allclose(x.grad.cpu().numpy(), [18.0, 0.0])

                # Direct whole-tensor mutations (`y.copy_`, bool-mask `y[mask] =`, root `h[0] =`) rebase immediately.
                x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                w = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                h = x * 2.0
                y = h[:1]
                calls = []
                y.register_hook(lambda g: calls.append(("old", g.detach().cpu().tolist())) or g * 5.0)
                before = y.sum()
                y.copy_(w[:1])
                y.register_hook(lambda g: calls.append(("new", g.detach().cpu().tolist())) or g + 3.0)
                (before + y.sum()).backward()
                self.assertEqual(sorted(calls), [("new", [1.0]), ("old", [1.0])])
                np.testing.assert_allclose(x.grad.cpu().numpy(), [10.0, 0.0])
                np.testing.assert_allclose(w.grad.cpu().numpy(), [4.0, 0.0])

                x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=dev, requires_grad=True)
                h = x * 2.0
                y = h[:2]
                calls = []
                y.register_hook(lambda g: calls.append(("old", g.detach().cpu().tolist())) or g * 5.0)
                before = y.sum()
                y[torch.tensor([True, False], device=dev)] = 9.0
                y.register_hook(lambda g: calls.append(("new", g.detach().cpu().tolist())) or g + 3.0)
                (before + y.sum()).backward()
                self.assertEqual(sorted(calls), [("new", [1.0, 1.0]), ("old", [1.0, 1.0])])
                np.testing.assert_allclose(x.grad.cpu().numpy(), [10.0, 18.0, 0.0])

                x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                w = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                h = x * 2.0
                calls = []
                h.register_hook(lambda g: calls.append(("old", g.detach().cpu().tolist())) or g * 5.0)
                before = h.sum()
                h[0] = w[0]
                h.register_hook(lambda g: calls.append(("new", g.detach().cpu().tolist())) or g + 3.0)
                (before + h.sum()).backward()
                self.assertEqual(calls, [("new", [1.0, 1.0]), ("old", [1.0, 5.0])])
                np.testing.assert_allclose(x.grad.cpu().numpy(), [10.0, 50.0])
                np.testing.assert_allclose(w.grad.cpu().numpy(), [4.0, 0.0])

                # Deferred capturing hook GC leaks 0 Python tensors & 0 native Vars.
                jt.sync_all(True)
                gc.collect()
                base_live = jt.liveness_info()["lived_vars"]

                def make_deferred_discarded():
                    xd = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                    hd = xd * 2.0
                    yd = hd[:1]
                    yd.register_hook(lambda g: g + yd * 0.0)
                    yd[0] = 3.0
                    return weakref.ref(yd)

                drefs = [make_deferred_discarded() for _ in range(4)]
                for _ in range(4):
                    jt.sync_all(True)
                    gc.collect()
                self.assertEqual(sum(r() is not None for r in drefs), 0, f"{dev}/deferred_gc")
                self.assertEqual(jt.liveness_info()["lived_vars"] - base_live, 0, f"{dev}/deferred_gc")

                # 2. Differentiable `pow_()` on views (hooked & unhooked, scalar & tensor exponent, self-alias check).
                for hooked in (False, True):
                    x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                    h = x * 2.0
                    y = h[:1]
                    hits = []
                    if hooked:
                        y.register_hook(lambda g, _h=hits: _h.append(g.detach().cpu().tolist()) or g * 5.0)
                    y.pow_(2)
                    y.sum().backward()
                    np.testing.assert_allclose(y.detach().cpu().numpy(), [4.0])
                    self.assertEqual(hits, [], f"{dev}/pow_scalar/hooked={hooked}")
                    np.testing.assert_allclose(x.grad.cpu().numpy(), [8.0, 0.0], err_msg=f"{dev}/pow_scalar/hooked={hooked}")

                x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                e = torch.tensor([3.0], dtype=torch.float32, device=dev, requires_grad=True)
                h = x * 2.0
                y = h[:1]
                hits = []
                y.register_hook(lambda g: hits.append(g.detach().cpu().tolist()) or g * 5.0)
                y.pow_(e)
                y.sum().backward()
                np.testing.assert_allclose(y.detach().cpu().numpy(), [8.0])
                self.assertEqual(hits, [])
                np.testing.assert_allclose(x.grad.cpu().numpy(), [24.0, 0.0])
                np.testing.assert_allclose(e.grad.cpu().numpy(), [8.0 * math.log(2.0)], rtol=1e-5, atol=1e-5)

                # Mutating an exponent tensor read by `pow_` backward still raises inplace-modification error.
                x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                h = x * 2.0
                y = h[:1]
                y.pow_(y)
                with self.assertRaises(RuntimeError):
                    y.sum().backward()

    def test_19143_tuple_index_full_slice_pow_edge_cases_and_self_rhs_gc(self):
        """Regression tests for multidim tuple-index hooks, full-slice timing, pow_ edge cases, and self-RHS GC."""
        import gc
        import math
        import weakref
        for dev in _available_devices():
            with self.subTest(device=dev):
                # 1. Multidimensional tuple-index assignments on hooked views bypass receiver hook
                #    while preserving explicit self-RHS hook edges.
                tuple_cases = [
                    ("y[0,0]=w[0]", lambda y, w: y.__setitem__((0, 0), w[0]), [], [0.0, 2.0, 2.0], [1.0, 0.0]),
                    ("y[:,0]=w[:1]", lambda y, w: y.__setitem__((slice(None), 0), w[:1]), [], [0.0, 2.0, 2.0], [1.0, 0.0]),
                    ("y[0,:2]=w", lambda y, w: y.__setitem__((0, slice(None, 2)), w), [], [0.0, 0.0, 2.0], [1.0, 1.0]),
                    ("y[:,1:]=w[None,:]", lambda y, w: y.__setitem__((slice(None), slice(1, None)), w[None, :]), [], [2.0, 0.0, 0.0], [1.0, 1.0]),
                    ("y[0,0]=y[0,0]*3", lambda y, w: y.__setitem__((0, 0), y[0, 0] * 3.0), [[[3.0, 0.0, 0.0]]], [30.0, 2.0, 2.0], None),
                ]
                for label, mutate, exp_calls, exp_xg0, exp_wg in tuple_cases:
                    x = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                    w = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                    y = (x * 2.0)[:1]
                    calls = []
                    y.register_hook(lambda g, _c=calls: _c.append(g.detach().cpu().tolist()) or g * 5.0)
                    mutate(y, w)
                    y.sum().backward()
                    self.assertEqual(calls, exp_calls, f"{dev}/{label}")
                    np.testing.assert_allclose(x.grad[0].cpu().numpy(), exp_xg0, err_msg=f"{dev}/{label}")
                    if exp_wg is not None:
                        np.testing.assert_allclose(w.grad.cpu().numpy(), exp_wg, err_msg=f"{dev}/{label}")

                # 2D tuple indexing with pre-mutation consumer keeps deferred hook-registration timing.
                x = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                w = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                y = (x * 2.0)[:1]
                calls = []
                y.register_hook(lambda g: calls.append(("old", g.detach().cpu().tolist())) or g * 5.0)
                before = y.sum()
                y[0, 0] = w[0]
                y.register_hook(lambda g: calls.append(("new", g.detach().cpu().tolist())) or g + 3.0)
                (before + y.sum()).backward()
                self.assertEqual(calls, [("old", [[1.0, 1.0, 1.0]]), ("new", [[5.0, 5.0, 5.0]])], f"{dev}/2d_deferred")
                np.testing.assert_allclose(x.grad[0].cpu().numpy(), [16.0, 18.0, 18.0], err_msg=f"{dev}/2d_deferred")
                np.testing.assert_allclose(w.grad.cpu().numpy(), [1.0, 0.0], err_msg=f"{dev}/2d_deferred")

                # 2. Full-range no-op slice assignments rebase immediately (like PyTorch direct setitem),
                #    while partial / negative-bound / None / child-view `.copy_()` stay deferred.
                full_1d_indices = [
                    ("[:]", slice(None)),
                    ("[...]", Ellipsis),
                    ("[()]", ()),
                    ("[::1]", slice(None, None, 1)),
                    ("[:2]", slice(None, 2)),
                    ("[:3]", slice(None, 3)),
                    ("[0:2]", slice(0, 2)),
                    ("[0:2:1]", slice(0, 2, 1)),
                    ("[t0:t2]", slice(torch.tensor(0, device=dev), torch.tensor(2, device=dev))),
                ]
                for label, idx in full_1d_indices:
                    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=dev, requires_grad=True)
                    w = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                    y = (x * 2.0)[:2]
                    calls = []
                    y.register_hook(lambda g, _c=calls: _c.append(("old", g.detach().cpu().tolist())) or g * 5.0)
                    before = y.sum()
                    y[idx] = w
                    y.register_hook(lambda g, _c=calls: _c.append(("new", g.detach().cpu().tolist())) or g + 3.0)
                    (before + y.sum()).backward()
                    self.assertEqual(sorted(calls), [("new", [1.0, 1.0]), ("old", [1.0, 1.0])], f"{dev}/full1d/{label}")
                    np.testing.assert_allclose(x.grad.cpu().numpy(), [10.0, 10.0, 0.0], err_msg=f"{dev}/full1d/{label}")
                    np.testing.assert_allclose(w.grad.cpu().numpy(), [4.0, 4.0], err_msg=f"{dev}/full1d/{label}")

                for label, idx in [
                    ("[:,:]", (slice(None), slice(None))),
                    ("[:,:3]", (slice(None), slice(None, 3))),
                    ("[...,:]", (Ellipsis, slice(None))),
                    ("[:,...]", (slice(None), Ellipsis)),
                    ("[0:1,:]", (slice(0, 1), slice(None))),
                ]:
                    x = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                    w = torch.tensor([[8.0, 9.0, 10.0]], dtype=torch.float32, device=dev, requires_grad=True)
                    y = (x * 2.0)[:1]
                    calls = []
                    y.register_hook(lambda g, _c=calls: _c.append(("old", g.detach().cpu().tolist())) or g * 5.0)
                    before = y.sum()
                    y[idx] = w
                    y.register_hook(lambda g, _c=calls: _c.append(("new", g.detach().cpu().tolist())) or g + 3.0)
                    (before + y.sum()).backward()
                    self.assertEqual(sorted(calls), [("new", [[1.0, 1.0, 1.0]]), ("old", [[1.0, 1.0, 1.0]])], f"{dev}/full2d/{label}")
                    np.testing.assert_allclose(x.grad[0].cpu().numpy(), [10.0, 10.0, 10.0], err_msg=f"{dev}/full2d/{label}")
                    np.testing.assert_allclose(w.grad.cpu().numpy(), [[4.0, 4.0, 4.0]], err_msg=f"{dev}/full2d/{label}")

                # Distinct subviews & explicit child-view `.copy_()` keep deferred timing.
                for label, mutate, exp_xg, exp_wg in [
                    ("y[:1]=w[:1]", lambda y, w: y.__setitem__(slice(None, 1), w[:1]), [16.0, 18.0, 0.0], [1.0, 0.0]),
                    ("y[-2:2]=w", lambda y, w: y.__setitem__(slice(-2, 2), w), [16.0, 16.0, 0.0], [1.0, 1.0]),
                    ("y[None,:]=w[None,:]", lambda y, w: y.__setitem__((None, slice(None)), w[None, :]), [16.0, 16.0, 0.0], [1.0, 1.0]),
                    ("y[:].copy_(w)", lambda y, w: y[:].copy_(w), [16.0, 16.0, 0.0], [1.0, 1.0]),
                ]:
                    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=dev, requires_grad=True)
                    w = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                    y = (x * 2.0)[:2]
                    calls = []
                    y.register_hook(lambda g, _c=calls: _c.append(("old", g.detach().cpu().tolist())) or g * 5.0)
                    before = y.sum()
                    mutate(y, w)
                    y.register_hook(lambda g, _c=calls: _c.append(("new", g.detach().cpu().tolist())) or g + 3.0)
                    (before + y.sum()).backward()
                    self.assertEqual(calls, [("old", [1.0, 1.0]), ("new", [5.0, 5.0])], f"{dev}/subview/{label}")
                    np.testing.assert_allclose(x.grad.cpu().numpy(), exp_xg, err_msg=f"{dev}/subview/{label}")
                    np.testing.assert_allclose(w.grad.cpu().numpy(), exp_wg, err_msg=f"{dev}/subview/{label}")

                # 3. Real `pow` / `pow_` at zero base with zero exponent gives 0 (not NaN).
                for label, exp_fn in [
                    ("int0", lambda: 0),
                    ("float0", lambda: 0.0),
                    ("tensor0d", lambda: torch.tensor(0.0, dtype=torch.float32, device=dev)),
                    ("tensor1d", lambda: torch.tensor([0.0], dtype=torch.float32, device=dev)),
                ]:
                    x = torch.tensor([0.0, 1.0], dtype=torch.float32, device=dev, requires_grad=True)
                    y = (x * 2.0)[:1]
                    y.pow_(exp_fn())
                    y.sum().backward()
                    np.testing.assert_allclose(y.detach().cpu().numpy(), [1.0], err_msg=f"{dev}/pow0/{label}")
                    np.testing.assert_allclose(x.grad.cpu().numpy(), [0.0, 0.0], err_msg=f"{dev}/pow0/{label}")

                # Zero base with requires_grad exponent tensor preserves both base & exponent grads.
                x = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                e = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                y = x * 1.0
                y.pow_(e)
                y.sum().backward()
                np.testing.assert_allclose(y.detach().cpu().numpy(), [1.0, 1.0, 4.0], err_msg=f"{dev}/pow0_req")
                np.testing.assert_allclose(x.grad.cpu().numpy(), [0.0, 1.0, 4.0], err_msg=f"{dev}/pow0_req")
                np.testing.assert_allclose(e.grad.cpu().numpy(), [0.0, 0.0, 4.0 * math.log(2.0)], rtol=1e-5, atol=1e-5, err_msg=f"{dev}/pow0_req")

                # 4. Negative scalar integer exponent on integer/bool tensors raises without mutating tensor or _version.
                for dt in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool):
                    init = [True, False] if dt == torch.bool else [2, 3]
                    xi = torch.tensor(init, dtype=dt, device=dev)
                    v0 = xi._version
                    with self.assertRaisesRegex(RuntimeError, "negative integer powers"):
                        xi.pow_(-1)
                    self.assertEqual(xi.detach().cpu().tolist(), init, f"{dev}/int_pow_/{dt}")
                    self.assertEqual(xi._version, v0, f"{dev}/int_pow_ver/{dt}")
                    with self.assertRaisesRegex(RuntimeError, "negative integer powers"):
                        xi.pow(-1)

                # Negative tensor exponents on integer tensors are still accepted (matching PyTorch 2.11).
                for dt in (torch.int64, torch.int32):
                    xi = torch.tensor([2, 3], dtype=dt, device=dev)
                    xi.pow_(torch.tensor(-1, dtype=dt, device=dev))
                    self.assertEqual(xi.detach().cpu().tolist(), [0, 0], f"{dev}/int_tensor_pow_/{dt}")
                    xi2 = torch.tensor([2, 3], dtype=dt, device=dev)
                    xi2.pow_(torch.tensor([-1, -2], dtype=dt, device=dev))
                    self.assertEqual(xi2.detach().cpu().tolist(), [0, 0], f"{dev}/int_vec_pow_/{dt}")

                # 5. Deferred self-RHS capturing hooks collect with 0 Python tensors & 0 native Var delta
                #    while preserving hooks whenever an external consumer or base stays live.
                jt.sync_all(True)
                gc.collect()
                base_live = jt.liveness_info()["lived_vars"]

                def make_self_rhs_discarded(kind):
                    if kind == "1d":
                        xd = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                        yd = (xd * 2.0)[:1]
                        yd.register_hook(lambda g: g + yd * 0.0)
                        yd[0] = yd[0] * 3.0
                    elif kind == "diamond":
                        xd = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                        yd = (xd * 2.0)[:1]
                        yd.register_hook(lambda g: g + yd * 0.0)
                        yd[0] = yd[0] * yd[0]
                    elif kind == "double":
                        xd = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                        yd = (xd * 2.0)[:1]
                        yd.register_hook(lambda g: g + yd * 0.0)
                        yd[0] = yd[0] * 3.0
                        yd[0] = yd[0] * 4.0
                    elif kind == "2d":
                        xd = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                        yd = (xd * 2.0)[:1]
                        yd.register_hook(lambda g: g + yd * 0.0)
                        yd[0, 0] = yd[0, 0] * 3.0
                    elif kind == "nested":
                        xd = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=dev, requires_grad=True)
                        yd = (xd * 2.0)[:2][:1]
                        yd.register_hook(lambda g: g + yd * 0.0)
                        yd[0] = yd[0] * 3.0
                    else:
                        xd = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                        yd = (xd * 2.0)[:1]
                        yd.register_hook(lambda g: g + yd.sum() * 0.0)
                        yd.t_()
                        yd[0, 0] = yd[0, 0] * 3.0
                    return weakref.ref(yd)

                for kind in ("1d", "diamond", "double", "2d", "nested", "transposed"):
                    refs = [make_self_rhs_discarded(kind) for _ in range(4)]
                    for _ in range(5):
                        jt.sync_all(True)
                        gc.collect()
                    self.assertEqual(sum(r() is not None for r in refs), 0, f"{dev}/self_rhs_gc/{kind}")
                    self.assertEqual(jt.liveness_info()["lived_vars"] - base_live, 0, f"{dev}/self_rhs_gc/{kind}")

                # Live external base `h` keeps self-RHS capturing hook alive across GC.
                x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                h = x * 2.0
                calls = []
                def attach_and_drop_y(base):
                    y_local = base[:1]
                    y_local.register_hook(lambda g: calls.append(g.detach().cpu().tolist()) or (g * 5.0 + y_local.sum() * 0.0))
                    y_local[0] = y_local[0] * 3.0
                attach_and_drop_y(h)
                for _ in range(3):
                    jt.sync_all(True)
                    gc.collect()
                h.sum().backward()
                self.assertEqual(calls, [[3.0]], f"{dev}/live_base_keeps_hook")
                np.testing.assert_allclose(x.grad.cpu().numpy(), [30.0, 2.0], err_msg=f"{dev}/live_base_keeps_hook")

                # Live external consumer `before = y.sum()` keeps capturing hook alive across GC.
                x = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                calls = []
                def make_before(src):
                    y_local = (src * 2.0)[:1]
                    y_local.register_hook(lambda g: calls.append(g.detach().cpu().tolist()) or (g * 5.0 + y_local.sum() * 0.0))
                    b = y_local.sum()
                    y_local[0] = y_local[0] * 3.0
                    return b
                before = make_before(x)
                for _ in range(3):
                    jt.sync_all(True)
                    gc.collect()
                before.backward()
                self.assertEqual(calls, [[1.0]], f"{dev}/live_before_keeps_hook")
                np.testing.assert_allclose(x.grad.cpu().numpy(), [10.0, 0.0], err_msg=f"{dev}/live_before_keeps_hook")

    def test_19143_mixed_basic_advanced_and_bool_slice_bound_hook_timing(self):
        """Regression tests for mixed basic+advanced indexing and boolean slice bounds matching PyTorch 2.11."""
        for dev in _available_devices():
            with self.subTest(device=dev):
                # 1. Exact Astra repro: `y[0, idx] = w` constructs an intermediate subview -> deferred timing.
                x = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                w = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                y = (x * 2.0)[:1]
                idx = torch.tensor([0, 1], dtype=torch.int64, device=dev)
                hits = []
                y.register_hook(lambda g: hits.append(("old", g.detach().cpu().tolist())) or g * 5.0)
                before = y.sum()
                y[0, idx] = w
                y.register_hook(lambda g: hits.append(("new", g.detach().cpu().tolist())) or g + 3.0)
                (before + y.sum()).backward()
                self.assertEqual(hits, [("old", [[1.0, 1.0, 1.0]]), ("new", [[5.0, 5.0, 5.0]])], f"{dev}/y[0,idx]")
                np.testing.assert_allclose(x.grad[0].cpu().numpy(), [16.0, 16.0, 18.0], err_msg=f"{dev}/y[0,idx]")
                np.testing.assert_allclose(w.grad.cpu().numpy(), [1.0, 1.0], err_msg=f"{dev}/y[0,idx]")

                # 2. Paired 2D (2, 3) matrix: mixed basic+advanced (DEFERRED) vs full-slice+advanced (DIRECT).
                idx2 = torch.tensor([0, 1], dtype=torch.int64, device=dev)
                mask2 = torch.tensor([True, False], dtype=torch.bool, device=dev)
                mask3 = torch.tensor([True, False, True], dtype=torch.bool, device=dev)
                mixed_cases = [
                    ("y[0,idx]", (0, idx2), True, 2.0),
                    ("y[idx,0]", (idx2, 0), True, 2.0),
                    ("y[idx,1:]", (idx2, slice(1, None)), True, 4.0),
                    ("y[1:,idx]", (slice(1, None), idx2), True, 2.0),
                    ("y[0,mask3]", (0, mask3), True, 2.0),
                    ("y[mask2,0]", (mask2, 0), True, 1.0),
                    ("y[mask2,1:]", (mask2, slice(1, None)), True, 2.0),
                    ("y[idx,None]", (idx2, None), True, 6.0),
                    ("y[None,idx]", (None, idx2), True, 6.0),
                    ("y[idx,-3:3]", (idx2, slice(-3, 3)), True, 6.0),
                    ("y[True,:]", (True, slice(None)), True, 6.0),
                    ("y[tensor(True)]", torch.tensor(True, dtype=torch.bool, device=dev), True, 6.0),
                    ("y[:,idx]", (slice(None), idx2), False, 16.0),
                    ("y[...,idx]", (Ellipsis, idx2), False, 16.0),
                    ("y[idx,:]", (idx2, slice(None)), False, 24.0),
                    ("y[mask2,:]", (mask2, slice(None)), False, 12.0),
                    ("y[:,mask3]", (slice(None), mask3), False, 16.0),
                    ("y[idx,0:3:1]", (idx2, slice(0, 3, 1)), False, 24.0),
                    ("y[idx,False:3:True]", (idx2, slice(False, 3, True)), False, 24.0),
                    ("y[idx,idx]", (idx2, idx2), False, 8.0),
                ]
                for label, index_expr, expect_deferred, exp_wg in mixed_cases:
                    x = torch.ones(3, 3, dtype=torch.float32, device=dev, requires_grad=True)
                    y = (x * 2.0)[:2]
                    w = torch.tensor(8.0, dtype=torch.float32, device=dev, requires_grad=True)
                    calls = []
                    y.register_hook(lambda g, _c=calls: _c.append(("old", float(g.sum().item()))) or g * 5.0)
                    before = y.sum()
                    y[index_expr] = w
                    y.register_hook(lambda g, _c=calls: _c.append(("new", float(g.sum().item()))) or g + 3.0)
                    (before + y.sum()).backward()
                    if expect_deferred:
                        self.assertEqual(calls, [("old", 6.0), ("new", 30.0)], f"{dev}/mixed/{label}")
                    else:
                        self.assertEqual(sorted(calls), [("new", 6.0), ("old", 6.0)], f"{dev}/mixed/{label}")
                    np.testing.assert_allclose(float(w.grad.item()), exp_wg, err_msg=f"{dev}/mixed/{label}")

                # 3. 3D (2, 3, 2) multi-dim boolean mask + Ellipsis + trailing full vs partial slice.
                mask2x3 = torch.tensor([[True, False, True], [False, True, False]], dtype=torch.bool, device=dev)
                for label, index_expr, expect_deferred, exp_wg in [
                    ("3d[mask2x3,0:2]", (mask2x3, slice(0, 2)), False, 24.0),
                    ("3d[mask2x3,0:1]", (mask2x3, slice(0, 1)), True, 3.0),
                    ("3d[mask2x3,0]", (mask2x3, 0), True, 3.0),
                    ("3d[idx,...,0:2]", (idx2, Ellipsis, slice(0, 2)), False, 48.0),
                    ("3d[idx,...,0:1]", (idx2, Ellipsis, slice(0, 1)), True, 6.0),
                ]:
                    x = torch.ones(3, 3, 2, dtype=torch.float32, device=dev, requires_grad=True)
                    y = (x * 2.0)[:2]
                    w = torch.tensor(8.0, dtype=torch.float32, device=dev, requires_grad=True)
                    calls = []
                    y.register_hook(lambda g, _c=calls: _c.append(("old", float(g.sum().item()))) or g * 5.0)
                    before = y.sum()
                    y[index_expr] = w
                    y.register_hook(lambda g, _c=calls: _c.append(("new", float(g.sum().item()))) or g + 3.0)
                    (before + y.sum()).backward()
                    if expect_deferred:
                        self.assertEqual(calls, [("old", 12.0), ("new", 60.0)], f"{dev}/mixed3d/{label}")
                    else:
                        self.assertEqual(sorted(calls), [("new", 12.0), ("old", 12.0)], f"{dev}/mixed3d/{label}")
                    np.testing.assert_allclose(float(w.grad.item()), exp_wg, err_msg=f"{dev}/mixed3d/{label}")

                # 4. Boolean slice bounds (`False:` / `::True` / `False:2:True` / 0D bool tensor bounds).
                for label, sl in [
                    ("False:", slice(False, None)),
                    ("::True", slice(None, None, True)),
                    ("False:2:True", slice(False, 2, True)),
                    ("tensor(False):", slice(torch.tensor(False, dtype=torch.bool, device=dev), None)),
                    ("::tensor(True)", slice(None, None, torch.tensor(True, dtype=torch.bool, device=dev))),
                ]:
                    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=dev, requires_grad=True)
                    w = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                    y = (x * 2.0)[:2]
                    calls = []
                    y.register_hook(lambda g, _c=calls: _c.append(("old", g.detach().cpu().tolist())) or g * 5.0)
                    before = y.sum()
                    y[sl] = w
                    y.register_hook(lambda g, _c=calls: _c.append(("new", g.detach().cpu().tolist())) or g + 3.0)
                    (before + y.sum()).backward()
                    self.assertEqual(sorted(calls), [("new", [1.0, 1.0]), ("old", [1.0, 1.0])], f"{dev}/bool_bound/{label}")
                    np.testing.assert_allclose(x.grad.cpu().numpy(), [10.0, 10.0, 0.0], err_msg=f"{dev}/bool_bound/{label}")
                    np.testing.assert_allclose(w.grad.cpu().numpy(), [4.0, 4.0], err_msg=f"{dev}/bool_bound/{label}")

    def test_19143_custom_index_bounds_standalone_false_and_bool_mask_representations(self):
        """Regression tests for single-eval __index__ slice bounds, standalone False no-op, and Tensor/NumPy/list masks."""
        class StatefulBound:
            def __init__(self):
                self.calls = 0

            def __index__(self):
                self.calls += 1
                return self.calls - 1

        class FlakyBound:
            def __init__(self):
                self.calls = 0

            def __index__(self):
                self.calls += 1
                if self.calls == 1:
                    raise ValueError("bad first bound")
                return 0

        for dev in _available_devices():
            with self.subTest(device=dev):
                # 1. Stateful __index__ slice bound evaluated exactly once with and without hooks (1D & 2D).
                for hooked in (False, True):
                    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=dev, requires_grad=True)
                    y = (x * 2.0)[:2]
                    if hooked:
                        y.register_hook(lambda g: g)
                    q = StatefulBound()
                    y[q:] = 9.0
                    self.assertEqual(q.calls, 1, f"{dev}/stateful1d/hooked={hooked}")
                    np.testing.assert_allclose(y.detach().cpu().numpy(), [9.0, 9.0], err_msg=f"{dev}/stateful1d/hooked={hooked}")

                    x2 = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                    y2 = (x2 * 2.0)[:1]
                    w2 = torch.full((1, 3), 9.0, dtype=torch.float32, device=dev, requires_grad=True)
                    if hooked:
                        y2.register_hook(lambda g: g)
                    q2 = StatefulBound()
                    y2[:, q2:] = w2
                    self.assertEqual(q2.calls, 1, f"{dev}/stateful2d/hooked={hooked}")
                    np.testing.assert_allclose(y2.detach().cpu().numpy(), [[9.0, 9.0, 9.0]], err_msg=f"{dev}/stateful2d/hooked={hooked}")

                    # Failing __index__ propagates ValueError without mutating tensor or _version.
                    xf = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=dev, requires_grad=True)
                    yf = (xf * 2.0)[:2]
                    if hooked:
                        yf.register_hook(lambda g: g)
                    v0 = yf._version
                    bf = FlakyBound()
                    with self.assertRaisesRegex(ValueError, "bad first bound"):
                        yf[bf:] = 9.0
                    self.assertEqual(bf.calls, 1, f"{dev}/flaky/hooked={hooked}")
                    self.assertEqual(yf._version, v0, f"{dev}/flaky_ver/hooked={hooked}")
                    np.testing.assert_allclose(yf.detach().cpu().numpy(), [2.0, 4.0], err_msg=f"{dev}/flaky_val/hooked={hooked}")

                # 2. Standalone Python `False` assignment is a true no-op (no version bump, hook preserved, leaf ok).
                x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=dev, requires_grad=True)
                y = (x * 2.0)[:2]
                w = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                hits = []
                y.register_hook(lambda g: hits.append(g.detach().cpu().tolist()) or g * 5.0)
                v0 = y._version
                y[False] = w
                self.assertEqual(y._version, v0, f"{dev}/false_ver")
                y.sum().backward()
                self.assertEqual(hits, [[1.0, 1.0]], f"{dev}/false_hits")
                np.testing.assert_allclose(x.grad.cpu().numpy(), [10.0, 10.0, 0.0], err_msg=f"{dev}/false_xgrad")
                self.assertIsNone(w.grad, f"{dev}/false_wgrad")

                # Saved tensor and leaf checks are not triggered by standalone `False`.
                xs = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=dev, requires_grad=True)
                ys = (xs * 2.0)[:2]
                before = (ys * ys).sum()
                ys[False] = 9.0
                before.backward()
                np.testing.assert_allclose(xs.grad.cpu().numpy(), [8.0, 16.0, 0.0], err_msg=f"{dev}/false_saved")
                xl = torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev, requires_grad=True)
                xl[False] = 9.0
                self.assertEqual(xl._version, 0, f"{dev}/false_leaf")

                # Controls: 0D tensor False, (False,), and (False, :) DO advance _version.
                for label, f_idx in [
                    ("tensor(False)", torch.tensor(False, dtype=torch.bool, device=dev)),
                    ("(False,)", (False,)),
                    ("(False,:)", (False, slice(None))),
                ]:
                    xc = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=dev, requires_grad=True)
                    yc = (xc * 2.0)[:2]
                    wc = torch.tensor([8.0, 9.0], dtype=torch.float32, device=dev, requires_grad=True)
                    v_before = yc._version
                    yc[f_idx] = wc
                    self.assertGreater(yc._version, v_before, f"{dev}/false_ctrl/{label}")

                # 3. Paired Tensor, NumPy, and nested-list 2D boolean masks with slices & Ellipsis.
                mask_list = [[True, False, True], [False, True, False]]
                mask_np = np.array(mask_list, dtype=bool)
                mask_pt = torch.tensor(mask_list, dtype=torch.bool, device=dev)
                mask_cases = [
                    ("tensor(m,:1)", (mask_pt, slice(None, 1)), True, [8.0, 2.0], 3.0),
                    ("tensor(m,...,:1)", (mask_pt, Ellipsis, slice(None, 1)), True, [8.0, 2.0], 3.0),
                    ("numpy(m,:1)", (mask_np, slice(None, 1)), True, [8.0, 2.0], 3.0),
                    ("numpy(m,...,:1)", (mask_np, Ellipsis, slice(None, 1)), False, [8.0, 8.0], 24.0),
                    ("numpy(m,:,:1)", (mask_np, slice(None), slice(None, 1)), False, [8.0, 8.0], 24.0),
                    ("list(m,:1)", (mask_list, slice(None, 1)), True, [8.0, 2.0], 3.0),
                    ("list(m,...,:1)", (mask_list, Ellipsis, slice(None, 1)), False, [8.0, 8.0], 24.0),
                    ("list(m,:,:1)", (mask_list, slice(None), slice(None, 1)), False, [8.0, 8.0], 24.0),
                ]
                for label, idx_expr, expect_deferred, exp_y00, exp_wg in mask_cases:
                    # Unhooked forward + backward check.
                    xu = torch.ones(3, 3, 2, dtype=torch.float32, device=dev, requires_grad=True)
                    yu = (xu * 2.0)[:2]
                    wu = torch.tensor(8.0, dtype=torch.float32, device=dev, requires_grad=True)
                    yu[idx_expr] = wu
                    yu.sum().backward()
                    np.testing.assert_allclose(yu[0, 0].detach().cpu().numpy(), exp_y00, err_msg=f"{dev}/unhooked/{label}")
                    np.testing.assert_allclose(float(wu.grad.item()), 3.0 if expect_deferred else 6.0, err_msg=f"{dev}/unhooked_wg/{label}")

                    # Pre/post hook timing check.
                    xh = torch.ones(3, 3, 2, dtype=torch.float32, device=dev, requires_grad=True)
                    yh = (xh * 2.0)[:2]
                    wh = torch.tensor(8.0, dtype=torch.float32, device=dev, requires_grad=True)
                    calls = []
                    yh.register_hook(lambda g, _c=calls: _c.append(("old", float(g.sum().item()))) or g * 5.0)
                    before = yh.sum()
                    yh[idx_expr] = wh
                    yh.register_hook(lambda g, _c=calls: _c.append(("new", float(g.sum().item()))) or g + 3.0)
                    (before + yh.sum()).backward()
                    np.testing.assert_allclose(yh[0, 0].detach().cpu().numpy(), exp_y00, err_msg=f"{dev}/hooked/{label}")
                    if expect_deferred:
                        self.assertEqual(calls, [("old", 12.0), ("new", 60.0)], f"{dev}/hooked_calls/{label}")
                    else:
                        self.assertEqual(sorted(calls), [("new", 12.0), ("old", 12.0)], f"{dev}/hooked_calls/{label}")
                    np.testing.assert_allclose(float(wh.grad.item()), exp_wg, err_msg=f"{dev}/hooked_wg/{label}")

    def test_19143_slice_bound_eval_order_int_subclass_and_overflow_slice_validation(self):
        """Regression tests for step->start->stop slice-bound order, int subclass __index__, and overflow-slice rejection."""
        class SharedBound:
            def __init__(self):
                self.i = 0

            def __index__(self):
                self.i += 1
                return self.i

        class LoggingBound:
            def __init__(self, tag, val, log):
                self.tag = tag
                self.val = val
                self.log = log

            def __index__(self):
                self.log.append(self.tag)
                return self.val

        class OddInt(int):
            def __int__(self):
                return 99

        for dev in _available_devices():
            with self.subTest(device=dev):
                # 1. Shared stateful bound & logging bounds evaluate in step -> start -> stop order (hooked & unhooked).
                for hooked in (False, True):
                    x = torch.arange(6.0, dtype=torch.float32, device=dev).detach().requires_grad_(True)
                    y = (x * 2.0)[:5]
                    if hooked:
                        y.register_hook(lambda g: g)
                    q = SharedBound()
                    y[q::q] = 9.0
                    self.assertEqual(q.i, 2, f"{dev}/shared_bound/hooked={hooked}")
                    np.testing.assert_allclose(y.detach().cpu().numpy(), [0.0, 2.0, 9.0, 9.0, 9.0], err_msg=f"{dev}/shared_bound/hooked={hooked}")

                    log = []
                    x2 = torch.arange(6.0, dtype=torch.float32, device=dev).detach().requires_grad_(True)
                    y2 = (x2 * 2.0)[:5]
                    if hooked:
                        y2.register_hook(lambda g: g)
                    s = slice(LoggingBound("start", 1, log), LoggingBound("stop", 4, log), LoggingBound("step", 2, log))
                    y2[s] = 9.0
                    self.assertEqual(log, ["step", "start", "stop"], f"{dev}/order/hooked={hooked}")
                    np.testing.assert_allclose(y2.detach().cpu().numpy(), [0.0, 9.0, 4.0, 9.0, 8.0], err_msg=f"{dev}/order/hooked={hooked}")

                    # int subclass with overridden __int__ must use __index__ (value 1, not 99).
                    x3 = torch.arange(5.0, dtype=torch.float32, device=dev).detach().requires_grad_(True)
                    y3 = (x3 * 2.0)[:4]
                    if hooked:
                        y3.register_hook(lambda g: g)
                    y3[OddInt(1):] = 9.0
                    np.testing.assert_allclose(y3.detach().cpu().numpy(), [0.0, 9.0, 9.0, 9.0], err_msg=f"{dev}/odd_int/hooked={hooked}")

                # 2. Overflowing trailing slices with NumPy & nested-list bool masks:
                #    no-op slices (`:1`, `:0`, `0:0`, `0:1`, `::1`) succeed; invalid/nontrivial slices raise.
                mask_list = [[True, False, True], [False, True, False]]
                mask_np = np.array(mask_list, dtype=bool)
                for m_label, mask in (("numpy", mask_np), ("list", mask_list)):
                    for sl_label, sl in (
                        (":1", slice(None, 1)),
                        (":0", slice(None, 0)),
                        ("0:0", slice(0, 0)),
                        ("0:1", slice(0, 1)),
                        ("::1", slice(None, None, 1)),
                    ):
                        xr = torch.arange(12.0, dtype=torch.float32, device=dev).reshape(2, 3, 2)
                        self.assertEqual(tuple(xr[mask, ..., sl].shape), (3, 2), f"{dev}/read_ok/{m_label}/{sl_label}")
                        xw = torch.zeros(2, 3, 2, dtype=torch.float32, device=dev)
                        xw[mask, ..., sl] = 9.0
                        np.testing.assert_allclose(float(xw.sum().item()), 54.0, err_msg=f"{dev}/write_ok/{m_label}/{sl_label}")

                    for sl_label, sl, exc_cls in (
                        ("1:", slice(1, None), IndexError),
                        ("-1:", slice(-1, None), IndexError),
                        (":-1", slice(None, -1), IndexError),
                        ("0:-1", slice(0, -1), IndexError),
                        ("::2", slice(None, None, 2), IndexError),
                        ("::0", slice(None, None, 0), ValueError),
                        ("::-1", slice(None, None, -1), ValueError),
                        ("'x':", slice("x", None), TypeError),
                    ):
                        xr = torch.zeros(2, 3, 2, dtype=torch.float32, device=dev)
                        with self.assertRaises(exc_cls, msg=f"{dev}/read_err/{m_label}/{sl_label}"):
                            _ = xr[mask, ..., sl]
                        xw = torch.zeros(2, 3, 2, dtype=torch.float32, device=dev)
                        v0 = xw._version
                        with self.assertRaises(exc_cls, msg=f"{dev}/write_err/{m_label}/{sl_label}"):
                            xw[mask, ..., sl] = 9.0
                        self.assertEqual(xw._version, v0, f"{dev}/write_err_ver/{m_label}/{sl_label}")
                        np.testing.assert_allclose(xw.detach().cpu().numpy(), np.zeros((2, 3, 2)), err_msg=f"{dev}/write_err_val/{m_label}/{sl_label}")

    def test_19143_cross_slice_tuple_eval_order_with_bool_masks(self):
        """Regression tests for left-to-right evaluation across retained and overflowing slices."""
        class SeqBound:
            def __init__(self, start_val=1):
                self.i = start_val

            def __index__(self):
                val = self.i
                self.i += 1
                return val

        mask_list = [[True, False, True], [False, True, False]]
        mask_np = np.array(mask_list, dtype=bool)
        for dev in _available_devices():
            with self.subTest(device=dev):
                for m_label, mask in (("numpy", mask_np), ("list", mask_list)):
                    # 1. `x[mask, :q, :q] = 9.` evaluates retained `:q` (1) BEFORE overflowing `:q` (2).
                    x = torch.zeros(2, 3, 2, dtype=torch.float32, device=dev)
                    q = SeqBound(1)
                    x[mask, :q, :q] = 9.0
                    self.assertEqual(q.i, 3, f"{dev}/{m_label}/calls")
                    np.testing.assert_allclose(x[0, 0].detach().cpu().numpy(), [9.0, 0.0], err_msg=f"{dev}/{m_label}/val")
                    np.testing.assert_allclose(float(x.sum().item()), 27.0, err_msg=f"{dev}/{m_label}/sum")

                    # Read parity: `xr[mask, :q, :q]` has shape (3, 1).
                    xr = torch.arange(12.0, dtype=torch.float32, device=dev).reshape(2, 3, 2)
                    qr = SeqBound(1)
                    self.assertEqual(tuple(xr[mask, :qr, :qr].shape), (3, 1), f"{dev}/{m_label}/read_shape")
                    self.assertEqual(qr.i, 3, f"{dev}/{m_label}/read_calls")

                    # Gradient parity with and without identity hook: x.grad.sum() == 18.0.
                    for hooked in (False, True):
                        xg = torch.ones(3, 3, 2, dtype=torch.float32, device=dev, requires_grad=True)
                        yg = (xg * 2.0)[:2]
                        if hooked:
                            yg.register_hook(lambda g: g)
                        qg = SeqBound(1)
                        yg[mask, :qg, :qg] = 9.0
                        yg.sum().backward()
                        self.assertEqual(qg.i, 3, f"{dev}/{m_label}/grad_calls/hooked={hooked}")
                        np.testing.assert_allclose(float(xg.grad.sum().item()), 18.0, err_msg=f"{dev}/{m_label}/grad/hooked={hooked}")

                    # 2. `x[mask, :q, q:] = 9.` evaluates retained `:q` (0) then overflowing `q:` (1:) -> raises IndexError!
                    xe = torch.zeros(2, 3, 2, dtype=torch.float32, device=dev)
                    v0 = xe._version
                    qe = SeqBound(0)
                    with self.assertRaises(IndexError, msg=f"{dev}/{m_label}/reject_write"):
                        xe[mask, :qe, qe:] = 9.0
                    self.assertEqual(qe.i, 2, f"{dev}/{m_label}/reject_write_calls")
                    self.assertEqual(xe._version, v0, f"{dev}/{m_label}/reject_write_ver")
                    np.testing.assert_allclose(float(xe.sum().item()), 0.0, err_msg=f"{dev}/{m_label}/reject_write_val")

                    xre = torch.zeros(2, 3, 2, dtype=torch.float32, device=dev)
                    qre = SeqBound(0)
                    with self.assertRaises(IndexError, msg=f"{dev}/{m_label}/reject_read"):
                        _ = xre[mask, :qre, qre:]
                    self.assertEqual(qre.i, 2, f"{dev}/{m_label}/reject_read_calls")

                # 3. Mixed scalar __index__ + slice on hooked view evaluates strictly left-to-right.
                for hooked in (False, True):
                    xm = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                    ym = (xm * 2.0)[:1]
                    if hooked:
                        ym.register_hook(lambda g: g)
                    qm = SeqBound(0)
                    ym[qm, :qm] = 9.0
                    self.assertEqual(qm.i, 2, f"{dev}/mixed_idx_slice/hooked={hooked}")
                    np.testing.assert_allclose(ym.detach().cpu().numpy(), [[9.0, 2.0, 2.0]], err_msg=f"{dev}/mixed_idx_slice/hooked={hooked}")

                    xm2 = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                    ym2 = (xm2 * 2.0)[:2]
                    if hooked:
                        ym2.register_hook(lambda g: g)
                    qm2 = SeqBound(1)
                    ym2[:qm2, qm2] = 9.0
                    self.assertEqual(qm2.i, 3, f"{dev}/mixed_slice_idx/hooked={hooked}")
                    np.testing.assert_allclose(ym2.detach().cpu().numpy(), [[2.0, 2.0, 9.0], [2.0, 2.0, 2.0]], err_msg=f"{dev}/mixed_slice_idx/hooked={hooked}")

    def test_19143_tensor_bounds_before_mutating_custom_index_and_validation_precedence(self):
        """Regression tests for LTR evaluation of 0D tensor bounds before custom __index__ and early validation precedence."""
        class MutatingStop:
            def __init__(self, bound, ret=1):
                self.bound = bound
                self.ret = ret
                self.calls = 0

            def __index__(self):
                self.calls += 1
                self.bound.fill_(2)
                return self.ret

        class FailingLater:
            def __init__(self):
                self.calls = 0

            def __index__(self):
                self.calls += 1
                raise ValueError("should not run")

        for dev in _available_devices():
            with self.subTest(device=dev):
                # 1. `y[:t, :q] = rhs` evaluates `:t` BEFORE `q.__index__()` mutates `t.fill_(2)`
                #    across scalar RHS, rank-matched tensor RHS, hooked, and unhooked receivers.
                for hooked in (False, True):
                    for tensor_rhs in (False, True):
                        x = torch.ones(3, 4, dtype=torch.float32, device=dev, requires_grad=True)
                        y = (x * 2.0)[:]
                        if hooked:
                            y.register_hook(lambda g: g)
                        t = torch.tensor(1, dtype=torch.int64, device=dev)
                        q = MutatingStop(t, 1)
                        rhs = torch.tensor([[9.0]], dtype=torch.float32, device=dev) if tensor_rhs else 9.0
                        y[:t, :q] = rhs
                        y.sum().backward()
                        self.assertEqual(q.calls, 1, f"{dev}/slice_t_q/hooked={hooked}/tensor_rhs={tensor_rhs}")
                        np.testing.assert_allclose(float(y[0, 0].item()), 9.0, err_msg=f"{dev}/slice_t_q/y00")
                        np.testing.assert_allclose(float(y[1, 0].item()), 2.0, err_msg=f"{dev}/slice_t_q/y10")
                        np.testing.assert_allclose(float(x.grad[1, 0].item()), 2.0, err_msg=f"{dev}/slice_t_q/xg10")

                    # Standalone 0D integer tensor selection `y[t, :q] = 9.` reads `t` BEFORE `q` mutates `t`.
                    xs = torch.ones(3, 4, dtype=torch.float32, device=dev, requires_grad=True)
                    ys = (xs * 2.0)[:]
                    if hooked:
                        ys.register_hook(lambda g: g)
                    ts = torch.tensor(0, dtype=torch.int64, device=dev)
                    qs = MutatingStop(ts, 2)
                    ys[ts, :qs] = 9.0
                    ys.sum().backward()
                    self.assertEqual(qs.calls, 1, f"{dev}/scalar_t_q/hooked={hooked}")
                    np.testing.assert_allclose(ys[0].detach().cpu().numpy(), [9.0, 9.0, 2.0, 2.0], err_msg=f"{dev}/scalar_t_q/row0")
                    np.testing.assert_allclose(ys[2].detach().cpu().numpy(), [2.0, 2.0, 2.0, 2.0], err_msg=f"{dev}/scalar_t_q/row2")

                # 2. Earlier invalid indices raise before invoking later custom `__index__` (0 calls, version unchanged).
                for hooked in (False, True):
                    for tensor_rhs in (False, True):
                        # Out-of-bounds scalar int before `:Later()`
                        x = torch.ones(2, 3, dtype=torch.float32, device=dev, requires_grad=True)
                        y = (x * 2.0)[:]
                        if hooked:
                            y.register_hook(lambda g: g)
                        v0 = y._version
                        later = FailingLater()
                        rhs = torch.tensor([3.0], dtype=torch.float32, device=dev) if tensor_rhs else 3.0
                        with self.assertRaises(IndexError, msg=f"{dev}/oob_int/hooked={hooked}/trhs={tensor_rhs}"):
                            y[99, :later] = rhs
                        self.assertEqual(later.calls, 0, f"{dev}/oob_int_calls/hooked={hooked}/trhs={tensor_rhs}")
                        self.assertEqual(y._version, v0)

                        # Zero step before `:Later()`
                        later0 = FailingLater()
                        rhs2 = torch.full((2, 1), 3.0, dtype=torch.float32, device=dev) if tensor_rhs else 3.0
                        with self.assertRaisesRegex(ValueError, "slice step cannot be zero"):
                            y[::0, :later0] = rhs2
                        self.assertEqual(later0.calls, 0, f"{dev}/step0_calls/hooked={hooked}/trhs={tensor_rhs}")
                        self.assertEqual(y._version, v0)

                        # Negative step before `:Later()`
                        later_neg = FailingLater()
                        with self.assertRaisesRegex(ValueError, "step must be greater than zero"):
                            y[::-1, :later_neg] = rhs2
                        self.assertEqual(later_neg.calls, 0, f"{dev}/negstep_calls/hooked={hooked}/trhs={tensor_rhs}")
                        self.assertEqual(y._version, v0)

                    # Out-of-bounds 0D tensor int before `:Later()`
                    later_t = FailingLater()
                    with self.assertRaises(IndexError, msg=f"{dev}/oob_0d_tensor/hooked={hooked}"):
                        y[torch.tensor(99, dtype=torch.int64, device=dev), :later_t] = 3.0
                    self.assertEqual(later_t.calls, 0, f"{dev}/oob_0d_tensor_calls/hooked={hooked}")

                    # Excess indices before `:Later()`
                    later_ex = FailingLater()
                    with self.assertRaises(IndexError, msg=f"{dev}/excess_dims/hooked={hooked}"):
                        y[0, 1, 2, :later_ex] = 3.0
                    self.assertEqual(later_ex.calls, 0, f"{dev}/excess_dims_calls/hooked={hooked}")

    def test_19143_scalar_mask_snapshot_read_precedence_and_type_level_index_lookup(self):
        """Regression tests for 0-D bool/uint8 mask snapshots, read-side precedence, invalid scalars, and __getattribute__."""
        class MutatingMaskStop:
            def __init__(self, mask, fill_val, ret=1):
                self.mask = mask
                self.fill_val = fill_val
                self.ret = ret
                self.calls = 0

            def __index__(self):
                self.calls += 1
                self.mask.fill_(self.fill_val)
                return self.ret

        class FailingLater:
            def __init__(self):
                self.calls = 0

            def __index__(self):
                self.calls += 1
                raise ValueError("should not run")

        class GuardedBound:
            def __init__(self, val=1):
                self._val = val
                self.calls = 0

            def __getattribute__(self, name):
                if name == "__index__":
                    raise RuntimeError("instance lookup")
                return object.__getattribute__(self, name)

            def __index__(self):
                self.calls += 1
                return object.__getattribute__(self, "_val")

        for dev in _available_devices():
            with self.subTest(device=dev):
                # 1. 0-D bool and uint8 masks are snapshotted at their tuple position before later custom __index__ runs.
                for dt, init_val, new_val in ((torch.bool, True, False), (torch.uint8, 1, 0)):
                    # Read shape preserves original True selection -> (1, 1, 4).
                    xr = torch.ones(3, 4, dtype=torch.float32, device=dev)
                    mr = torch.tensor(init_val, dtype=dt, device=dev)
                    qr = MutatingMaskStop(mr, new_val, 1)
                    out_r = xr[mr, :qr]
                    self.assertEqual(qr.calls, 1, f"{dev}/mask_read_calls/{dt}")
                    self.assertEqual(tuple(out_r.shape), (1, 1, 4), f"{dev}/mask_read_shape/{dt}")

                    # Write preserves original True selection across scalar/tensor RHS and hooked/unhooked views.
                    for hooked in (False, True):
                        for tensor_rhs in (False, True):
                            x = torch.ones(3, 4, dtype=torch.float32, device=dev, requires_grad=True)
                            y = (x * 2.0)[:]
                            if hooked:
                                y.register_hook(lambda g: g)
                            m = torch.tensor(init_val, dtype=dt, device=dev)
                            q = MutatingMaskStop(m, new_val, 1)
                            rhs = torch.full((1, 1, 4), 9.0, dtype=torch.float32, device=dev) if tensor_rhs else 9.0
                            y[m, :q] = rhs
                            y.sum().backward()
                            self.assertEqual(q.calls, 1, f"{dev}/mask_write_calls/{dt}/{hooked}/{tensor_rhs}")
                            np.testing.assert_allclose(y[0].detach().cpu().numpy(), [9.0, 9.0, 9.0, 9.0], err_msg=f"{dev}/mask_write_y0/{dt}/{hooked}/{tensor_rhs}")
                            np.testing.assert_allclose(y[1].detach().cpu().numpy(), [2.0, 2.0, 2.0, 2.0], err_msg=f"{dev}/mask_write_y1/{dt}/{hooked}/{tensor_rhs}")
                            np.testing.assert_allclose(x.grad[0].cpu().numpy(), [0.0, 0.0, 0.0, 0.0], err_msg=f"{dev}/mask_write_xg0/{dt}/{hooked}/{tensor_rhs}")
                            np.testing.assert_allclose(x.grad[1].cpu().numpy(), [2.0, 2.0, 2.0, 2.0], err_msg=f"{dev}/mask_write_xg1/{dt}/{hooked}/{tensor_rhs}")

                # 2. Read-side and write-side exception precedence (including invalid scalar types like float/str).
                x2 = torch.ones(2, 3, dtype=torch.float32, device=dev)
                for label, make_idx, exc_cls in (
                    ("oob_int", lambda l: (99, slice(None, l)), IndexError),
                    ("zero_step", lambda l: (slice(None, None, 0), slice(None, l)), ValueError),
                    ("neg_step", lambda l: (slice(None, None, -1), slice(None, l)), ValueError),
                    ("excess_dims", lambda l: (0, 1, 2, slice(None, l)), IndexError),
                    ("float_scalar", lambda l: (1.2, slice(None, l)), IndexError),
                    ("str_scalar", lambda l: ("bad", slice(None, l)), TypeError),
                    ("bytes_scalar", lambda l: (b"bad", slice(None, l)), TypeError),
                    ("str_list", lambda l: (["a"], slice(None, l)), TypeError),
                    ("object_scalar", lambda l: (object(), slice(None, l)), IndexError),
                ):
                    lr = FailingLater()
                    with self.assertRaises(exc_cls, msg=f"{dev}/read_prec/{label}"):
                        _ = x2[make_idx(lr)]
                    self.assertEqual(lr.calls, 0, f"{dev}/read_prec_calls/{label}")

                    lw = FailingLater()
                    v0 = x2._version
                    with self.assertRaises(exc_cls, msg=f"{dev}/write_prec/{label}"):
                        x2[make_idx(lw)] = 3.0
                    self.assertEqual(lw.calls, 0, f"{dev}/write_prec_calls/{label}")
                    self.assertEqual(x2._version, v0, f"{dev}/write_prec_ver/{label}")

                # 3. Type-level __index__ lookup never triggers instance __getattribute__.
                for hooked in (False, True):
                    xg = torch.ones(3, 4, dtype=torch.float32, device=dev, requires_grad=True)
                    yg = (xg * 2.0)[:]
                    if hooked:
                        yg.register_hook(lambda g: g)
                    gb = GuardedBound(1)
                    yg[0, :gb] = 3.0
                    self.assertEqual(gb.calls, 1, f"{dev}/guarded_write/hooked={hooked}")
                    np.testing.assert_allclose(yg[0].detach().cpu().numpy(), [3.0, 2.0, 2.0, 2.0], err_msg=f"{dev}/guarded_write_val/hooked={hooked}")

                    gb_r = GuardedBound(2)
                    self.assertEqual(tuple(yg[0, :gb_r].shape), (2,), f"{dev}/guarded_read/hooked={hooked}")
                    self.assertEqual(gb_r.calls, 1, f"{dev}/guarded_read_calls/hooked={hooked}")

                    # With an earlier OOB index, IndexError wins without triggering __getattribute__ or __index__.
                    gb_oob = GuardedBound(1)
                    with self.assertRaises(IndexError, msg=f"{dev}/guarded_oob_write/hooked={hooked}"):
                        yg[99, :gb_oob] = 3.0
                    self.assertEqual(gb_oob.calls, 0, f"{dev}/guarded_oob_write_calls/hooked={hooked}")
                    with self.assertRaises(IndexError, msg=f"{dev}/guarded_oob_read/hooked={hooked}"):
                        _ = yg[99, :gb_oob]
                    self.assertEqual(gb_oob.calls, 0, f"{dev}/guarded_oob_read_calls/hooked={hooked}")

    def test_19143_mutable_list_snapshot_alias_controls_and_advanced_dtype_precedence(self):
        """Regression tests for LTR list materialization, tensor/ndarray aliasing, and deferred advanced dtype checks."""
        class MutatingIntList:
            def __init__(self, seq):
                self.seq = seq
                self.calls = 0

            def __index__(self):
                self.calls += 1
                self.seq[0] = 1
                return 1

        class MutatingBoolList:
            def __init__(self, seq):
                self.seq = seq
                self.calls = 0

            def __index__(self):
                self.calls += 1
                self.seq[0] = False
                self.seq[1] = True
                return 1

        class FailingLater:
            def __init__(self):
                self.calls = 0

            def __index__(self):
                self.calls += 1
                raise ValueError("later")

        class OneBound:
            def __index__(self):
                return 1

        for dev in _available_devices():
            with self.subTest(device=dev):
                # 1. Mutable Python int list is materialized BEFORE later custom __index__ mutates it.
                for hooked in (False, True):
                    for tensor_rhs in (False, True):
                        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=dev, requires_grad=True)
                        y = (x * 2.0)[:]
                        if hooked:
                            y.register_hook(lambda g: g)
                        # Read before write uses original [0] -> [[2.0]]
                        r_idx = [0]
                        r_q = MutatingIntList(r_idx)
                        np.testing.assert_allclose(y[r_idx, :r_q].detach().cpu().numpy(), [[2.0]], err_msg=f"{dev}/list_read/{hooked}/{tensor_rhs}")
                        self.assertEqual(r_q.calls, 1)

                        w_idx = [0]
                        w_q = MutatingIntList(w_idx)
                        rhs = torch.tensor([[9.0]], dtype=torch.float32, device=dev) if tensor_rhs else 9.0
                        y[w_idx, :w_q] = rhs
                        y.sum().backward()
                        self.assertEqual(w_q.calls, 1)
                        np.testing.assert_allclose(y.detach().cpu().numpy(), [[9.0, 4.0], [6.0, 8.0]], err_msg=f"{dev}/list_write/{hooked}/{tensor_rhs}")
                        np.testing.assert_allclose(x.grad.cpu().numpy(), [[0.0, 2.0], [2.0, 2.0]], err_msg=f"{dev}/list_grad/{hooked}/{tensor_rhs}")

                # 2. Mutable Python bool list is also materialized BEFORE later custom __index__ mutates it.
                xb = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=dev, requires_grad=True)
                yb = (xb * 2.0)[:]
                yb.register_hook(lambda g: g)
                blst = [True, False]
                bq = MutatingBoolList(blst)
                yb[blst, :bq] = 9.0
                yb.sum().backward()
                self.assertEqual(bq.calls, 1)
                np.testing.assert_allclose(yb.detach().cpu().numpy(), [[9.0, 4.0], [6.0, 8.0]], err_msg=f"{dev}/blist_write")
                np.testing.assert_allclose(xb.grad.cpu().numpy(), [[0.0, 2.0], [2.0, 2.0]], err_msg=f"{dev}/blist_grad")

                # 3. Controls: 1D Tensor and NumPy ndarray retain alias semantics (mutated before advanced indexing).
                xa = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=dev)
                arr = np.array([0], dtype=np.int64)
                np.testing.assert_allclose(xa[arr, :MutatingIntList(arr)].detach().cpu().numpy(), [[3.0]], err_msg=f"{dev}/np_alias")
                t1 = torch.tensor([0], dtype=torch.int64, device=dev)
                np.testing.assert_allclose(xa[t1, :MutatingIntList(t1)].detach().cpu().numpy(), [[3.0]], err_msg=f"{dev}/tensor_alias")

                # 4. Advanced tensor / ndarray / numeric-list validation happens AFTER basic slicing (Later runs first).
                xp = torch.tensor([[10.0, 20.0], [30.0, 40.0]], dtype=torch.float32, device=dev)
                for label, make_idx in (
                    ("tensor(1.)", lambda l: (torch.tensor(1.0, dtype=torch.float32, device=dev), slice(None, l))),
                    ("tensor([1.])", lambda l: (torch.tensor([1.0], dtype=torch.float32, device=dev), slice(None, l))),
                    ("np.array([1.])", lambda l: (np.array([1.0], dtype=np.float32), slice(None, l))),
                    ("[1.]", lambda l: ([1.0], slice(None, l))),
                ):
                    lr = FailingLater()
                    with self.assertRaisesRegex(ValueError, "later"):
                        _ = xp[make_idx(lr)]
                    self.assertEqual(lr.calls, 1, f"{dev}/adv_read_later/{label}")
                    lw = FailingLater()
                    with self.assertRaisesRegex(ValueError, "later"):
                        xp[make_idx(lw)] = 9.0
                    self.assertEqual(lw.calls, 1, f"{dev}/adv_write_later/{label}")

                # Float lists and float ndarrays convert to int64 indices (matching PyTorch 2.11),
                # while float Tensors still raise IndexError after basic slicing.
                np.testing.assert_allclose(xp[[1.0], :OneBound()].detach().cpu().numpy(), [[30.0]], err_msg=f"{dev}/float_list_ok")
                np.testing.assert_allclose(xp[np.array([1.0], dtype=np.float32), :OneBound()].detach().cpu().numpy(), [[30.0]], err_msg=f"{dev}/float_np_ok")
                with self.assertRaises(IndexError, msg=f"{dev}/float_tensor_err"):
                    _ = xp[torch.tensor([1.0], dtype=torch.float32, device=dev), :OneBound()]

    def test_19143_numpy_dtype_materialization_and_nested_bool_or_numeric_tuples(self):
        """Regression tests for NumPy dtype-dependent materialization and nested boolean/numeric tuple indices."""
        class MutatingNpStop:
            def __init__(self, arr, new_val=1):
                self.arr = arr
                self.new_val = new_val
                self.calls = 0

            def __index__(self):
                self.calls += 1
                if self.arr.ndim == 0:
                    self.arr[...] = self.new_val
                elif self.arr.dtype == np.bool_:
                    self.arr[0] = False
                    self.arr[1] = True
                elif self.arr.dtype == np.uint8:
                    self.arr[0] = 0
                    self.arr[1] = 1
                else:
                    self.arr[0] = self.new_val
                return 1

        for dev in _available_devices():
            with self.subTest(device=dev):
                # 1. NumPy dtypes requiring conversion (float64/float32/int32/int16/int8 & 0D float32)
                #    materialize at their tuple position (selecting row 0), while int64/bool/uint8 stay aliased (row 1).
                for dt in (np.float64, np.float32, np.int32, np.int16, np.int8):
                    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=dev, requires_grad=True)
                    y = (x * 2.0)[:]
                    idx_r = np.array([0], dtype=dt)
                    qr = MutatingNpStop(idx_r, 1)
                    np.testing.assert_allclose(y[idx_r, :qr].detach().cpu().numpy(), [[2.0]], err_msg=f"{dev}/np_read/{dt}")
                    self.assertEqual(qr.calls, 1)

                    idx_w = np.array([0], dtype=dt)
                    qw = MutatingNpStop(idx_w, 1)
                    y[idx_w, :qw] = 9.0
                    y.sum().backward()
                    self.assertEqual(qw.calls, 1)
                    np.testing.assert_allclose(y[:, 0].detach().cpu().numpy(), [9.0, 6.0], err_msg=f"{dev}/np_write/{dt}")
                    np.testing.assert_allclose(x.grad[:, 0].cpu().numpy(), [0.0, 2.0], err_msg=f"{dev}/np_grad/{dt}")

                # 0-D float32 ndarray also snapshots before later __index__ mutation.
                x0 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=dev, requires_grad=True)
                y0 = (x0 * 2.0)[:]
                idx0_r = np.array(0.0, dtype=np.float32)
                np.testing.assert_allclose(y0[idx0_r, :MutatingNpStop(idx0_r, 1.0)].detach().cpu().numpy(), [2.0], err_msg=f"{dev}/np0d_read")
                idx0_w = np.array(0.0, dtype=np.float32)
                y0[idx0_w, :MutatingNpStop(idx0_w, 1.0)] = 9.0
                y0.sum().backward()
                np.testing.assert_allclose(y0[:, 0].detach().cpu().numpy(), [9.0, 6.0], err_msg=f"{dev}/np0d_write")
                np.testing.assert_allclose(x0.grad[:, 0].cpu().numpy(), [0.0, 2.0], err_msg=f"{dev}/np0d_grad")

                # Controls: 1-D int64, bool, and uint8 ndarrays preserve PyTorch alias semantics (row 1).
                xc = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=dev)
                a64 = np.array([0], dtype=np.int64)
                np.testing.assert_allclose(xc[a64, :MutatingNpStop(a64, 1)].detach().cpu().numpy(), [[3.0]], err_msg=f"{dev}/np_alias_i64")
                ab = np.array([True, False], dtype=np.bool_)
                np.testing.assert_allclose(xc[ab, :MutatingNpStop(ab)].detach().cpu().numpy(), [[3.0]], err_msg=f"{dev}/np_alias_bool")
                au8 = np.array([1, 0], dtype=np.uint8)
                np.testing.assert_allclose(xc[au8, :MutatingNpStop(au8)].detach().cpu().numpy(), [[3.0]], err_msg=f"{dev}/np_alias_u8")

                # 2. Nested boolean sequences (tuple-of-tuples, list-of-tuples, tuple-of-lists, list-of-lists)
                #    match PyTorch identically with both plain Python int and NumPy int64 slice bounds.
                mask_variants = [
                    ("tuple_of_tuples", ((True, False), (False, True))),
                    ("list_of_tuples", [(True, False), (False, True)]),
                    ("tuple_of_lists", ([True, False], [False, True])),
                    ("list_of_lists", [[True, False], [False, True]]),
                ]
                for m_label, mask in mask_variants:
                    for b_label, stop in (("py_int", 1), ("np_int64", np.int64(1))):
                        x = torch.arange(8.0, dtype=torch.float32, device=dev, requires_grad=True)
                        y = (x * 2.0).reshape(2, 2, 2)
                        self.assertEqual(tuple(y[mask, :stop].shape), (2, 1), f"{dev}/{m_label}/{b_label}/shape")
                        y[mask, :stop] = 20.0
                        y.sum().backward()
                        flat = y.detach().cpu().numpy().reshape(-1)
                        np.testing.assert_allclose(flat, [20.0, 2.0, 4.0, 6.0, 8.0, 10.0, 20.0, 14.0], err_msg=f"{dev}/{m_label}/{b_label}/val")
                        np.testing.assert_allclose(x.grad.cpu().numpy(), [0.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.0, 2.0], err_msg=f"{dev}/{m_label}/{b_label}/grad")

                # 3. Numeric nested tuple indices match list indices identically with Python int and NumPy int64 bounds.
                for idx_label, idx_seq in (("tuple_float", (1.5,)), ("list_float", [1.5]), ("tuple_int", (1,)), ("list_int", [1])):
                    for b_label, stop in (("py_int", 1), ("np_int64", np.int64(1))):
                        x = torch.arange(8.0, dtype=torch.float32, device=dev, requires_grad=True)
                        y = (x * 2.0).reshape(2, 2, 2)
                        self.assertEqual(tuple(y[idx_seq, :stop].shape), (1, 1, 2), f"{dev}/{idx_label}/{b_label}/read_shape")
                        y[idx_seq, :stop] = 20.0
                        y.sum().backward()
                        np.testing.assert_allclose(x.grad.cpu().numpy(), [2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 2.0, 2.0], err_msg=f"{dev}/{idx_label}/{b_label}/grad")

    def test_19143_scalar_uint8_masks_bool_tensor_sequences_0d_float_bounds_and_byte_mask_fill(self):
        """Regression tests for 0-D uint8 masks, 0-D bool-tensor sequences, 0-D float ndarray bounds, and Byte masked_fill_ rejection."""
        class FailingLater:
            def __init__(self):
                self.calls = 0

            def __index__(self):
                self.calls += 1
                raise ValueError("later")

        for dev in _available_devices():
            with self.subTest(device=dev):
                # 1. Scalar NumPy & Torch uint8 masks (0 and 1) behave identically with Python int and np.int64 bounds.
                for make_mask, m_label in (
                    (lambda v: np.array(v, dtype=np.uint8), "np_u8"),
                    (lambda v: torch.tensor(v, dtype=torch.uint8, device=dev), "pt_u8"),
                ):
                    for b_label, stop in (("py_int", 1), ("np_int64", np.int64(1))):
                        # Value 0 -> empty leading selection axis (0, 1, 2), no elements overwritten, version bumps.
                        x0 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=dev, requires_grad=True)
                        y0 = (x0 * 2.0)[:]
                        m0 = make_mask(0)
                        self.assertEqual(tuple(y0[m0, :stop].shape), (0, 1, 2), f"{dev}/{m_label}/0/{b_label}/shape")
                        v0 = y0._version
                        y0[m0, :stop] = 9.0
                        self.assertEqual(y0._version, v0 + 1, f"{dev}/{m_label}/0/{b_label}/ver")
                        y0.sum().backward()
                        np.testing.assert_allclose(y0.detach().cpu().numpy(), [[2.0, 4.0], [6.0, 8.0]], err_msg=f"{dev}/{m_label}/0/{b_label}/val")
                        np.testing.assert_allclose(x0.grad.cpu().numpy(), [[2.0, 2.0], [2.0, 2.0]], err_msg=f"{dev}/{m_label}/0/{b_label}/grad")

                        # Value 1 -> size-1 leading selection axis (1, 1, 2), row 0 overwritten, version bumps.
                        x1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=dev, requires_grad=True)
                        y1 = (x1 * 2.0)[:]
                        m1 = make_mask(1)
                        self.assertEqual(tuple(y1[m1, :stop].shape), (1, 1, 2), f"{dev}/{m_label}/1/{b_label}/shape")
                        v1 = y1._version
                        y1[m1, :stop] = 9.0
                        self.assertEqual(y1._version, v1 + 1, f"{dev}/{m_label}/1/{b_label}/ver")
                        y1.sum().backward()
                        np.testing.assert_allclose(y1.detach().cpu().numpy(), [[9.0, 9.0], [6.0, 8.0]], err_msg=f"{dev}/{m_label}/1/{b_label}/val")
                        np.testing.assert_allclose(x1.grad.cpu().numpy(), [[0.0, 0.0], [2.0, 2.0]], err_msg=f"{dev}/{m_label}/1/{b_label}/grad")

                # 2. Nested sequences of 0-D boolean tensors act as boolean masks (not integer indices [1, 0]),
                #    while mixed (bool_tensor, int) sequences stay integer indices.
                t_true = torch.tensor(True, dtype=torch.bool, device=dev)
                t_false = torch.tensor(False, dtype=torch.bool, device=dev)
                for m_label, mask in (
                    ("tuple_bool_vars", (t_true, t_false)),
                    ("list_bool_vars", [t_true, t_false]),
                    ("mixed_var_pybool", (t_true, False)),
                ):
                    for b_label, stop in (("py_int", 1), ("np_int64", np.int64(1))):
                        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=dev, requires_grad=True)
                        y = (x * 2.0)[:]
                        np.testing.assert_allclose(y[mask, :stop].detach().cpu().numpy(), [[2.0]], err_msg=f"{dev}/{m_label}/{b_label}/read")
                        y[mask, :stop] = 9.0
                        y.sum().backward()
                        np.testing.assert_allclose(y.detach().cpu().numpy(), [[9.0, 4.0], [6.0, 8.0]], err_msg=f"{dev}/{m_label}/{b_label}/val")
                        np.testing.assert_allclose(x.grad.cpu().numpy(), [[0.0, 2.0], [2.0, 2.0]], err_msg=f"{dev}/{m_label}/{b_label}/grad")

                # Mixed (bool_tensor, int) still promotes to integer indices [1, 0].
                xm = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=dev)
                ym = xm * 2.0
                np.testing.assert_allclose(ym[(t_true, 0), :1].detach().cpu().numpy(), [[6.0], [2.0]], err_msg=f"{dev}/mixed_bool_int")

                # 3. Out-of-bounds 0-D floating-point NumPy array raises IndexError BEFORE later custom __index__.
                xf = torch.ones(2, 2, dtype=torch.float32, device=dev)
                lr = FailingLater()
                with self.assertRaises(IndexError, msg=f"{dev}/oob_0d_float_read"):
                    _ = xf[np.array(9.0), :lr]
                self.assertEqual(lr.calls, 0, f"{dev}/oob_0d_float_read_calls")
                lw = FailingLater()
                with self.assertRaises(IndexError, msg=f"{dev}/oob_0d_float_write"):
                    xf[np.array(9.0), :lw] = 3.0
                self.assertEqual(lw.calls, 0, f"{dev}/oob_0d_float_write_calls")

                # 4. Non-scalar uint8 mask with scalar / 1-element RHS raises RuntimeError without mutating or bumping _version;
                #    multi-element RHS and reads still succeed.
                for m_label, mask in (
                    ("np_u8_1d", np.array([1, 0], dtype=np.uint8)),
                    ("pt_u8_1d", torch.tensor([1, 0], dtype=torch.uint8, device=dev)),
                ):
                    xu = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=dev, requires_grad=True)
                    yu = (xu * 2.0)[:]
                    # Read succeeds.
                    np.testing.assert_allclose(yu[mask, :1].detach().cpu().numpy(), [[2.0]], err_msg=f"{dev}/{m_label}/read")
                    v0 = yu._version
                    for rhs in (9.0, torch.tensor([[9.0]], dtype=torch.float32, device=dev)):
                        with self.assertRaisesRegex(RuntimeError, "boolean masks"):
                            yu[mask, :1] = rhs
                        self.assertEqual(yu._version, v0, f"{dev}/{m_label}/ver")
                        np.testing.assert_allclose(yu.detach().cpu().numpy(), [[2.0, 4.0], [6.0, 8.0]], err_msg=f"{dev}/{m_label}/unchanged")
                    # Multi-element tensor RHS succeeds (dispatches to index_put_ semantics, not masked_fill_).
                    yu[mask] = torch.tensor([[9.0, 8.0]], dtype=torch.float32, device=dev)
                    np.testing.assert_allclose(yu.detach().cpu().numpy(), [[9.0, 8.0], [6.0, 8.0]], err_msg=f"{dev}/{m_label}/multi_rhs")

    def test_19143_ellipsis_0d_numpy_mask_complex_byte_fill_and_mixed_uint8_scalar_mask(self):
        """Regression tests for Ellipsis+0D ndarray masks, complex scalar Byte masked_fill_, and mixed uint8+0D masks."""
        for dev in _available_devices():
            with self.subTest(device=dev):
                # 1. Ellipsis + 0-D NumPy bool/uint8 mask counts as 1 specified dim for Ellipsis expansion
                #    (unlike 0-D Tensor masks which count as 0), then consumes 0 dims during slicing.
                base = torch.arange(6.0, dtype=torch.float32, device=dev).reshape(2, 3)
                for m_label, np_m_true, np_m_false in (
                    ("np_u8", np.array(1, dtype=np.uint8), np.array(0, dtype=np.uint8)),
                    ("np_bool", np.array(True), np.array(False)),
                ):
                    r_slice = base[..., np_m_true, :1]
                    self.assertEqual(tuple(r_slice.shape), (1, 1, 3), f"{dev}/{m_label}/ell_slice_shape")
                    np.testing.assert_allclose(r_slice.detach().cpu().numpy(), [[[0.0, 1.0, 2.0]]], err_msg=f"{dev}/{m_label}/ell_slice_val")

                    r_false = base[..., np_m_false, :1]
                    self.assertEqual(tuple(r_false.shape), (0, 1, 3), f"{dev}/{m_label}/ell_false_slice_shape")

                    r_trail = base[..., np_m_true]
                    self.assertEqual(tuple(r_trail.shape), (2, 1, 3), f"{dev}/{m_label}/ell_trail_shape")
                    np.testing.assert_allclose(r_trail.detach().cpu().numpy(), [[[0.0, 1.0, 2.0]], [[3.0, 4.0, 5.0]]], err_msg=f"{dev}/{m_label}/ell_trail_val")

                    # Write parity + autograd gradient routing on Ellipsis + 0-D NumPy mask.
                    xw = torch.arange(6.0, dtype=torch.float32, device=dev).reshape(2, 3).requires_grad_(True)
                    yw = (xw * 2.0)[:]
                    yw[..., np_m_true, :1] = 99.0
                    yw.sum().backward()
                    np.testing.assert_allclose(yw.detach().cpu().numpy(), [[99.0, 99.0, 99.0], [6.0, 8.0, 10.0]], err_msg=f"{dev}/{m_label}/ell_write_val")
                    np.testing.assert_allclose(xw.grad.cpu().numpy(), [[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]], err_msg=f"{dev}/{m_label}/ell_write_grad")

                    # Excess specified dims with 0-D NumPy mask raises IndexError (matches count_specified_dimensions).
                    with self.assertRaises(IndexError, msg=f"{dev}/{m_label}/too_many"):
                        _ = base[:1, np_m_true, :1]

                # Control: 0-D Tensor bool/uint8 masks count as 0 specified dims during Ellipsis expansion.
                t_u8 = torch.tensor(1, dtype=torch.uint8, device=dev)
                self.assertEqual(tuple(base[..., t_u8, :1].shape), (2, 1, 1), f"{dev}/pt_u8_ell_slice_shape")
                self.assertEqual(tuple(base[..., t_u8].shape), (2, 3, 1), f"{dev}/pt_u8_ell_trail_shape")

                # 2. Python complex scalar RHS on single non-scalar uint8 mask raises RuntimeError without mutation/version bump.
                mask_u8 = torch.tensor([1, 0], dtype=torch.uint8, device=dev)
                zc = torch.zeros(2, dtype=torch.complex64, device=dev)
                vc = zc._version
                for rhs in (3 + 2j, torch.tensor(3 + 2j, dtype=torch.complex64, device=dev)):
                    with self.assertRaisesRegex(RuntimeError, "boolean masks"):
                        zc[mask_u8] = rhs
                    self.assertEqual(zc._version, vc, f"{dev}/cplx_ver")
                    np.testing.assert_allclose(zc.detach().cpu().numpy(), [0j, 0j], err_msg=f"{dev}/cplx_unchanged")

                # 3. Non-scalar uint8 mask combined with a 0-D bool/uint8 mask dispatches via index_put_ and succeeds.
                t_true = torch.tensor(True, dtype=torch.bool, device=dev)
                t_false = torch.tensor(False, dtype=torch.bool, device=dev)
                t_u8_1 = torch.tensor(1, dtype=torch.uint8, device=dev)
                t_u8_0 = torch.tensor(0, dtype=torch.uint8, device=dev)
                mixed_cases = [
                    ("u8_True", (mask_u8, True), True),
                    ("u8_False", (mask_u8, False), False),
                    ("True_u8", (True, mask_u8), True),
                    ("False_u8", (False, mask_u8), False),
                    ("u8_tTrue", (mask_u8, t_true), True),
                    ("u8_tFalse", (mask_u8, t_false), False),
                    ("u8_t1u8", (mask_u8, t_u8_1), True),
                    ("u8_t0u8", (mask_u8, t_u8_0), False),
                    ("u8_np1u8", (mask_u8, np.array(1, dtype=np.uint8)), True),
                    ("u8_np0u8", (mask_u8, np.array(0, dtype=np.uint8)), False),
                ]
                for label, idx, active in mixed_cases:
                    xm = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=dev, requires_grad=True)
                    ym = (xm * 2.0)[:]
                    v0 = ym._version
                    ym[idx] = 9.0
                    self.assertEqual(ym._version, v0 + 1, f"{dev}/{label}/ver")
                    ym.sum().backward()
                    exp_val = [[9.0, 9.0], [6.0, 8.0]] if active else [[2.0, 4.0], [6.0, 8.0]]
                    exp_grad = [[0.0, 0.0], [2.0, 2.0]] if active else [[2.0, 2.0], [2.0, 2.0]]
                    np.testing.assert_allclose(ym.detach().cpu().numpy(), exp_val, err_msg=f"{dev}/{label}/val")
                    np.testing.assert_allclose(xm.grad.cpu().numpy(), exp_grad, err_msg=f"{dev}/{label}/grad")

                # Control: 0-D integer tensor with single uint8 mask still rejects as Byte masked_fill_.
                xi = torch.tensor([[2.0, 4.0], [6.0, 8.0]], dtype=torch.float32, device=dev)
                vi = xi._version
                with self.assertRaisesRegex(RuntimeError, "boolean masks"):
                    xi[mask_u8, torch.tensor(0, dtype=torch.int64, device=dev)] = 9.0
                self.assertEqual(xi._version, vi, f"{dev}/u8_0d_int_ver")

                # 4. Mixed masks with 0 / 1 / 2 selected entries: valid broadcasts succeed, while
                #    incompatible shapes raise immediate IndexError without bumping _version,
                #    corrupting storage, or breaking a pre-existing saved backward graph.
                m0 = torch.tensor([0, 0], dtype=torch.uint8, device=dev)
                m2 = torch.tensor([1, 1], dtype=torch.uint8, device=dev)
                b2 = torch.tensor([True, True], dtype=torch.bool, device=dev)
                for label, idx, exp_val, exp_grad in (
                    ("u8_0_True", (m0, True), [[2.0, 4.0], [6.0, 8.0]], [[2.0, 2.0], [2.0, 2.0]]),
                    ("u8_0_False", (m0, False), [[2.0, 4.0], [6.0, 8.0]], [[2.0, 2.0], [2.0, 2.0]]),
                    ("u8_2_True", (m2, True), [[9.0, 9.0], [9.0, 9.0]], [[0.0, 0.0], [0.0, 0.0]]),
                    ("True_u8_2", (True, m2), [[9.0, 9.0], [9.0, 9.0]], [[0.0, 0.0], [0.0, 0.0]]),
                ):
                    xv = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=dev, requires_grad=True)
                    yv = (xv * 2.0)[:]
                    vv = yv._version
                    yv[idx] = 9.0
                    self.assertEqual(yv._version, vv + 1, f"{dev}/{label}/ver")
                    yv.sum().backward()
                    np.testing.assert_allclose(yv.detach().cpu().numpy(), exp_val, err_msg=f"{dev}/{label}/val")
                    np.testing.assert_allclose(xv.grad.cpu().numpy(), exp_grad, err_msg=f"{dev}/{label}/grad")

                for mat in (False, True):
                    for label, idx in (
                        ("u8_2_False", (m2, False)),
                        ("False_u8_2", (False, m2)),
                        ("u8_2_t0u8", (m2, t_u8_0)),
                        ("bool_2_False", (b2, False)),
                        ("u8_2_idx3", (m2, torch.tensor([0, 1, 0], dtype=torch.int64, device=dev))),
                    ):
                        xr = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=dev, requires_grad=True)
                        yr = (xr * 2.0)[:]
                        if mat:
                            _ = yr.detach().cpu().numpy()
                        loss = (yr * yr).sum()
                        vr = yr._version
                        with self.assertRaises(IndexError, msg=f"{dev}/mat={mat}/{label}/read"):
                            _ = yr[idx]
                        with self.assertRaises(IndexError, msg=f"{dev}/mat={mat}/{label}/write"):
                            yr[idx] = 9.0
                        self.assertEqual(yr._version, vr, f"{dev}/mat={mat}/{label}/ver")
                        np.testing.assert_allclose(yr.detach().cpu().numpy(), [[2.0, 4.0], [6.0, 8.0]], err_msg=f"{dev}/mat={mat}/{label}/unchanged")
                        loss.backward()
                        np.testing.assert_allclose(xr.grad.cpu().numpy(), [[8.0, 16.0], [24.0, 32.0]], err_msg=f"{dev}/mat={mat}/{label}/loss_grad")

    def test_19143_dtype_view_differentiable_root_and_sibling_propagation(self):
        """Regression tests for preserve_grad=False dtype-view root/child/sibling autograd propagation."""
        for dev in _available_devices():
            with self.subTest(device=dev):
                cases = [
                    ("child_copy", [3.0, 2.0], [3.0]),
                    ("child_mul", [3.0, 2.0], [3.0]),
                    ("grandchild_mul", [3.0, 2.0], [3.0]),
                    ("d_setitem", [3.0, 2.0], [3.0]),
                    ("d_mul", [3.0, 6.0], [7.0]),
                ]
                for op_name, exp_d, exp_grad in cases:
                    storage = torch.tensor([1065353216, 1073741824], dtype=torch.int32, device=dev)
                    d = storage.view(torch.float32)  # [1.0, 2.0]
                    sibling = d[:]
                    child = d[:1]
                    grandchild = child[:1]
                    a = torch.tensor([3.0], dtype=torch.float32, device=dev, requires_grad=True)
                    base_ptr = storage.data_ptr()
                    if op_name == "child_copy":
                        child.copy_(a)
                    elif op_name == "child_mul":
                        child.mul_(a)
                    elif op_name == "grandchild_mul":
                        grandchild.mul_(a)
                    elif op_name == "d_setitem":
                        d[:1] = a
                    elif op_name == "d_mul":
                        d.mul_(a)
                    self.assertFalse(storage.requires_grad, f"{dev}/{op_name}/storage_rg")
                    self.assertTrue(d.requires_grad, f"{dev}/{op_name}/d_rg")
                    self.assertTrue(sibling.requires_grad, f"{dev}/{op_name}/sibling_rg")
                    self.assertTrue(child.requires_grad, f"{dev}/{op_name}/child_rg")
                    self.assertTrue(grandchild.requires_grad, f"{dev}/{op_name}/grandchild_rg")
                    self.assertEqual(storage._version, 1, f"{dev}/{op_name}/storage_ver")
                    self.assertEqual(d._version, 1, f"{dev}/{op_name}/d_ver")
                    self.assertEqual(sibling._version, 1, f"{dev}/{op_name}/sibling_ver")
                    self.assertEqual(child._version, 1, f"{dev}/{op_name}/child_ver")
                    self.assertEqual(d.data_ptr(), base_ptr, f"{dev}/{op_name}/d_ptr")
                    self.assertEqual(sibling.data_ptr(), base_ptr, f"{dev}/{op_name}/sibling_ptr")
                    np.testing.assert_allclose(d.detach().cpu().numpy(), exp_d, err_msg=f"{dev}/{op_name}/d_val")
                    np.testing.assert_allclose(sibling.detach().cpu().numpy(), exp_d, err_msg=f"{dev}/{op_name}/sib_val")
                    (a.sum() + d.sum() + sibling.sum()).backward()
                    np.testing.assert_allclose(a.grad.cpu().numpy(), exp_grad, err_msg=f"{dev}/{op_name}/a_grad")

                # Chained dtype view d2 = d.view(float32) is its own independent detached root.
                storage = torch.tensor([1065353216, 1073741824], dtype=torch.int32, device=dev)
                d = storage.view(torch.float32)
                d2 = d.view(torch.float32)
                sib2 = d2[:]
                a2 = torch.tensor([3.0], dtype=torch.float32, device=dev, requires_grad=True)
                d2[:1].mul_(a2)
                self.assertFalse(d.requires_grad, f"{dev}/chained/d_rg")
                self.assertTrue(d2.requires_grad, f"{dev}/chained/d2_rg")
                self.assertTrue(sib2.requires_grad, f"{dev}/chained/sib2_rg")
                (a2.sum() + d2.sum() + sib2.sum()).backward()
                np.testing.assert_allclose(a2.grad.cpu().numpy(), [3.0], err_msg=f"{dev}/chained/a2_grad")

                # Making a dtype view a trainable leaf blocks in-place writes through derived views.
                storage_leaf = torch.tensor([1065353216, 1073741824], dtype=torch.int32, device=dev)
                d_leaf = storage_leaf.view(torch.float32)
                d_leaf.requires_grad_(True)
                c_leaf = d_leaf[:1]
                with self.assertRaisesRegex(RuntimeError, "view of a leaf"):
                    c_leaf.mul_(torch.tensor([3.0], dtype=torch.float32, device=dev))

                # Detached dtype view of differentiable split/chunk/unbind/custom-backward output
                # clears inherited multi_output/custom_backward restrictions while preserving them on the original output.
                def _make_full_bwd_hook_out(h):
                    mod = torch.nn.Identity()
                    mod.register_full_backward_hook(lambda m, gi, go: None)
                    return mod(h)

                for src_label, make_src, exp_a_grad in (
                    ("split", lambda h: h.split(2)[0], [2.0]),
                    ("chunk", lambda h: h.chunk(2)[0], [2.0]),
                    ("unbind", lambda h: h.reshape(2, 2).unbind(0)[0], [2.0]),
                    ("custom_backward", _make_full_bwd_hook_out, [12.0]),
                ):
                    for mode in ("d_mul", "child_mul", "d_copy", "leaf_d"):
                        x = torch.arange(4.0, dtype=torch.float32, device=dev, requires_grad=True)
                        h = 2.0 * x
                        orig_out = make_src(h)
                        d = orig_out.view(torch.float32)
                        sib = d[:]
                        self.assertIsNone(d._base, f"{dev}/{src_label}/{mode}/d_base")
                        if mode == "leaf_d":
                            d.requires_grad_(True)
                            loss_d = (d * 2.0).sum()
                            loss_d.backward()
                            np.testing.assert_allclose(d.grad.cpu().numpy(), np.full(d.shape, 2.0), err_msg=f"{dev}/{src_label}/leaf_d_grad")
                            self.assertIsNone(x.grad, f"{dev}/{src_label}/leaf_x_grad")
                            continue
                        a = torch.tensor([3.0], dtype=torch.float32, device=dev, requires_grad=True)
                        if mode == "d_mul":
                            d.mul_(a)
                            exp_g = exp_a_grad
                        elif mode == "child_mul":
                            d[:1].mul_(a)
                            exp_g = [0.0]
                        elif mode == "d_copy":
                            a_full = torch.full(d.shape, 3.0, dtype=torch.float32, device=dev, requires_grad=True)
                            d.copy_(a_full)
                            (d.sum() + sib.sum()).backward()
                            np.testing.assert_allclose(a_full.grad.cpu().numpy(), np.full(d.shape, 2.0), err_msg=f"{dev}/{src_label}/d_copy_grad")
                            self.assertIsNone(x.grad, f"{dev}/{src_label}/d_copy_x_grad")
                            self.assertEqual(h._version, 1, f"{dev}/{src_label}/d_copy_h_ver")
                            continue
                        d.sum().backward()
                        np.testing.assert_allclose(a.grad.cpu().numpy(), exp_g, err_msg=f"{dev}/{src_label}/{mode}/a_grad")
                        self.assertIsNone(x.grad, f"{dev}/{src_label}/{mode}/x_grad")
                        self.assertEqual(h._version, 1, f"{dev}/{src_label}/{mode}/h_ver")
                        self.assertEqual(d._version, 1, f"{dev}/{src_label}/{mode}/d_ver")
                        # Original split/custom-backward output still enforces its in-place restriction.
                        with self.assertRaises(RuntimeError, msg=f"{dev}/{src_label}/{mode}/orig_restricted"):
                            orig_out.sum().backward()

        # Meta-tensor mixed mask / advanced index assignments must not call .item() on meta storage.
        for label, mk_idx in (
            ("meta_mask_idx", lambda: (torch.tensor([True, False], device="meta"), torch.tensor([0], device="meta"))),
            ("meta_mask_True", lambda: (torch.tensor([True, False], device="meta"), True)),
            ("meta_mask_False", lambda: (torch.tensor([True, False], device="meta"), False)),
            ("meta_mask_mask", lambda: (torch.tensor([True, False], device="meta"), torch.tensor([True, False], device="meta"))),
            ("cpu_mask_idx_on_meta", lambda: (torch.tensor([True, False]), torch.tensor([0]))),
        ):
            xm = torch.empty(2, 2, device="meta")
            vm = xm._version
            xm[mk_idx()] = 1.0
            self.assertEqual(xm._version, vm + 1, f"meta/{label}/ver")

        # Align with PyTorch 2.11: meta mask-extent mismatch accepts and bumps _version,
        # while excess rank (both standalone mask and tuple mask) raises IndexError without bumping _version.
        xm_mism = torch.empty(2, 2, device="meta")
        xm_mism[torch.tensor([True, False, True], device="meta"), torch.tensor([0], device="meta")] = 1.0
        self.assertEqual(xm_mism._version, 1, "meta/mismatched_mask_ver")
        xm_mism_single = torch.empty(2, 2, device="meta")
        xm_mism_single[torch.tensor([True, False, True], device="meta")] = 1.0
        self.assertEqual(xm_mism_single._version, 1, "meta/mismatched_single_mask_ver")
        for m_dev in ("cpu", "meta"):
            for m_shape in ((2, 2, 2), (2, 2, 2, 1)):
                mask_hi = torch.ones(m_shape, dtype=torch.bool, device=m_dev)
                xm_s = torch.empty(2, 2, device="meta")
                with self.assertRaises(IndexError, msg=f"meta/standalone_rank/{m_dev}/{m_shape}"):
                    xm_s[mask_hi] = 1.0
                self.assertEqual(xm_s._version, 0, f"meta/standalone_rank_ver/{m_dev}/{m_shape}")
                xm_t = torch.empty(2, 2, device="meta")
                with self.assertRaises(IndexError, msg=f"meta/tuple_rank/{m_dev}/{m_shape}"):
                    xm_t[mask_hi,] = 1.0
                self.assertEqual(xm_t._version, 0, f"meta/tuple_rank_ver/{m_dev}/{m_shape}")
        xm_rank = torch.empty(2, 2, device="meta")
        with self.assertRaises(IndexError, msg="meta/too_many_indices"):
            xm_rank[torch.tensor([True, False], device="meta"), 0, 0] = 1.0
        self.assertEqual(xm_rank._version, 0, "meta/too_many_indices_ver")

        # Trainable leaf meta tensor still rejects in-place masked assignment.
        xm_leaf = torch.empty(2, 2, device="meta", requires_grad=True)
        vm_leaf = xm_leaf._version
        with self.assertRaisesRegex(RuntimeError, "leaf Variable"):
            xm_leaf[torch.tensor([True, False], device="meta"), torch.tensor([0], device="meta")] = 1.0
        self.assertEqual(xm_leaf._version, vm_leaf, "meta/leaf_rg_ver")

        # Differentiable meta masked assignment preserves BOTH pre-write destination
        # and RHS gradient edges (including successive writes and CPU-origin indices).
        mask_cpu = torch.tensor([True, False])
        idx_cpu = torch.tensor([0])
        a_meta = torch.empty(2, 3, device="meta", requires_grad=True)
        rhs1 = torch.empty((), device="meta", requires_grad=True)
        rhs2 = torch.empty((), device="meta", requires_grad=True)
        xm_diff = a_meta * 2.0
        xm_diff[mask_cpu, idx_cpu] = rhs1
        self.assertEqual(xm_diff._version, 1, "meta/diff_ver1")
        xm_diff[mask_cpu, idx_cpu] = rhs2
        self.assertEqual(xm_diff._version, 2, "meta/diff_ver2")
        xm_diff.sum().backward()
        self.assertIsNotNone(a_meta.grad, "meta/diff_dst_grad")
        self.assertIsNotNone(rhs1.grad, "meta/diff_rhs1_grad")
        self.assertIsNotNone(rhs2.grad, "meta/diff_rhs2_grad")

        # Mutating saved CPU/meta indices before backward raises version-mismatch RuntimeError.
        for mut_label, mutate_fn in (
            ("mask_fill", lambda m, i: m.fill_(False)),
            ("idx_fill", lambda m, i: i.fill_(1)),
            ("idx_detach_add", lambda m, i: i.detach().add_(1)),
        ):
            m_v = torch.tensor([True, False])
            i_v = torch.tensor([0])
            x_v = torch.empty(2, 2, device="meta")
            r_v = torch.empty((), device="meta", requires_grad=True)
            x_v[m_v, i_v] = r_v
            mutate_fn(m_v, i_v)
            with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation", msg=f"meta/ver/{mut_label}"):
                x_v.sum().backward()
            self.assertIsNone(r_v.grad, f"meta/ver/{mut_label}/no_grad")

        # Trainable CPU-origin scalar / 1-element RHS establishes forward edge, and backward raises
        # NotImplementedError without installing a fabricated gradient on the real CPU tensor.
        for rhs_label, mk_cpu_rhs in (
            ("scalar", lambda: torch.tensor(1.0, requires_grad=True)),
            ("elem1", lambda: torch.tensor([1.0], requires_grad=True)),
        ):
            xm_cpu_rhs = torch.empty(2, 2, device="meta")
            cpu_rhs = mk_cpu_rhs()
            xm_cpu_rhs[mask_cpu, idx_cpu] = cpu_rhs
            self.assertEqual(xm_cpu_rhs._version, 1, f"meta/cpu_rhs/{rhs_label}/ver")
            self.assertTrue(xm_cpu_rhs.requires_grad, f"meta/cpu_rhs/{rhs_label}/rg")
            self.assertIsNotNone(xm_cpu_rhs.grad_fn, f"meta/cpu_rhs/{rhs_label}/grad_fn")
            with self.assertRaisesRegex(NotImplementedError, "meta tensor", msg=f"meta/cpu_rhs/{rhs_label}/bwd"):
                xm_cpu_rhs.sum().backward()
            self.assertIsNone(cpu_rhs.grad, f"meta/cpu_rhs/{rhs_label}/no_fabricated_grad")

        # Differentiable meta masked assignment on transposed views preserves exact root & sibling
        # layout metadata; CPU-origin masks support backward while meta-resident masks raise NotImplementedError
        # on nonzero() during backward (matching PyTorch 2.11).
        for idx_label, mk_idx, expect_bwd_ok in (
            ("cpu_idx", lambda: (torch.tensor([0]), torch.tensor([True, False])), True),
            ("meta_idx_py_true", lambda: (torch.tensor([0], device="meta"), True), True),
            ("meta_mask", lambda: (torch.tensor([0], device="meta"), torch.tensor([True, False], device="meta")), False),
        ):
            base_m = torch.empty(2, 3, device="meta")
            y_t = base_m.t()
            sib_t = base_m.t()
            rhs_t = torch.empty((), device="meta", requires_grad=True)
            y_t[mk_idx()] = rhs_t
            self.assertEqual(base_m.stride(), (3, 1), f"meta/{idx_label}/base_stride")
            self.assertEqual(y_t.stride(), (1, 3), f"meta/{idx_label}/y_stride")
            self.assertEqual(sib_t.stride(), (1, 3), f"meta/{idx_label}/sib_stride")
            self.assertFalse(y_t.is_contiguous(), f"meta/{idx_label}/y_noncontig")
            self.assertFalse(sib_t.is_contiguous(), f"meta/{idx_label}/sib_noncontig")
            self.assertEqual(base_m._version, 1, f"meta/{idx_label}/base_ver")
            self.assertEqual(y_t._version, 1, f"meta/{idx_label}/y_ver")
            self.assertEqual(sib_t._version, 1, f"meta/{idx_label}/sib_ver")
            self.assertTrue(y_t.requires_grad, f"meta/{idx_label}/y_rg")
            self.assertTrue(sib_t.requires_grad, f"meta/{idx_label}/sib_rg")
            if expect_bwd_ok:
                (y_t.sum() + sib_t.sum()).backward()
                self.assertIsNotNone(rhs_t.grad, f"meta/{idx_label}/rhs_grad")
            else:
                with self.assertRaisesRegex(NotImplementedError, "nonzero", msg=f"meta/{idx_label}/bwd_err"):
                    (y_t.sum() + sib_t.sum()).backward()
                self.assertIsNone(rhs_t.grad, f"meta/{idx_label}/rhs_no_grad")

        # Sliced meta view preserves storage_offset and strides after differentiable masked assignment.
        base_s = torch.empty(3, 4, device="meta")
        y_s = base_s[1:, 1:]
        sib_s = base_s[1:, 1:]
        orig_off = y_s.storage_offset()
        orig_stride = y_s.stride()
        rhs_s = torch.empty((), device="meta", requires_grad=True)
        y_s[torch.tensor([True, False]), torch.tensor([0])] = rhs_s
        self.assertEqual(base_s.stride(), (4, 1), "meta/slice/base_stride")
        self.assertEqual(y_s.stride(), orig_stride, "meta/slice/y_stride")
        self.assertEqual(sib_s.stride(), orig_stride, "meta/slice/sib_stride")
        self.assertEqual(y_s.storage_offset(), orig_off, "meta/slice/y_off")
        self.assertEqual(sib_s.storage_offset(), orig_off, "meta/slice/sib_off")
        self.assertEqual(base_s._version, 1, "meta/slice/ver")

        # Constant Python scalar and non-trainable Tensor RHS through a meta-resident mask on a
        # differentiable meta destination complete backward and populate destination gradients.
        for rhs_label, mk_rhs in (
            ("py_scalar", lambda: 1.0),
            ("const_meta_tensor", lambda: torch.empty((), device="meta")),
        ):
            a_c = torch.empty(2, 3, device="meta", requires_grad=True)
            y_c = a_c * 2.0
            m_c = torch.tensor([True, False], device="meta")
            i_c = torch.tensor([0], device="meta")
            y_c[m_c, i_c] = mk_rhs()
            self.assertEqual(y_c._version, 1, f"meta/const_rhs/{rhs_label}/ver")
            y_c.sum().backward()
            self.assertIsNotNone(a_c.grad, f"meta/const_rhs/{rhs_label}/a_grad")

        # Consumed scalar 0-D integer and boolean indices are not version-saved for backward,
        # and custom __index__ mutations during forward normalization do not trigger false mismatches.
        for idx_label, mk_scalar in (
            ("0d_int", lambda: torch.tensor(0)),
            ("0d_bool", lambda: torch.tensor(True)),
        ):
            xs = torch.empty(2, 3, device="meta")
            rs = torch.empty((), device="meta", requires_grad=True)
            ms = torch.tensor([True, False])
            sc = mk_scalar()
            xs[ms, sc] = rs
            sc.fill_(1 if idx_label == "0d_int" else False)
            xs.sum().backward()
            self.assertIsNotNone(rs.grad, f"meta/consumed_scalar/{idx_label}/rhs_grad")

        m_mut = torch.tensor([True, False])
        class _FwdMaskMutator:
            def __index__(self):
                m_mut.fill_(False)
                return 0
        x_mut = torch.empty(2, 3, device="meta")
        r_mut = torch.empty((), device="meta", requires_grad=True)
        x_mut[m_mut, _FwdMaskMutator()] = r_mut
        x_mut.sum().backward()
        self.assertIsNotNone(r_mut.grad, "meta/fwd_mutator/rhs_grad")

        # Inference-mode non-scalar indices cannot be saved for backward (version stays 0),
        # while 0-D inference indices and non-recorded assignments succeed.
        with torch.inference_mode():
            inf_m1 = torch.tensor([True, False])
            inf_m0 = torch.tensor(True)
            inf_i1 = torch.tensor([0])
            inf_i0 = torch.tensor(0)
        for inf_label, idx_pair in (
            ("inf_mask_1d", (inf_m1, torch.tensor([0]))),
            ("inf_idx_1d", (torch.tensor([True, False]), inf_i1)),
        ):
            xi = torch.empty(2, 3, device="meta")
            ri = torch.empty((), device="meta", requires_grad=True)
            with self.assertRaisesRegex(RuntimeError, "Inference tensors cannot be saved", msg=f"meta/{inf_label}"):
                xi[idx_pair] = ri
            self.assertEqual(xi._version, 0, f"meta/{inf_label}/ver")
        for ok_label, idx_pair, rhs_val in (
            ("inf_0d_int", (torch.tensor([True, False]), inf_i0), torch.empty((), device="meta", requires_grad=True)),
            ("inf_0d_bool", (inf_m0, torch.tensor([True, False])), torch.empty((), device="meta", requires_grad=True)),
            ("inf_nonrecorded", (inf_m1, inf_i1), 1.0),
        ):
            xo = torch.empty(2, 3, device="meta")
            xo[idx_pair] = rhs_val
            self.assertEqual(xo._version, 1, f"meta/{ok_label}/ver")

        # Isolated subprocess stress check: trainable meta destination + trainable CPU scalar/vector RHS
        # must complete forward, raise NotImplementedError on backward without fabricating CPU grads,
        # and exit cleanly without native cleanup crashes.
        sub_code = "\n".join([
            "import torch",
            "for _ in range(12):",
            "    for shape in ((), (1,)):",
            "        a = torch.empty(2, 3, device='meta', requires_grad=True)",
            "        y = a * 2.0",
            "        r = torch.ones(shape, requires_grad=True)",
            "        m = torch.tensor([True, False])",
            "        i = torch.tensor([0])",
            "        y[m, i] = r",
            "        assert y._version == 1 and y.requires_grad and y.grad_fn is not None",
            "        try:",
            "            y.sum().backward()",
            "            raise AssertionError('expected NotImplementedError')",
            "        except NotImplementedError:",
            "            pass",
            "        assert r.grad is None",
            "print('SUBPROCESS_OK')",
        ])
        proc = run_python_child(["-c", sub_code], timeout=120)
        self.assertEqual(proc.returncode, 0, f"subprocess failed rc={proc.returncode} stderr={proc.stderr}")
        self.assertIn("SUBPROCESS_OK", proc.stdout)

        # P1-1: Mixed-device custom Functions returning real or (real, meta) outputs materialize real
        # outputs cleanly and propagate gradients in both input orders.
        class _PairReal(torch.autograd.Function):
            @staticmethod
            def forward(ctx, first, second):
                ctx.first_is_real = first.device.type != "meta"
                return (first if ctx.first_is_real else second) * 2.0

            @staticmethod
            def backward(ctx, g):
                return (g * 2.0, None) if ctx.first_is_real else (None, g * 2.0)

        class _PairMixed(torch.autograd.Function):
            @staticmethod
            def forward(ctx, first, second):
                ctx.first_is_real = first.device.type != "meta"
                real_in = first if ctx.first_is_real else second
                meta_in = second if ctx.first_is_real else first
                return real_in * 2.0, meta_in * 3.0

            @staticmethod
            def backward(ctx, g_real, g_meta):
                dr = g_real * 2.0 if g_real is not None else None
                dm = g_meta * 3.0 if g_meta is not None else None
                return (dr, dm) if ctx.first_is_real else (dm, dr)

        for reverse in (False, True):
            a_r = torch.tensor([1.0, 2.0], requires_grad=True)
            b_m = torch.empty(2, device="meta", requires_grad=True)
            out_r = _PairReal.apply(*( (b_m, a_r) if reverse else (a_r, b_m) ))
            self.assertEqual(out_r.device.type, "cpu", f"mixed_fn/single/rev={reverse}/dev")
            np.testing.assert_allclose(out_r.detach().cpu().numpy(), [2.0, 4.0], err_msg=f"mixed_fn/single/rev={reverse}/val")
            out_r.sum().backward()
            np.testing.assert_allclose(a_r.grad.cpu().numpy(), [2.0, 2.0], err_msg=f"mixed_fn/single/rev={reverse}/grad")
            self.assertIsNone(b_m.grad, f"mixed_fn/single/rev={reverse}/meta_grad")

            a_r2 = torch.tensor([1.0, 2.0], requires_grad=True)
            b_m2 = torch.empty(2, device="meta", requires_grad=True)
            out_r2, out_m2 = _PairMixed.apply(*( (b_m2, a_r2) if reverse else (a_r2, b_m2) ))
            self.assertEqual(out_r2.device.type, "cpu", f"mixed_fn/dual/rev={reverse}/rdev")
            self.assertEqual(out_m2.device.type, "meta", f"mixed_fn/dual/rev={reverse}/mdev")
            np.testing.assert_allclose(out_r2.detach().cpu().numpy(), [2.0, 4.0], err_msg=f"mixed_fn/dual/rev={reverse}/rval")
            out_r2.sum().backward(retain_graph=True)
            np.testing.assert_allclose(a_r2.grad.cpu().numpy(), [2.0, 2.0], err_msg=f"mixed_fn/dual/rev={reverse}/rgrad")
            out_m2.sum().backward()
            self.assertIsNotNone(b_m2.grad, f"mixed_fn/dual/rev={reverse}/mgrad")
            self.assertEqual(b_m2.grad.device.type, "meta", f"mixed_fn/dual/rev={reverse}/mgrad_dev")

            # Combined single-pass torch.autograd.backward() & torch.autograd.grad() across real + meta roots
            a_comb = torch.tensor([1.0, 2.0], requires_grad=True)
            b_comb = torch.empty(2, device="meta", requires_grad=True)
            r_c, m_c = _PairMixed.apply(*((b_comb, a_comb) if reverse else (a_comb, b_comb)))
            torch.autograd.backward([m_c.sum(), r_c.sum()] if reverse else [r_c.sum(), m_c.sum()])
            np.testing.assert_allclose(a_comb.grad.cpu().numpy(), [2.0, 2.0], err_msg=f"mixed_fn/comb_bwd/rev={reverse}/rgrad")
            self.assertIsNotNone(b_comb.grad, f"mixed_fn/comb_bwd/rev={reverse}/mgrad")
            self.assertEqual(b_comb.grad.device.type, "meta", f"mixed_fn/comb_bwd/rev={reverse}/mgrad_dev")

            a_g = torch.tensor([1.0, 2.0], requires_grad=True)
            b_g = torch.empty(2, device="meta", requires_grad=True)
            r_g, m_g = _PairMixed.apply(*((b_g, a_g) if reverse else (a_g, b_g)))
            ga_g, gb_g = torch.autograd.grad(
                [m_g.sum(), r_g.sum()] if reverse else [r_g.sum(), m_g.sum()],
                [a_g, b_g],
            )
            np.testing.assert_allclose(ga_g.cpu().numpy(), [2.0, 2.0], err_msg=f"mixed_fn/comb_grad/rev={reverse}/rgrad")
            self.assertEqual(gb_g.device.type, "meta", f"mixed_fn/comb_grad/rev={reverse}/mgrad_dev")
            self.assertEqual(tuple(gb_g.shape), (2,), f"mixed_fn/comb_grad/rev={reverse}/mgrad_shape")

            # Combined grad() with explicit per-device grad_outputs (non-scalar outputs)
            a_go = torch.tensor([1.0, 2.0], requires_grad=True)
            b_go = torch.empty(2, device="meta", requires_grad=True)
            r_go, m_go = _PairMixed.apply(*((b_go, a_go) if reverse else (a_go, b_go)))
            w_r = torch.tensor([5.0, 7.0])
            w_m = torch.empty(2, device="meta")
            ga_go, gb_go = torch.autograd.grad(
                [m_go, r_go] if reverse else [r_go, m_go],
                [a_go, b_go],
                grad_outputs=[w_m, w_r] if reverse else [w_r, w_m],
            )
            np.testing.assert_allclose(ga_go.cpu().numpy(), [10.0, 14.0], err_msg=f"mixed_fn/comb_go/rev={reverse}/rgrad")
            self.assertEqual(gb_go.device.type, "meta", f"mixed_fn/comb_go/rev={reverse}/mgrad_dev")
            self.assertEqual(tuple(gb_go.shape), (2,), f"mixed_fn/comb_go/rev={reverse}/mgrad_shape")

        # Independent CPU + meta roots with create_graph=True and duplicate root accumulation
        a_cg = torch.tensor([1.0, 2.0], requires_grad=True)
        b_cg = torch.empty(2, device="meta", requires_grad=True)
        r_cg, m_cg = (a_cg * a_cg).sum(), (b_cg * b_cg).sum()
        ga_cg, gb_cg = torch.autograd.grad([r_cg, m_cg], [a_cg, b_cg], create_graph=True)
        np.testing.assert_allclose(ga_cg.detach().cpu().numpy(), [2.0, 4.0], err_msg="mixed_roots/cg/val")
        self.assertTrue(ga_cg.requires_grad, "mixed_roots/cg/r_req")
        self.assertEqual(gb_cg.device.type, "meta", "mixed_roots/cg/m_dev")
        self.assertTrue(gb_cg.requires_grad, "mixed_roots/cg/m_req")
        (ga2_cg,) = torch.autograd.grad(ga_cg.sum(), a_cg)
        np.testing.assert_allclose(ga2_cg.cpu().numpy(), [2.0, 2.0], err_msg="mixed_roots/cg/2nd")

        a_dup = torch.tensor([1.0, 2.0], requires_grad=True)
        b_dup = torch.empty(2, device="meta", requires_grad=True)
        r_dup, m_dup = (a_dup * 2.0).sum(), (b_dup * 3.0).sum()
        torch.autograd.backward([r_dup, r_dup, m_dup])
        np.testing.assert_allclose(a_dup.grad.cpu().numpy(), [4.0, 4.0], err_msg="mixed_roots/dup/rgrad")
        self.assertEqual(b_dup.grad.device.type, "meta", "mixed_roots/dup/mgrad_dev")

        # P1-2: Destination-only torch.autograd.grad(x.sum(), a) succeeds across all 4 (mask, rhs)
        # device combinations without evaluating unsupported RHS gradients, while requesting RHS
        # gradient still raises NotImplementedError for the 3 unsupported combinations.
        for mask_dev in ("cpu", "meta"):
            for rhs_dev in ("cpu", "meta"):
                a_sel = torch.ones(2, 3, device="meta", requires_grad=True)
                x_sel = a_sel * 2.0
                rhs_sel = torch.ones((), device=rhs_dev, requires_grad=True)
                m_sel = torch.tensor([True, False], device=mask_dev)
                i_sel = torch.tensor([0], device=mask_dev)
                x_sel[m_sel, i_sel] = rhs_sel
                (ga,) = torch.autograd.grad(x_sel.sum(), a_sel, retain_graph=True)
                self.assertEqual(ga.device.type, "meta", f"meta/sel/{mask_dev}/{rhs_dev}/ga_dev")
                self.assertEqual(tuple(ga.shape), (2, 3), f"meta/sel/{mask_dev}/{rhs_dev}/ga_shape")
                if mask_dev == "cpu" and rhs_dev == "meta":
                    (gr,) = torch.autograd.grad(x_sel.sum(), rhs_sel)
                    self.assertEqual(gr.device.type, "meta", "meta/sel/cpu/meta/gr_dev")
                    self.assertEqual(tuple(gr.shape), (), "meta/sel/cpu/meta/gr_shape")
                else:
                    with self.assertRaises(NotImplementedError, msg=f"meta/sel/{mask_dev}/{rhs_dev}/gr_err"):
                        torch.autograd.grad(x_sel.sum(), rhs_sel)

        # P1-3: Scalar 0-D meta Tensor indices (bool, uint8, int64) are rejected in forward
        # with RuntimeError without bumping _version, while CPU scalar controls succeed.
        for s_label, mk_idx in (
            ("0d_meta_bool", lambda: torch.tensor(True, device="meta")),
            ("0d_meta_u8", lambda: torch.tensor(1, dtype=torch.uint8, device="meta")),
            ("0d_meta_i64_alone", lambda: torch.tensor(0, device="meta")),
            ("0d_meta_i64_with_meta_mask", lambda: (torch.tensor([True, False], device="meta"), torch.tensor(0, device="meta"))),
            ("0d_meta_i64_with_cpu_mask", lambda: (torch.tensor([True, False]), torch.tensor(0, device="meta"))),
        ):
            for rhs_label, mk_rhs in (
                ("scalar", lambda: 1.0),
                ("trainable_meta", lambda: torch.empty((), device="meta", requires_grad=True)),
            ):
                x0 = torch.empty(2, 3, device="meta")
                with self.assertRaisesRegex(RuntimeError, r"item\(\) cannot be called on meta", msg=f"meta/0d/{s_label}/{rhs_label}"):
                    x0[mk_idx()] = mk_rhs()
                self.assertEqual(x0._version, 0, f"meta/0d/{s_label}/{rhs_label}/ver")

        # P1-2 (Round 30): Scalar-meta validation preserves PyTorch's rank-first & LTR tuple evaluation order.
        m_int = torch.tensor(0, device="meta")
        m_bool = torch.tensor(True, device="meta")
        m_flt = torch.tensor(0.0, device="meta")

        class _BoomIdx:
            calls = 0

            def __index__(self):
                _BoomIdx.calls += 1
                raise KeyError("boom")

        ltr_cases = [
            ("oob_before_int", (99, m_int), IndexError, 0),
            ("oob_before_bool", (99, m_bool), IndexError, 0),
            ("zero_step_before_int", (slice(None, None, 0), m_int), ValueError, 0),
            ("excess_rank_int", (m_int, 0, 0), IndexError, 0),
            ("excess_rank_bool", (m_bool, 0, 0, 0), IndexError, 0),
            ("bool_valid_rank", (m_bool, 0, 0), RuntimeError, 0),
            ("int_before_oob", (m_int, 99), RuntimeError, 0),
            ("bool_before_oob", (m_bool, 99), RuntimeError, 0),
            ("int_before_zero_step", (m_int, slice(None, None, 0)), RuntimeError, 0),
            ("boom_before_int", (slice(None, _BoomIdx()), m_int), KeyError, 1),
            ("int_before_boom", (m_int, slice(None, _BoomIdx())), RuntimeError, 0),
            ("bool_before_boom", (m_bool, slice(None, _BoomIdx())), RuntimeError, 0),
            ("tensor_oob_before_int", (torch.tensor(99), m_int), IndexError, 0),
            ("slice_meta_bound", (slice(m_int), 0), RuntimeError, 0),
            ("oob_before_slice_meta", (99, slice(m_int)), IndexError, 0),
            ("oob_double_ellipsis_int", (99, Ellipsis, Ellipsis, m_int), IndexError, 0),
            ("double_ellipsis_int", (Ellipsis, Ellipsis, m_int), RuntimeError, 0),
            ("flt_before_int", (m_flt, m_int), RuntimeError, 0),
            ("str_before_int", ("a", m_int), TypeError, 0),
            ("int_before_str", (m_int, "a"), RuntimeError, 0),
        ]
        for label, idx_spec, exc_type, exp_calls in ltr_cases:
            xm = torch.empty(2, 3, device="meta")
            _BoomIdx.calls = 0
            with self.assertRaises(exc_type, msg=f"meta/ltr/get/{label}"):
                _ = xm[idx_spec]
            self.assertEqual(_BoomIdx.calls, exp_calls, f"meta/ltr/get/{label}/calls")
            _BoomIdx.calls = 0
            with self.assertRaises(exc_type, msg=f"meta/ltr/set/{label}"):
                xm[idx_spec] = 3.0
            self.assertEqual(_BoomIdx.calls, exp_calls, f"meta/ltr/set/{label}/calls")
            self.assertEqual(xm._version, 0, f"meta/ltr/set/{label}/ver")

        # 0-D tensor rank vs scalar-meta bool/int and float meta index non-item rejection
        x_scalar_meta = torch.empty((), device="meta")
        with self.assertRaises(IndexError, msg="meta/0d_base/int/get"):
            _ = x_scalar_meta[m_int]
        with self.assertRaises(IndexError, msg="meta/0d_base/int/set"):
            x_scalar_meta[m_int] = 1.0
        self.assertEqual(x_scalar_meta._version, 0, "meta/0d_base/int/ver")
        with self.assertRaisesRegex(RuntimeError, r"item\(\) cannot be called on meta", msg="meta/0d_base/bool/get"):
            _ = x_scalar_meta[m_bool]
        with self.assertRaisesRegex(RuntimeError, r"item\(\) cannot be called on meta", msg="meta/0d_base/bool/set"):
            x_scalar_meta[m_bool] = 1.0
        self.assertEqual(x_scalar_meta._version, 0, "meta/0d_base/bool/ver")
        # Intentional stricter uniform dtype check: unlike PyTorch's meta stubs (which raise
        # RuntimeError on meta getitem and skip index dtype checks on meta index_put_), Jittor
        # consistently rejects floating-point Tensor indices with IndexError on both CPU and meta
        # without raising the scalar-meta `.item()` error or bumping `_version`.
        x_flt_chk = torch.empty(2, 3, device="meta")
        with self.assertRaisesRegex(IndexError, r"must be long, int, byte or bool", msg="meta/0d_flt/get"):
            _ = x_flt_chk[m_flt]
        with self.assertRaisesRegex(IndexError, r"must be long, int, byte or bool", msg="meta/0d_flt/set"):
            x_flt_chk[m_flt] = 1.0
        self.assertEqual(x_flt_chk._version, 0, "meta/0d_flt/ver")

        # P1-1 (Round 31): Zero-dimensional NumPy ndarrays on meta destinations match PyTorch 2.11:
        # rejected with RuntimeError("Tensor.item() cannot be called on meta tensors") (or TypeError
        # for unsupported dtypes such as str) after rank checks and in LTR tuple order, without
        # bumping _version, while NumPy scalars (np.int64(0)), CPU Tensors, 1-D ndarrays, and real
        # destinations keep working.
        np_meta_cases = [
            ("standalone_i64", np.array(0, dtype=np.int64), RuntimeError),
            ("standalone_f64", np.array(0.0, dtype=np.float64), RuntimeError),
            ("standalone_bool", np.array(True, dtype=np.bool_), RuntimeError),
            ("standalone_u8", np.array(1, dtype=np.uint8), RuntimeError),
            ("standalone_c64", np.array(1 + 2j, dtype=np.complex64), RuntimeError),
            ("standalone_str", np.array("a"), TypeError),
            ("tuple_i64_slice", (np.array(0, dtype=np.int64), slice(None, 1)), RuntimeError),
            ("tuple_bool_slice", (np.array(True, dtype=np.bool_), slice(None, 1)), RuntimeError),
            ("tuple_u8_slice", (np.array(1, dtype=np.uint8), slice(None, 1)), RuntimeError),
            ("tuple_f64_slice", (np.array(0.0, dtype=np.float64), slice(None, 1)), RuntimeError),
            ("tuple_oob_before_np_i64", (99, np.array(0, dtype=np.int64)), IndexError),
            ("tuple_oob_before_np_bool", (99, np.array(True, dtype=np.bool_)), IndexError),
            ("tuple_np_99_before_meta", (np.array(99, dtype=np.int64), m_int), RuntimeError),
            ("tuple_np_bool_before_oob", (np.array(True, dtype=np.bool_), 99), RuntimeError),
            ("tuple_np_i64_excess_rank", (np.array(0, dtype=np.int64), 0, 0), IndexError),
            ("tuple_np_bool_excess_rank", (np.array(True, dtype=np.bool_), 0, 0), IndexError),
            ("tuple_zero_step_before_np", (slice(None, None, 0), np.array(0, dtype=np.int64)), ValueError),
            ("tuple_np_before_zero_step", (np.array(0, dtype=np.int64), slice(None, None, 0)), RuntimeError),
            ("tuple_np_str_before_meta", (np.array("a"), m_int), TypeError),
            ("tuple_np_c64_before_meta", (np.array(1 + 2j, dtype=np.complex64), m_int), RuntimeError),
        ]
        for label, idx_spec, exc_type in np_meta_cases:
            xm = torch.empty(2, 3, device="meta")
            with self.assertRaises(exc_type, msg=f"meta/np0d/get/{label}"):
                _ = xm[idx_spec]
            with self.assertRaises(exc_type, msg=f"meta/np0d/set/{label}"):
                xm[idx_spec] = 1.0
            self.assertEqual(xm._version, 0, f"meta/np0d/set/{label}/ver")

        # 0-D meta base raises excess-rank IndexError before .item() for 0-D ndarrays
        for dt_label, arr in (("i64", np.array(0, dtype=np.int64)), ("bool", np.array(True, dtype=np.bool_))):
            x0m = torch.empty((), device="meta")
            with self.assertRaises(IndexError, msg=f"meta/0d_base/np0d/{dt_label}/get"):
                _ = x0m[arr]
            with self.assertRaises(IndexError, msg=f"meta/0d_base/np0d/{dt_label}/set"):
                x0m[arr] = 1.0
            self.assertEqual(x0m._version, 0, f"meta/0d_base/np0d/{dt_label}/ver")

        # Controls: NumPy scalar, CPU scalar Tensor, 1-D ndarray on meta, and 0-D ndarray on CPU
        xm_ctl = torch.empty(2, 3, device="meta")
        self.assertEqual(tuple(xm_ctl[np.int64(0)].shape), (3,), "meta/ctl/np_scalar/get")
        xm_ctl[np.int64(0)] = 1.0
        self.assertEqual(xm_ctl._version, 1, "meta/ctl/np_scalar/ver")
        self.assertEqual(tuple(xm_ctl[torch.tensor(0)].shape), (3,), "meta/ctl/cpu_tensor/get")
        xm_ctl[torch.tensor(0)] = 1.0
        self.assertEqual(xm_ctl._version, 2, "meta/ctl/cpu_tensor/ver")
        self.assertEqual(tuple(xm_ctl[np.array([0, 1])].shape), (2, 3), "meta/ctl/np1d/get")
        x_cpu_ctl = torch.zeros(2, 3)
        x_cpu_ctl[np.array(0, dtype=np.int64), :1] = 5.0
        self.assertEqual(float(x_cpu_ctl[0, 0].item()), 5.0, "cpu/ctl/np0d_i64")
        x_cpu_ctl[np.array(True, dtype=np.bool_), :1] = 7.0
        self.assertEqual(float(x_cpu_ctl[0, 0].item()), 7.0, "cpu/ctl/np0d_bool")

        # P2-1: Isolated subprocess test deliberately triggering Tapes::init() exception inside
        # tape_together() AFTER forward() runs (mutating a multi-output split view's base inside
        # forward() so input taping succeeds and Tapes::init() throws after wiring bridges).
        # Covers both single-output and multi-output Functions with zero residual liveness.
        rollback_code = "\n".join([
            "import gc, traceback, jittor as jt, torch",
            "state = {'fwd_calls': 0, 'base': None}",
            "class _FailInitSingle(torch.autograd.Function):",
            "    @staticmethod",
            "    def forward(ctx, v, a):",
            "        state['fwd_calls'] += 1",
            "        state['base'].add_(1.0)",
            "        return a * 2.0",
            "    @staticmethod",
            "    def backward(ctx, g):",
            "        return None, g * 2.0",
            "class _FailInitMulti(torch.autograd.Function):",
            "    @staticmethod",
            "    def forward(ctx, v, a):",
            "        state['fwd_calls'] += 1",
            "        state['base'].add_(1.0)",
            "        return a * 2.0, a * 3.0",
            "    @staticmethod",
            "    def backward(ctx, g1, g2):",
            "        return None, g1 * 2.0 + g2 * 3.0",
            "def run_once(fn_cls, a):",
            "    x = torch.arange(4.0, requires_grad=True)",
            "    h = x * 2.0",
            "    v = h.split(2)[0]",
            "    state['base'] = h",
            "    before = state['fwd_calls']",
            "    try:",
            "        fn_cls.apply(v, a)",
            "        raise AssertionError('expected Tapes::init() alias-history error')",
            "    except RuntimeError:",
            "        tb = traceback.format_exc()",
            "        assert state['fwd_calls'] == before + 1, (state['fwd_calls'], before)",
            "        assert 'tape_together' in tb, tb",
            "    finally:",
            "        state['base'] = None",
            "a = torch.tensor([1.0, 2.0], requires_grad=True)",
            "gc.collect()",
            "run_once(_FailInitSingle, a)",
            "run_once(_FailInitMulti, a)",
            "gc.collect()",
            "base_vars = jt.liveness_info()['lived_vars']",
            "base_ops = jt.liveness_info()['lived_ops']",
            "for _ in range(20):",
            "    run_once(_FailInitSingle, a)",
            "    run_once(_FailInitMulti, a)",
            "gc.collect()",
            "assert state['fwd_calls'] == 42, state['fwd_calls']",
            "assert jt.liveness_info()['lived_vars'] == base_vars, (jt.liveness_info()['lived_vars'], base_vars)",
            "assert jt.liveness_info()['lived_ops'] == base_ops, (jt.liveness_info()['lived_ops'], base_ops)",
            "y = (a * 3.0).sum()",
            "y.backward()",
            "assert a.grad.tolist() == [3.0, 3.0], a.grad.tolist()",
            "print('ROLLBACK_OK')",
        ])
        proc_rb = run_python_child(["-c", rollback_code], timeout=120)
        self.assertEqual(proc_rb.returncode, 0, f"rollback subprocess failed rc={proc_rb.returncode} stderr={proc_rb.stderr}")
        self.assertIn("ROLLBACK_OK", proc_rb.stdout)

if __name__ == "__main__":
    unittest.main()
