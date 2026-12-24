"""CPU + CUDA regression tests for broadcasted indexing, shape/view/algebra/FFT,
module hooks/state_dict, EmbeddingBag, interpolate/grid_sample, optimizer,
scheduler, and dataset edge cases."""

import math
import unittest
from unittest import mock
import warnings

import jittor as jt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from _helpers.common import device_flags_for, get_all_device_types
from jittor._runtime.fallback import forbid_backend_fallbacks


def _test_devices():
    return [d for d in get_all_device_types() if d in ("cpu", "cuda")]


class TestIndexingAndTernaryBroadcastRegressions(unittest.TestCase):
    def test_index_put_accumulate_validation_broadcast_duplicates_and_partial(self):
        devices = _test_devices()
        for dev in devices:
            with self.subTest(device=dev), jt.flag_scope(**device_flags_for(dev)), forbid_backend_fallbacks():
                x = torch.zeros(2, 2, device=dev)
                rows = torch.tensor([[0], [1]], device=dev)
                cols = torch.tensor([[0, 1]], device=dev)
                y = x.index_put((rows, cols), torch.tensor(5.0, device=dev), accumulate=True)
                self.assertEqual(y.cpu().tolist(), [[5.0, 5.0], [5.0, 5.0]])

                # Duplicate coordinates must accumulate all contributions.
                dup = torch.zeros(2, 2, device=dev)
                dup.index_put_(
                    (torch.tensor([0, 0, 1], device=dev), torch.tensor([1, 1, 0], device=dev)),
                    torch.tensor([2.0, 3.0, 4.0], device=dev),
                    accumulate=True,
                )
                self.assertEqual(dup.cpu().tolist(), [[0.0, 5.0], [4.0, 0.0]])

                # Out-of-bounds axis coordinates must raise IndexError instead of
                # silently wrapping into another row during linearization.
                oob = torch.zeros(2, 2, device=dev)
                with self.assertRaises(IndexError):
                    oob.index_put_(
                        (torch.tensor([0], device=dev), torch.tensor([2], device=dev)),
                        torch.tensor([9.0], device=dev),
                        accumulate=True,
                    )
                with self.assertRaises(IndexError):
                    oob.index_put_(
                        (torch.tensor([0], device=dev), torch.tensor([-3], device=dev)),
                        torch.tensor([9.0], device=dev),
                        accumulate=True,
                    )
                self.assertEqual(oob.cpu().tolist(), [[0.0, 0.0], [0.0, 0.0]])

                # Non-integer / narrow signed integer index dtypes must be rejected.
                with self.assertRaises(IndexError):
                    oob.index_put_(
                        (torch.tensor([0.0], device=dev), torch.tensor([0], device=dev)),
                        torch.tensor([1.0], device=dev),
                        accumulate=True,
                    )
                with self.assertRaises(IndexError):
                    oob.index_put_(
                        (torch.tensor([0], dtype=torch.int16, device=dev), torch.tensor([0], device=dev)),
                        torch.tensor([1.0], device=dev),
                        accumulate=True,
                    )

                # Byte (uint8) mask and mixed mask + integer indices must expand masks first.
                bm = torch.zeros(2, device=dev)
                bm.index_put_(
                    (torch.tensor([1, 0], dtype=torch.uint8, device=dev),),
                    torch.tensor(5.0, device=dev),
                    accumulate=True,
                )
                self.assertEqual(bm.cpu().tolist(), [5.0, 0.0])

                mixed = torch.zeros(2, 3, device=dev)
                mixed.index_put_(
                    (torch.tensor([True, False], device=dev), torch.tensor([0, 2], device=dev)),
                    torch.tensor(5.0, device=dev),
                    accumulate=True,
                )
                self.assertEqual(mixed.cpu().tolist(), [[5.0, 0.0, 5.0], [0.0, 0.0, 0.0]])

                mixed_u8 = torch.zeros(2, 3, device=dev)
                mixed_u8.index_put_(
                    (torch.tensor([0, 1], device=dev), torch.tensor([1, 0, 1], dtype=torch.uint8, device=dev)),
                    torch.tensor([2.0, 3.0], device=dev),
                    accumulate=True,
                )
                self.assertEqual(mixed_u8.cpu().tolist(), [[2.0, 0.0, 0.0], [0.0, 0.0, 3.0]])

                # Partial indices with scalar values (both 1-axis and multi-axis).
                p2 = torch.zeros(2, 3, device=dev)
                p2.index_put_(
                    (torch.tensor([0, 0, 1], device=dev),),
                    torch.tensor(5.0, device=dev),
                    accumulate=True,
                )
                self.assertEqual(p2.cpu().tolist(), [[10.0, 10.0, 10.0], [5.0, 5.0, 5.0]])

                p3 = torch.zeros(2, 3, 2, device=dev)
                p3.index_put_(
                    (torch.tensor([[0], [1]], device=dev), torch.tensor([[0, 2]], device=dev)),
                    torch.tensor(5.0, device=dev),
                    accumulate=True,
                )
                self.assertEqual(
                    p3.cpu().tolist(),
                    [[[5.0, 5.0], [0.0, 0.0], [5.0, 5.0]], [[5.0, 5.0], [0.0, 0.0], [5.0, 5.0]]],
                )

                # Backends such as ACL return a list (not tuple) from jt.where.
                orig_where = jt.where
                with mock.patch.object(jt, "where", side_effect=lambda cond: list(orig_where(cond))):
                    wl = torch.zeros(3, device=dev)
                    wl.index_put_(
                        (torch.tensor([True, False, True], device=dev),),
                        torch.tensor([2.0, 4.0], device=dev),
                        accumulate=True,
                    )
                    self.assertEqual(wl.cpu().tolist(), [2.0, 0.0, 4.0])

                # All-False bool and uint8 masks must preserve zero gradients to differentiable values.
                for acc in (True, False):
                    for mask_t in (
                        torch.tensor([False, False, False], device=dev),
                        torch.tensor([0, 0, 0], dtype=torch.uint8, device=dev),
                    ):
                        xn = torch.ones(3, device=dev)
                        vs = torch.tensor(5.0, device=dev, requires_grad=True)
                        rn = xn.index_put_((mask_t,), vs, accumulate=acc)
                        rn.sum().backward()
                        self.assertIsNotNone(vs.grad)
                        self.assertEqual(tuple(vs.grad.shape), ())
                        self.assertEqual(vs.grad.item(), 0.0)

                        x0 = torch.ones(3, device=dev, requires_grad=True)
                        xg = x0.clone()
                        ve = torch.empty((0,), device=dev, requires_grad=True)
                        rg = xg.index_put_((mask_t,), ve, accumulate=acc)
                        rg.sum().backward()
                        self.assertIsNotNone(ve.grad)
                        self.assertEqual(tuple(ve.grad.shape), (0,))
                        self.assertEqual(x0.grad.cpu().tolist(), [1.0, 1.0, 1.0])

                # Empty mask with accumulate=True must preserve -0.0 bitwise while keeping zero grad on values.
                empty_m = torch.tensor([False], device=dev)
                nz_plain = torch.tensor([-0.0], device=dev)
                v_nz = torch.tensor(5.0, device=dev, requires_grad=True)
                r_nz = nz_plain.index_put_((empty_m,), v_nz, accumulate=True)
                self.assertEqual(math.copysign(1.0, float(r_nz.item())), -1.0)
                r_nz.sum().backward()
                self.assertIsNotNone(v_nz.grad)
                self.assertEqual(tuple(v_nz.grad.shape), ())
                self.assertEqual(v_nz.grad.item(), 0.0)

                nz_leaf = torch.tensor([-0.0], device=dev, requires_grad=True)
                nz_view = nz_leaf.clone()
                v_nz2 = torch.empty((0,), device=dev, requires_grad=True)
                r_nz2 = nz_view.index_put_((empty_m,), v_nz2, accumulate=True)
                self.assertEqual(math.copysign(1.0, float(r_nz2.item())), -1.0)
                r_nz2.sum().backward()
                self.assertIsNotNone(v_nz2.grad)
                self.assertEqual(tuple(v_nz2.grad.shape), (0,))
                self.assertEqual(nz_leaf.grad.cpu().tolist(), [1.0])

        if "cuda" in devices:
            with jt.flag_scope(**device_flags_for("cuda")), forbid_backend_fallbacks():
                xc = torch.zeros(2, 2, device="cuda")
                with self.assertRaises(RuntimeError):
                    xc.index_put_(
                        (torch.tensor([0], device="cpu"), torch.tensor([0], device="cuda")),
                        torch.tensor([1.0], device="cuda"),
                        accumulate=True,
                    )

    def test_masked_select_validation_broadcast_and_out(self):
        for dev in _test_devices():
            with self.subTest(device=dev), jt.flag_scope(**device_flags_for(dev)), forbid_backend_fallbacks():
                x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=dev)
                mask = torch.tensor([True, False], device=dev)
                y = x.masked_select(mask)
                self.assertEqual(tuple(y.shape), (2,))
                self.assertEqual(y.cpu().tolist(), [1.0, 3.0])

                # Non-boolean masks must be rejected strictly.
                with self.assertRaises(RuntimeError):
                    torch.masked_select(x, torch.tensor([1, 0], device=dev))

                # out= must be populated and resized across broadcast/non-broadcast/empty paths.
                out = torch.empty(0, dtype=x.dtype, device=dev)
                ret = torch.masked_select(x, mask, out=out)
                self.assertIs(ret, out)
                self.assertEqual(out.cpu().tolist(), [1.0, 3.0])

                empty_x = torch.empty((0, 2), dtype=x.dtype, device=dev)
                out_empty = torch.ones(3, dtype=x.dtype, device=dev)
                ret_empty = torch.masked_select(empty_x, mask, out=out_empty)
                self.assertIs(ret_empty, out_empty)
                self.assertEqual(tuple(out_empty.shape), (0,))

                wrong_dtype_out = torch.empty(0, dtype=torch.float64, device=dev)
                with self.assertRaises(RuntimeError):
                    torch.masked_select(x, mask, out=wrong_dtype_out)

    def test_masked_fill_and_ternary_broadcast_known_empty_dynamic_and_backward(self):
        for dev in _test_devices():
            with self.subTest(device=dev), jt.flag_scope(**device_flags_for(dev)), forbid_backend_fallbacks():
                x = torch.tensor([[1.0], [2.0]], device=dev, requires_grad=True)
                y_in = torch.tensor([[-1.0, -2.0]], device=dev, requires_grad=True)
                mask = torch.tensor([[True, False]], device=dev)
                filled = x.detach().masked_fill(mask, -1.0)
                self.assertEqual(tuple(filled.shape), (2, 2))
                self.assertEqual(filled.cpu().tolist(), [[-1.0, 1.0], [-1.0, 2.0]])

                w = torch.where(mask, y_in, x)
                self.assertEqual(w.cpu().tolist(), [[-1.0, 1.0], [-1.0, 2.0]])
                w.sum().backward()
                self.assertEqual(x.grad.cpu().tolist(), [[1.0], [1.0]])
                self.assertEqual(y_in.grad.cpu().tolist(), [[2.0, 0.0]])

                # Empty 3-way broadcast forward and backward.
                xe = torch.empty((0, 1), device=dev, requires_grad=True)
                ye = torch.ones((1, 2), device=dev, requires_grad=True)
                me = torch.ones((0, 2), dtype=torch.bool, device=dev)
                we = torch.where(me, xe, ye)
                self.assertEqual(tuple(we.shape), (0, 2))
                we.sum().backward()
                self.assertEqual(tuple(xe.grad.shape), (0, 1))
                self.assertEqual(tuple(ye.grad.shape), (1, 2))
                self.assertEqual(ye.grad.cpu().tolist(), [[0.0, 0.0]])

                # Dynamic shape ternary broadcast (including negative dynamic dim * 0 dim).
                dyn_idx = jt.where(jt.array([True, False, True]))[0]
                dyn_cond = (dyn_idx > 0).unsqueeze(1)
                dyn_x = jt.array([[10.0, 20.0]], dtype="float32")
                dyn_y = jt.array([[1.0, 2.0]], dtype="float32")
                dyn_out = jt.ternary(dyn_cond, dyn_x, dyn_y)
                self.assertEqual(tuple(dyn_out.shape), (2, 2))
                self.assertEqual(dyn_out.numpy().tolist(), [[1.0, 2.0], [10.0, 20.0]])

                dyn_empty_x = jt.zeros((1, 0), dtype="float32")
                dyn_empty_y = jt.ones((1, 0), dtype="float32")
                dyn_empty_out = jt.ternary(dyn_cond, dyn_empty_x, dyn_empty_y)
                self.assertEqual(tuple(dyn_empty_out.shape), (2, 0))

    def test_gather_accepts_empty_indices_before_rank_and_dtype_checks(self):
        for dev in _test_devices():
            with self.subTest(device=dev), jt.flag_scope(**device_flags_for(dev)), forbid_backend_fallbacks():
                x = torch.ones(2, 1, device=dev, requires_grad=True)
                idx = torch.empty((0, 3), dtype=torch.long, device=dev)
                out = torch.gather(x, 0, idx)
                self.assertEqual(tuple(out.shape), (0, 3))
                self.assertEqual(torch.device(str(out.device)).type, dev)
                out.sum().backward()
                self.assertEqual(tuple(x.grad.shape), (2, 1))

                # PyTorch also accepts empty indices with different rank or float dtype.
                x2 = torch.ones(2, 3, device=dev)
                out_1d = torch.gather(x2, 0, torch.empty((0,), dtype=torch.long, device=dev))
                self.assertEqual(tuple(out_1d.shape), (0,))
                out_f = torch.gather(x2, 0, torch.empty((0,), dtype=torch.float32, device=dev))
                self.assertEqual(tuple(out_f.shape), (0,))

                with self.assertRaises(IndexError):
                    torch.gather(x2, 5, torch.empty((0,), dtype=torch.long, device=dev))


class TestShapeViewDiagRollSplitRegressions(unittest.TestCase):
    def test_roll_accumulates_duplicate_dims(self):
        for dev in _test_devices():
            with self.subTest(device=dev), jt.flag_scope(**device_flags_for(dev)), forbid_backend_fallbacks():
                x = torch.arange(5, device=dev)
                self.assertEqual(x.roll((1, 2), (0, 0)).cpu().tolist(), [2, 3, 4, 0, 1])

    def test_diag_embed_honors_offset_dims_device_and_empty_autograd(self):
        for dev in _test_devices():
            with self.subTest(device=dev), jt.flag_scope(**device_flags_for(dev)), forbid_backend_fallbacks():
                x = torch.tensor([3.0, 5.0], device=dev)
                out = x.diag_embed(offset=1)
                self.assertEqual(torch.device(str(out.device)).type, dev)
                self.assertEqual(
                    out.cpu().tolist(),
                    [[0.0, 3.0, 0.0], [0.0, 0.0, 5.0], [0.0, 0.0, 0.0]],
                )
                out_neg = x.diag_embed(offset=-1)
                self.assertEqual(
                    out_neg.cpu().tolist(),
                    [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 5.0, 0.0]],
                )

                # Non-square batch/diag dimensions with permuted dim1/dim2.
                batched = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], device=dev)
                out_perm = batched.diag_embed(offset=0, dim1=0, dim2=2)
                self.assertEqual(tuple(out_perm.shape), (2, 3, 2))
                self.assertEqual(
                    out_perm.cpu().tolist(),
                    [
                        [[1.0, 0.0], [3.0, 0.0], [5.0, 0.0]],
                        [[0.0, 2.0], [0.0, 4.0], [0.0, 6.0]],
                    ],
                )

                # Empty input must keep autograd edge with exact grad shape/dtype/device.
                for shp, off, exp_out_shp in [
                    ((0,), 0, (0, 0)),
                    ((0,), 2, (2, 2)),
                    ((0, 2), 0, (0, 2, 2)),
                ]:
                    xe = torch.empty(shp, dtype=torch.float32, device=dev, requires_grad=True)
                    ye = xe.diag_embed(offset=off)
                    self.assertEqual(tuple(ye.shape), exp_out_shp)
                    self.assertEqual(torch.device(str(ye.device)).type, dev)
                    ye.sum().backward()
                    self.assertIsNotNone(xe.grad)
                    self.assertEqual(tuple(xe.grad.shape), shp)
                    self.assertEqual(xe.grad.dtype, xe.dtype)
                    self.assertEqual(torch.device(str(xe.grad.device)).type, dev)

    def test_diag_rectangular_matrices(self):
        for dev in _test_devices():
            with self.subTest(device=dev), jt.flag_scope(**device_flags_for(dev)), forbid_backend_fallbacks():
                x = torch.tensor([[1, 2, 3], [4, 5, 6]], device=dev)
                self.assertEqual(x.diag(diagonal=0).cpu().tolist(), [1, 5])
                self.assertEqual(x.diag(diagonal=1).cpu().tolist(), [2, 6])
                self.assertEqual(x.diag(diagonal=-1).cpu().tolist(), [4])
                self.assertEqual(tuple(x.diag(diagonal=5).shape), (0,))

    def test_as_strided_scalar_storage_offset_alias_and_unfold_scalar(self):
        for dev in _test_devices():
            with self.subTest(device=dev), jt.flag_scope(**device_flags_for(dev)), forbid_backend_fallbacks():
                x = torch.tensor([7, 8], device=dev)
                y = x.as_strided((), ())
                self.assertEqual(tuple(y.shape), ())
                self.assertEqual(y.item(), 7)
                y1 = x.as_strided((), (), storage_offset=1)
                self.assertEqual(tuple(y1.shape), ())
                self.assertEqual(y1.item(), 8)

                # storage_offset is relative to underlying storage, not sliced view, and aliases it.
                base = torch.arange(4, device=dev)
                sliced = base[2:]
                self.assertEqual(sliced.as_strided((), ()).item(), 2)
                alias0 = sliced.as_strided((), (), storage_offset=0)
                self.assertEqual(tuple(alias0.shape), ())
                self.assertEqual(alias0.item(), 0)
                alias0.fill_(99)
                self.assertEqual(base.cpu().tolist(), [99, 1, 2, 3])

                # Autograd through a sliced view preserves grad wrt `v` for in-window,
                # out-of-window, and partially overlapping strided views, while sharing
                # underlying storage for write-through aliasing.
                gbase = torch.arange(4, dtype=torch.float32, device=dev, requires_grad=True)
                gv = gbase[2:]
                g_in, = torch.autograd.grad(gv.as_strided((), ()), gv, retain_graph=True)
                self.assertEqual(g_in.cpu().tolist(), [1.0, 0.0])
                y_out = gv.as_strided((), (), 0)
                g_out, = torch.autograd.grad(y_out, gv, retain_graph=True)
                self.assertEqual(g_out.cpu().tolist(), [0.0, 0.0])
                y_span = gv.as_strided((3,), (1,), 1)
                g_span, = torch.autograd.grad(y_span.sum(), gv)
                self.assertEqual(g_span.cpu().tolist(), [1.0, 1.0])
                self.assertEqual(y_out.data_ptr(), gbase.data_ptr())
                self.assertEqual(y_span.data_ptr(), gbase.data_ptr() + gbase.element_size())
                with torch.no_grad():
                    y_out.fill_(99.0)
                    y_span[0] = 42.0
                self.assertEqual(gbase.detach().cpu().tolist(), [99.0, 42.0, 2.0, 3.0])

                # Non-contiguous views (transposed / strided) must keep grad edges to `v`
                # and share underlying storage.
                nc_base = torch.arange(6, dtype=torch.float32, device=dev, requires_grad=True)
                nc_v = nc_base.reshape(2, 3).t()
                nc_y0 = nc_v.as_strided((), ())
                self.assertEqual(nc_y0.item(), 0.0)
                nc_g0, = torch.autograd.grad(nc_y0, nc_v, retain_graph=True)
                self.assertEqual(nc_g0.cpu().tolist(), [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
                nc_y1 = nc_v.as_strided((2,), (1,), 1)
                self.assertEqual(nc_y1.cpu().tolist(), [1.0, 2.0])
                nc_g1, = torch.autograd.grad(nc_y1.sum(), nc_v, retain_graph=True)
                self.assertEqual(nc_g1.cpu().tolist(), [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
                nc_slice = nc_base[::2]
                nc_ys = nc_slice.as_strided((3,), (1,), 1)
                nc_gs, = torch.autograd.grad(nc_ys.sum(), nc_slice)
                self.assertEqual(nc_gs.cpu().tolist(), [0.0, 1.0, 0.0])
                self.assertEqual(nc_y1.data_ptr(), nc_base.data_ptr() + nc_base.element_size())
                with torch.no_grad():
                    nc_y1.fill_(55.0)
                self.assertEqual(nc_base.detach().cpu().tolist(), [0.0, 55.0, 55.0, 3.0, 4.0, 5.0])

                # Non-contiguous differentiable as_strided (e.g. stride (2,) and non-divisible (3, 2))
                # must share storage and write through via fill_.
                ns_base = torch.arange(4, dtype=torch.float32, device=dev, requires_grad=True)
                ns_y = ns_base[2:].as_strided((2,), (2,), 0)
                self.assertEqual(ns_y.cpu().tolist(), [0.0, 2.0])
                self.assertEqual(ns_y.data_ptr(), ns_base.data_ptr())
                with torch.no_grad():
                    ns_y.fill_(99.0)
                self.assertEqual(ns_base.detach().cpu().tolist(), [99.0, 1.0, 99.0, 3.0])

                nd_base = torch.arange(12, dtype=torch.float32, device=dev, requires_grad=True)
                nd_y = nd_base.as_strided((2, 3), (3, 2), 1)
                self.assertEqual(nd_y.cpu().tolist(), [[1.0, 3.0, 5.0], [4.0, 6.0, 8.0]])
                self.assertEqual(nd_y.data_ptr(), nd_base.data_ptr() + nd_base.element_size())
                nd_g, = torch.autograd.grad(nd_y.sum(), nd_base, retain_graph=True)
                self.assertEqual(
                    nd_g.cpu().tolist(),
                    [0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                )
                with torch.no_grad():
                    nd_y.fill_(77.0)
                self.assertEqual(
                    nd_base.detach().cpu().tolist(),
                    [0.0, 77.0, 2.0, 77.0, 77.0, 77.0, 77.0, 7.0, 77.0, 9.0, 10.0, 11.0],
                )

                # Chained as_strided preserves root view storage_offset and shared backward version counter.
                ch_base = torch.arange(4, dtype=torch.float32, device=dev, requires_grad=True)
                ch_loss = (ch_base * ch_base).sum()
                ch_y = ch_base[2:].as_strided((2,), (1,), 1)
                self.assertEqual(ch_y.as_strided((), (), 0).item(), 0.0)
                with torch.no_grad():
                    ch_y.fill_(88.0)
                with self.assertRaises(RuntimeError):
                    ch_loss.backward()

                # Overlapping input views (e.g. expand) deduplicate physical offset gradients.
                ov_a = torch.tensor([10.0, 20.0], dtype=torch.float32, device=dev, requires_grad=True)
                ov_v = ov_a.reshape(2, 1).expand(2, 3)
                ov_v.as_strided((), ()).backward()
                self.assertEqual(ov_a.grad.cpu().tolist(), [1.0, 0.0])

                # Normal in-place ops on non-leaf differentiable as_strided views and post-no_grad reuse.
                nl_leaf = torch.arange(4, dtype=torch.float32, device=dev, requires_grad=True)
                nl_x = nl_leaf * 2.0
                nl_y = nl_x.as_strided((2,), (1,), 1)
                nl_y.add_(1.0)
                self.assertEqual(nl_y.detach().cpu().tolist(), [3.0, 5.0])
                self.assertEqual(nl_x.detach().cpu().tolist(), [0.0, 3.0, 5.0, 6.0])
                nl_y.sum().backward()
                self.assertEqual(nl_leaf.grad.cpu().tolist(), [0.0, 2.0, 2.0, 0.0])

                ng_leaf = torch.arange(4, dtype=torch.float32, device=dev, requires_grad=True)
                ng_x = ng_leaf * 2.0
                ng_y = ng_x.as_strided((2,), (1,), 1)
                ng_pre = (ng_y * ng_y).sum()
                with torch.no_grad():
                    ng_y.add_(1.0)
                with self.assertRaises(RuntimeError):
                    ng_pre.backward()
                ng_y.sum().backward()
                self.assertEqual(ng_leaf.grad.cpu().tolist(), [0.0, 2.0, 2.0, 0.0])

                lf_x = torch.arange(4, dtype=torch.float32, device=dev, requires_grad=True)
                lf_y = lf_x.as_strided((2,), (1,), 1)
                with self.assertRaises(RuntimeError):
                    lf_y.add_(1.0)

                # Overlapping strided copy_ must reject before mutating underlying storage.
                ov_base = torch.arange(4, dtype=torch.float32, device=dev)
                ov_dst = ov_base.as_strided((2, 2), (0, 1))
                ov_src = torch.ones((2, 2), dtype=torch.float32, device=dev, requires_grad=True)
                with self.assertRaises(RuntimeError):
                    ov_dst.copy_(ov_src)
                self.assertEqual(ov_base.cpu().tolist(), [0.0, 1.0, 2.0, 3.0])

                # Materialized logical transpose (independent storage) must read its own bytes
                # and preserve logical writeback to the original root.
                mt_x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=dev)
                with jt.flag_scope(transpose_storage_view=0):
                    mt_t = jt.transpose(mt_x, (1, 0))
                mt_y = mt_t.as_strided(mt_t.shape, mt_t.stride())
                self.assertEqual(mt_y.cpu().tolist(), [[1.0, 3.0], [2.0, 4.0]])
                mt_y.copy_(torch.tensor([[5.0, 6.0], [7.0, 8.0]], device=dev))
                self.assertEqual(mt_x.cpu().tolist(), [[5.0, 7.0], [6.0, 8.0]])

                # 3-D interleaved non-overlapping strided view must write through via fill_.
                b3 = torch.arange(10, dtype=torch.float32, device=dev)
                v3 = b3.as_strided((2, 2, 2), (2, 3, 4))
                v3.fill_(42.0)
                self.assertEqual(
                    b3.cpu().tolist(),
                    [42.0, 1.0, 42.0, 42.0, 42.0, 42.0, 42.0, 42.0, 8.0, 42.0],
                )

                # Materialized transpose with overlapping sibling must refresh cleanly on copy_.
                sb_x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=dev)
                with jt.flag_scope(transpose_storage_view=0):
                    sb_t = jt.transpose(sb_x, (1, 0))
                sb_ov = sb_t.as_strided((2, 2), (1, 1))
                sb_dst = sb_t.as_strided(sb_t.shape, sb_t.stride())
                sb_src = torch.ones((2, 2), device=dev, requires_grad=True)
                sb_dst.copy_(sb_src)
                self.assertEqual(sb_x.detach().cpu().tolist(), [[1.0, 1.0], [1.0, 1.0]])
                self.assertEqual(sb_t.detach().cpu().tolist(), [[1.0, 1.0], [1.0, 1.0]])
                self.assertEqual(sb_ov.detach().cpu().tolist(), [[1.0, 1.0], [1.0, 1.0]])
                sb_dst.sum().backward()
                self.assertEqual(sb_src.grad.cpu().tolist(), [[1.0, 1.0], [1.0, 1.0]])

                # Failed overlapping add_ must not bump version counter or poison saved tensors.
                vb_leaf = torch.arange(4, dtype=torch.float32, device=dev, requires_grad=True)
                vb_x = vb_leaf * 2.0
                vb_saved = (vb_x * vb_x).sum()
                vb_ov = vb_x.as_strided((2, 2), (0, 1))
                with self.assertRaises(RuntimeError):
                    vb_ov.add_(1.0)
                vb_saved.backward()
                self.assertEqual(vb_leaf.grad.cpu().tolist(), [0.0, 8.0, 16.0, 24.0])

                # Materialized transpose created under no_grad must refresh cleanly
                # when a differentiable non-leaf root is updated via as_strided copy_.
                ng_base = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=dev, requires_grad=True)
                ng_nl = ng_base * 2.0
                with torch.no_grad(), jt.flag_scope(transpose_storage_view=0):
                    ng_t = jt.transpose(ng_nl, (1, 0))
                    _ = ng_t.cpu().tolist()
                ng_dst = ng_nl.as_strided(ng_nl.shape, ng_nl.stride())
                ng_src = torch.tensor([[5.0, 6.0], [7.0, 8.0]], device=dev, requires_grad=True)
                ng_dst.copy_(ng_src)
                self.assertEqual(ng_nl.detach().cpu().tolist(), [[5.0, 6.0], [7.0, 8.0]])
                self.assertEqual(ng_t.detach().cpu().tolist(), [[5.0, 7.0], [6.0, 8.0]])
                ng_nl.sum().backward()
                self.assertEqual(ng_src.grad.cpu().tolist(), [[1.0, 1.0], [1.0, 1.0]])

                # Non-differentiable dtype view must not reconnect grad via empty or non-empty
                # as_strided, including when the root starts frozen and later enables grad.
                dv_x = torch.tensor([1.0, 2.0, 3.0], device=dev, requires_grad=True)
                dv_v = dv_x.view(torch.float32)
                dv_w = dv_v.as_strided(dv_v.shape, dv_v.stride())
                self.assertFalse(dv_w.requires_grad)
                self.assertIsNone(dv_w.grad_fn)
                dv_empty = dv_v.as_strided((0,), (1,))
                self.assertFalse(dv_empty.requires_grad)
                self.assertIsNone(dv_empty.grad_fn)
                dv_frozen = torch.tensor([1.0, 2.0, 3.0], device=dev, requires_grad=False)
                dv_sub = dv_frozen.view(torch.float32)[1:].as_strided((1,), (1,))
                dv_frozen.requires_grad_(True)
                self.assertFalse(dv_sub.requires_grad)

                # FP16 expand with large multiplicity (65536) must accumulate/divide in FP32.
                fp16_x = torch.tensor([[1.0], [2.0]], dtype=torch.float16, device=dev, requires_grad=True)
                fp16_x.expand(2, 65536).as_strided((), ()).backward()
                self.assertEqual(fp16_x.grad.cpu().tolist(), [[1.0], [0.0]])

                # Sub-slices (offset 0 and nonzero) of materialized transpose and nonzero-offset
                # dtype views must address their physical allocation origin and preserve dtype writeback.
                ms_x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=dev)
                with jt.flag_scope(transpose_storage_view=0):
                    ms_t = jt.transpose(ms_x, (1, 0))
                self.assertEqual(ms_t[0].as_strided((), (), 2).item(), 2.0)
                ms_s = ms_t[1]
                ms_y2 = ms_s.as_strided((), (), 2)
                ms_y0 = ms_s.as_strided((), (), 0)
                self.assertEqual(ms_y2.item(), 2.0)
                self.assertEqual(ms_y0.item(), 1.0)
                ms_y2.fill_(99.0)
                self.assertEqual(ms_x.cpu().tolist(), [[1.0, 99.0], [3.0, 4.0]])
                ms_y0.fill_(77.0)
                self.assertEqual(ms_x.cpu().tolist(), [[77.0, 99.0], [3.0, 4.0]])

                i16_base = torch.tensor([257, 514, 771], dtype=torch.int16, device=dev)
                u8_from_off = i16_base[1:].view(torch.uint8).as_strided((), (), 0)
                self.assertEqual(u8_from_off.item(), 1)
                u8_from_off.fill_(9)
                self.assertEqual(i16_base.cpu().tolist(), [265, 514, 771])

                mt_byte_x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=dev)
                with jt.flag_scope(transpose_storage_view=0):
                    mt_byte_t = jt.transpose(mt_byte_x, (1, 0))
                mt_byte_v8 = mt_byte_t[1].view(torch.uint8).as_strided((), (), 8)
                mt_byte_v8.fill_(0)
                mt_byte_v11 = mt_byte_t[1].view(torch.uint8).as_strided((), (), 11)
                self.assertEqual(mt_byte_v11.item(), 64)
                mt_byte_v11.fill_(0)
                self.assertEqual(mt_byte_t.cpu().tolist(), [[1.0, 3.0], [0.0, 4.0]])
                self.assertEqual(mt_byte_x.cpu().tolist(), [[1.0, 0.0], [3.0, 4.0]])

                # Failed empty as_strided rank mismatch must restore grad mode (RAII guard).
                with self.assertRaises((RuntimeError, ValueError)):
                    torch.arange(4, device=dev)[1:].as_strided((0,), ())
                self.assertTrue(torch.is_grad_enabled())
                rg_after = torch.tensor([1.0, 2.0], device=dev, requires_grad=True)
                self.assertTrue((rg_after * 2.0).requires_grad)

                # Chained out-of-window as_strided after set_ preserves allocation capacity & writeback.
                sw_x = torch.arange(4, device=dev)
                sw_s = torch.empty(0, dtype=sw_x.dtype, device=dev).set_(sw_x, 2, (2,), (1,))
                sw_y = sw_s.as_strided((1,), (1,), 0)
                sw_z = sw_y.as_strided((), (), 3)
                self.assertEqual(sw_z.item(), 3)
                sw_z.fill_(99)
                self.assertEqual(sw_x.cpu().tolist(), [0, 1, 2, 99])
                sw_y0 = sw_y.as_strided((), (), 0)
                sw_z2 = sw_y0.as_strided((), (), 2)
                self.assertEqual(sw_z2.item(), 2)
                sw_z2.fill_(88)
                self.assertEqual(sw_x.cpu().tolist(), [0, 1, 88, 99])

                # Differentiable copy_ into detached dtype-view strided target on a trainable leaf
                # updates storage and attaches RHS grad on the view without failing leaf check on root.
                dl_x = torch.tensor([1.0, 2.0], device=dev, requires_grad=True)
                dl_v = dl_x.view(torch.float32).as_strided((1,), (1,))
                dl_src = torch.tensor([5.0], device=dev, requires_grad=True)
                dl_v.copy_(dl_src)
                self.assertEqual(dl_x.detach().cpu().tolist(), [5.0, 2.0])
                self.assertTrue(dl_x.is_leaf)
                dl_v.sum().backward()
                self.assertEqual(dl_src.grad.cpu().tolist(), [1.0])
                dl_x2 = torch.tensor([1.0, 2.0], device=dev, requires_grad=True)
                with self.assertRaises(RuntimeError):
                    dl_x2.as_strided((1,), (1,)).copy_(dl_src)

                # Deep (> 64-hop) differentiable view chain from a trainable leaf still enforces leaf check.
                deep_leaf = torch.tensor([1.0, 2.0], device=dev, requires_grad=True)
                deep_view = deep_leaf
                for _ in range(70):
                    deep_view = deep_view.as_strided((2,), (1,), 0)
                with self.assertRaises(RuntimeError):
                    deep_view.copy_(torch.tensor([3.0, 4.0], device=dev, requires_grad=True))

                # Zero-stride view must bound as_strided by physical storage capacity, not logical numel.
                zs_base = torch.arange(4, device=dev)
                zs_raw = zs_base.as_strided((2, 4), (0, 1), 0)
                for zs_view in (
                    zs_raw,
                    zs_raw.detach(),
                    torch.from_dlpack(zs_raw),
                    torch.from_dlpack(zs_raw).detach(),
                ):
                    self.assertEqual(zs_view.as_strided((), (), 3).item(), 3)
                    with self.assertRaises(ValueError):
                        zs_view.as_strided((), (), 4)

                # Large 3-D modular-disjoint strided view (> 2^24 span and > 2^20 numel) must write through.
                big = torch.zeros(16_777_298, dtype=torch.float32, device=dev)
                big.as_strided((2, 2, 262145), (32, 49, 64)).fill_(42.0)
                for idx_hit in (0, 32, 49, 64, 81, 16_777_297):
                    self.assertEqual(big[idx_hit].item(), 42.0)
                for idx_miss in (1, 31, 63):
                    self.assertEqual(big[idx_miss].item(), 0.0)

                s = torch.tensor(7, device=dev)
                u = s.unfold(0, 1, 1)
                self.assertEqual(tuple(u.shape), (1,))
                self.assertEqual(u.cpu().tolist(), [7])

    def test_tensor_split_and_repeat_interleave_1arg_validation(self):
        devices = _test_devices()
        for dev in devices:
            with self.subTest(device=dev), jt.flag_scope(**device_flags_for(dev)), forbid_backend_fallbacks():
                x = torch.arange(5, device=dev)
                parts = torch.tensor_split(x, torch.tensor(3, dtype=torch.long))
                self.assertEqual(tuple(tuple(p.shape) for p in parts), ((2,), (2,), (1,)))
                parts_idx = torch.tensor_split(x, torch.tensor([1, 4], dtype=torch.long))
                self.assertEqual(tuple(tuple(p.shape) for p in parts_idx), ((1,), (3,), (1,)))

                with self.assertRaises(TypeError):
                    torch.tensor_split(x, 2.5)
                with self.assertRaises(TypeError):
                    torch.tensor_split(x, True)
                with self.assertRaises(TypeError):
                    torch.tensor_split(x, [1.5])
                with self.assertRaises(RuntimeError):
                    torch.tensor_split(x, 0)
                with self.assertRaises(RuntimeError):
                    torch.tensor_split(x, -1)
                with self.assertRaises(RuntimeError):
                    torch.tensor_split(x, torch.tensor(2.0))
                with self.assertRaises(RuntimeError):
                    torch.tensor_split(x, torch.tensor(2, dtype=torch.int32))
                with self.assertRaises(IndexError):
                    torch.tensor_split(x, 2, dim=2)
                with self.assertRaises(IndexError):
                    torch.tensor_split(torch.tensor(1, device=dev), 1, dim=0)

                # Counts-only repeat_interleave preserves int32/int64 and validates rank/dtype/output_size.
                reps64 = torch.tensor([2, 0, 3], dtype=torch.int64, device=dev)
                out64 = torch.repeat_interleave(reps64)
                self.assertEqual(out64.dtype, torch.int64)
                self.assertEqual(out64.cpu().tolist(), [0, 0, 2, 2, 2])

                reps32 = torch.tensor([2, 0, 1], dtype=torch.int32, device=dev)
                out32 = torch.repeat_interleave(reps32)
                self.assertEqual(out32.dtype, torch.int32)
                self.assertEqual(out32.cpu().tolist(), [0, 0, 2])

                with self.assertRaises(RuntimeError):
                    torch.repeat_interleave(torch.tensor(2, dtype=torch.int64, device=dev))
                with self.assertRaises(RuntimeError):
                    torch.repeat_interleave(torch.tensor([[1, 2]], dtype=torch.int64, device=dev))
                with self.assertRaises(RuntimeError):
                    torch.repeat_interleave(torch.tensor([1.0, 2.0], device=dev))
                with self.assertRaises(RuntimeError):
                    torch.repeat_interleave(torch.tensor([1, 2], dtype=torch.int16, device=dev))
                with self.assertRaises(RuntimeError):
                    torch.repeat_interleave(torch.tensor([1, 2], device=dev), 2, output_size=5)
                # 1-element / 0-D non-integer repeats tensors must fail before scalar fast-path.
                x_ri = torch.tensor([1, 2], device=dev)
                for bad_rep in (
                    torch.tensor([1.5], device=dev),
                    torch.tensor(1.5, device=dev),
                    torch.tensor([True], device=dev),
                    torch.tensor(True, device=dev),
                ):
                    with self.assertRaises(RuntimeError):
                        torch.repeat_interleave(x_ri, bad_rep)
                # Mismatched output_size (including 0) and negative repeats must fail on BOTH CPU and CUDA.
                with self.assertRaises(RuntimeError):
                    torch.repeat_interleave(reps64, output_size=6).sync()
                with self.assertRaises(RuntimeError):
                    torch.repeat_interleave(reps64, output_size=0).sync()
                with self.assertRaises(RuntimeError):
                    torch.repeat_interleave(torch.tensor([-1, 2], dtype=torch.int64, device=dev), output_size=1).sync()
                zeros_rep = torch.repeat_interleave(torch.tensor([0, 0, 0], dtype=torch.int64, device=dev), output_size=0)
                self.assertEqual(tuple(zeros_rep.shape), (0,))

        if "cuda" in devices:
            with jt.flag_scope(**device_flags_for("cuda")), forbid_backend_fallbacks():
                xc = torch.arange(5, device="cuda")
                with self.assertRaises(RuntimeError):
                    torch.tensor_split(xc, torch.tensor(2, dtype=torch.long, device="cuda"))


class TestTensorAlgebraFftAndSpecialRegressions(unittest.TestCase):
    def tearDown(self):
        cache = getattr(jt.fft, "_dft_mat_cache", None)
        if cache is not None:
            cache.clear()

    def test_linalg_cross_validation_broadcasts_and_empty_autograd(self):
        for dev in _test_devices():
            with self.subTest(device=dev), jt.flag_scope(**device_flags_for(dev)), forbid_backend_fallbacks():
                a = torch.empty((0, 3), dtype=torch.float32, device=dev, requires_grad=True)
                b = torch.tensor([[float("inf"), 1.0, 2.0]], dtype=torch.float32, device=dev, requires_grad=True)
                out = torch.linalg.cross(a, b)
                self.assertEqual(tuple(out.shape), (0, 3))
                out.sum().backward()
                self.assertIsNotNone(a.grad)
                self.assertIsNotNone(b.grad)
                self.assertEqual(tuple(a.grad.shape), (0, 3))
                self.assertEqual(a.grad.dtype, a.dtype)
                self.assertEqual(torch.device(str(a.grad.device)).type, dev)
                self.assertEqual(tuple(b.grad.shape), (1, 3))
                self.assertEqual(b.grad.dtype, b.dtype)
                self.assertEqual(torch.device(str(b.grad.device)).type, dev)
                self.assertEqual(b.grad.cpu().tolist(), [[0.0, 0.0, 0.0]])

                c1 = torch.tensor([[1.0, 0.0, 0.0]], device=dev)
                c2 = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device=dev)
                c = torch.linalg.cross(c1, c2)
                self.assertEqual(c.cpu().tolist(), [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])

                # Strict Torch linalg.cross contract before broadcasting batch dims.
                with self.assertRaises(RuntimeError):
                    torch.linalg.cross(torch.ones(3, device=dev), torch.ones(2, 3, device=dev))
                with self.assertRaises(RuntimeError):
                    torch.linalg.cross(torch.ones(2, 1, device=dev), torch.ones(2, 3, device=dev))
                with self.assertRaises(RuntimeError):
                    torch.linalg.cross(
                        torch.ones(2, 3, dtype=torch.float32, device=dev),
                        torch.ones(2, 3, dtype=torch.float64, device=dev),
                    )

    def test_einsum_sublist_ordering_and_tensordot_tensor_dims(self):
        for dev in _test_devices():
            with self.subTest(device=dev), jt.flag_scope(**device_flags_for(dev)), forbid_backend_fallbacks():
                x = torch.tensor([1.0, 2.0], device=dev)
                y = torch.einsum(x, [0], x, [0], [])
                self.assertEqual(tuple(y.shape), ())
                self.assertAlmostEqual(float(y.item()), 5.0, places=5)

                # PyTorch integer label ordering keeps [0, 26] as (2, 3), not NumPy's aA->Aa transpose.
                m = torch.arange(6, dtype=torch.float32, device=dev).reshape(2, 3)
                kept = torch.einsum(m, [0, 26])
                self.assertEqual(tuple(kept.shape), (2, 3))
                self.assertEqual(kept.cpu().tolist(), m.cpu().tolist())
                transposed = torch.einsum(m, [26, 0])
                self.assertEqual(tuple(transposed.shape), (3, 2))
                self.assertEqual(transposed.cpu().tolist(), m.transpose(0, 1).cpu().tolist())

                td = torch.tensordot(x, x, dims=torch.tensor(1, dtype=torch.long))
                self.assertEqual(tuple(td.shape), ())
                self.assertAlmostEqual(float(td.item()), 5.0, places=5)

    def test_fft_s_neg1_numeric_1d_rejection_and_special_entr_default_dtype(self):
        for dev in _test_devices():
            with self.subTest(device=dev), jt.flag_scope(**device_flags_for(dev)), forbid_backend_fallbacks():
                arr = np.arange(1, 25, dtype=np.float32).reshape(4, 6)
                x = torch.tensor(arr, device=dev)
                out = torch.fft.fftn(x, s=(-1, 4))
                ref = np.fft.fftn(arr, s=(4, 4), axes=(-2, -1))
                self.assertEqual(tuple(out.shape), (4, 4))
                np.testing.assert_allclose(out.real.cpu().numpy(), ref.real, rtol=1e-4, atol=1e-4)
                np.testing.assert_allclose(out.imag.cpu().numpy(), ref.imag, rtol=1e-4, atol=1e-4)

                out2 = torch.fft.fft2(x, s=(-1, 4))
                np.testing.assert_allclose(out2.real.cpu().numpy(), ref.real, rtol=1e-4, atol=1e-4)
                np.testing.assert_allclose(out2.imag.cpu().numpy(), ref.imag, rtol=1e-4, atol=1e-4)

                out_r = torch.fft.rfftn(x, s=(-1, 4))
                ref_r = np.fft.rfftn(arr, s=(4, 4), axes=(-2, -1))
                self.assertEqual(tuple(out_r.shape), (4, 3))
                np.testing.assert_allclose(out_r.real.cpu().numpy(), ref_r.real, rtol=1e-4, atol=1e-4)
                np.testing.assert_allclose(out_r.imag.cpu().numpy(), ref_r.imag, rtol=1e-4, atol=1e-4)

                # 1D fft/ifft/rfft/irfft must reject n=-1.
                for fn in (torch.fft.fft, torch.fft.ifft, torch.fft.rfft, torch.fft.irfft):
                    with self.assertRaises(RuntimeError):
                        fn(x, n=-1)

                xi = torch.tensor([-1, 0, 1], dtype=torch.int32, device=dev)
                ye = torch.special.entr(xi)
                self.assertEqual(ye.dtype, torch.float32)
                vals = ye.cpu().tolist()
                self.assertTrue(math.isinf(vals[0]) and vals[0] < 0)
                self.assertAlmostEqual(vals[1], 0.0, places=5)
                self.assertAlmostEqual(vals[2], 0.0, places=5)

                prev_default = torch.get_default_dtype()
                try:
                    torch.set_default_dtype(torch.float64)
                    ye64 = torch.special.entr(xi)
                    self.assertEqual(ye64.dtype, torch.float64)
                    yb64 = torch.special.entr(torch.tensor([False, True], device=dev))
                    self.assertEqual(yb64.dtype, torch.float64)
                finally:
                    torch.set_default_dtype(prev_default)

                with self.assertRaises(RuntimeError):
                    torch.special.entr(torch.tensor([1.0 + 1.0j], dtype=torch.complex64, device=dev))


class TestModuleHooksStateDictNnOptimSchedulerDataRegressions(unittest.TestCase):
    def test_always_call_forward_hook_runs_once_and_propagates_errors(self):
        for dev in _test_devices():
            with self.subTest(device=dev), jt.flag_scope(**device_flags_for(dev)), forbid_backend_fallbacks():
                layer, calls = nn.Identity(), []

                def fail(*args):
                    raise ValueError("pre-hook failed")

                layer.register_forward_pre_hook(fail)
                layer.register_forward_hook(lambda *args: calls.append("cleanup"), always_call=True)
                with self.assertRaises(ValueError):
                    layer(torch.ones(1, device=dev))
                self.assertEqual(calls, ["cleanup"])

                # An always_call hook that already executed before a later forward hook
                # raises must NOT be called a second time, and pending always_call hooks
                # must receive the current `ret` (propagating replacements) while re-raising.
                layer2, calls2 = nn.Identity(), []
                layer2.register_forward_hook(
                    lambda mod, inp, out: (calls2.append(("first", out.item())), out + 10.0)[1],
                    always_call=True,
                )

                def fail_post(mod, inp, out):
                    calls2.append(("fail_post", out.item()))
                    raise RuntimeError("post-hook failed")

                layer2.register_forward_hook(fail_post)
                layer2.register_forward_hook(
                    lambda mod, inp, out: (calls2.append(("last1", out.item())), out + 100.0)[1],
                    always_call=True,
                )
                layer2.register_forward_hook(
                    lambda mod, inp, out: calls2.append(("last2", out.item())),
                    always_call=True,
                )
                with self.assertRaises(RuntimeError):
                    layer2(torch.tensor(1.0, device=dev))
                self.assertEqual(
                    calls2,
                    [("first", 1.0), ("fail_post", 11.0), ("last1", 11.0), ("last2", 111.0)],
                )

                # Hooks added during a pre-hook are picked up live.
                layer3, calls3 = nn.Identity(), []

                def add_then_fail(mod, args):
                    mod.register_forward_hook(lambda *a: calls3.append("added_cleanup"), always_call=True)
                    raise ValueError("boom")

                layer3.register_forward_pre_hook(add_then_fail)
                with self.assertRaises(ValueError):
                    layer3(torch.ones(1, device=dev))
                self.assertEqual(calls3, ["added_cleanup"])

    def test_load_state_dict_assign_and_metadata_version(self):
        for dev in _test_devices():
            with self.subTest(device=dev), jt.flag_scope(**device_flags_for(dev)), forbid_backend_fallbacks():
                layer = nn.Linear(2, 1, bias=False).to(dev)
                old = layer.weight
                incoming = nn.Parameter(torch.ones_like(old))
                layer.load_state_dict({"weight": incoming}, assign=True)
                self.assertIsNot(layer.weight, old)
                self.assertIs(layer.weight, incoming)

                class Versioned(nn.Linear):
                    _version = 2

                    def _load_from_state_dict(self, state, prefix, metadata, *args):
                        self.seen = metadata.get("version", 1)
                        super()._load_from_state_dict(state, prefix, metadata, *args)

                model = nn.Sequential(Versioned(1, 1).to(dev))
                sd = model.state_dict()
                self.assertEqual(sd._metadata["0"]["version"], 2)
                model.load_state_dict(sd)
                self.assertEqual(model[0].seen, 2)

    def test_embedding_bag_max_ties_interpolate_1d_nearest_and_grid_sample_empty_autograd(self):
        for dev in _test_devices():
            with self.subTest(device=dev), jt.flag_scope(**device_flags_for(dev)), forbid_backend_fallbacks():
                # 2D input: argmax tie-breaking selects first occurrence (index 0, row 0).
                bag = nn.EmbeddingBag(2, 1, mode="max").to(dev)
                with torch.no_grad():
                    bag.weight.fill_(1.0)
                bag(torch.tensor([[0, 1]], device=dev)).sum().backward()
                self.assertEqual(
                    [round(float(v), 4) for v in bag.weight.grad.cpu().flatten().tolist()],
                    [1.0, 0.0],
                )

                # 1D input + offsets entry: first occurrence in bag is row 1.
                bag2 = nn.EmbeddingBag(3, 1, mode="max").to(dev)
                with torch.no_grad():
                    bag2.weight.fill_(2.0)
                bag2(
                    torch.tensor([1, 0, 2], device=dev),
                    offsets=torch.tensor([0, 2], device=dev),
                ).sum().backward()
                self.assertEqual(
                    [round(float(v), 4) for v in bag2.weight.grad.cpu().flatten().tolist()],
                    [0.0, 1.0, 1.0],
                )

                x = torch.arange(5, dtype=torch.float32, device=dev).reshape(1, 1, 5)
                out = F.interpolate(x, scale_factor=1.7, mode="nearest", recompute_scale_factor=True)
                self.assertEqual(out.cpu().flatten().tolist(), [0.0, 0.0, 1.0, 1.0, 2.0, 3.0, 3.0, 4.0])
                with self.assertRaises(ValueError):
                    F.interpolate(x, size=8, mode="nearest", recompute_scale_factor=True)

                # Empty batch and empty grid must preserve gradients to BOTH X and grid.
                gx = torch.empty((0, 1, 3, 3), dtype=torch.float32, device=dev, requires_grad=True)
                gg = torch.empty((0, 2, 2, 2), dtype=torch.float32, device=dev, requires_grad=True)
                gs = F.grid_sample(gx, gg, align_corners=False)
                self.assertEqual(tuple(gs.shape), (0, 1, 2, 2))
                gs.sum().backward()
                self.assertIsNotNone(gx.grad)
                self.assertIsNotNone(gg.grad)
                self.assertEqual(tuple(gx.grad.shape), (0, 1, 3, 3))
                self.assertEqual(tuple(gg.grad.shape), (0, 2, 2, 2))
                self.assertEqual(torch.device(str(gx.grad.device)).type, dev)
                self.assertEqual(torch.device(str(gg.grad.device)).type, dev)

                gx2 = torch.ones((1, 2, 3, 3), dtype=torch.float32, device=dev, requires_grad=True)
                gg2 = torch.empty((1, 0, 2, 2), dtype=torch.float32, device=dev, requires_grad=True)
                gs2 = F.grid_sample(gx2, gg2, align_corners=False)
                self.assertEqual(tuple(gs2.shape), (1, 2, 0, 2))
                gs2.sum().backward()
                self.assertIsNotNone(gx2.grad)
                self.assertIsNotNone(gg2.grad)
                self.assertEqual(tuple(gx2.grad.shape), (1, 2, 3, 3))
                self.assertEqual(tuple(gg2.grad.shape), (1, 0, 2, 2))
                self.assertEqual(float(gx2.grad.abs().sum().item()), 0.0)

                # Zero input spatial dimensions must still be rejected even when grid/batch is empty.
                with self.assertRaises(RuntimeError):
                    F.grid_sample(
                        torch.empty((1, 1, 0, 3), dtype=torch.float32, device=dev),
                        torch.empty((1, 0, 2, 2), dtype=torch.float32, device=dev),
                        align_corners=False,
                    )
                with self.assertRaises(RuntimeError):
                    F.grid_sample(
                        torch.empty((0, 1, 0, 3), dtype=torch.float32, device=dev),
                        torch.empty((0, 2, 2, 2), dtype=torch.float32, device=dev),
                        align_corners=False,
                    )

    def test_optimizer_duplicates_schedulers_and_datasets(self):
        for dev in _test_devices():
            with self.subTest(device=dev), jt.flag_scope(**device_flags_for(dev)), forbid_backend_fallbacks():
                p = nn.Parameter(torch.ones(1, device=dev))
                opt = torch.optim.Adam([p])
                with self.assertRaises(ValueError):
                    opt.add_param_group({"params": [p]})
                with self.assertRaises(ValueError):
                    torch.optim.Adam([{"params": [p]}, {"params": [p]}])

                # Within-group duplicates warn consistently in __init__ and add_param_group.
                with warnings.catch_warnings(record=True) as w_init:
                    warnings.simplefilter("always")
                    opt_dup = torch.optim.Adam([p, p])
                self.assertTrue(any(issubclass(w.category, UserWarning) for w in w_init))
                q = nn.Parameter(torch.ones(1, device=dev))
                with warnings.catch_warnings(record=True) as w_add:
                    warnings.simplefilter("always")
                    opt_dup.add_param_group({"params": [q, q]})
                self.assertTrue(any(issubclass(w.category, UserWarning) for w in w_add))

                p2 = nn.Parameter(torch.ones(1, device=dev))
                opt2 = torch.optim.SGD([p2], lr=1.0)
                plat = torch.optim.lr_scheduler.ReduceLROnPlateau(opt2, patience=1, factor=0.5)
                for m in [float("nan"), 1.0, 0.5]:
                    plat.step(m)
                self.assertAlmostEqual(float(opt2.param_groups[0]["lr"]), 1.0, places=6)

                # OneCycleLR resume with default cycle_momentum=True reads saved LR & momentum bounds.
                opt3 = torch.optim.SGD([nn.Parameter(torch.ones(1, device=dev))], lr=0.1, momentum=0.9)
                s1 = torch.optim.lr_scheduler.OneCycleLR(
                    opt3, 0.4, total_steps=10, cycle_momentum=True, base_momentum=0.8, max_momentum=0.9
                )
                opt3.step()
                s1.step()
                s2 = torch.optim.lr_scheduler.OneCycleLR(
                    opt3,
                    0.9,
                    total_steps=10,
                    cycle_momentum=True,
                    base_momentum=0.5,
                    max_momentum=0.6,
                    last_epoch=s1.last_epoch,
                )
                self.assertAlmostEqual(float(s2.get_last_lr()[0]), 0.4, places=5)
                self.assertAlmostEqual(float(opt3.param_groups[0]["momentum"]), 0.8, places=5)

                # Missing saved group state keys on resume must raise KeyError.
                opt4 = torch.optim.SGD([nn.Parameter(torch.ones(1, device=dev))], lr=0.1, momentum=0.9)
                opt4.param_groups[0]["initial_lr"] = 0.016
                with self.assertRaises(KeyError):
                    torch.optim.lr_scheduler.OneCycleLR(opt4, 0.4, total_steps=10, last_epoch=0)

        class Stream(torch.utils.data.IterableDataset):
            def __iter__(self):
                return iter(range(5))

            def __len__(self):
                return 5

        self.assertEqual(len(torch.utils.data.DataLoader(Stream(), batch_size=2)), 3)
        self.assertEqual(len(torch.utils.data.DataLoader(Stream(), batch_size=2, drop_last=True)), 2)

        cd = torch.utils.data.ConcatDataset([["a", "b"], ["c", "d"]])
        self.assertEqual(cd[-1], "d")
        self.assertEqual(cd[-3], "b")
        with self.assertRaises(ValueError):
            _ = cd[-5]

    def test_inner_dtype_dot_out_autograd_and_tensordot_out_validation(self):
        devices = _test_devices()
        for dev in devices:
            with self.subTest(device=dev), jt.flag_scope(**device_flags_for(dev)), forbid_backend_fallbacks():
                x8 = torch.tensor([10, 10], device=dev, dtype=torch.int8)
                r8 = torch.inner(x8, x8)
                self.assertEqual(r8.dtype, torch.int8)
                self.assertEqual(r8.item(), -56)

                x32 = torch.tensor([40000, 40000], device=dev, dtype=torch.int32)
                r32 = torch.inner(x32, x32)
                self.assertEqual(r32.dtype, torch.int32)
                self.assertEqual(r32.item(), -1094967296)

                # Scalar multiply branch preserves 0-D Torch dtype priority; non-scalar rejects mixed dtypes.
                sc = torch.inner(
                    torch.tensor(2, dtype=torch.int8, device=dev),
                    torch.tensor([3, 4], dtype=torch.int32, device=dev),
                )
                self.assertEqual(sc.dtype, torch.int32)
                self.assertEqual(sc.cpu().tolist(), [6, 8])
                sc_f32 = torch.inner(
                    torch.tensor(2.0, dtype=torch.float64, device=dev),
                    torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev),
                )
                self.assertEqual(sc_f32.dtype, torch.float32)
                self.assertEqual(sc_f32.cpu().tolist(), [2.0, 4.0])
                with self.assertRaises(RuntimeError):
                    torch.inner(
                        torch.tensor([1, 2], dtype=torch.int8, device=dev),
                        torch.tensor([3, 4], dtype=torch.int32, device=dev),
                    )

                gx = torch.tensor([1.0, 2.0], device=dev, requires_grad=True)
                gy = torch.tensor([3.0, 4.0], device=dev)
                out_dot = torch.full((), -7.0, device=dev)
                with self.assertRaises(RuntimeError):
                    torch.dot(gx, gy, out=out_dot)
                self.assertEqual(out_dot.item(), -7.0)

                a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=dev)
                b = torch.tensor([[5.0, 6.0], [7.0, 8.0]], device=dev)
                out_td = torch.full((2, 2), -7.0, device=dev)
                res_td = torch.tensordot(a, b, dims=1, out=out_td)
                self.assertIs(res_td, out_td)
                self.assertEqual(out_td.cpu().tolist(), [[19.0, 22.0], [43.0, 50.0]])

                # Empty out buffer must be resized and populated.
                out_empty = torch.empty(0, dtype=a.dtype, device=dev)
                res_empty = torch.tensordot(a, b, dims=1, out=out_empty)
                self.assertIs(res_empty, out_empty)
                self.assertEqual(tuple(out_empty.shape), (2, 2))
                self.assertEqual(out_empty.cpu().tolist(), [[19.0, 22.0], [43.0, 50.0]])

                # Wrong dtype out buffer must raise RuntimeError.
                out_bad_dtype = torch.empty((2, 2), dtype=torch.float64, device=dev)
                with self.assertRaises(RuntimeError):
                    torch.tensordot(a, b, dims=1, out=out_bad_dtype)

                ag = a.clone().requires_grad_(True)
                out_td2 = torch.full((2, 2), -7.0, device=dev)
                with self.assertRaises(RuntimeError):
                    torch.tensordot(ag, b, dims=1, out=out_td2)
                self.assertEqual(out_td2.cpu().tolist(), [[-7.0, -7.0], [-7.0, -7.0]])

        if "cuda" in devices:
            with jt.flag_scope(**device_flags_for("cuda")), forbid_backend_fallbacks():
                ac = torch.ones((2, 2), device="cuda")
                bc = torch.ones((2, 2), device="cuda")
                out_cpu = torch.empty((2, 2), device="cpu")
                with self.assertRaises(RuntimeError):
                    torch.tensordot(ac, bc, dims=1, out=out_cpu)


if __name__ == "__main__":
    unittest.main()
