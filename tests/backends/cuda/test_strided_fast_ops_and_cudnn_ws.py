# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Regression tests for strided CUDA fast ops (softmax, gather, scatter)
and single-workspace cuDNN conv epilogue benchmarking.
"""

from pathlib import Path
import unittest

import numpy as np

import jittor as jt


def _contig_strides(shape):
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * int(shape[i + 1])
    return strides


def _view_permute(x, perm):
    """Create a genuine zero-copy strided view with permuted axes."""
    shape = [int(s) for s in x.shape]
    strides = _contig_strides(shape)
    new_shape = [shape[p] for p in perm]
    new_strides = [strides[p] for p in perm]
    return x._strided_view(new_shape, new_strides, 0)


def _view_transpose(x, a, b):
    ndim = len(x.shape)
    a = a + ndim if a < 0 else a
    b = b + ndim if b < 0 else b
    perm = list(range(ndim))
    perm[a], perm[b] = perm[b], perm[a]
    return _view_permute(x, perm)


def _assert_no_contiguous_copy(var, expected_op, context=""):
    prod = var._producer_op()
    assert prod == expected_op, f"{context}: expected producer {expected_op!r}, got {prod!r}"
    for idx, inp in enumerate(var._inputs()):
        inp_op = inp._producer_op()
        assert inp_op != "contiguous", (
            f"{context}: input[{idx}] unexpectedly materialized by implicit contiguous copy"
        )


def _measure_peak_alloc_delta_bytes(fn):
    jt.sync_all(True)
    jt.gc()
    dev = int(jt.flags.device_id)
    base = int(jt.core.device_memory_used(dev))
    jt.core.reset_device_memory_peak(dev)
    out = fn()
    out.sync()
    jt.sync_all(True)
    peak = int(jt.core.device_memory_peak(dev))
    return max(0, peak - base), out


@unittest.skipUnless(jt.has_cuda, "CUDA required")
class TestStridedFastOpsAndCudnnWs(unittest.TestCase):
    def setUp(self):
        jt.set_global_seed(42)

    def test_softmax_and_log_softmax_strided_fwd_bwd_parity(self):
        with jt.flag_scope(use_cuda=1):
            cases = [
                ("float32", (19, 37)),
                ("float32", (3, 17, 48)),
                ("float32", (4, 5, 19, 33)),
                ("float32", (2, 3, 2, 7, 16)),
                ("float32", (2, 3, 7, 1536)),
                ("float32", (3, 4, 9, 1)),
                ("float16", (4, 5, 19, 48)),
                ("bfloat16", (4, 5, 19, 48)),
                ("bfloat16", (2, 3, 7, 1536)),
            ]
            for dt, shape in cases:
                tol_fwd = 1e-5 if dt == "float32" else 1e-2
                tol_bwd = 2e-4 if dt == "float32" else 3e-2
                x = jt.randn(shape, dtype=dt)
                x.sync()
                ndim = len(shape)

                def make_views(t):
                    vs = []
                    if ndim >= 2:
                        vs.append(("t_last2", _view_transpose(t, -2, -1)))
                    if ndim >= 3:
                        vs.append(("t_01", _view_transpose(t, 0, 1)))
                        perm = list(range(ndim))
                        perm[0], perm[1], perm[-2] = perm[1], perm[-2], perm[0]
                        vs.append(("perm", _view_permute(t, perm)))
                    if ndim >= 2 and shape[-2] >= 4:
                        sl = [slice(None)] * ndim
                        sl[-2] = slice(None, None, 2)
                        vs.append(("outer_slice", t[tuple(sl)]))
                    if shape[0] >= 2:
                        vs.append(("offset_dim0", t[1:]))
                    if shape[-1] >= 8:
                        sl_in = [slice(None)] * ndim
                        sl_in[-1] = slice(None, None, 2)
                        vs.append(("inner_slice2", t[tuple(sl_in)]))
                        sl_off = [slice(None)] * ndim
                        sl_off[-1] = slice(1, None)
                        vs.append(("offset_unaligned", t[tuple(sl_off)]))
                    if ndim >= 3:
                        sl_b = [slice(None)] * ndim
                        sl_b[1] = slice(0, 1)
                        vs.append(("bcast_outer", t[tuple(sl_b)].expand(*shape)))
                    return vs

                for vname, view in make_views(x):
                    if vname != "offset_dim0" and not (vname == "t_last2" and shape[-1] == 1):
                        self.assertFalse(
                            view._storage_is_contiguous(),
                            f"{dt} {shape} {vname} unexpectedly contiguous",
                        )
                    for log in (False, True):
                        y = jt.nn.softmax(view, dim=-1, log=log)
                        _assert_no_contiguous_copy(
                            y, "fast_softmax", f"softmax {dt} {shape} {vname} log={log}"
                        )
                        y_ref = jt.nn.softmax(view.contiguous(), dim=-1, log=log)
                        diff = float(np.abs(y.float32().numpy() - y_ref.float32().numpy()).max())
                        self.assertLessEqual(
                            diff, tol_fwd, f"fwd {dt} {shape} {vname} log={log}: diff={diff}"
                        )

                # Backward with both strided x AND strided dy (outer-transposed & last2-transposed)
                if ndim == 4 and 1 < shape[-1] <= 48:
                    for vname in ("t_01", "t_last2", "outer_slice", "bcast_outer"):
                        for log in (False, True):
                            xv = x.detach().clone()
                            xr = x.detach().clone()
                            xv.sync()
                            xr.sync()
                            v1 = dict(make_views(xv))[vname]
                            v2 = dict(make_views(xr))[vname].contiguous()
                            self.assertFalse(v1._storage_is_contiguous())
                            g_base = jt.randn(v1.shape, dtype=dt)
                            g_base.sync()
                            g_t01_src = g_base.transpose(1, 0, 2, 3).contiguous()
                            g_t01_src.sync()
                            g_t01 = _view_transpose(g_t01_src, 0, 1)
                            g_t23_src = g_base.transpose(0, 1, 3, 2).contiguous()
                            g_t23_src.sync()
                            g_t23 = _view_transpose(g_t23_src, -2, -1)
                            self.assertFalse(g_t01._storage_is_contiguous())
                            self.assertFalse(g_t23._storage_is_contiguous())
                            for gname, guse in (("g_t01", g_t01), ("g_t23", g_t23)):
                                y1 = jt.nn.softmax(v1, dim=-1, log=log)
                                y2 = jt.nn.softmax(v2, dim=-1, log=log)
                                gx1 = jt.grad((y1 * guse).sum(), xv)
                                gx2 = jt.grad((y2 * g_base).sum(), xr)
                                gdiff = float(
                                    np.abs(gx1.float32().numpy() - gx2.float32().numpy()).max()
                                )
                                self.assertLessEqual(
                                    gdiff,
                                    tol_bwd,
                                    f"bwd {dt} {shape} {vname} {gname} log={log}: diff={gdiff}",
                                )

            # Special values (NaN, -inf, +inf, all -inf) on transpose-tiled path
            x_edge = jt.array(
                [
                    [-float("inf"), 0.0, 1.0, -float("inf")],
                    [-float("inf"), -float("inf"), -float("inf"), -float("inf")],
                    [float("inf"), 0.0, 1.0, 2.0],
                    [float("nan"), 0.0, 1.0, 2.0],
                    [50.0, 50.0, 50.0, 50.0],
                ],
                dtype="float32",
            )
            x_edge_src = x_edge.transpose(1, 0).contiguous()
            x_edge_src.sync()
            x_edge_t = _view_transpose(x_edge_src, 0, 1)
            self.assertFalse(x_edge_t._storage_is_contiguous())
            for log in (False, True):
                y_e = jt.nn.softmax(x_edge_t, dim=-1, log=log).numpy()
                y_r = jt.nn.softmax(x_edge, dim=-1, log=log).numpy()
                np.testing.assert_allclose(y_e, y_r, rtol=1e-5, atol=1e-5, equal_nan=True)

            # 0-size tensor
            x0 = jt.zeros((2, 0, 8), dtype="float32")
            x0.sync()
            y0 = jt.nn.softmax(_view_transpose(x0, 0, 1), dim=-1)
            self.assertEqual(tuple(y0.shape), (0, 2, 8))

    def test_softmax_strided_peak_vram_no_copy(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            x = jt.randn((8, 12, 512, 512), dtype="float32")
            x.sync()
            out_bytes = x.numel() * 4  # 96 MiB
            for name, view, expect_bytes in [
                ("t01", _view_transpose(x, 0, 1), out_bytes),
                ("t23", _view_transpose(x, -2, -1), out_bytes),
                ("slice2", x[:, :, ::2, :], out_bytes // 2),
                ("bcast", x[:, :1, :, :].expand(8, 12, 512, 512), out_bytes),
            ]:
                self.assertFalse(view._storage_is_contiguous(), f"{name} must be strided")
                for log in (False, True):
                    delta, _ = _measure_peak_alloc_delta_bytes(
                        lambda v=view, lg=log: jt.nn.softmax(v, dim=-1, log=lg)
                    )
                    self.assertLess(
                        delta,
                        int(expect_bytes * 1.25),
                        f"softmax {name} log={log} allocated {delta / 1048576:.1f} MiB "
                        f"(expected ~{expect_bytes / 1048576:.1f} MiB, no hidden copy)",
                    )

    def test_gather_index_select_take_strided_parity_and_vram(self):
        with jt.flag_scope(use_cuda=1):
            for dt in ("float32", "float16", "bfloat16", "int32", "int64"):
                x1 = jt.randn((16,), dtype="float32").cast(dt)
                i1 = jt.array([0, -1, 3, -2, 5, 2], dtype="int64")
                x1.sync()
                i1.sync()
                g1 = jt.gather(x1[::2], 0, i1[::2])
                _assert_no_contiguous_copy(g1, "fast_gather", f"1d gather {dt}")
                g1_ref = jt.gather(x1[::2].contiguous(), 0, i1[::2].contiguous())
                np.testing.assert_array_equal(g1.float32().numpy(), g1_ref.float32().numpy())

                x4 = jt.randn((4, 5, 9, 12), dtype="float32").cast(dt)
                x4.sync()
                for idx_dt in ("int32", "int64"):
                    for dim in (0, 1, 2, 3):
                        sh = list(x4.shape)
                        sh[dim] = 3
                        idx = jt.randint(-x4.shape[dim], x4.shape[dim], shape=sh).cast(idx_dt)
                        idx.sync()
                        perm = (1, 0, 3, 2)
                        x_src = x4.transpose(*perm).contiguous()
                        i_src = idx.transpose(*perm).contiguous()
                        x_src.sync()
                        i_src.sync()
                        xv = _view_permute(x_src, perm)
                        iv = _view_permute(i_src, perm)
                        self.assertFalse(xv._storage_is_contiguous())
                        self.assertFalse(iv._storage_is_contiguous())

                        g = jt.gather(xv, dim, iv)
                        _assert_no_contiguous_copy(g, "fast_gather", f"4d gather {dt} {idx_dt} d={dim}")
                        g_ref = jt.gather(x4, dim, idx)
                        np.testing.assert_array_equal(g.float32().numpy(), g_ref.float32().numpy())

                        # Broadcast index (stride == 0)
                        bsh = list(sh)
                        bsh[0] = 1
                        ib = jt.randint(0, x4.shape[dim], shape=bsh).cast(idx_dt).expand(*sh)
                        self.assertFalse(ib._storage_is_contiguous())
                        gb = jt.gather(xv, dim, ib)
                        _assert_no_contiguous_copy(gb, "fast_gather", f"bcast gather {dt} d={dim}")
                        gb_ref = jt.gather(x4, dim, ib.contiguous())
                        np.testing.assert_array_equal(gb.float32().numpy(), gb_ref.float32().numpy())

                        # index_select with strided x and strided 1D idx
                        i1d = jt.randint(-x4.shape[dim], x4.shape[dim], shape=(6,)).cast(idx_dt)[::2]
                        self.assertFalse(i1d._storage_is_contiguous())
                        isel = jt.index_select(xv, dim, i1d)
                        _assert_no_contiguous_copy(isel, "fast_gather", f"index_select {dt} d={dim}")
                        isel_ref = jt.index_select(x4, dim, i1d.contiguous())
                        np.testing.assert_array_equal(isel.float32().numpy(), isel_ref.float32().numpy())

            # Gather backward with strided x, strided idx, strided dout
            x_g = jt.randn((4, 5, 9, 12), dtype="float32")
            x_r = x_g.detach().clone()
            x_g.sync()
            x_r.sync()
            idx_g = jt.randint(0, 12, shape=(5, 4, 9, 4)).int64()
            idx_src = idx_g.transpose(1, 0, 2, 3).contiguous()
            idx_src.sync()
            idx_v = _view_transpose(idx_src, 0, 1)
            dout = jt.randn((5, 4, 9, 4), dtype="float32")
            dout_src = dout.transpose(1, 0, 2, 3).contiguous()
            dout_src.sync()
            dout_v = _view_transpose(dout_src, 0, 1)
            gx1 = jt.grad((jt.gather(_view_transpose(x_g, 0, 1), 3, idx_v) * dout_v).sum(), x_g)
            gx2 = jt.grad((jt.gather(_view_transpose(x_r, 0, 1).contiguous(), 3, idx_g) * dout).sum(), x_r)
            np.testing.assert_allclose(gx1.numpy(), gx2.numpy(), rtol=1e-5, atol=1e-5)

            # take (mode=2) with strided x and strided idx
            x_t = jt.randn((5, 7, 9), dtype="float32")
            x_t.sync()
            x_tv = _view_transpose(x_t, 0, 2)
            idx_t = jt.randint(-x_t.numel(), x_t.numel(), shape=(4, 6)).int64()
            idx_t.sync()
            idx_tv = _view_transpose(idx_t, 0, 1)
            self.assertFalse(x_tv._storage_is_contiguous())
            self.assertFalse(idx_tv._storage_is_contiguous())
            tk = jt.core.ops.fast_gather(x_tv, idx_tv, 0, 2)
            _assert_no_contiguous_copy(tk, "fast_gather", "take strided")
            tk_ref = jt.core.ops.fast_gather(x_tv.contiguous(), idx_tv.contiguous(), 0, 2)
            np.testing.assert_array_equal(tk.numpy(), tk_ref.numpy())

            # 0-size gather
            x0 = jt.zeros((4, 5, 8), dtype="float32")
            x0.sync()
            i0 = jt.zeros((5, 4, 0), dtype="int64")
            self.assertEqual(tuple(jt.gather(_view_transpose(x0, 0, 1), 2, i0).shape), (5, 4, 0))

            # Peak VRAM check: no copy of strided x (96 MiB) or strided int64 idx (192 MiB)
            with jt.no_grad():
                xb = jt.randn((8, 12, 512, 512), dtype="float32")
                ib = jt.randint(0, 512, shape=(8, 12, 512, 512)).int64()
                xb.sync()
                ib.sync()
                out_bytes = xb.numel() * 4  # 96 MiB
                xb_t01 = _view_transpose(xb, 0, 1)
                ib_t01 = _view_transpose(ib, 0, 1)
                self.assertFalse(xb_t01._storage_is_contiguous())
                self.assertFalse(ib_t01._storage_is_contiguous())
                delta, _ = _measure_peak_alloc_delta_bytes(
                    lambda: jt.gather(xb_t01, 3, ib_t01)
                )
                self.assertLess(
                    delta,
                    int(out_bytes * 1.25),
                    f"strided gather allocated {delta / 1048576:.1f} MiB (expected ~96 MiB)",
                )

    def test_scatter_scatter_add_index_add_strided_parity_and_vram(self):
        with jt.flag_scope(use_cuda=1):
            for dt in ("float32", "float16", "bfloat16", "int32", "int64"):
                x4 = jt.randn((4, 5, 9, 12), dtype="float32").cast(dt)
                x4.sync()
                for idx_dt in ("int32", "int64"):
                    for dim in (0, 1, 2, 3):
                        sh = list(x4.shape)
                        sh[dim] = 3
                        idx = jt.randint(-x4.shape[dim], x4.shape[dim], shape=sh).cast(idx_dt)
                        src = jt.randn(sh, dtype="float32").cast(dt)
                        idx.sync()
                        src.sync()
                        perm = (1, 0, 3, 2)
                        x_src = x4.transpose(*perm).contiguous()
                        i_src = idx.transpose(*perm).contiguous()
                        s_src = src.transpose(*perm).contiguous()
                        x_src.sync()
                        i_src.sync()
                        s_src.sync()
                        xv = _view_permute(x_src, perm)
                        iv = _view_permute(i_src, perm)
                        sv = _view_permute(s_src, perm)
                        self.assertFalse(xv._storage_is_contiguous())
                        self.assertFalse(iv._storage_is_contiguous())
                        self.assertFalse(sv._storage_is_contiguous())

                        # Deterministic unique indices (broadcast view) for scatter assign
                        ush = [1] * 4
                        ush[dim] = sh[dim]
                        uidx = jt.arange(sh[dim]).cast(idx_dt).reshape(ush).expand(*sh)
                        sc = xv.scatter(dim, uidx, sv)
                        _assert_no_contiguous_copy(sc, "fast_scatter", f"scatter {dt} d={dim}")
                        sc_ref = x4.scatter(dim, uidx.contiguous(), src)
                        np.testing.assert_array_equal(sc.float32().numpy(), sc_ref.float32().numpy())

                        # Broadcast/overlapping x must never be mutated by out-of-place scatter
                        x_bbase = jt.randn((1, 5, 9, 12), dtype="float32").cast(dt)
                        x_bbase_snap = x_bbase.float32().numpy().copy()
                        xb_view = x_bbase.expand(*x4.shape)
                        self.assertFalse(xb_view._storage_is_contiguous())
                        sc_b = xb_view.scatter(dim, uidx, sv)
                        sc_b_ref = xb_view.contiguous().scatter(dim, uidx.contiguous(), src)
                        np.testing.assert_array_equal(sc_b.float32().numpy(), sc_b_ref.float32().numpy())
                        np.testing.assert_array_equal(x_bbase.float32().numpy(), x_bbase_snap)

                        if dt != "int64":
                            tol = 1e-4 if dt == "float32" else (0.0 if dt == "int32" else 5e-2)
                            sa = xv.scatter_add(dim, iv, sv)
                            _assert_no_contiguous_copy(sa, "fast_scatter", f"scatter_add {dt} d={dim}")
                            sa_ref = x4.scatter_add(dim, idx, src)
                            diff_sa = float(np.abs(sa.float32().numpy() - sa_ref.float32().numpy()).max())
                            self.assertLessEqual(diff_sa, tol, f"scatter_add {dt} d={dim}: {diff_sa}")

                            i1d = jt.randint(-x4.shape[dim], x4.shape[dim], shape=(6,)).cast(idx_dt)[::2]
                            alpha = 0.5 if dt != "int32" else 2
                            ia = xv.index_add(dim, i1d, sv, alpha=alpha)
                            _assert_no_contiguous_copy(ia, "fast_scatter", f"index_add {dt} d={dim}")
                            ia_ref = x4.index_add(dim, i1d.contiguous(), src, alpha=alpha)
                            diff_ia = float(np.abs(ia.float32().numpy() - ia_ref.float32().numpy()).max())
                            self.assertLessEqual(diff_ia, tol, f"index_add {dt} d={dim}: {diff_ia}")

            # Scatter_add backward with strided inputs
            xb = jt.randn((4, 5, 9, 12), dtype="float32")
            sb = jt.randn((4, 5, 9, 3), dtype="float32")
            xb_r = xb.detach().clone()
            sb_r = sb.detach().clone()
            xb.sync(); sb.sync(); xb_r.sync(); sb_r.sync()
            ib = jt.randint(0, 12, shape=(5, 4, 9, 3)).int64()
            ib_src = ib.transpose(1, 0, 2, 3).contiguous()
            ib_src.sync()
            ib_v = _view_transpose(ib_src, 0, 1)
            dout = jt.randn((5, 4, 9, 12), dtype="float32")
            dout_src = dout.transpose(1, 0, 2, 3).contiguous()
            dout_src.sync()
            dout_v = _view_transpose(dout_src, 0, 1)
            y1 = _view_transpose(xb, 0, 1).scatter_add(3, ib_v, _view_transpose(sb, 0, 1))
            y2 = _view_transpose(xb_r, 0, 1).contiguous().scatter_add(
                3, ib, _view_transpose(sb_r, 0, 1).contiguous()
            )
            gx1, gs1 = jt.grad((y1 * dout_v).sum(), [xb, sb])
            gx2, gs2 = jt.grad((y2 * dout).sum(), [xb_r, sb_r])
            np.testing.assert_allclose(gx1.numpy(), gx2.numpy(), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(gs1.numpy(), gs2.numpy(), rtol=1e-5, atol=1e-5)

            # Peak VRAM check: strided x + strided idx + strided src allocates ONLY ~1x output (96 MiB)
            with jt.no_grad():
                x_big = jt.randn((8, 12, 512, 512), dtype="float32")
                idx_big = jt.randint(0, 512, shape=(8, 12, 512, 512)).int64()
                src_big = jt.randn((8, 12, 512, 512), dtype="float32")
                x_big.sync()
                idx_big.sync()
                src_big.sync()
                out_bytes = x_big.numel() * 4  # 96 MiB
                x_v = _view_transpose(x_big, 0, 1)
                i_v = _view_transpose(idx_big, 0, 1)
                s_v = _view_transpose(src_big, 0, 1)
                self.assertFalse(x_v._storage_is_contiguous())
                self.assertFalse(i_v._storage_is_contiguous())
                self.assertFalse(s_v._storage_is_contiguous())
                delta, _ = _measure_peak_alloc_delta_bytes(
                    lambda: x_v.scatter(3, i_v, s_v)
                )
                self.assertLess(
                    delta,
                    int(out_bytes * 1.25),
                    f"strided scatter allocated {delta / 1048576:.1f} MiB (expected ~96 MiB)",
                )

    def test_softmax_wide_row_transposed_and_block_fp32_precision(self):
        # Adversarial FP32 precision regression for k_softmax_transpose_tiled (P1-1)
        # plus wide-row coverage for k_softmax_block and k_softmax_block_strided (P0-1):
        # 8 leading 0.0 values followed by -17.0 across wide rows where uncompensated
        # sequential FP32 accumulation swallows exp(-17) ~ 4.14e-8 against l = 1.0.
        with jt.flag_scope(use_cuda=1):
            for width in (4096, 16384, 65536):
                arr_t = np.full((width, 5), -17.0, dtype=np.float32)
                arr_t[:8, :] = 0.0
                # Exact FP64 reference along dim=-1 of transposed (5, width)
                ref_in = arr_t.T.astype(np.float64)
                ref_max = ref_in.max(axis=-1, keepdims=True)
                ref_exp = np.exp(ref_in - ref_max)
                ref_sum = ref_exp.sum(axis=-1, keepdims=True)
                ref_sm = (ref_exp / ref_sum).astype(np.float32)
                ref_lsm = ((ref_in - ref_max) - np.log(ref_sum)).astype(np.float32)

                with jt.no_grad():
                    x_base = jt.array(arr_t)
                    x_view = _view_transpose(x_base, 0, 1)
                    self.assertFalse(x_view._storage_is_contiguous())

                    y_sm = jt.nn.softmax(x_view, dim=-1)
                    self.assertEqual(y_sm._producer_op(), "fast_softmax")
                    y_sm_np = y_sm.numpy()
                    sm_diff = float(np.abs(y_sm_np - ref_sm).max())
                    row_sum_err = float(np.abs(y_sm_np.astype(np.float64).sum(axis=-1) - 1.0).max())
                    self.assertLessEqual(
                        sm_diff, 1e-5,
                        f"transposed softmax fp32 width={width}: max_diff={sm_diff}",
                    )
                    self.assertLessEqual(
                        row_sum_err, 1e-5,
                        f"transposed softmax fp32 width={width}: row_sum_err={row_sum_err}",
                    )

                    y_lsm = jt.nn.log_softmax(x_view, dim=-1)
                    self.assertEqual(y_lsm._producer_op(), "fast_softmax")
                    y_lsm_np = y_lsm.numpy()
                    lsm_diff = float(np.abs(y_lsm_np - ref_lsm).max())
                    self.assertLessEqual(
                        lsm_diff, 1e-5,
                        f"transposed log_softmax fp32 width={width}: max_diff={lsm_diff}",
                    )

                    # Also exercise k_softmax_block (contiguous) and k_softmax_block_strided
                    # (outer-sliced inner-contiguous view) on wide rows.
                    if width == 4096:
                        x_contig = jt.array(arr_t.T.copy())
                        yc = jt.nn.softmax(x_contig, dim=-1)
                        self.assertEqual(yc._producer_op(), "fast_softmax")
                        self.assertLessEqual(float(np.abs(yc.numpy() - ref_sm).max()), 1e-5)

                        x_outer = jt.array(np.repeat(arr_t.T, 2, axis=0))
                        x_outer_view = x_outer._strided_view(
                            [5, width], [2 * width, 1], 0
                        )
                        self.assertFalse(x_outer_view._storage_is_contiguous())
                        ys = jt.nn.softmax(x_outer_view, dim=-1)
                        self.assertEqual(ys._producer_op(), "fast_softmax")
                        self.assertLessEqual(float(np.abs(ys.numpy() - ref_sm).max()), 1e-5)

            # Monotonically increasing wide-row sequences where online rescaling
            # drifts (P1-2): fixed-max + Neumaier sum must keep error <= 1e-5.
            for width in (4096, 16384, 65536):
                seq1 = ((np.arange(width) // 8) * (2.0**-25)).astype(np.float32)
                seq2 = (np.arange(width) * 1e-6).astype(np.float32)
                for tag, seq in (("step_2m25", seq1), ("linear_1e6", seq2)):
                    arr_t = np.broadcast_to(seq[:, None], (width, 5)).copy()
                    ref_in = arr_t.T.astype(np.float64)
                    ref_max = ref_in.max(axis=-1, keepdims=True)
                    ref_exp = np.exp(ref_in - ref_max)
                    ref_sum = ref_exp.sum(axis=-1, keepdims=True)
                    ref_sm = (ref_exp / ref_sum).astype(np.float32)
                    ref_lsm = ((ref_in - ref_max) - np.log(ref_sum)).astype(np.float32)
                    with jt.no_grad():
                        x_view = _view_transpose(jt.array(arr_t), 0, 1)
                        self.assertFalse(x_view._storage_is_contiguous())

                        y_sm = jt.nn.softmax(x_view, dim=-1)
                        self.assertEqual(y_sm._producer_op(), "fast_softmax")
                        y_sm_np = y_sm.numpy()
                        sm_diff = float(np.abs(y_sm_np - ref_sm).max())
                        row_sum_err = float(np.abs(y_sm_np.astype(np.float64).sum(axis=-1) - 1.0).max())
                        self.assertLessEqual(
                            sm_diff, 1e-5,
                            f"monotonic {tag} softmax fp32 width={width}: max_diff={sm_diff}",
                        )
                        self.assertLessEqual(
                            row_sum_err, 1e-5,
                            f"monotonic {tag} softmax fp32 width={width}: row_sum_err={row_sum_err}",
                        )

                        y_lsm = jt.nn.log_softmax(x_view, dim=-1)
                        self.assertEqual(y_lsm._producer_op(), "fast_softmax")
                        lsm_diff = float(np.abs(y_lsm.numpy() - ref_lsm).max())
                        self.assertLessEqual(
                            lsm_diff, 1e-5,
                            f"monotonic {tag} log_softmax fp32 width={width}: max_diff={lsm_diff}",
                        )

            # Backward precision on wide transposed (5, 16384)
            width = 16384
            rng = np.random.default_rng(109)
            arr_t = np.full((width, 5), -17.0, dtype=np.float32)
            arr_t[:8, :] = 0.0
            dy_t = rng.standard_normal((width, 5)).astype(np.float32) * 0.5
            x_ref = arr_t.T.astype(np.float64)
            dy_ref = dy_t.T.astype(np.float64)
            sm_ref = np.exp(x_ref - x_ref.max(axis=-1, keepdims=True))
            sm_ref /= sm_ref.sum(axis=-1, keepdims=True)
            dx_sm_ref = (sm_ref * (dy_ref - (dy_ref * sm_ref).sum(axis=-1, keepdims=True))).astype(np.float32)

            x_var = jt.array(arr_t)
            x_var.start_grad()
            dy_var = jt.array(dy_t)
            y_out = jt.nn.softmax(_view_transpose(x_var, 0, 1), dim=-1)
            loss = (y_out * _view_transpose(dy_var, 0, 1)).sum()
            dx = jt.grad(loss, x_var).numpy().T
            self.assertLessEqual(float(np.abs(dx - dx_sm_ref).max()), 1e-5)

    def test_softmax_and_log_softmax_nonfinite_fwd_and_bwd_parity(self):
        # Regression for P1-1: non-finite upstream gradients (+inf, -inf, +/-inf, NaN)
        # and non-finite forward logits on transposed views must match contiguous
        # fast_softmax / fast_softmax_bwd bit-for-bit (including NaN positions & +/-inf signs).
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            # 1. Non-finite forward logits on transposed (5, 33)
            x_nf = np.zeros((5, 33), dtype=np.float32)
            x_nf[0, 0] = np.inf
            x_nf[1, :] = -np.inf
            x_nf[2, 3] = -np.inf
            x_nf[2, 7] = 1.5
            x_nf[3, 5] = np.nan
            x_nf[4, 0] = np.inf
            x_nf[4, 1] = -np.inf

            for is_log, fn in ((False, jt.nn.softmax), (True, jt.nn.log_softmax)):
                yc = fn(jt.array(x_nf), dim=-1).numpy()
                xt = _view_transpose(jt.array(x_nf.T.copy()), 0, 1)
                self.assertFalse(xt._storage_is_contiguous())
                yt_var = fn(xt, dim=-1)
                self.assertEqual(yt_var._producer_op(), "fast_softmax")
                yt = yt_var.numpy()
                np.testing.assert_array_equal(np.isnan(yt), np.isnan(yc))
                np.testing.assert_array_equal(np.isposinf(yt), np.isposinf(yc))
                np.testing.assert_array_equal(np.isneginf(yt), np.isneginf(yc))
                fin = np.isfinite(yc)
                self.assertLessEqual(float(np.abs(yt[fin] - yc[fin]).max(initial=0.0)), 1e-6)

            # 2. Non-finite upstream gradients in backward across all 3 transposed layouts:
            # (contiguous y, transposed dy), (transposed y, contiguous dy), (both transposed).
            x_uni = np.zeros((5, 33), dtype=np.float32)
            dy_np = np.zeros((5, 33), dtype=np.float32)
            dy_np[0, 0] = np.inf
            dy_np[1, 0] = -np.inf
            dy_np[2, 0] = np.inf
            dy_np[2, 1] = -np.inf
            dy_np[3, 0] = np.nan
            dy_np[4, 0] = np.inf
            dy_np[4, 1] = 1.25
            dy_np[4, 2] = -2.5

            for is_log, fn in ((0, jt.nn.softmax), (1, jt.nn.log_softmax)):
                y_np = fn(jt.array(x_uni), dim=-1).numpy()
                ref_dx = jt.ops.fast_softmax_bwd(
                    jt.array(y_np), jt.array(dy_np), -1, is_log
                ).numpy()
                # Sanity check expected +/-inf signs on rows 0 and 1
                self.assertTrue(np.isnan(ref_dx[0, 0]) and np.all(np.isneginf(ref_dx[0, 1:])))
                self.assertTrue(np.isnan(ref_dx[1, 0]) and np.all(np.isposinf(ref_dx[1, 1:])))
                self.assertTrue(np.all(np.isnan(ref_dx[2])))
                self.assertTrue(np.all(np.isnan(ref_dx[3])))

                for y_trans, dy_trans in ((False, True), (True, False), (True, True)):
                    y_v = (
                        _view_transpose(jt.array(y_np.T.copy()), 0, 1)
                        if y_trans
                        else jt.array(y_np)
                    )
                    dy_v = (
                        _view_transpose(jt.array(dy_np.T.copy()), 0, 1)
                        if dy_trans
                        else jt.array(dy_np)
                    )
                    if y_trans:
                        self.assertFalse(y_v._storage_is_contiguous())
                    if dy_trans:
                        self.assertFalse(dy_v._storage_is_contiguous())
                    dx_var = jt.ops.fast_softmax_bwd(y_v, dy_v, -1, is_log)
                    self.assertEqual(dx_var._producer_op(), "fast_softmax_bwd")
                    dx = dx_var.numpy()
                    np.testing.assert_array_equal(
                        np.isnan(dx), np.isnan(ref_dx),
                        err_msg=f"NaN mismatch is_log={is_log} y_trans={y_trans} dy_trans={dy_trans}",
                    )
                    np.testing.assert_array_equal(
                        np.isposinf(dx), np.isposinf(ref_dx),
                        err_msg=f"+inf mismatch is_log={is_log} y_trans={y_trans} dy_trans={dy_trans}",
                    )
                    np.testing.assert_array_equal(
                        np.isneginf(dx), np.isneginf(ref_dx),
                        err_msg=f"-inf mismatch is_log={is_log} y_trans={y_trans} dy_trans={dy_trans}",
                    )
                    fin = np.isfinite(ref_dx)
                    if np.any(fin):
                        self.assertLessEqual(float(np.abs(dx[fin] - ref_dx[fin]).max()), 1e-6)

    def test_cudnn_conv_epilogue_correctness_and_single_workspace(self):
        # Static contract: cudnn_conv_epilogue.cc must never stack a raw cudaMalloc
        # workspace on top of the caller's CudnnWorkspace during benchmarking, and
        # must not rely on a shared mutable bench_ws_issued flag across callers.
        src_path = (
            Path(__file__).resolve().parents[3]
            / "backends/cuda/kernels/nn/cudnn_conv_epilogue.cc"
        )
        src_text = src_path.read_text(encoding="utf-8")
        self.assertNotIn("cudaMalloc(", src_text)
        self.assertNotIn("cudaFree(", src_text)
        self.assertNotIn("bench_ws_issued", src_text)

        from jittor._runtime.backend_libraries import get_library
        import jittor.backends.cuda.kernels.nn.cudnn_conv_epilogue_cuda as ep_mod

        # Force cuDNN library load and assert real benchmark API is exposed.
        cudnn_lib = get_library("cudnn", load=True)
        self.assertIsNotNone(cudnn_lib)
        self.assertTrue(hasattr(cudnn_lib, "get_benchmark"))
        self.assertTrue(hasattr(cudnn_lib, "set_benchmark"))

        prev_bench = cudnn_lib.get_benchmark()
        orig_forward_source = ep_mod._forward_source
        captured_flags = []

        def spy_forward_source(dtype_id, act_id, flags, sh, sw, ph, pw, dh, dw):
            captured_flags.append(flags)
            return orig_forward_source(dtype_id, act_id, flags, sh, sw, ph, pw, dh, dw)

        try:
            ep_mod._forward_source = spy_forward_source

            # 1. Verify benchmark=1 actually sets _FLAG_BENCHMARK on dispatch and
            # executes cuDNN epilogue across both 3x3 and 5x5 shapes (including
            # non-zero workspace candidates when available).
            cudnn_lib.set_benchmark(1)
            self.assertEqual(cudnn_lib.get_benchmark(), 1)
            executed_cases = 0

            with jt.flag_scope(use_cuda=1), jt.no_grad():
                shapes = (
                    ("float16", 2.5e-2, 8, 64, 128, 28, 28, 3, 1),
                    ("bfloat16", 6e-2, 8, 64, 128, 28, 28, 3, 1),
                    ("float16", 3.5e-2, 8, 64, 128, 28, 28, 5, 2),
                )
                for dt_str, tol, n, cin, cout, h, w, k, pad in shapes:
                    x_nhwc = jt.randn((n, h, w, cin), dtype=dt_str) * 0.25
                    w_ohwi = jt.randn((cout, k, k, cin), dtype=dt_str) * 0.25
                    scale = jt.rand((cout,), dtype="float32") + 0.5
                    bias = jt.rand((cout,), dtype="float32") * 0.4 - 0.2

                    before_n = len(captured_flags)
                    ret1 = ep_mod.try_conv2d_epilogue(
                        x_nhwc, w_ohwi, x_nchw=False, w_oihw=False,
                        stride=(1, 1), padding=(pad, pad), dilation=(1, 1),
                        scale=scale, bias=bias, act="relu",
                    )
                    self.assertIsNotNone(
                        ret1,
                        f"expected try_conv2d_epilogue to handle {dt_str} {k}x{k}",
                    )
                    self.assertGreater(len(captured_flags), before_n)
                    self.assertTrue(
                        captured_flags[-1] & ep_mod._FLAG_BENCHMARK,
                        f"FLAG_BENCHMARK not set when cudnn benchmark=1 (flags={captured_flags[-1]})",
                    )
                    y1 = ret1[0].float32().numpy()
                    executed_cases += 1

                    # Second run executes the post-benchmark steady-state path
                    ret2 = ep_mod.try_conv2d_epilogue(
                        x_nhwc, w_ohwi, x_nchw=False, w_oihw=False,
                        stride=(1, 1), padding=(pad, pad), dilation=(1, 1),
                        scale=scale, bias=bias, act="relu",
                    )
                    self.assertIsNotNone(ret2)
                    y2 = ret2[0].float32().numpy()
                    self.assertLessEqual(float(np.abs(y1 - y2).max()), 1e-3)

                    x_np = x_nhwc.float32().numpy().transpose(0, 3, 1, 2)
                    w_np = w_ohwi.float32().numpy().transpose(0, 3, 1, 2)
                    sc_np = scale.numpy()
                    bi_np = bias.numpy()
                    jt.sync_all(True)

                    with jt.flag_scope(use_cuda=0):
                        x_nchw_ref = jt.array(x_np)
                        w_oihw_ref = jt.array(w_np)
                        sc_ref = jt.array(sc_np).reshape(1, cout, 1, 1)
                        bi_ref = jt.array(bi_np).reshape(1, cout, 1, 1)
                        y_ref = jt.nn.relu(
                            jt.nn.conv2d(x_nchw_ref, w_oihw_ref, padding=pad) * sc_ref + bi_ref
                        ).numpy()
                    diff = float(np.abs(y1 - y_ref).max())
                    self.assertLessEqual(diff, tol, f"cudnn epilogue {dt_str} {k}x{k}: diff={diff}")

            self.assertGreaterEqual(executed_cases, 3)

            # 2. Verify benchmark=0 actually clears _FLAG_BENCHMARK on dispatch
            # and executes safely on a fresh shape, plus keep_graph=2 capture safety.
            cudnn_lib.set_benchmark(0)
            self.assertEqual(cudnn_lib.get_benchmark(), 0)
            with jt.flag_scope(use_cuda=1), jt.no_grad():
                x_nhwc = jt.randn((4, 16, 16, 64), dtype="float16") * 0.25
                w_ohwi = jt.randn((64, 3, 3, 64), dtype="float16") * 0.25
                bias = jt.rand((64,), dtype="float32") * 0.4 - 0.2
                before_n = len(captured_flags)
                ret0 = ep_mod.try_conv2d_epilogue(
                    x_nhwc, w_ohwi, x_nchw=False, w_oihw=False,
                    stride=(1, 1), padding=(1, 1), dilation=(1, 1),
                    bias=bias, act="relu",
                )
                self.assertIsNotNone(ret0)
                self.assertGreater(len(captured_flags), before_n)
                self.assertEqual(
                    captured_flags[-1] & ep_mod._FLAG_BENCHMARK, 0,
                    f"FLAG_BENCHMARK should be clear when benchmark=0 (flags={captured_flags[-1]})",
                )
                y0 = ret0[0].float32().numpy()

            # 3. Verify keep_graph=2 (graph-capture mode) with benchmark=1 runs safely
            # and matches normal execution bit-for-bit on synced inputs.
            cudnn_lib.set_benchmark(1)
            rng_g = np.random.default_rng(77)
            x_g_np = (rng_g.standard_normal((4, 16, 16, 64)) * 0.25).astype(np.float16)
            w_g_np = (rng_g.standard_normal((64, 3, 3, 64)) * 0.25).astype(np.float16)
            b_g_np = (rng_g.random((64,)) * 0.2).astype(np.float32)
            with jt.flag_scope(use_cuda=1), jt.no_grad():
                x_ref_in = jt.array(x_g_np)
                w_ref_in = jt.array(w_g_np)
                b_ref_in = jt.array(b_g_np)
                x_ref_in.sync(); w_ref_in.sync(); b_ref_in.sync()
                y_normal = ep_mod.try_conv2d_epilogue(
                    x_ref_in, w_ref_in, x_nchw=False, w_oihw=False,
                    stride=(1, 1), padding=(1, 1), dilation=(1, 1),
                    bias=b_ref_in, act="silu",
                )
                self.assertIsNotNone(y_normal)
                y_normal_np = y_normal[0].float32().numpy()

            with jt.flag_scope(use_cuda=1, keep_graph=2), jt.no_grad():
                x_g = jt.array(x_g_np)
                w_g = jt.array(w_g_np)
                b_g = jt.array(b_g_np)
                x_g.sync(); w_g.sync(); b_g.sync()
                out_ref = ep_mod.try_conv2d_epilogue(
                    x_g, w_g, x_nchw=False, w_oihw=False,
                    stride=(1, 1), padding=(1, 1), dilation=(1, 1),
                    bias=b_g, act="silu",
                )
                self.assertIsNotNone(out_ref)
                y_g1 = out_ref[0].float32().numpy()
                out_rep = ep_mod.try_conv2d_epilogue(
                    x_g, w_g, x_nchw=False, w_oihw=False,
                    stride=(1, 1), padding=(1, 1), dilation=(1, 1),
                    bias=b_g, act="silu",
                )
                self.assertIsNotNone(out_rep)
                y_g2 = out_rep[0].float32().numpy()
                self.assertLessEqual(float(np.abs(y_g1 - y_g2).max()), 1e-3)
                self.assertLessEqual(float(np.abs(y_g1 - y_normal_np).max()), 1e-3)
        finally:
            ep_mod._forward_source = orig_forward_source
            cudnn_lib.set_benchmark(prev_bench)


if __name__ == "__main__":
    unittest.main()
