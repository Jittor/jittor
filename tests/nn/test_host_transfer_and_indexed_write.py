"""Unit tests for jittor.kernels.fetch_async and jittor.kernels.indexed_write_."""
import threading
import time
import unittest
from unittest import mock
import numpy as np

import jittor as jt
import jittor.kernels
from _helpers import capability
from jittor._runtime.dispatch import override_kernel, select_kernel


class TestHostTransferAndIndexedWrite(unittest.TestCase):
    def test_cpu_fetch_async(self):
        with jt.flag_scope(use_cuda=0):
            # Single-Var owned snapshot survives immediate in-place overwrite of source
            src_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
            src = jt.from_dlpack(src_np, copy=False)
            src.sync()
            handle = jt.kernels.fetch_async(src, sync=True, label="single snapshot")
            # Overwrite source storage immediately after queueing fetch
            overwrite = jt.full((2, 2), 99.0, dtype="float32")
            src._copy_into(overwrite)
            handle.synchronize()
            self.assertTrue(handle.query())
            self.assertEqual(len(handle), 1)
            np.testing.assert_array_equal(
                handle.result(),
                np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            )
            np.testing.assert_array_equal(handle.numpy(), handle.result())
            self.assertEqual(handle.tolist(), [[1.0, 2.0], [3.0, 4.0]])
            self.assertEqual(handle[0].tolist(), [[1.0, 2.0], [3.0, 4.0]])
            self.assertEqual(handle[-1].tolist(), [[1.0, 2.0], [3.0, 4.0]])

            # Multi-Var lazy producer graph + lazy AsyncHostArrayView + AMP 5/6
            for amp_level in (0, 5, 6):
                with jt.flag_scope(auto_mixed_precision_level=amp_level):
                    a = jt.array([10, 20, 30], dtype="int32") + 1
                    b = jt.array([1.5, -2.5], dtype="float32")
                    h2 = jt.kernels.fetch_async(a, b, sync=False)
                    v0, v1 = h2[0], h2[1]
                    self.assertEqual(v0.tolist(), [11, 21, 31])
                    np.testing.assert_allclose(v1.numpy(), np.array([1.5, -2.5], dtype=np.float32))
                    self.assertEqual(len(h2), 2)
                    arrs = h2.result()
                    self.assertIsInstance(arrs, tuple)
                    self.assertEqual(len(arrs), 2)
                    with self.assertRaises(ValueError):
                        h2.numpy()

            # Multi-Var sync=False snapshot survives immediate in-place overwrite
            # even when a sibling input is lazy (covers both _copy_into and indexed_write_)
            for use_iw in (False, True):
                src_lazy = jt.array([0, 1, 2, 3], dtype="int32")
                src_lazy.sync()
                lazy_sib = jt.array([7, 8], dtype="int32") + 1
                h_iso = jt.kernels.fetch_async(src_lazy, lazy_sib, sync=False)
                if use_iw:
                    jt.kernels.indexed_write_(
                        src_lazy,
                        jt.array([0, 1, 2, 3], dtype="int32"),
                        jt.array([77, 77, 77, 77], dtype="int32"),
                    )
                else:
                    src_lazy._copy_into(jt.full((4,), 77, dtype="int32"))
                a0, a1 = h_iso.result()
                np.testing.assert_array_equal(a0, np.array([0, 1, 2, 3], dtype=np.int32))
                np.testing.assert_array_equal(a1, np.array([8, 9], dtype=np.int32))

            # Materialized zero-copy DLPack sources survive immediate overwrite via
            # independent alias, external NumPy mutation, Var.data, or indexed_write_
            # even when paired with an unsubmitted lazy Var under sync=False.
            for mut_kind in ("independent", "external", "data", "iw"):
                dl_buf = np.arange(4, dtype=np.int32)
                dl_a = jt.from_dlpack(dl_buf, copy=False)
                dl_b = jt.from_dlpack(dl_buf, copy=False)
                z_aux = jt.array([8, 9], dtype="int32")
                w_over = jt.full((4,), 77, dtype="int32")
                jt.sync_all()
                h_dl = jt.kernels.fetch_async(dl_b, z_aux + 1, sync=False)
                if mut_kind == "independent":
                    dl_a._copy_into(w_over)
                elif mut_kind == "external":
                    dl_buf[:] = 77
                elif mut_kind == "data":
                    dl_b.data[:] = 77
                else:
                    jt.kernels.indexed_write_(dl_a, jt.array([0, 1, 2, 3], dtype="int32"), w_over)
                got_b, got_z = h_dl.result()
                np.testing.assert_array_equal(got_b, np.array([0, 1, 2, 3], dtype=np.int32))
                np.testing.assert_array_equal(got_z, np.array([9, 10], dtype=np.int32))

            # query() and synchronize(timeout=0) are strictly non-blocking on unsubmitted lazy fetches
            slow_x = jt.array([1, 2, 3], dtype="int32")
            slow_x.sync()
            slow_y = jt.numpy_code(
                slow_x.shape,
                slow_x.dtype,
                [slow_x],
                lambda np_mod, data: (
                    time.sleep(0.06),
                    np_mod.copyto(data["outputs"][0], data["inputs"][0]),
                ),
            )
            h_nb = jt.kernels.fetch_async(slow_y, sync=False)
            t0 = time.monotonic()
            self.assertFalse(h_nb.query())
            self.assertLess(time.monotonic() - t0, 0.03)
            t1 = time.monotonic()
            with self.assertRaises(TimeoutError):
                h_nb.synchronize(timeout=0.0)
            self.assertLess(time.monotonic() - t1, 0.03)
            np.testing.assert_array_equal(h_nb.result(), np.array([1, 2, 3], dtype=np.int32))
            self.assertTrue(h_nb.query())

            # Polling or timing out one submitted handle must never execute an
            # unrelated unsubmitted slow lazy CPU fetch.
            other_slow = jt.numpy_code(
                slow_x.shape,
                slow_x.dtype,
                [slow_x],
                lambda np_mod, data: (
                    time.sleep(0.08),
                    np_mod.copyto(data["outputs"][0], data["inputs"][0]),
                ),
            )
            h_other = jt.kernels.fetch_async(other_slow, sync=False)
            captured_cb = []
            with mock.patch.object(
                jt.core,
                "_create_fetch",
                side_effect=lambda snaps, cb, submit_now=False: (captured_cb.append(cb), 0)[1],
            ):
                h_pend = jt.kernels.fetch_async(slow_x, sync=True, timeout=0.02)
            h_pend._has_accelerator = True
            t2 = time.monotonic()
            self.assertFalse(h_pend.query())
            self.assertLess(time.monotonic() - t2, 0.03)
            self.assertFalse(h_other.query())
            t3 = time.monotonic()
            with self.assertRaises(TimeoutError):
                h_pend.synchronize(timeout=0.0)
            self.assertLess(time.monotonic() - t3, 0.03)
            self.assertFalse(h_other.query())
            t4 = time.monotonic()
            with self.assertRaises(TimeoutError):
                h_pend.synchronize(timeout=0.005)
            self.assertLess(time.monotonic() - t4, 0.04)
            self.assertFalse(h_other.query())
            captured_cb[0](np.array([1, 2, 3], dtype=np.int32))
            self.assertTrue(h_pend.query())
            np.testing.assert_array_equal(h_pend.result(), np.array([1, 2, 3], dtype=np.int32))
            np.testing.assert_array_equal(h_other.result(), np.array([1, 2, 3], dtype=np.int32))

            # Polling or timing out an unsubmitted / host-only handle must never
            # flush unrelated slow callbacks on the accelerator event queue.
            flushed = []
            with mock.patch.object(
                jt.core,
                "flush_fetch_events",
                side_effect=lambda: (flushed.append(1), time.sleep(0.08)),
            ):
                h_unsub = jt.kernels.fetch_async(slow_x + 1, sync=False, timeout=2.0)
                t_q0 = time.monotonic()
                self.assertFalse(h_unsub.query())
                self.assertLess(time.monotonic() - t_q0, 0.03)
                t_q1 = time.monotonic()
                with self.assertRaises(TimeoutError):
                    h_unsub.synchronize(timeout=0.0)
                self.assertLess(time.monotonic() - t_q1, 0.03)
                self.assertEqual(flushed, [])
                np.testing.assert_array_equal(
                    h_unsub.result(), np.array([2, 3, 4], dtype=np.int32)
                )

            # Reentrant fetch created during queue-overflow (>20) flush must not
            # hijack the enclosing fetch_async handle's own fetch_id.
            ov_base = jt.array([1, 2, 3], dtype="int32")
            ov_base.sync()
            ov_seen = []

            def _nested_cb(_arr):
                ov_seen.append(("outer_id", int(jt.core._latest_fetch_id())))
                jt.fetch(
                    ov_base + 300,
                    lambda a: ov_seen.append(("inner_val", a.tolist())),
                )
                ov_seen.append(("inner_id", int(jt.core._latest_fetch_id())))

            jt.fetch(ov_base + 1, _nested_cb)
            for idx_k in range(19):
                jt.fetch(ov_base + idx_k + 5, lambda _a: None)
            prev_fid = int(jt.core._latest_fetch_id())
            h_ov = jt.kernels.fetch_async(ov_base + 100)
            self.assertEqual(h_ov._fetch_id, prev_fid + 1)
            self.assertEqual(ov_seen[0], ("outer_id", prev_fid + 1))
            self.assertEqual(ov_seen[1], ("inner_id", prev_fid + 2))
            np.testing.assert_array_equal(
                h_ov.result(timeout=0.5), np.array([101, 102, 103], dtype=np.int32)
            )
            jt.sync_all()
            self.assertIn(("inner_val", [301, 302, 303]), ov_seen)

            # Non-blocking polling (query / synchronize(timeout=0)) must not wait on
            # another thread holding the executor lock.
            lock_base = jt.array([1.0, 2.0, 3.0], dtype="float32")
            lock_base.sync()
            cb_entered = threading.Event()

            def _slow_lock_cb(_arr):
                cb_entered.set()
                time.sleep(0.08)

            jt.fetch(lock_base + 1.0, _slow_lock_cb)
            h_contend = jt.kernels.fetch_async(lock_base + 2.0, sync=False)
            h_contend._submitted = True
            h_contend._has_accelerator = True
            worker = threading.Thread(target=lambda: jt.sync_all(False))
            worker.start()
            self.assertTrue(cb_entered.wait(timeout=2.0))
            t_lock0 = time.monotonic()
            self.assertFalse(h_contend.query())
            with self.assertRaises(TimeoutError):
                h_contend.synchronize(timeout=0.0)
            poll_elapsed = time.monotonic() - t_lock0
            worker.join()
            self.assertLess(poll_elapsed, 0.04)

            # _complete_fetch must be marked no_graph_entry so pyjt_compiler
            # does not emit a blocking GraphEntryScope before NonBlocking entry.
            from jittor.build.pyjt_compiler import parse_attrs
            self.assertEqual(parse_attrs("no_graph_entry"), {"no_graph_entry": 1})

            # Empty tensor snapshot
            empty_v = jt.empty((0, 4), dtype="float32")
            he = jt.kernels.fetch_async(empty_v, sync=True)
            self.assertEqual(he.result().shape, (0, 4))

            # Validation errors
            with self.assertRaises(ValueError):
                jt.kernels.fetch_async()
            with self.assertRaises(TypeError):
                jt.kernels.fetch_async(123)
            with self.assertRaises(ValueError):
                jt.kernels.fetch_async(empty_v, timeout=-1.0)
            with self.assertRaises(IndexError):
                _ = he[1]

    def test_cpu_indexed_write(self):
        with jt.flag_scope(use_cuda=0):
            # Contiguous 2D DLPack buffer preserves physical pointer and orders lazy readers
            ext = np.zeros((3, 4), dtype=np.float32)
            dst = jt.from_dlpack(ext, copy=False)
            dst.sync()
            self.assertTrue(bool(dst.requires_grad))
            ptr0 = int(dst._mem_ptr_now)
            with jt.no_grad():
                old_reader = dst.sum()
                idx = jt.array([1, 5, -1, 12, 11], dtype="int64")
                vals = jt.array([10.0, 20.0, 99.0, 88.0, 30.0], dtype="float32")
                ret = jt.kernels.indexed_write_(dst, idx, vals)
            self.assertIs(ret, dst)
            self.assertTrue(bool(ret.requires_grad))
            self.assertEqual(int(dst._mem_ptr_now), ptr0)
            self.assertAlmostEqual(float(old_reader.numpy()), 0.0, places=5)
            expected = np.zeros((3, 4), dtype=np.float32)
            expected.reshape(-1)[[1, 5, 11]] = [10.0, 20.0, 30.0]
            np.testing.assert_array_equal(ext, expected)
            np.testing.assert_array_equal(dst.numpy(), expected)

            # Independent zero-copy DLPack aliases sharing the same NumPy buffer
            shared_np = np.arange(12, dtype=np.int32)
            alias_a = jt.from_dlpack(shared_np, copy=False)
            alias_b = jt.from_dlpack(shared_np, copy=False)
            alias_a.sync()
            alias_b.sync()
            reader_b = alias_b.sum()
            jt.kernels.indexed_write_(
                alias_a,
                jt.array([0, 5, 11], dtype="int32"),
                jt.array([10, 20, 32], dtype="int32"),
            )
            self.assertEqual(int(reader_b.numpy()), 66)
            self.assertEqual(int(alias_b.sum().numpy()), 112)

            # Same guarantee under jt.no_grad() on strided 2D DLPack column alias
            with jt.no_grad():
                mat_np = np.arange(12, dtype=np.int32).reshape(3, 4)
                col_read = jt.from_dlpack(mat_np[:, 3], copy=False)
                full_write = jt.from_dlpack(mat_np, copy=False)
                jt.sync_all()
                col_old = col_read.sum()
                jt.kernels.indexed_write_(
                    full_write,
                    jt.array([3, 7, 11], dtype="int32"),
                    jt.array([100, 200, 300], dtype="int32"),
                )
                self.assertEqual(int(col_old.numpy()), 21)
                self.assertEqual(int(mat_np[0, 3]), 100)
                self.assertEqual(int(mat_np[1, 3]), 200)
                self.assertEqual(int(mat_np[2, 3]), 300)

            # Reentrant fetch callback writing a disjoint index must not be
            # clobbered by an outer indexed_write_ snapshot.
            re_x = jt.array([1, 2, 3], dtype="int32")
            re_t = jt.array([8], dtype="int32")
            re_i = jt.array([0], dtype="int32")
            re_v = jt.array([10], dtype="int32")
            re_j = jt.array([1], dtype="int32")
            re_w = jt.array([20], dtype="int32")
            jt.sync_all()
            jt.fetch(re_t + 1, lambda _arr: jt.kernels.indexed_write_(re_x, re_j, re_w))
            jt.kernels.indexed_write_(re_x, re_i, re_v)
            jt.sync_all()
            np.testing.assert_array_equal(re_x.numpy(), np.array([10, 20, 3], dtype=np.int32))

            # Independent zero-copy DLPack alias ordering under _state_capture_begin()
            # via _order_prepared_storage_writes CodeOp control edges.
            cap_buf = np.arange(4, dtype=np.int32)
            cap_dst = jt.from_dlpack(cap_buf, copy=False)
            cap_alias = jt.from_dlpack(cap_buf, copy=False)
            cap_idx = jt.array([1], dtype="int32")
            cap_val = jt.array([99], dtype="int32")
            jt.sync_all()
            jt.core._state_capture_begin()
            try:
                cap_old = cap_alias.sum()
                jt.code(
                    [cap_idx, cap_val],
                    [cap_dst],
                    cpu_src="out0_p[in0_p[0]] = in1_p[0];",
                    data={"_order_prepared_storage_writes": 1},
                )
            finally:
                jt.core._state_capture_end()
            cap_dst.sync(False, False)
            self.assertEqual(int(cap_old.item()), 6)
            np.testing.assert_array_equal(cap_buf, np.array([0, 99, 2, 3], dtype=np.int32))

            # Non-contiguous view target updates parent storage in place
            pool = jt.zeros((2, 2, 4), dtype="int32")
            pool.sync()
            view0 = pool[:, 0, :]
            jt.kernels.indexed_write_(
                view0,
                jt.array([0, 3, 7], dtype="int32"),
                jt.array([7, 8, 9], dtype="int32"),
                check_bounds=True,
            )
            np.testing.assert_array_equal(
                pool[:, 0, :].numpy().reshape(-1),
                np.array([7, 0, 0, 8, 0, 0, 0, 9], dtype=np.int32),
            )
            np.testing.assert_array_equal(pool[:, 1, :].numpy(), np.zeros((2, 4), dtype=np.int32))

            # BF16 exact bit preservation + input aliasing dst
            with jt.no_grad():
                bf_dst = jt.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)).bfloat16()
                bf_dst.sync()
                jt.kernels.indexed_write_(
                    bf_dst,
                    jt.array([3, 2, 1, 0], dtype="int32"),
                    bf_dst.reshape((4,)),
                )
                np.testing.assert_array_equal(
                    bf_dst.float32().numpy(),
                    np.array([4.0, 3.0, 2.0, 1.0], dtype=np.float32),
                )

            # Bool & int64 dtypes + empty writes
            b_dst = jt.zeros((4,), dtype="bool")
            jt.kernels.indexed_write_(
                b_dst, jt.array([1, 3], dtype="int32"), jt.array([True, True], dtype="bool")
            )
            np.testing.assert_array_equal(b_dst.numpy(), np.array([False, True, False, True]))
            jt.kernels.indexed_write_(
                b_dst, jt.empty((0,), dtype="int32"), jt.empty((0,), dtype="bool"), check_bounds=True
            )

            # check_bounds=True rejects OOB without mutating dst
            with jt.no_grad():
                guard_dst = jt.full((4,), 5.0, dtype="float32")
                guard_dst.sync()
                with self.assertRaises(ValueError):
                    jt.kernels.indexed_write_(
                        guard_dst,
                        jt.array([0, 4], dtype="int32"),
                        jt.array([1.0, 2.0], dtype="float32"),
                        check_bounds=True,
                    )
                np.testing.assert_array_equal(guard_dst.numpy(), np.full((4,), 5.0, dtype=np.float32))

            # Strided foreign alias reader ordering (normal & capture mode)
            for use_capture in (False, True):
                arr = np.array([1, 2, 3, 4, 5, 6], dtype=np.int32)
                strided_read = jt.from_dlpack(arr[::2], copy=False)
                tail_write = jt.from_dlpack(arr[4:], copy=False)
                w_idx = jt.array([0], dtype="int32")
                w_val = jt.array([100], dtype="int32")
                jt.sync_all()
                if use_capture:
                    jt.core._state_capture_begin()
                    try:
                        old_sum = strided_read.sum()
                        jt.code(
                            [w_idx, w_val],
                            [tail_write],
                            cpu_src="out0_p[in0_p[0]] = in1_p[0];",
                            data={"_order_prepared_storage_writes": 1},
                        )
                    finally:
                        jt.core._state_capture_end()
                    tail_write.sync(False, False)
                else:
                    old_sum = strided_read.sum()
                    jt.code(
                        [w_idx, w_val],
                        [tail_write],
                        cpu_src="out0_p[in0_p[0]] = in1_p[0];",
                        data={"_order_prepared_storage_writes": 1},
                    )
                    tail_write.sync(False, False)
                self.assertEqual(int(old_sum.numpy()), 9)
                self.assertEqual(int(arr[4]), 100)

            # Previously failed reader op (and transitive consumers bad+x, bad+1)
            # must not be re-triggered by later writes
            for use_capture in (False, True):
                fbuf = np.array([1, 2, 3, 4], dtype=np.int32)
                f_read = jt.from_dlpack(fbuf, copy=False)
                f_write = jt.from_dlpack(fbuf, copy=False)
                w_idx = jt.array([0], dtype="int32")
                w_val = jt.array([77], dtype="int32")
                jt.sync_all()
                bad_reader = jt.code(
                    f_read.shape,
                    f_read.dtype,
                    [f_read],
                    cpu_src='USER_ERROR << "forced reader failure";',
                )
                with self.assertRaises(RuntimeError):
                    bad_reader.sync()
                bad_consumer_x = bad_reader + f_read
                bad_consumer_const = bad_reader + 1
                if use_capture:
                    jt.core._state_capture_begin()
                    try:
                        good_reader = f_read.sum()
                        jt.code(
                            [w_idx, w_val],
                            [f_write],
                            cpu_src="out0_p[in0_p[0]] = in1_p[0];",
                            data={"_order_prepared_storage_writes": 1},
                        )
                    finally:
                        jt.core._state_capture_end()
                else:
                    good_reader = f_read.sum()
                    jt.code(
                        [w_idx, w_val],
                        [f_write],
                        cpu_src="out0_p[in0_p[0]] = in1_p[0];",
                        data={"_order_prepared_storage_writes": 1},
                    )
                f_write.sync(False, False)
                self.assertEqual(int(good_reader.numpy()), 10)
                self.assertEqual(int(fbuf[0]), 77)
                # Public indexed_write_ must also ignore unrelated bad_consumer_const
                # and bad_consumer_x without re-throwing the prior error.
                jt.kernels.indexed_write_(
                    f_write,
                    jt.array([1], dtype="int32"),
                    jt.array([88], dtype="int32"),
                )
                self.assertEqual(int(fbuf[1]), 88)
                del bad_consumer_x, bad_consumer_const, bad_reader

            # Ephemeral (unheld) fetch readers AND related reentrant fetch callbacks
            # writing a disjoint index must both observe pre-write bytes and not
            # have their disjoint write clobbered by outer indexed_write_.
            for use_ng in (False, True):
                for use_cap in (False, True):
                    for use_alias in (False, True):
                        for held in (False, True):
                            ep_buf = np.array([1, 2, 3], dtype=np.int32)
                            ep_dst = jt.from_dlpack(ep_buf, copy=False) if use_alias else jt.array([1, 2, 3], dtype="int32")
                            ep_r = jt.from_dlpack(ep_buf, copy=False) if use_alias else ep_dst
                            ep_i = jt.array([0], dtype="int32")
                            ep_v = jt.array([10], dtype="int32")
                            ep_j = jt.array([1], dtype="int32")
                            ep_u = jt.array([20], dtype="int32")
                            jt.sync([ep_dst, ep_r, ep_i, ep_v, ep_j, ep_u], False, False)
                            seen_vals = []

                            def _reentrant_cb(arr, _dst=ep_dst, _j=ep_j, _u=ep_u, _seen=seen_vals):
                                _seen.append(arr.tolist())
                                jt.kernels.indexed_write_(_dst, _j, _u)

                            ng_cm = jt.no_grad() if use_ng else None
                            if ng_cm is not None:
                                ng_cm.__enter__()
                            try:
                                if use_cap:
                                    jt.core._state_capture_begin()
                                try:
                                    if held:
                                        ep_tmp = ep_r + 1
                                        jt.fetch(ep_tmp, _reentrant_cb)
                                    else:
                                        jt.fetch(ep_r + 1, _reentrant_cb)
                                    jt.kernels.indexed_write_(ep_dst, ep_i, ep_v)
                                finally:
                                    if use_cap:
                                        jt.core._state_capture_end()
                            finally:
                                if ng_cm is not None:
                                    ng_cm.__exit__(None, None, None)
                            jt.sync_all()
                            self.assertEqual(
                                seen_vals,
                                [[2, 3, 4]],
                                (use_ng, use_cap, use_alias, held),
                            )
                            self.assertEqual(
                                ep_dst.tolist(),
                                [10, 20, 3],
                                (use_ng, use_cap, use_alias, held),
                            )

            # Reentrant fetch callbacks attached to lazy values, lazy indices,
            # or a lazy dst writing a disjoint index must neither crash nor be
            # clobbered by outer indexed_write_.
            for fetch_kind in ("val", "idx", "dst_lazy", "val_from_dst"):
                rk_dst = (
                    jt.array([0, 1, 2], dtype="int32") + 1
                    if fetch_kind == "dst_lazy"
                    else jt.array([1, 2, 3], dtype="int32")
                )
                if fetch_kind != "dst_lazy":
                    rk_dst.sync()
                rk_base_v = jt.array([9], dtype="int32")
                rk_base_i = jt.array([0], dtype="int32")
                rk_j = jt.array([1], dtype="int32")
                rk_u = jt.array([20], dtype="int32")
                jt.sync([rk_base_v, rk_base_i, rk_j, rk_u], False, False)
                rk_val = (
                    rk_dst[0:1] + 9 if fetch_kind == "val_from_dst" else rk_base_v + 1
                )
                rk_idx = rk_base_i + 0
                rk_seen = []

                def _rk_cb(arr, _d=rk_dst, _j=rk_j, _u=rk_u, _s=rk_seen):
                    _s.append(arr.tolist())
                    jt.kernels.indexed_write_(_d, _j, _u)

                if fetch_kind == "val" or fetch_kind == "val_from_dst":
                    jt.fetch(rk_val, _rk_cb)
                elif fetch_kind == "idx":
                    jt.fetch(rk_idx, _rk_cb)
                else:
                    jt.fetch(rk_dst, _rk_cb)
                jt.kernels.indexed_write_(rk_dst, rk_idx, rk_val)
                jt.sync_all()
                self.assertEqual(len(rk_seen), 1, fetch_kind)
                self.assertEqual(rk_dst.tolist(), [10, 20, 3], fetch_kind)

            # Validation errors
            with jt.no_grad():
                with self.assertRaises(ValueError):
                    jt.kernels.indexed_write_(
                        guard_dst, jt.array([0], dtype="int32"), jt.array([1], dtype="int32")
                    )
                with self.assertRaises(ValueError):
                    jt.kernels.indexed_write_(
                        guard_dst, jt.array([[0]], dtype="int32"), jt.array([1.0], dtype="float32")
                    )

    @unittest.skipUnless(capability.check_accelerator("cuda", backend=jt).enabled, "CUDA required")
    def test_cuda_fetch_async_and_indexed_write(self):
        import jittor.backends.cuda.kernels.nn.indexed_write_cuda as cuda_mod

        with jt.flag_scope(use_cuda=1), jt.no_grad():
            # 1. CUDA fetch_async multi-Var owned snapshot survives immediate overwrite
            g_src = jt.array([10, 20, 30, 40], dtype="int32")
            g_aux = jt.array([1.25, -2.5], dtype="float32")
            g_src.sync()
            g_aux.sync()
            fh = jt.kernels.fetch_async(g_src, g_aux, sync=True)
            jt.kernels.indexed_write_(
                g_src, jt.array([0, 1], dtype="int32"), jt.array([999, 888], dtype="int32")
            )
            np.testing.assert_array_equal(fh[0].numpy(), np.array([10, 20, 30, 40], dtype=np.int32))
            np.testing.assert_allclose(fh[1].numpy(), np.array([1.25, -2.5], dtype=np.float32))

            # 2. CUDA indexed_write_ dispatch spy + reader ordering + self-aliasing + >65535*256 grid-stride
            raw_iw = cuda_mod._indexed_write_cuda.__wrapped__
            hits = []

            def _spy(*args, **kwargs):
                res = raw_iw(*args, **kwargs)
                if res is not None:
                    hits.append("iw")
                return res

            dst = jt.full((4, 8), 3.0, dtype="bfloat16")
            dst.sync()
            old_sum = dst.float32().sum()
            idx = jt.array([0, 15, 31, -1, 100], dtype="int64")
            vals = jt.array([1.0, 2.0, 4.0, 9.0, 8.0], dtype="float32").bfloat16()
            self.assertIs(select_kernel("kernels.indexed_write_cuda", dst, idx, vals), raw_iw)
            with override_kernel("kernels.indexed_write_cuda", "cuda", _spy):
                ret = jt.kernels.indexed_write_(dst, idx, vals)
            self.assertIs(ret, dst)
            self.assertEqual(hits, ["iw"])
            self.assertAlmostEqual(float(old_sum.numpy()), 96.0, places=2)
            got = dst.float32().numpy().reshape(-1)
            self.assertEqual(float(got[0]), 1.0)
            self.assertEqual(float(got[15]), 2.0)
            self.assertEqual(float(got[31]), 4.0)
            self.assertEqual(float(got[1]), 3.0)

            # Self-aliasing reverse scatter on GPU (must isolate values before write)
            rev = jt.array([1.0, 2.0, 3.0, 4.0], dtype="float32")
            rev.sync()
            hits.clear()
            with override_kernel("kernels.indexed_write_cuda", "cuda", _spy):
                jt.kernels.indexed_write_(rev, jt.array([3, 2, 1, 0], dtype="int32"), rev.reshape((4,)))
            self.assertEqual(hits, ["iw"])
            np.testing.assert_array_equal(rev.numpy(), np.array([4.0, 3.0, 2.0, 1.0], dtype=np.float32))

            # P1-6: Deterministic last-occurrence-wins on CUDA with heavy duplicate contention
            dup_dst = jt.zeros((16,), dtype="int32")
            dup_dst.sync()
            dup_idx = jt.array(np.tile(np.arange(16, dtype=np.int32), 64), dtype="int32")
            dup_vals = jt.array(np.arange(16 * 64, dtype=np.int32), dtype="int32")
            jt.kernels.indexed_write_(dup_dst, dup_idx, dup_vals)
            np.testing.assert_array_equal(
                dup_dst.numpy(), np.arange(16 * 63, 16 * 64, dtype=np.int32)
            )

            # True > 65535 * 256 grid-stride loop exercise with last-occurrence-wins across waves
            n_big = 65535 * 256 + 1024
            big_dst = jt.zeros((256,), dtype="uint8")
            big_dst.sync()
            big_idx = jt.arange(n_big, dtype="int32") % 256
            big_vals = (jt.arange(n_big, dtype="int32") // 256 + 1).cast("uint8")
            big_idx.sync()
            big_vals.sync()
            jt.kernels.indexed_write_(big_dst, big_idx, big_vals)
            # Last wave writes elements n_big - 256 .. n_big - 1
            last_start = n_big - 256
            expected_big = np.zeros((256,), dtype=np.uint8)
            for off in range(256):
                pos = (last_start + off) % 256
                expected_big[pos] = np.uint8(((last_start + off) // 256 + 1) & 0xFF)
            np.testing.assert_array_equal(big_dst.numpy(), expected_big)

            # P1-3: sync=False lazy fetch submitted externally via jt.sync_all(False) becomes visible to query()
            lazy_x = jt.array([7, 8, 9], dtype="int32") + 1
            fh_ext = jt.kernels.fetch_async(lazy_x, sync=False)
            self.assertFalse(fh_ext.query())
            jt.sync_all(False)
            deadline = time.monotonic() + 5.0
            while not fh_ext.query():
                if time.monotonic() >= deadline:
                    self.fail("externally submitted sync=False fetch stayed invisible to query()")
                time.sleep(0.001)
            np.testing.assert_array_equal(fh_ext.numpy(), np.array([8, 9, 10], dtype=np.int32))

            # P1-7 on CUDA: trainable destination rejected outside no_grad; preserved inside no_grad
            with jt.flag_scope(use_cuda=1, no_grad=0):
                cw = jt.array([1.0, 2.0, 3.0], dtype="float32")
                cw.requires_grad = True
                with self.assertRaises(RuntimeError):
                    jt.kernels.indexed_write_(cw, jt.array([0], dtype="int32"), jt.array([9.0], dtype="float32"))
                with jt.no_grad():
                    jt.kernels.indexed_write_(cw, jt.array([1], dtype="int32"), jt.array([25.0], dtype="float32"))
                self.assertTrue(bool(cw.requires_grad))
                np.testing.assert_allclose(cw.numpy(), [1.0, 25.0, 3.0], atol=0.0)

            # P0-2: Multithreaded non-blocking query() while another thread destroys Vars
            # must never deadlock via graph-lock / GIL inversion.
            import threading
            stop_bg = threading.Event()
            bg_errors = []

            def _churn_vars():
                try:
                    with jt.flag_scope(use_cuda=1), jt.no_grad():
                        while not stop_bg.is_set():
                            tmp = jt.ones((64,), dtype="float32") + 1.0
                            del tmp
                except BaseException as exc:
                    bg_errors.append(exc)

            worker = threading.Thread(target=_churn_vars, daemon=True)
            worker.start()
            try:
                for step in range(20):
                    s = jt.full((128,), float(step), dtype="float32")
                    h = jt.kernels.fetch_async(s, sync=True)
                    arr = h.numpy(timeout=10.0)
                    self.assertEqual(float(arr[0]), float(step))
            finally:
                stop_bg.set()
                worker.join(timeout=5.0)
            self.assertFalse(worker.is_alive(), "background Var churn thread deadlocked")
            self.assertEqual(bg_errors, [])

    def test_review_regressions_grad_policy_failed_fetch_and_multithreaded_readers(self):
        import threading

        with jt.flag_scope(use_cuda=0):
            # P1-7: Reject trainable dst outside no_grad(), preserve requires_grad inside no_grad()
            w = jt.array([1.0, 2.0, 3.0], dtype="float32")
            w.requires_grad = True
            with self.assertRaises(RuntimeError):
                jt.kernels.indexed_write_(w, jt.array([0], dtype="int32"), jt.array([9.0], dtype="float32"))
            # Even empty no-op outside no_grad() is rejected without killing requires_grad
            with self.assertRaises(RuntimeError):
                jt.kernels.indexed_write_(w, jt.empty((0,), dtype="int32"), jt.empty((0,), dtype="float32"))
            self.assertTrue(bool(w.requires_grad))

            with jt.no_grad():
                jt.kernels.indexed_write_(w, jt.array([1], dtype="int32"), jt.array([20.0], dtype="float32"))
            self.assertTrue(bool(w.requires_grad))
            np.testing.assert_allclose(w.numpy(), [1.0, 20.0, 3.0], atol=0.0)

            # P1-6: Deterministic last-occurrence-wins on CPU (including bfloat16)
            for dt in ("float32", "bfloat16"):
                dst = jt.zeros((4,), dtype=dt)
                with jt.no_grad():
                    jt.kernels.indexed_write_(
                        dst,
                        jt.array([1, 2, 1, 2, 1], dtype="int32"),
                        jt.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype="float32").cast(dt),
                    )
                np.testing.assert_allclose(dst.float32().numpy(), [0.0, 5.0, 4.0, 0.0], atol=1e-2)

            # P1-5: Producer failure retires failed fetch so subsequent unrelated sync_all() succeeds
            bad_src = jt.code(
                (2,),
                "float32",
                [],
                cpu_src='LOGf << "intentional fetch producer failure";',
            )
            bad_fh = jt.kernels.fetch_async(bad_src, sync=False)
            with self.assertRaises(RuntimeError):
                bad_fh.synchronize(timeout=5.0)
            ok = jt.array([1.0, 2.0], dtype="float32") + 3.0
            jt.sync_all(True)
            np.testing.assert_allclose(ok.numpy(), [4.0, 5.0], atol=0.0)

            # P0-1: Concurrent reader creation/destruction while _preserve_step_readers runs
            errs = []
            stop = threading.Event()
            shared_dst = jt.zeros((16,), dtype="float32")
            shared_dst.sync()

            def _reader_churn():
                try:
                    with jt.flag_scope(use_cuda=0), jt.no_grad():
                        while not stop.is_set():
                            r = shared_dst + 1.0
                            del r
                except BaseException as exc:
                    errs.append(exc)

            t = threading.Thread(target=_reader_churn, daemon=True)
            t.start()
            try:
                with jt.no_grad():
                    for k in range(40):
                        jt.kernels.indexed_write_(
                            shared_dst,
                            jt.array([k % 16], dtype="int32"),
                            jt.array([float(k)], dtype="float32"),
                        )
            finally:
                stop.set()
                t.join(timeout=5.0)
            self.assertFalse(t.is_alive())
            self.assertEqual(errs, [])



    def test_p1_p2_indexed_write_scalability_autograd_and_fetch_error_persistence(self):
        # P1-1: Contiguous sequential writes > 65536 AND sort-and-segment collision-free path.
        if jt.has_cuda:
            import jittor.backends.cuda.kernels.nn.indexed_write_cuda as iwc

            with jt.flag_scope(use_cuda=1), jt.no_grad():
                n_big = 131072
                dst_big = jt.zeros((n_big,), dtype="float32").sync()
                idx_big = jt.arange(n_big, dtype="int32").sync()
                val_big = (jt.arange(n_big, dtype="float32") + 1.0).sync()
                jt.kernels.indexed_write_(dst_big, idx_big, val_big)
                jt.sync_all(True)
                np.testing.assert_allclose(
                    dst_big.numpy(),
                    np.arange(1, n_big + 1, dtype=np.float32),
                    atol=0.0,
                )

                # Force the large-destination sort+segment path and test adversarial
                # mod-65536 collisions + duplicates + negative + INT64_MIN/INT64_MAX.
                orig_cap = iwc._DIRECT_WINNER_MAX_DST_NUMEL
                try:
                    iwc._DIRECT_WINNER_MAX_DST_NUMEL = 16
                    dst_seg = jt.zeros((200000,), dtype="float32").sync()
                    adv_idx = np.array(
                        [0, 65536, 131072, 65536, -1, -(1 << 63), (1 << 63) - 1, 131072, 0],
                        dtype=np.int64,
                    )
                    adv_val = np.array([1.0, 2.0, 3.0, 22.0, 99.0, 88.0, 77.0, 33.0, 11.0], dtype=np.float32)
                    jt.kernels.indexed_write_(
                        dst_seg,
                        jt.array(adv_idx, dtype="int64").sync(),
                        jt.array(adv_val, dtype="float32").sync(),
                    )
                    jt.sync_all(True)
                    got_seg = dst_seg.numpy()
                    self.assertEqual(float(got_seg[0]), 11.0)
                    self.assertEqual(float(got_seg[65536]), 22.0)
                    self.assertEqual(float(got_seg[131072]), 33.0)
                    self.assertEqual(float(got_seg[1]), 0.0)
                finally:
                    iwc._DIRECT_WINNER_MAX_DST_NUMEL = orig_cap

                # P2-2: Empty CUDA destination with both check_bounds=False and check_bounds=True.
                empty_dst = jt.empty((0,), dtype="float32").sync()
                jt.kernels.indexed_write_(
                    empty_dst,
                    jt.array([0], dtype="int32").sync(),
                    jt.array([1.0], dtype="float32").sync(),
                    check_bounds=False,
                )
                with self.assertRaises(ValueError):
                    jt.kernels.indexed_write_(
                        empty_dst,
                        jt.array([0], dtype="int32").sync(),
                        jt.array([1.0], dtype="float32").sync(),
                        check_bounds=True,
                    )

                # P2-2: Destination aliased by index tensor itself (int32 dst used as indices).
                aliased = jt.array([2, 0, 1, 3], dtype="int32").sync()
                vals_a = jt.array([10, 20, 30, 40], dtype="int32").sync()
                jt.kernels.indexed_write_(aliased, aliased, vals_a)
                jt.sync_all(True)
                np.testing.assert_array_equal(aliased.numpy(), np.array([20, 30, 10, 40], dtype=np.int32))

            # P1-2: Trainable non-leaf destination under jt.no_grad() must preserve autograd graph
            # matching CPU physical storage write!
            for use_cuda in (0, 1):
                with jt.flag_scope(use_cuda=use_cuda):
                    x = jt.array([1.0, 2.0, 3.0], dtype="float32").start_grad()
                    dst = x * 2.0
                    with jt.no_grad():
                        jt.kernels.indexed_write_(
                            dst,
                            jt.array([1], dtype="int32"),
                            jt.array([9.0], dtype="float32"),
                        )
                    np.testing.assert_allclose(dst.numpy(), [2.0, 9.0, 6.0], atol=0.0)
                    gx = jt.grad(dst.sum(), x)
                    np.testing.assert_allclose(gx.numpy(), [2.0, 2.0, 2.0], atol=0.0)

        # P1-3: One-shot native completion conversion exception must persist as terminal failure.
        with jt.flag_scope(use_cuda=0):
            src = jt.array([1.0, 2.0], dtype="float32").sync()
            fh = jt.kernels.fetch_async(src, sync=False)
            fh._ready.clear()
            fh._arrays = None
            fh._error = None
            fh._submitted = True
            fh._has_accelerator = True
            fh._fetch_id = 999999999
            calls = [0]
            orig_complete = getattr(jt.core, "_complete_fetch", None)
            def _boom_once(fid):
                calls[0] += 1
                if calls[0] == 1:
                    raise MemoryError("simulated conversion failure")
                return False
            try:
                jt.core._complete_fetch = _boom_once
                with self.assertRaises(RuntimeError) as cm1:
                    fh.synchronize(timeout=0.5)
                self.assertIsInstance(cm1.exception.__cause__, MemoryError)
                self.assertTrue(fh.query())
                # Second wait MUST re-raise the persisted MemoryError, NOT TimeoutError!
                with self.assertRaises(RuntimeError) as cm2:
                    fh.synchronize(timeout=0.5)
                self.assertIsInstance(cm2.exception.__cause__, MemoryError)
            finally:
                if orig_complete is not None:
                    jt.core._complete_fetch = orig_complete

        # P1-5: Failed overflow flush during registration must retire the newly created fetch.
        with jt.flag_scope(use_cuda=0):
            bad_old = jt.code(
                (1,),
                "float32",
                [],
                cpu_src='LOGf << "intentional overflow flush failure";',
            )
            queued = []
            try:
                queued.append(jt.kernels.fetch_async(bad_old, sync=False))
                base = jt.array([1.0], dtype="float32").sync()
                hit_overflow_err = False
                for k in range(25):
                    # Use lazy (unmaterialized) tensors so fetches stay queued until overflow flush.
                    lazy_val = base + float(k + 1)
                    try:
                        queued.append(jt.kernels.fetch_async(lazy_val, sync=False))
                    except RuntimeError:
                        hit_overflow_err = True
                        break
                self.assertTrue(hit_overflow_err, "expected overflow flush failure to surface")
            finally:
                for h in queued:
                    h._retire_own()
            # Subsequent clean sync_all must succeed without orphan fetches remaining.
            ok = jt.array([3.0, 4.0], dtype="float32") + 1.0
            jt.sync_all(True)
            np.testing.assert_allclose(ok.numpy(), [4.0, 5.0], atol=0.0)

        # P2-2: Concurrent query() and result() on the same AsyncHostFetch handle.
        if jt.has_cuda:
            with jt.flag_scope(use_cuda=1):
                big = (jt.arange(4096, dtype="float32") * 0.5).sync()
                fh_conc = jt.kernels.fetch_async(big, sync=True)
                thread_errs = []
                def _poller():
                    try:
                        for _ in range(20):
                            fh_conc.query()
                        res = fh_conc.result(timeout=10.0)
                        np.testing.assert_allclose(res, np.arange(4096, dtype=np.float32) * 0.5)
                    except BaseException as exc:
                        thread_errs.append(exc)
                ts = [threading.Thread(target=_poller) for _ in range(4)]
                for t in ts:
                    t.start()
                for t in ts:
                    t.join(timeout=15.0)
                    self.assertFalse(t.is_alive())
                self.assertEqual(thread_errs, [])

    def test_nonblocking_query_and_zero_timeout_never_block_during_slow_submission(self):
        """R2-P1-1: query() and synchronize(timeout=0) must return immediately while another thread submits."""
        import threading
        import time

        a = (jt.arange(16, dtype="float32") + 1.0) * 2.0
        handle = jt.kernels.fetch_async(a, sync=False)
        entered = threading.Event()
        release = threading.Event()
        orig_sync = jt.sync

        def slow_sync(vars_list, *args, **kwargs):
            entered.set()
            release.wait(timeout=5.0)
            return orig_sync(vars_list, *args, **kwargs)

        submit_err = []
        def submit_worker():
            try:
                handle.synchronize(timeout=5.0)
            except BaseException as exc:
                submit_err.append(exc)

        jt.sync = slow_sync
        try:
            t = threading.Thread(target=submit_worker)
            t.start()
            assert entered.wait(timeout=2.0), "submit thread did not enter jt.sync"

            t0 = time.monotonic()
            assert handle.query() is False
            dt_q = time.monotonic() - t0
            assert dt_q < 0.05, f"query() blocked during submission ({dt_q:.3f}s)"

            t1 = time.monotonic()
            with self.assertRaises(TimeoutError):
                handle.synchronize(timeout=0.0)
            dt_s = time.monotonic() - t1
            assert dt_s < 0.05, f"synchronize(timeout=0) blocked during submission ({dt_s:.3f}s)"
        finally:
            release.set()
            jt.sync = orig_sync
            t.join(timeout=10.0)
            assert not t.is_alive()
        assert not submit_err, f"submit worker failed: {submit_err!r}"
        np.testing.assert_allclose(handle.result(), (np.arange(16, dtype=np.float32) + 1.0) * 2.0)

    def test_lazy_handle_submission_contention_all_workers_terminate(self):
        """R2-P2-2: Multiple threads contending on a lazy unsubmitted handle all converge and terminate."""
        import threading

        x = (jt.arange(32, dtype="float32") + 3.0) * 1.5
        handle = jt.kernels.fetch_async(x, sync=False)
        barrier = threading.Barrier(4)
        results = [None] * 4
        errs = []

        def worker(idx):
            try:
                barrier.wait()
                if idx == 0:
                    handle.query()
                results[idx] = handle.result(timeout=10.0)
            except BaseException as exc:
                errs.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            assert not t.is_alive(), "lazy contention worker hung"
        assert not errs, f"lazy contention errors: {errs!r}"
        expected = (np.arange(32, dtype=np.float32) + 3.0) * 1.5
        for res in results:
            np.testing.assert_allclose(res, expected)


    def test_external_sync_all_records_fetch_completion_error_for_later_poll(self):
        """R2-P1-2: Completion error raised during external jt.sync_all() is recorded and delivered on _complete_fetch."""
        if not jt.has_cuda:
            self.skipTest("CUDA required")
        with jt.flag_scope(use_cuda=1):
            x = (jt.arange(8, dtype="float32") + 1.0)
            def failing_cb(arr):
                raise RuntimeError("injected-external-fetch-error")
            jt.fetch(x, failing_cb)
            try:
                fid = int(jt.core._latest_fetch_id())
                self.assertGreater(fid, 0)
                with self.assertRaisesRegex(RuntimeError, "injected-external-fetch-error"):
                    jt.sync_all(True)
                with self.assertRaisesRegex(RuntimeError, "injected-external-fetch-error"):
                    jt.core._complete_fetch(fid)
                # Recorded error is consumed once; subsequent poll must not re-raise or hang.
                self.assertFalse(jt.core._complete_fetch(fid))
            finally:
                try:
                    jt.sync_all(True)
                except RuntimeError:
                    pass
            # Subsequent unrelated sync_all must remain clean
            jt.sync_all(True)

    def test_external_cpu_sync_all_failure_surfaces_on_repeated_handle_waits(self):
        """R3-P1-1 & R3-P2-1: External CPU sync_all failure records exact error and unblocks repeated handle waits."""
        with jt.flag_scope(use_cuda=0):
            # 1) Direct jt.fetch CPU callback failure via external jt.sync_all() preserves exact message
            x = jt.arange(8, dtype="float32") + 2.0
            def failing_cpu_cb(arr):
                raise RuntimeError("injected-external-cpu-fetch-error")
            jt.fetch(x, failing_cpu_cb)
            try:
                fid = int(jt.core._latest_fetch_id())
                self.assertGreater(fid, 0)
                with self.assertRaisesRegex(RuntimeError, "injected-external-cpu-fetch-error"):
                    jt.sync_all(True)
                with self.assertRaisesRegex(RuntimeError, "injected-external-cpu-fetch-error"):
                    jt.core._complete_fetch(fid)
                self.assertFalse(jt.core._complete_fetch(fid))
            finally:
                try:
                    jt.sync_all(True)
                except RuntimeError:
                    pass

            # 2) AsyncHostFetch lazy CPU handle stranded by external conversion failure reports failure consistently
            y = jt.arange(8, dtype="float32") + 5.0
            handle = jt.kernels.fetch_async(y, sync=False)
            # Simulate a native conversion/post-retire failure for this handle's fetch_id
            # by forcing its underlying CPU FetchOp callback to raise during external sync_all.
            y2 = jt.arange(8, dtype="float32") + 9.0
            def fail_cb2(arr):
                raise RuntimeError("cpu-handle-external-boom")
            jt.fetch(y2, fail_cb2)
            fid2 = int(jt.core._latest_fetch_id())
            with self.assertRaisesRegex(RuntimeError, "cpu-handle-external-boom"):
                jt.sync_all(True)
            # Create a fresh lazy handle wired to fid2 (modeling pre-callback native failure where _complete never ran)
            h_fail = jt.kernels.fetch_async(jt.arange(4, dtype="float32"), sync=False)
            h_fail._retire_own()
            h_fail._fetch_id = fid2
            h_fail._submitted = False
            self.assertTrue(h_fail.query())
            for _ in range(3):
                with self.assertRaises(RuntimeError) as ctx:
                    h_fail.synchronize(timeout=1.0)
                self.assertIn("cpu-handle-external-boom", str(ctx.exception.__cause__))
                with self.assertRaises(RuntimeError) as ctx2:
                    h_fail.result(timeout=1.0)
                self.assertIn("cpu-handle-external-boom", str(ctx2.exception.__cause__))
            # Original clean handle still completes normally
            np.testing.assert_allclose(handle.result(timeout=5.0), np.arange(8, dtype=np.float32) + 5.0)

if __name__ == "__main__":
    unittest.main()
