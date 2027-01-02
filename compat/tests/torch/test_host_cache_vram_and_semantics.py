"""Regression tests for host_cache VRAM eviction, where clone isolation, and scalar math."""

import ctypes
import gc
import unittest
import weakref

import jittor as jt
import numpy as np
import torch
import torch.nn.functional as F
from jittor._runtime import host_cache

_HAS_CUDA = torch.cuda.is_available() and bool(getattr(jt.compiler, "is_cuda", False))


class _ReentrantOwner:
    __slots__ = ("_callback",)

    def __init__(self, callback):
        self._callback = callback

    def __del__(self):
        self._callback()


class TestHostCacheVramAndSemantics(unittest.TestCase):
    def test_host_scalar_helpers_and_reentrant_eviction_cpu(self):
        self.assertEqual(host_cache._wrap_host_scalar(2, "bool"), True)
        self.assertEqual(host_cache._wrap_host_scalar(0, "bool"), False)
        self.assertEqual(host_cache._wrap_host_scalar((1 << 31), "int32"), -(1 << 31))
        self.assertEqual(host_cache._wrap_host_scalar(-(1 << 31) - 1, "int32"), (1 << 31) - 1)
        self.assertEqual(host_cache._wrap_host_scalar((1 << 63), "int64"), -(1 << 63))
        self.assertEqual(host_cache._wrap_host_scalar(-(1 << 63) - 1, "int64"), (1 << 63) - 1)

        self.assertEqual(host_cache._eval_host_binary_val("add", True, True, "bool"), (True, True))
        self.assertEqual(host_cache._eval_host_binary_val("add", True, 1, "int64"), (True, 2))
        self.assertEqual(
            host_cache._eval_host_binary_val("add", (1 << 31) - 1, 1, "int32"),
            (True, -(1 << 31)),
        )
        self.assertEqual(
            host_cache._eval_host_binary_val("sub", -(1 << 31), 1, "int32"),
            (True, (1 << 31) - 1),
        )
        self.assertEqual(host_cache._eval_host_binary_val("sub", True, True, "bool"), (False, None))

        # Raw jt.Var cannot be weak-referenced; _set_host_tag uses _TagLifetime guard.
        host_cache._clear_host_tags()
        raw = jt.array(np.array(7, dtype=np.int64))
        ver = raw._host_cache_version()
        host_cache._set_host_tag(raw, ("val", raw.var_ptr, ver, 7))
        key = id(raw)
        self.assertIn(key, host_cache._HOST_TAGS)
        del raw
        gc.collect()
        self.assertNotIn(key, host_cache._HOST_TAGS)

        # Reentrant registration during _clear_host_tags() must never orphan its entry.
        host_cache._clear_host_tags()
        reentrant_holder = []

        def _on_clear():
            t = torch.tensor(11, dtype=torch.int64, device="cpu")
            host_cache._set_host_tag(t, ("val", t.var_ptr, t._host_cache_version(), 11))
            reentrant_holder.append(t)

        anchor = torch.tensor(3, dtype=torch.int64, device="cpu")
        host_cache._set_host_tag(
            anchor,
            ("elem", _ReentrantOwner(_on_clear), 0, anchor.var_ptr, anchor._host_cache_version()),
        )
        host_cache._clear_host_tags()
        self.assertEqual(len(reentrant_holder), 1)
        self.assertEqual(len(host_cache._HOST_TAGS), 1)
        del anchor
        reentrant_holder.clear()
        gc.collect()
        self.assertEqual(len(host_cache._HOST_TAGS), 0)

    @unittest.skipUnless(_HAS_CUDA, "CUDA required")
    def test_try_host_where_returns_independent_clones_and_handles_empty_nnz(self):
        with torch.no_grad():
            sel = torch.tensor(
                [[0, 1], [1, 2], [2, 0], [0, 2]], device="cuda", dtype=torch.int64
            )
            oh = F.one_hot(sel, num_classes=4)
            mask = oh.permute(2, 1, 0)

            # First lookup populates _jt_host_where_3d; second lookup hits cache.
            a0, a1 = torch.where(mask[0])
            b0, b1 = torch.where(mask[0])
            self.assertIsNot(a0, b0)
            self.assertIsNot(a1, b1)
            expected0 = a0.cpu().numpy().copy()
            expected1 = a1.cpu().numpy().copy()
            entry = getattr(oh, "_jt_host_where_3d", None)
            self.assertIsNotNone(entry)
            packed_cuda, packed_ver = entry[7], entry[8]

            # Mutating returned tensors must not alias other results or cached storage.
            a0.add_(99)
            a1.zero_()
            np.testing.assert_array_equal(b0.cpu().numpy(), expected0)
            np.testing.assert_array_equal(b1.cpu().numpy(), expected1)
            self.assertEqual(packed_cuda._host_cache_version(), packed_ver)

            c0, c1 = torch.where(mask[0])
            np.testing.assert_array_equal(c0.cpu().numpy(), expected0)
            np.testing.assert_array_equal(c1.cpu().numpy(), expected1)

            # Empty bucket (bucket 3) and all-zero 3D tensor (nnz == 0).
            e0, e1 = torch.where(mask[3])
            f0, f1 = torch.where(mask[3])
            self.assertIsNot(e0, f0)
            self.assertEqual(tuple(e0.shape), (0,))
            self.assertEqual(tuple(f0.shape), (0,))

            zero_oh = torch.zeros((3, 2, 4), device="cuda", dtype=torch.int64)
            zero_mask = zero_oh.permute(2, 1, 0)
            z0, z1 = torch.where(zero_mask[0])
            z2, z3 = torch.where(zero_mask[0])
            self.assertIsNot(z0, z2)
            self.assertEqual(tuple(z0.shape), (0,))
            self.assertEqual(tuple(z1.shape), (0,))
            self.assertEqual(tuple(z2.shape), (0,))

    @unittest.skipUnless(_HAS_CUDA, "CUDA required")
    def test_host_scalar_lazy_and_eager_bool_int_overflow_and_frontend_type(self):
        with torch.no_grad():
            # 1. bool + True: lazy expr and eager path both produce True (bool) and torch.Tensor.
            b_t = torch.tensor([True, True, False], device="cuda", dtype=torch.bool)
            b_elems = list(b_t)
            lazy_bt = b_elems[0] + True
            lazy_val = lazy_bt.item()
            eager_bt = b_elems[1] + True
            eager_val = eager_bt.item()
            eager_bf = b_elems[2] + False
            gt_bt = (torch.tensor(True, device="cuda", dtype=torch.bool) + True).item()
            self.assertIsInstance(eager_bt, torch.Tensor)
            self.assertEqual(str(eager_bt.dtype), "torch.bool")
            self.assertIs(lazy_val, True)
            self.assertIs(eager_val, True)
            self.assertIs(eager_bf.item(), False)
            self.assertEqual(lazy_val, gt_bt)
            self.assertEqual(eager_val, gt_bt)

            # 2. bool + 1 (Python int): promotes to torch.int64, both lazy and eager -> 2.
            b2 = torch.tensor([True, True], device="cuda", dtype=torch.bool)
            b2_elems = list(b2)
            lazy_bi = b2_elems[0] + 1
            lazy_bi_val = lazy_bi.item()
            eager_bi = b2_elems[1] + 1
            eager_bi_val = eager_bi.item()
            self.assertIsInstance(eager_bi, torch.Tensor)
            self.assertEqual(str(eager_bi.dtype), "torch.int64")
            self.assertEqual(lazy_bi_val, 2)
            self.assertEqual(eager_bi_val, 2)

            # 3. int32 wraparound: 2147483647 + 1 == -2147483648 in both lazy and eager paths.
            i32 = torch.tensor([2147483647, 2147483647], device="cuda", dtype=torch.int32)
            i32_elems = list(i32)
            lazy_i32 = i32_elems[0] + 1
            lazy_i32_val = lazy_i32.item()
            eager_i32 = i32_elems[1] + 1
            eager_i32_val = eager_i32.item()
            gt_i32 = (torch.tensor(2147483647, device="cuda", dtype=torch.int32) + 1).item()
            self.assertIsInstance(eager_i32, torch.Tensor)
            self.assertEqual(str(eager_i32.dtype), "torch.int32")
            self.assertEqual(lazy_i32_val, -2147483648)
            self.assertEqual(eager_i32_val, -2147483648)
            self.assertEqual(gt_i32, -2147483648)
            self.assertEqual(
                host_cache.read_host_scalar(eager_i32, allow_sync=False), (True, -2147483648)
            )

            # 4. int64 wraparound: (2^63 - 1) + 1 == -2^63 in both lazy and eager paths.
            i64_max = (1 << 63) - 1
            i64 = torch.tensor([i64_max, i64_max], device="cuda", dtype=torch.int64)
            i64_elems = list(i64)
            lazy_i64 = i64_elems[0] + 1
            lazy_i64_val = lazy_i64.item()
            eager_i64 = i64_elems[1] + 1
            eager_i64_val = eager_i64.item()
            self.assertIsInstance(eager_i64, torch.Tensor)
            self.assertEqual(str(eager_i64.dtype), "torch.int64")
            self.assertEqual(lazy_i64_val, -(1 << 63))
            self.assertEqual(eager_i64_val, -(1 << 63))

            # 5. Eager eq preserves torch.Tensor frontend and torch.bool dtype.
            eq_eager = i64_elems[1] == i64_max
            self.assertIsInstance(eq_eager, torch.Tensor)
            self.assertEqual(str(eq_eager.dtype), "torch.bool")
            self.assertIs(eq_eager.item(), True)

            # 6. Out-of-range Python ints decline host caching consistently on both cold & warm paths.
            i32_oob = torch.tensor([1, 1], device="cuda", dtype=torch.int32)
            oob_elems = list(i32_oob)
            for op in ("eq", "add", "sub"):
                self.assertIsNone(host_cache._host_binary_eligible_dtype(op, oob_elems[0], (1 << 32) + 1))
                self.assertIsNone(host_cache._host_binary_eligible_dtype(op, oob_elems[0], 1 << 40))
                self.assertIsNone(host_cache._host_binary_eligible_dtype(op, oob_elems[0], 1 << 65))
            self.assertIsNone(host_cache._host_binary_eligible_dtype("eq", i64_elems[0], 1 << 65))
            # Cold vs warm int32 + (1 << 40) match ground truth.
            cold_oob = oob_elems[0] + (1 << 40)
            self.assertNotIn(id(cold_oob), host_cache._HOST_TAGS)
            _ = oob_elems[0].item()  # prime snapshot
            warm_oob = oob_elems[1] + (1 << 40)
            gt_oob = torch.tensor(1, device="cuda", dtype=torch.int32) + (1 << 40)
            self.assertEqual(cold_oob.item(), gt_oob.item())
            self.assertEqual(warm_oob.item(), gt_oob.item())

            # 7. Mixed boolean subtraction is excluded for all operand orders.
            for lhs, rhs in (
                (b_elems[0], b_elems[1]),
                (b_elems[0], True),
                (b_elems[0], 1),
                (1, b_elems[0]),
                (i32_elems[0], True),
                (True, i32_elems[0]),
                (i64_elems[0], b_elems[0]),
                (b_elems[0], i64_elems[0]),
            ):
                self.assertIsNone(host_cache._host_binary_eligible_dtype("sub", lhs, rhs))

    @unittest.skipUnless(_HAS_CUDA, "CUDA required")
    def test_host_tags_weakref_eviction_releases_gpu_parent_and_operands(self):
        host_cache._clear_host_tags()
        with torch.no_grad():
            parent = torch.arange(64, device="cuda", dtype=torch.int64)
            parent.sync()
            parent_ref = weakref.ref(parent)

            # Retain all yielded elements, drop them + parent without reading -> immediate eviction.
            elems = list(parent)
            self.assertGreaterEqual(len(host_cache._HOST_TAGS), 64)
            del elems, parent
            gc.collect()
            self.assertIsNone(parent_ref())
            self.assertEqual(len(host_cache._HOST_TAGS), 0)

            # Live lazy "expr" holds weak refs to operands: dropping elem & parent
            # frees their Python wrappers BEFORE derived is read or deleted.
            parent2 = torch.arange(32, device="cuda", dtype=torch.int64)
            parent2.sync()
            p2_ref = weakref.ref(parent2)
            e0 = list(parent2)[0]
            e0_ref = weakref.ref(e0)
            derived = e0 + 5
            self.assertIn(id(derived), host_cache._HOST_TAGS)
            self.assertEqual(host_cache._HOST_TAGS[id(derived)][1][0], "expr")
            del e0, parent2
            gc.collect()
            self.assertIsNone(e0_ref())
            self.assertIsNone(p2_ref())
            self.assertEqual(derived.item(), 5)
            del derived
            gc.collect()
            self.assertEqual(len(host_cache._HOST_TAGS), 0)

    @unittest.skipUnless(_HAS_CUDA, "CUDA required")
    def test_externally_visible_storage_escape_invalidates_warm_caches(self):
        with torch.no_grad():
            sel = torch.tensor([[0, 1], [1, 2], [2, 0]], device="cuda", dtype=torch.int64)
            oh = F.one_hot(sel, num_classes=4)
            oh.sync()
            mask = oh.permute(2, 1, 0)

            # 1. Warm both _jt_host_where_3d and _HOST_SNAP_NP first.
            r0_before, r1_before = torch.where(mask[0])
            self.assertIsNotNone(getattr(oh, "_jt_host_where_3d", None))
            self.assertIn(oh.var_ptr, host_cache._HOST_SNAP_NP)

            # 2. Export storage via DLPack so _host_cache_version() becomes empty.
            cap = jt.to_dlpack(oh)
            self.assertFalse(oh._host_cache_version())

            # 3. Mutate the exported GPU buffer directly via libcudart (true external write
            # bypassing Jittor storage version counters) and verify warm caches are bypassed.
            cudart = None
            for lib in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0"):
                try:
                    cudart = ctypes.CDLL(lib)
                    break
                except OSError:
                    continue
            self.assertIsNotNone(cudart)
            cudart.cudaMemcpy.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
            ]
            cudart.cudaMemcpy.restype = ctypes.c_int
            new_arr = np.zeros(tuple(oh.shape), dtype=np.int64)
            new_arr[1, 1, 0] = 1
            rc = cudart.cudaMemcpy(
                ctypes.c_void_p(int(oh.data_ptr())),
                ctypes.c_void_p(int(new_arr.ctypes.data)),
                new_arr.nbytes,
                1,  # cudaMemcpyHostToDevice
            )
            self.assertEqual(rc, 0)

            r0_after, r1_after = torch.where(mask[0])
            np.testing.assert_array_equal(r0_after.cpu().numpy(), np.array([1], dtype=np.int64))
            np.testing.assert_array_equal(r1_after.cpu().numpy(), np.array([1], dtype=np.int64))
            # _HOST_SNAP_NP must never store an empty-version entry.
            snap = host_cache._HOST_SNAP_NP.get(oh.var_ptr)
            if snap is not None:
                self.assertTrue(snap[0])
            del cap

            # 4. Pre-exported base never creates _jt_host_where_3d.
            oh2 = F.one_hot(sel, num_classes=4)
            oh2.sync()
            _cap2 = jt.to_dlpack(oh2)
            self.assertFalse(oh2._host_cache_version())
            mask2 = oh2.permute(2, 1, 0)
            _ = torch.where(mask2[0])
            self.assertIsNone(getattr(oh2, "_jt_host_where_3d", None))
            del _cap2

    @unittest.skipUnless(_HAS_CUDA, "CUDA required")
    def test_host_cache_and_step_capture_use_raw_fetch_sync_under_torch_shim(self):
        from jittor._runtime import step_capture

        with torch.no_grad():
            # 1. Indexing CPU & CUDA tensors with unprimed CUDA iteration scalars
            # (e.g. diffusers schedulers doing `self.alphas_cumprod[t]` for `t in timesteps`).
            alphas_cpu = torch.linspace(0.1, 0.9, 100, device="cpu")
            alphas_cuda = alphas_cpu.cuda()
            timesteps = torch.tensor([10, 25, 99], device="cuda", dtype=torch.int64)
            got_cpu = [float(alphas_cpu[t].item()) for t in timesteps]
            got_cuda = [float(alphas_cuda[t].item()) for t in timesteps]
            expected = [float(alphas_cpu[i].item()) for i in (10, 25, 99)]
            np.testing.assert_allclose(got_cpu, expected, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(got_cuda, expected, rtol=1e-6, atol=1e-6)

            # 2. Slicing with unprimed CUDA iteration scalars.
            arr = torch.arange(20, device="cuda", dtype=torch.int64)
            bounds = torch.tensor([3, 11], device="cuda", dtype=torch.int64)
            s_idx, e_idx = list(bounds)
            np.testing.assert_array_equal(arr[s_idx:e_idx].cpu().numpy(), np.arange(3, 11))

            # 3. Direct host_cache helpers outside _internal_numpy_export_scope().
            sel = torch.tensor([[0, 1], [1, 2]], device="cuda", dtype=torch.int64)
            oh = F.one_hot(sel, num_classes=3)
            w0, w1 = host_cache.try_host_where(oh.permute(2, 1, 0)[0])
            np.testing.assert_array_equal(w0.cpu().numpy(), np.array([0], dtype=np.int64))
            np.testing.assert_array_equal(w1.cpu().numpy(), np.array([0], dtype=np.int64))

            b = torch.tensor([True, False, True], device="cuda", dtype=torch.bool)
            nz = host_cache.try_host_nonzero_1d_bool(b)
            np.testing.assert_array_equal(nz.cpu().numpy(), np.array([[0], [2]], dtype=np.int64))

            # 4. step_capture._scalar_guards_unchanged on a CUDA tensor.
            src = torch.tensor([42], device="cuda", dtype=torch.int64)
            src.sync()
            cap = type("_Cap", (), {
                "scalar_guards": {
                    id(src): (src, src._saved_storage_version(), src.fetch_sync().tobytes()),
                }
            })()
            self.assertTrue(step_capture._scalar_guards_unchanged(cap))
            src.fill_(99)
            src.sync()
            self.assertFalse(step_capture._scalar_guards_unchanged(cap))


if __name__ == "__main__":
    unittest.main()
