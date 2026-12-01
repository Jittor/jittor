"""Regression tests for Wave 48D SFRLAllocator intrusive tree & eager runtime dispatch."""

import gc
import unittest

import numpy as np

import jittor as jt
import torch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for Wave 48D allocator/eager tests")
class TestWave48AllocChurn(unittest.TestCase):
    def setUp(self):
        self._cuda_scope = jt.flag_scope(use_cuda=1)
        self._cuda_scope.__enter__()
        torch.cuda.synchronize()
        gc.collect()

    def tearDown(self):
        torch.cuda.synchronize()
        gc.collect()
        self._cuda_scope.__exit__(None, None, None)

    def test_sfrl_split_merge_reuse_and_memory_stats_parity(self):
        """Exercise intrusive RB-tree split/merge across small and large pools."""
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base_live = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.reset_accumulated_memory_stats()

        # Mix small-pool (<=1 MiB) and large-pool (>1 MiB) sizes across several cycles.
        sizes = (1024, 32768, 131072, 524288, 2097152, 4194304)
        with torch.no_grad():
            # Warm one cycle so segments are cached in the pool.
            warm = [torch.empty((n,), device="cuda", dtype=torch.float32) for n in sizes]
            del warm
            gc.collect()
            torch.cuda.synchronize()

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.reset_accumulated_memory_stats()
            seg_before = torch.cuda.memory_stats()["segment.all.current"]

            # Allocate and free in forward, reverse, and interleaved orders.
            for order in (
                (0, 1, 2, 3, 4, 5),
                (5, 4, 3, 2, 1, 0),
                (2, 0, 4, 1, 5, 3),
                (3, 5, 1, 4, 0, 2),
            ):
                bufs = [torch.empty((n,), device="cuda", dtype=torch.float32) for n in sizes]
                expected_live_bytes = sum(((n * 4 + 511) // 512) * 512 for n in sizes)
                self.assertGreaterEqual(
                    torch.cuda.memory_allocated() - base_live, expected_live_bytes
                )
                for idx in order:
                    bufs[idx] = None
                del bufs
                gc.collect()

            torch.cuda.synchronize()
            stats = torch.cuda.memory_stats()
            self.assertEqual(torch.cuda.memory_allocated(), base_live)
            self.assertEqual(stats["allocation.all.allocated"], stats["allocation.all.freed"])
            self.assertGreaterEqual(stats["allocation.all.allocated"], len(sizes) * 4)
            # Steady-state reuse should not allocate new underlying segments.
            self.assertEqual(stats["segment.all.allocated"], 0)
            self.assertEqual(stats["segment.all.current"], seg_before)
            self.assertGreaterEqual(
                torch.cuda.max_memory_allocated() - base_live,
                sum(n * 4 for n in sizes),
            )

        # Verify empty_cache releases cached segments cleanly without leaking live bytes.
        torch.cuda.empty_cache()
        self.assertEqual(torch.cuda.memory_allocated(), base_live)

    def test_rt_alloc_churn_parity_and_real_allocation_contract(self):
        """Verify rt_alloc_churn numerical parity, materialized live[-1], and peak VRAM."""
        rng = np.random.default_rng(1234)
        sizes = (32768, 131072, 524288, 2097152, 8388608)
        src_np = rng.standard_normal((max(sizes),)).astype(np.float32)
        src = torch.tensor(src_np, device="cuda")
        src.sync()
        torch.cuda.synchronize()

        base_live = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.reset_accumulated_memory_stats()

        with torch.no_grad():
            acc = torch.zeros((1,), device="cuda", dtype=torch.float32)
            ref_acc = np.zeros((1,), dtype=np.float32)
            for _ in range(4):
                live = []
                for n in sizes:
                    buf = torch.empty((n,), device="cuda", dtype=torch.float32)
                    buf.copy_(src[:n])
                    live.append(buf * 1.001 + 0.5)
                mv = live[-1].mean()
                # live[-1] must be genuinely materialized on GPU with exact computed values.
                self.assertTrue(live[-1].is_finished)
                self.assertTrue(mv.is_finished)
                acc = acc + mv
                self.assertTrue(acc.is_finished)
                ref_last = src_np[: sizes[-1]] * np.float32(1.001) + np.float32(0.5)
                ref_acc = ref_acc + np.float32(ref_last.mean())
                if _ == 0:
                    np.testing.assert_allclose(
                        live[-1][:128].cpu().numpy(), ref_last[:128], rtol=1e-6, atol=1e-6
                    )
                    np.testing.assert_allclose(
                        live[-1][-128:].cpu().numpy(), ref_last[-128:], rtol=1e-6, atol=1e-6
                    )
                del live

            torch.cuda.synchronize()
            np.testing.assert_allclose(acc.cpu().numpy(), ref_acc, rtol=1e-4, atol=1e-4)

        peak_delta = torch.cuda.max_memory_allocated() - base_live
        # Must simultaneously allocate all 5 bufs + materialized live[-1] (>= 74 MiB).
        expected_min_peak = (sum(sizes) + sizes[-1]) * 4
        self.assertGreaterEqual(peak_delta, expected_min_peak)
        del acc, src
        gc.collect()

    def test_eager_mean_finished_and_affine_chains_parity(self):
        """Verify fast NVRTC mean for finished tensors and 1-op/2-op affine chains."""
        rng = np.random.default_rng(2026)

        with torch.no_grad():
            # Various sizes: 1, unaligned tail (3, 17, 1027), single block (1024), multi-block (1M)
            for shape in ((1,), (3,), (17,), (1024,), (1027,), (16, 32, 64), (1048576,)):
                arr = rng.standard_normal(shape).astype(np.float32)
                x = torch.tensor(arr, device="cuda")
                self.assertEqual(x.dtype, torch.float32)
                x.sync()
                m = x.mean()
                self.assertEqual(tuple(m.shape), ())
                self.assertTrue(m.is_finished)
                np.testing.assert_allclose(
                    float(m.item()), float(arr.mean(dtype=np.float64)), rtol=1e-5, atol=1e-5
                )

            # All 7 affine modes (1-op and 2-op) on both small (tail) and large tensors
            for n in (13, 1024, 131075):
                arr = rng.standard_normal((n,)).astype(np.float32)
                x = torch.tensor(arr, device="cuda")
                x.sync()
                cases = [
                    (lambda t: t * 1.001 + 0.5, arr * np.float32(1.001) + np.float32(0.5)),
                    (lambda t: 0.5 + t * 1.001, np.float32(0.5) + arr * np.float32(1.001)),
                    (lambda t: t * 1.001 - 0.5, arr * np.float32(1.001) - np.float32(0.5)),
                    (lambda t: 0.5 - t * 1.001, np.float32(0.5) - arr * np.float32(1.001)),
                    (lambda t: t * 2.25, arr * np.float32(2.25)),
                    (lambda t: 2.25 * t, np.float32(2.25) * arr),
                    (lambda t: t + 1.5, arr + np.float32(1.5)),
                    (lambda t: t - 1.5, arr - np.float32(1.5)),
                    (lambda t: 1.5 - t, np.float32(1.5) - arr),
                ]
                for fn, ref in cases:
                    y = fn(x)
                    m = y.mean()
                    self.assertEqual(tuple(m.shape), ())
                    np.testing.assert_allclose(
                        float(m.item()), float(ref.mean(dtype=np.float64)), rtol=1e-5, atol=1e-5
                    )
                    np.testing.assert_allclose(y.cpu().numpy(), ref, rtol=1e-6, atol=1e-6)

            # Shared consumer must NOT be corrupted when y.mean() runs
            arr = rng.standard_normal((4096,)).astype(np.float32)
            x = torch.tensor(arr, device="cuda")
            x.sync()
            y = x * 1.5 + 0.25
            z = y + 3.0
            m = y.mean()
            ref_y = arr * np.float32(1.5) + np.float32(0.25)
            np.testing.assert_allclose(float(m.item()), float(ref_y.mean()), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(z.cpu().numpy(), ref_y + np.float32(3.0), rtol=1e-6, atol=1e-6)

            # Non-contiguous view and dim/keepdim/dtype fallbacks
            mat_np = rng.standard_normal((16, 32)).astype(np.float32)
            mat = torch.tensor(mat_np, device="cuda")
            mat.sync()
            np.testing.assert_allclose(
                float(mat[:, ::2].mean().item()), float(mat_np[:, ::2].mean()), rtol=1e-5, atol=1e-5
            )
            np.testing.assert_allclose(
                mat.mean(dim=1, keepdim=True).cpu().numpy(),
                mat_np.mean(axis=1, keepdims=True),
                rtol=1e-5,
                atol=1e-5,
            )

    def test_mean_autograd_and_scalar_broadcast_accumulation(self):
        """Ensure autograd mean and (1,) + () / () + (1,) scalar binary ops stay exact."""
        rng = np.random.default_rng(77)
        arr = rng.standard_normal((256,)).astype(np.float32)
        x = torch.tensor(arr, device="cuda", requires_grad=True)
        loss = (x * 2.0 + 0.5).mean()
        loss.backward()
        np.testing.assert_allclose(
            x.grad.cpu().numpy(), np.full((256,), 2.0 / 256.0, dtype=np.float32), rtol=1e-6, atol=1e-6
        )

        with torch.no_grad():
            t = torch.tensor(arr, device="cuda")
            t.sync()
            mv = t.mean()
            r1 = torch.zeros((1,), device="cuda", dtype=torch.float32) + mv
            r2 = mv + torch.ones((1,), device="cuda", dtype=torch.float32)
            r3 = torch.full((1,), 2.5, device="cuda", dtype=torch.float32) - mv
            r4 = mv - torch.full((1,), 2.5, device="cuda", dtype=torch.float32)
            self.assertEqual(tuple(r1.shape), (1,))
            self.assertEqual(tuple(r2.shape), (1,))
            self.assertEqual(tuple(r3.shape), (1,))
            self.assertEqual(tuple(r4.shape), (1,))
            ref_m = float(arr.mean(dtype=np.float64))
            np.testing.assert_allclose(r1.cpu().numpy(), [ref_m], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(r2.cpu().numpy(), [1.0 + ref_m], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(r3.cpu().numpy(), [2.5 - ref_m], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(r4.cpu().numpy(), [ref_m - 2.5], rtol=1e-5, atol=1e-5)

            # Fast copy with unaligned slice offset and _version tracking
            buf = torch.empty((4096,), device="cuda", dtype=torch.float32)
            src = torch.tensor(rng.standard_normal((5000,)).astype(np.float32), device="cuda")
            src.sync()
            buf.copy_(src[37:4133])
            self.assertEqual(buf._version, 1)
            np.testing.assert_allclose(buf.cpu().numpy(), src[37:4133].cpu().numpy(), rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
