"""Regression tests for materialized .data aliases, narrow slices, inplace ops, streams, and NVTX."""
import numpy as np
import pytest
import torch

from _helpers.device_types import instantiate_device_type_tests


def _torch_dev(device):
    return "cuda" if device == "rocm" else device


class _Scale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(w)
        return x * w

    @staticmethod
    def backward(ctx, dy):
        w, = ctx.saved_tensors
        return dy * w, None


def _saved_weight(device):
    import jittor as jt

    device = _torch_dev(device)
    x = torch.tensor([1., 2.], device=device, requires_grad=True)
    w = torch.tensor([3., 4.], device=device)
    loss = _Scale.apply(x, w).sum()
    assert loss.item() == 11.
    jt.sync_all(True)  # A pending forward reader would block the CUDA fast path.
    return loss, x, w


class TestFastInplaceViewsAndStreams:
    def test_data_copy_invalidates_iteration_cache(self, device):
        import jittor as jt
        from jittor._runtime.host_cache import _get_parent_snap_list

        device = _torch_dev(device)

        for method in ("copy_", "_copy_into"):
            with self.subTest(method=method), torch.no_grad():
                w = torch.tensor([3, 4], device=device, dtype=torch.int64)
                src = torch.tensor([7, 9], device=device, dtype=torch.int64)
                back = torch.tensor([11, 13], device=device, dtype=torch.int64)
                jt.sync_all(True)
                r = w.data
                for dst, reader, values, old, new in (
                    (w, r, src, [3, 4], [7, 9]),
                    (r, w, back, [7, 9], [11, 13]),
                ):
                    before = reader._saved_storage_version()
                    version = dst._saved_storage_version()[-1]
                    held = list(reader)
                    assert [v.item() for v in held] == old
                    # CPU iteration bypasses the accelerator cache. Exercise
                    # its snapshot guard explicitly on both devices.
                    _get_parent_snap_list(reader, allow_sync=True)
                    jt.sync_all(True)
                    getattr(dst, method)(values)
                    jt.sync_all(True)
                    assert reader._saved_storage_version() == before
                    assert dst._saved_storage_version()[-1] == version + 1
                    assert _get_parent_snap_list(reader, allow_sync=False) is None
                    assert [v.item() for v in reader] == new
                    assert [v.item() for v in held] == new

    def test_data_alias_invalidates_preexisting_scalar_tags(self, device):
        import jittor as jt
        from jittor._runtime.host_cache import read_host_scalar

        raw_device = device
        device = _torch_dev(device)

        with torch.no_grad():
            w = torch.tensor([3, 4], device=device, dtype=torch.int64)
            src = torch.tensor([11, 13], device=device, dtype=torch.int64)
            jt.sync_all(True)
            first, second = w
            assert first.item() == 3
            if raw_device == "cuda":
                assert read_host_scalar(first, allow_sync=False) == (True, 3)
            jt.sync_all(True)
            before = w._saved_storage_version()
            w.data.copy_(src)
            jt.sync_all(True)
            assert w._saved_storage_version() == before
            assert [first.item(), second.item()] == [11, 13]

    def test_data_write_preserves_saved_weight(self, device):
        device = _torch_dev(device)
        for op, expected in (
            ("mul_", [6., 8.]), ("copy_", [7., 9.]), ("add_", [5., 6.]),
            ("div_", [1.5, 2.]), ("sub_", [1., 2.]), ("view", [6., 8.]),
        ):
            with self.subTest(op=op):
                loss, x, w = _saved_weight(device)
                before = w._saved_storage_version()
                alias = w.data
                if op == "view":
                    alias.view(1, 2).mul_(2.)
                elif op == "copy_":
                    alias.copy_(torch.tensor(expected, device=device))
                else:
                    getattr(alias, op)(2.)
                assert w._version == 0 and alias._version == 1
                assert w._saved_storage_version() == before
                assert alias._saved_storage_version()[-1] == 1
                grad, = torch.autograd.grad(loss, x)
                np.testing.assert_array_equal(grad.cpu().numpy(), expected)

    def test_direct_write_invalidates_saved_weight(self, device):
        loss, x, w = _saved_weight(device)
        alias = w.data
        before = alias._saved_storage_version()
        version = w._saved_storage_version()[-1]
        w.mul_(2.)
        assert w._version == 1 and alias._version == 0
        assert w._saved_storage_version()[-1] == version + 1
        assert alias._saved_storage_version() == before
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            torch.autograd.grad(loss, x)

    def test_data_write_invalidates_sibling_scalar_cache(self, device):
        device = _torch_dev(device)
        with torch.no_grad():
            w = torch.tensor([3.], device=device)
            w.sync()
            reader = w.data
            before = reader._saved_storage_version()
            assert reader.item() == 3.
            w.data.mul_(2.)
            assert reader._saved_storage_version() == before
            assert reader.item() == 6.

    def test_materialized_data_alias_shares_storage_without_pending_ops(self, device):
        device = _torch_dev(device)
        x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device=device, requires_grad=True)
        if hasattr(torch, "_torch_compat_install_context"):
            x.sync()
        alias = x.data
        assert alias.data_ptr() == x.data_ptr()
        assert not alias.requires_grad
        if hasattr(torch, "_torch_compat_install_context"):
            assert alias.is_finished
        alias.mul_(3.0)
        np.testing.assert_allclose(x.detach().cpu().numpy(), [3.0, 6.0, 9.0, 12.0])

    def test_materialized_data_replacement_preserves_readers_and_versions(self, device):
        import jittor as jt

        device = _torch_dev(device)

        x = torch.tensor([1., 2.], device=device, requires_grad=True)
        backing = torch.tensor([9., 4., 5., 8.], device=device)
        rhs = backing.narrow(0, 1, 2)
        old = x.data
        jt.sync_all(True)
        before = x._version
        reader = x + 3.
        x.data = rhs
        assert x.data_ptr() == rhs.data_ptr()
        assert x.requires_grad and x.is_leaf and x._version == before
        np.testing.assert_array_equal(reader.detach().cpu().numpy(), [4., 5.])
        np.testing.assert_array_equal(old.cpu().numpy(), [1., 2.])
        jt.sync_all(True)
        with jt.profile(device=False, memory=False) as prof:
            x.data = rhs
            x.data = x
        assert not prof.batches
        assert x.data_ptr() == rhs.data_ptr()
        rhs.mul_(2.)
        np.testing.assert_array_equal(x.detach().cpu().numpy(), [8., 10.])

    def test_data_alias_add_checks_storage_and_pending_readers(self, device):
        import jittor as jt

        raw_device = device
        device = _torch_dev(device)
        owner = torch.tensor([1., 2., 3., 4.], device=device, requires_grad=True)
        grad = torch.tensor([.5, 1., 1.5, 2.], dtype=torch.bfloat16, device=device)
        jt.sync_all(True)
        alias = owner.data
        before = owner._version
        with torch.no_grad():
            update = grad.data.to(torch.float32).view(4)
            if raw_device == "cuda":
                assert jt.core._cuda_fast_inplace_add(alias, update, 1.)
            else:
                alias.add_(update)
            assert owner._version == before and alias._version == 1
            snapshot = owner * 2.
            if raw_device == "cuda":
                assert not jt.core._cuda_fast_inplace_add(alias, update, 1.)
            alias.add_(update)
        np.testing.assert_array_equal(snapshot.cpu().numpy(), [3., 6., 9., 12.])
        np.testing.assert_array_equal(owner.detach().cpu().numpy(), [2., 4., 6., 8.])
        if raw_device == "cuda":
            owner.data = torch.zeros_like(owner)
            assert not jt.core._cuda_fast_inplace_add(alias, update, 1.)

    def test_narrow_materialized_slice_and_detached_inplace_writes(self, device):
        device = _torch_dev(device)
        buf = torch.arange(16, dtype=torch.float32, device=device)
        if hasattr(torch, "_torch_compat_install_context"):
            buf.sync()
        left = buf.narrow(0, 0, 8)
        right = buf.narrow(0, 8, 8)
        assert left.data_ptr() == buf.data_ptr()
        assert right.data_ptr() == buf.data_ptr() + 8 * 4
        # Detached writes outside torch.no_grad() must still update shared storage in place.
        src_bf16 = torch.ones(8, dtype=torch.bfloat16, device=device) * 2.0
        left.copy_(src_bf16, non_blocking=True)
        right.div_(2.0)
        np.testing.assert_allclose(buf.cpu().numpy()[:8], np.full(8, 2.0))
        np.testing.assert_allclose(buf.cpu().numpy()[8:], np.arange(8, 16, dtype=np.float32) / 2.0)

    def test_inplace_add_cross_dtype_and_same16_preserves_pending_readers(self, device):
        device = _torch_dev(device)
        for dst_dtype, src_dtype in (
            (torch.float32, torch.float32),
            (torch.float32, torch.bfloat16),
            (torch.float32, torch.float16),
            (torch.bfloat16, torch.bfloat16),
            (torch.float16, torch.float16),
        ):
            base = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=dst_dtype, device=device)
            view = base.narrow(0, 2, 4)
            snap = view * 1.0  # pending reader on overlapping range
            rhs = torch.tensor([0.5, 1.5, 2.5, 3.5], dtype=src_dtype, device=device)
            with torch.no_grad():
                view.add_(rhs.to(dst_dtype), alpha=2.0)
            np.testing.assert_allclose(snap.float().cpu().numpy(), [3.0, 4.0, 5.0, 6.0], rtol=1e-2, atol=1e-2)
            np.testing.assert_allclose(view.float().cpu().numpy(), [4.0, 7.0, 10.0, 13.0], rtol=1e-2, atol=1e-2)
            np.testing.assert_allclose(base.float().cpu().numpy()[:2], [1.0, 2.0], rtol=1e-2, atol=1e-2)
            np.testing.assert_allclose(base.float().cpu().numpy()[6:], [7.0, 8.0], rtol=1e-2, atol=1e-2)

    def test_inplace_mul_python_and_scalar_tensor_and_div(self, device):
        device = _torch_dev(device)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            t = torch.tensor([2.0, 4.0, 6.0, 8.0], dtype=dtype, device=device)
            ptr = t.data_ptr()
            t.mul_(0.5)
            assert t.data_ptr() == ptr
            np.testing.assert_allclose(t.float().cpu().numpy(), [1.0, 2.0, 3.0, 4.0], rtol=1e-2, atol=1e-2)
            scale = torch.tensor(3.0, dtype=torch.float32, device=device)
            t.mul_(scale)
            assert t.data_ptr() == ptr
            np.testing.assert_allclose(t.float().cpu().numpy(), [3.0, 6.0, 9.0, 12.0], rtol=1e-2, atol=1e-2)
            t.div_(3.0)
            assert t.data_ptr() == ptr
            np.testing.assert_allclose(t.float().cpu().numpy(), [1.0, 2.0, 3.0, 4.0], rtol=1e-2, atol=1e-2)
            scale64 = torch.tensor(2.0, dtype=torch.float64, device=device)
            t.mul_(scale64)
            assert t.data_ptr() == ptr
            np.testing.assert_allclose(t.float().cpu().numpy(), [2.0, 4.0, 6.0, 8.0], rtol=1e-2, atol=1e-2)

    def test_empty_zero_chunk_and_materialized_view(self, device):
        device = _torch_dev(device)
        e = torch.empty(0, dtype=torch.bfloat16, device=device)
        assert tuple(e.shape) == (0,) and e.numel() == 0
        x = torch.arange(8, dtype=torch.float32, device=device)
        if hasattr(torch, "_torch_compat_install_context"):
            x.sync()
        v = x.view(2, 4)
        assert v.data_ptr() == x.data_ptr()
        if hasattr(torch, "_torch_compat_install_context"):
            assert v.is_finished
        c0, c1 = torch.chunk(x, 2, dim=0)
        assert c0.data_ptr() == x.data_ptr()
        assert c1.data_ptr() == x.data_ptr() + 4 * 4
        c1.mul_(10.0)
        np.testing.assert_allclose(x.cpu().numpy(), [0, 1, 2, 3, 40, 50, 60, 70])

    def test_overlapping_copy_and_cast_copy_safety(self, device):
        device = _torch_dev(device)
        buf = torch.arange(8, dtype=torch.float32, device=device)
        # Disjoint same-storage slice copy updates in place.
        buf[4:8].copy_(buf[0:4])
        np.testing.assert_allclose(buf.cpu().numpy(), [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0])
        # Partial overlap must decline direct cudaMemcpyAsync rather than corrupting memory.
        if hasattr(torch, "_torch_compat_install_context"):
            with pytest.raises(Exception, match="overlap"):
                buf[2:6].copy_(buf[0:4])
            np.testing.assert_allclose(buf.cpu().numpy(), [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0])
        # FP32 -> BF16 cast copy into a narrowed partition buffer.
        bf16_buf = torch.zeros(8, dtype=torch.bfloat16, device=device)
        bf16_buf.narrow(0, 2, 4).copy_(torch.tensor([1.5, -2.5, 3.5, 4.5], dtype=torch.float32, device=device))
        np.testing.assert_allclose(
            bf16_buf.float().cpu().numpy(),
            [0.0, 0.0, 1.5, -2.5, 3.5, 4.5, 0.0, 0.0],
            rtol=1e-2, atol=1e-2,
        )

    def test_vector_norm_grad_and_no_grad_zero_handling(self, device):
        device = _torch_dev(device)
        z = torch.zeros(4, dtype=torch.float32, device=device, requires_grad=True)
        out = torch.linalg.vector_norm(z, ord=2)
        assert float(out.item()) == 0.0
        out.backward()
        np.testing.assert_array_equal(z.grad.cpu().numpy(), [0.0, 0.0, 0.0, 0.0])

        with torch.no_grad():
            z2 = torch.zeros(4, dtype=torch.float32, device=device)
            assert float(torch.linalg.vector_norm(z2, ord=2).item()) == 0.0
            v = torch.tensor([3.0, 4.0], dtype=torch.float32, device=device)
            assert float(torch.linalg.vector_norm(v, ord=2).item()) == pytest.approx(5.0, rel=1e-6)

    def test_cuda_stream_record_stream_and_nvtx_depth(self, device):
        if device not in ("cuda", "rocm"):
            pytest.skip("CUDA/ROCm stream and NVTX check")
        s_def = torch.cuda.default_stream()
        s_user = torch.cuda.Stream()
        t = torch.ones(16, dtype=torch.float32, device="cuda")
        assert t.record_stream(s_def) is None
        assert t.record_stream(s_user) is None
        with torch.cuda.stream(s_user):
            t.mul_(2.0)
            t.record_stream(s_user)
        np.testing.assert_allclose(t.cpu().numpy(), np.full(16, 2.0))
        d0 = torch.cuda.nvtx.range_push("outer")
        d1 = torch.cuda.nvtx.range_push("inner")
        assert d1 == d0 + 1
        assert torch.cuda.nvtx.range_pop() == d1
        assert torch.cuda.nvtx.range_pop() == d0

    def test_narrowing_cast_rounding_preserved_on_copy_and_add(self, device):
        device = _torch_dev(device)
        vals = np.array([1.0003, 1.0007, 1.0012, 1.0021], dtype=np.float32)
        expected_f16 = vals.astype(np.float16).astype(np.float32)
        x = torch.tensor(vals, dtype=torch.float32, device=device)
        if hasattr(torch, "_torch_compat_install_context"):
            x.sync()
        dst_copy = torch.zeros(4, dtype=torch.float32, device=device)
        dst_copy.copy_(x.half().float())
        np.testing.assert_allclose(dst_copy.cpu().numpy(), expected_f16, rtol=0, atol=0)
        dst_add = torch.zeros(4, dtype=torch.float32, device=device)
        dst_add.add_(x.half())
        np.testing.assert_allclose(dst_add.cpu().numpy(), expected_f16, rtol=0, atol=0)

    def test_inplace_mul_broadcast_rank_large_f64_scale_and_self_add(self, device):
        device = _torch_dev(device)
        t = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device=device)
        with pytest.raises(RuntimeError):
            t.mul_(torch.ones((1, 1), dtype=torch.float32, device=device))

        # 1-D float64 promotes float32 * float64 -> float64 before narrowing back to float32
        # on devices with native IEEE-754 FP64 exponent range.
        has_native_f64 = bool(
            (torch.tensor([1e-20], dtype=torch.float64, device=device)
             * torch.tensor([1e40], dtype=torch.float64, device=device)).isfinite().all().item()
        )
        if has_native_f64:
            small = torch.tensor([1e-20, 2e-20, 3e-20, 4e-20], dtype=torch.float32, device=device)
            small.mul_(torch.tensor([1e40], dtype=torch.float64, device=device))
            np.testing.assert_allclose(small.cpu().numpy(), [1e20, 2e20, 3e20, 4e20], rtol=1e-5)

        # 0-D float64 scalar tensor narrows to float32 first (PyTorch 0-D scalar promotion rule).
        small_0d = torch.tensor([1e-20, 2e-20, 3e-20, 4e-20], dtype=torch.float32, device=device)
        small_0d.mul_(torch.tensor(1e40, dtype=torch.float64, device=device))
        assert np.all(np.isinf(small_0d.cpu().numpy()))

        self_add = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device=device)
        self_add.add_(self_add, alpha=2.0)
        np.testing.assert_allclose(self_add.cpu().numpy(), [3.0, 6.0, 9.0, 12.0])

    def test_narrow_high_rank_tensor_falls_back_cleanly(self, device):
        device = _torch_dev(device)
        t11 = torch.arange(4, dtype=torch.float32, device=device).reshape((4,) + (1,) * 10)
        if hasattr(torch, "_torch_compat_install_context"):
            t11.sync()
        sl = t11.narrow(0, 1, 2)
        assert tuple(sl.shape) == (2,) + (1,) * 10
        np.testing.assert_allclose(sl.reshape(-1).cpu().numpy(), [1.0, 2.0])

    def test_stream_context_restores_after_inner_set_stream(self, device):
        default = torch.cuda.current_stream()
        other = torch.cuda.Stream()
        with torch.cuda.stream(default):
            torch.cuda.set_stream(other)
            assert torch.cuda.current_stream() is other
        assert torch.cuda.current_stream() is default

    def test_unmaterialized_multi_consumer_data_alias_propagates_inplace_writes(self, device):
        device = _torch_dev(device)
        # When `x` is pending and has another consumer `y`, `x.data` cannot share
        # storage and falls back to `TensorObjectState.data_owner`. Fast inplace
        # ops must propagate writes back to `x` without disturbing `y`.
        for op_name in ("mul_", "div_", "add_", "copy_"):
            a = torch.ones(4, dtype=torch.float32, device=device)
            x = a + 1.0
            y = x * 10.0
            alias = x.data
            if op_name == "mul_":
                alias.mul_(3.0)
                expected = [6.0, 6.0, 6.0, 6.0]
            elif op_name == "div_":
                alias.sync()
                alias.div_(2.0)
                expected = [1.0, 1.0, 1.0, 1.0]
            elif op_name == "add_":
                alias.sync()
                alias.add_(torch.full((4,), 5.0, dtype=torch.float32, device=device))
                expected = [7.0, 7.0, 7.0, 7.0]
            else:
                alias.sync()
                alias.copy_(torch.full((4,), 9.0, dtype=torch.float32, device=device))
                expected = [9.0, 9.0, 9.0, 9.0]
            np.testing.assert_allclose(x.detach().cpu().numpy(), expected)
            np.testing.assert_allclose(y.detach().cpu().numpy(), [20.0, 20.0, 20.0, 20.0])

    def test_sliced_data_alias_propagates_inplace_writes(self, device):
        device = _torch_dev(device)
        for op_name in ("mul_", "div_", "add_", "copy_"):
            a = torch.tensor([1.0, 3.0, 5.0, 7.0], dtype=torch.float32, device=device)
            x = a + 1.0
            y = x * 10.0
            sub = x.data[0:2]
            y.sync()
            sub.sync()
            if op_name == "mul_":
                sub.mul_(3.0)
                expected = [6.0, 12.0, 6.0, 8.0]
            elif op_name == "div_":
                sub.div_(2.0)
                expected = [1.0, 2.0, 6.0, 8.0]
            elif op_name == "add_":
                sub.add_(torch.tensor([5.0, 10.0], dtype=torch.float32, device=device))
                expected = [7.0, 14.0, 6.0, 8.0]
            else:
                sub.copy_(torch.tensor([9.0, 11.0], dtype=torch.float32, device=device))
                expected = [9.0, 11.0, 6.0, 8.0]
            np.testing.assert_allclose(x.detach().cpu().numpy(), expected)
            np.testing.assert_allclose(y.detach().cpu().numpy(), [20.0, 40.0, 60.0, 80.0])

    def test_failed_tensor_stays_poisoned_across_fast_views_and_inplace(self, device):
        if device != "cpu":
            pytest.skip("in-process non-trapping host execution failure check")
        src = torch.arange(3, dtype=torch.float32, device="cpu") + 100.0
        src.sync()
        bad = src[torch.tensor([10], dtype=torch.int64, device="cpu")]
        with pytest.raises((RuntimeError, IndexError)):
            bad.cpu().numpy()
        with pytest.raises((RuntimeError, IndexError)):
            bad.data.cpu().numpy()
        with pytest.raises((RuntimeError, IndexError)):
            bad.view(-1).cpu().numpy()
        with pytest.raises((RuntimeError, IndexError)):
            bad.narrow(0, 0, 1).cpu().numpy()
        with pytest.raises((RuntimeError, IndexError)):
            bad.mul_(2.0)
            bad.cpu().numpy()

    def test_fast_inplace_and_cast_copy_attributed_in_profiler(self, device):
        if device != "cuda":
            pytest.skip("CUDA-only profiler device attribution check")
        import jittor as jt

        dst = torch.zeros(4096, dtype=torch.float32, device="cuda")
        src_f16 = torch.ones(4096, dtype=torch.float16, device="cuda")
        src_f32 = torch.ones(4096, dtype=torch.float32, device="cuda") * 2.0
        dst.sync()
        src_f16.sync()
        src_f32.sync()
        # Warm up kernels outside the profiler window.
        dst.copy_(src_f16)
        dst.copy_(src_f32)
        dst.narrow(0, 0, 2048).add_(src_f32.narrow(0, 0, 2048), alpha=0.5)
        dst.mul_(1.5)
        dst.div_(3.0)
        jt.sync_all(True)

        with jt.profile(device=True, memory=False) as prof:
            dst.copy_(src_f16)
            dst.copy_(src_f32)
            dst.narrow(0, 0, 2048).add_(src_f32.narrow(0, 0, 2048), alpha=0.5)
            dst.mul_(1.5)
            dst.div_(3.0)
            jt.sync_all(True)

        d = prof.device
        total_dev = d["kernel"] + d["copy"]
        assert total_dev > 0
        assert d["attributed"] >= 0.99 * total_dev, d


    def test_cuda_fast_inplace_add_bool_and_eager_bool_reduce(self, device):
        if device != "cuda":
            pytest.skip("CUDA-only fast bool reduce and f32 += bool check")
        import jittor as jt

        # 1. float32 += bool shapes ([1]+=[], []+=[], [N]+=[N], fused logical_not, []+=[1] rejected, alpha!=1 fallback)
        acc = torch.zeros(1, dtype=torch.float32, device="cuda")
        acc.sync()
        ptr_acc = acc.data_ptr()
        v_true = torch.tensor(True, dtype=torch.bool, device="cuda")
        v_false = torch.tensor(False, dtype=torch.bool, device="cuda")
        v_true.sync()
        v_false.sync()
        assert jt.core._cuda_fast_inplace_add(acc, v_true, 1.0)
        assert acc.data_ptr() == ptr_acc and float(acc.item()) == 1.0
        assert jt.core._cuda_fast_inplace_add(acc, v_false, 1.0)
        assert float(acc.item()) == 1.0
        # Pending logical_not(finished bool) fused directly into f32 += bool without extra sync
        neg_f = v_false.logical_not()
        neg_t = v_true.logical_not()
        assert jt.core._cuda_fast_inplace_add(acc, neg_f, 1.0)
        assert float(acc.item()) == 2.0
        assert jt.core._cuda_fast_inplace_add(acc, neg_t, 1.0)
        assert float(acc.item()) == 2.0
        # Original pending logical_not Vars remain valid if materialized later.
        assert bool(neg_f.item()) is True and bool(neg_t.item()) is False

        # 0-D += 0-D and [N] += [N]
        s0 = torch.tensor(2.0, dtype=torch.float32, device="cuda")
        s0.sync()
        assert jt.core._cuda_fast_inplace_add(s0, v_true, 1.0)
        assert float(s0.item()) == 3.0
        vec_dst = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32, device="cuda")
        vec_src = torch.tensor([True, False, True, True], dtype=torch.bool, device="cuda")
        vec_dst.sync()
        vec_src.sync()
        assert jt.core._cuda_fast_inplace_add(vec_dst, vec_src, 1.0)
        np.testing.assert_allclose(vec_dst.cpu().numpy(), [2.0, 2.0, 4.0, 5.0])

        # [] += [1] must be rejected by fast path and preserve broadcast expansion error.
        b1 = torch.tensor([True], dtype=torch.bool, device="cuda")
        b1.sync()
        assert not jt.core._cuda_fast_inplace_add(s0, b1, 1.0)
        with pytest.raises(RuntimeError):
            s0 += b1
        # alpha != 1.0 falls back cleanly without losing correctness.
        assert not jt.core._cuda_fast_inplace_add(acc, v_true, 2.0)
        acc.add_(v_true, alpha=2.0)
        assert float(acc.item()) == 4.0

        # 2. Eager CUDA all()/any() on finished bool (offset=0 and nonzero offset) and empty tensors
        buf = torch.tensor([True, True, False, True, True, True], dtype=torch.bool, device="cuda")
        buf.sync()
        assert bool(buf.all().item()) is False and bool(buf.any().item()) is True
        tail = buf.narrow(0, 3, 3)
        tail.sync()
        r_tail_all = tail.all()
        assert r_tail_all.is_finished and bool(r_tail_all.item()) is True
        assert bool(torch.any(tail).item()) is True
        empty_b = torch.empty((0,), dtype=torch.bool, device="cuda")
        empty_b.sync()
        r_ea = empty_b.all()
        r_ey = empty_b.any()
        assert r_ea.is_finished and bool(r_ea.item()) is True
        assert r_ey.is_finished and bool(r_ey.item()) is False

        # P1.3: empty meta, unfinished CUDA, and explicit CPU tensors must not bypass placement/graph.
        empty_meta = torch.empty((0,), dtype=torch.bool, device="meta")
        assert jt.core._cuda_eager_bool_reduce(empty_meta, True) is None
        assert empty_meta.all().device.type == "meta"
        assert empty_meta.any().device.type == "meta"
        empty_cpu = torch.empty((0,), dtype=torch.bool, device="cpu")
        empty_cpu.sync()
        assert jt.core._cuda_eager_bool_reduce(empty_cpu, True) is None
        assert empty_cpu.all().device.type == "cpu" and bool(empty_cpu.all().item()) is True
        assert empty_cpu.any().device.type == "cpu" and bool(empty_cpu.any().item()) is False
        empty_pending = torch.empty((0,), dtype=torch.bool, device="cuda")
        if not empty_pending.is_finished:
            assert jt.core._cuda_eager_bool_reduce(empty_pending, True) is None
        assert bool(empty_pending.all().item()) is True
        assert bool(empty_pending.any().item()) is False

        # uint8 retains uint8 dtype; explicit dim=() performs no reduction.
        u8 = torch.tensor([1, 2, 0], dtype=torch.uint8, device="cuda")
        u8.sync()
        assert u8.all().dtype == torch.uint8 and int(u8.all().item()) == 0
        assert u8.any().dtype == torch.uint8 and int(u8.any().item()) == 1
        dim_empty = buf.all(dim=())
        assert tuple(dim_empty.shape) == tuple(buf.shape)

        # 3. Fused pending isfinite/isnan/isinf + all()/any() across FP32/FP16/BF16, small & >4096 multi-block,
        #    including +/-0, subnormal, +/-Inf, NaN, and nonzero storage_offset_bytes views.
        for dt, subnormal in (
            (torch.float32, 1e-40),
            (torch.float16, 1e-6),
            (torch.bfloat16, 1e-40),
        ):
            for size in (64, 8192):
                base = torch.zeros(size + 16, dtype=dt, device="cuda")
                base[8:8 + size] = torch.tensor(
                    [0.0, -0.0, subnormal, 1.5] * (size // 4), dtype=dt, device="cuda"
                )
                base.sync()
                view = base.narrow(0, 8, size)
                view.sync()
                pred_fin = torch.isfinite(view)
                res_fin_all = pred_fin.all()
                assert res_fin_all.is_finished and bool(res_fin_all.item()) is True
                # Pending predicate itself must still materialize independently if read.
                assert bool(pred_fin.cpu().numpy().all()) is True
                assert bool(torch.isnan(view).any().item()) is False
                assert bool(torch.isinf(view).any().item()) is False

                # Inject +Inf at end of multi-block tensor
                base[8 + size - 1] = float("inf")
                base.sync()
                assert bool(torch.isfinite(view).all().item()) is False
                assert bool(torch.isinf(view).any().item()) is True
                assert bool(torch.isnan(view).any().item()) is False

                # Inject -Inf
                base[8 + size - 1] = float("-inf")
                base.sync()
                assert bool(torch.isfinite(view).all().item()) is False
                assert bool(torch.isinf(view).any().item()) is True

                # Inject NaN
                base[8 + size - 1] = float("nan")
                base.sync()
                assert bool(torch.isfinite(view).all().item()) is False
                assert bool(torch.isnan(view).any().item()) is True
                assert bool(torch.isinf(view).any().item()) is False

        # End-to-end DeepSpeed overflow idiom: overflow_gpu += torch.isfinite(g.detach()).all().logical_not()
        overflow = torch.zeros(1, dtype=torch.float32, device="cuda")
        overflow.sync()
        g_ok = torch.ones(8192, dtype=torch.bfloat16, device="cuda")
        g_bad = torch.ones(8192, dtype=torch.bfloat16, device="cuda")
        g_bad[7777] = float("nan")
        g_ok.sync()
        g_bad.sync()
        overflow += torch.isfinite(g_ok.detach()).all().logical_not()
        assert float(overflow.item()) == 0.0
        overflow += torch.isfinite(g_bad.detach()).all().logical_not()
        assert float(overflow.item()) == 1.0

        # keep_graph=1 must bypass eager path cleanly and still match results.
        with jt.flag_scope(keep_graph=1):
            r_kg = torch.isfinite(g_bad).all()
            assert bool(r_kg.item()) is False

        # Finished non-view requires_grad producer (e.g. cat flat buffer with persistent views):
        # direct cast-copy into a .data view must succeed while inplace mutation on exp(x) still
        # trips backward saved-version checks.
        p_a = torch.nn.Parameter(torch.ones(64, dtype=torch.bfloat16, device="cuda"))
        p_b = torch.nn.Parameter(torch.ones(64, dtype=torch.bfloat16, device="cuda") * 2.0)
        flat = torch.cat([p_a, p_b], dim=0)
        v_a = flat.narrow(0, 0, 64)
        v_b = flat.narrow(0, 64, 64)
        fp32_part = torch.full((64,), 3.5, dtype=torch.float32, device="cuda")
        jt.sync_all(True)
        with torch.no_grad():
            assert jt.core._cuda_fast_copy(v_a.data, fp32_part.data, False)
            np.testing.assert_allclose(v_a.detach().float().cpu().numpy(), 3.5, atol=1e-2)
            np.testing.assert_allclose(v_b.detach().float().cpu().numpy(), 2.0, atol=1e-2)

        x_exp = torch.randn(32, dtype=torch.float32, device="cuda", requires_grad=True)
        y_exp = torch.exp(x_exp)
        y_exp.sync()
        with torch.no_grad():
            y_exp.add_(torch.ones_like(y_exp))
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            y_exp.sum().backward()


instantiate_device_type_tests(TestFastInplaceViewsAndStreams, globals())
