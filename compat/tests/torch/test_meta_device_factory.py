"""A ``device="meta"`` factory argument creates a genuine storage-free meta tensor."""

import tracemalloc

import numpy as np
import pytest

import jittor as jt
import torch


def test_factory_meta_argument_reports_meta():
    value = torch.empty((2, 3), device="meta")
    assert value.device.type == "meta"
    assert value.is_meta
    assert value.data_ptr() == 0
    assert tuple(value.shape) == (2, 3)


def test_meta_factory_result_does_not_leak_into_later_factories():
    meta = torch.zeros(4, device="meta")
    assert meta.device.type == "meta"
    assert meta.data_ptr() == 0
    assert torch.zeros(4).device.type == "cpu"


def test_tensor_meta_context_is_factory_local():
    # Transformers' init_weights probes exactly this empty-data constructor.
    existing = torch.tensor([1], device="cpu")
    with torch.device("meta"):
        probe = torch.tensor([])
        value = torch.tensor([2.5])
        assert probe.is_meta and probe.device == torch.device("meta")
        assert value.is_meta
        assert tuple(probe.shape) == (0,)
        assert existing.device.type == "cpu"
        assert torch.tensor([], device="cpu").device.type == "cpu"
        with torch.device("cpu"):
            assert torch.tensor([]).device.type == "cpu"
        assert torch.tensor([]).device.type == "meta"
    assert probe.is_meta and value.is_meta
    assert torch.tensor([]).device.type == "cpu"
    assert torch.tensor([], device="meta").is_meta
    assert torch.tensor([1], device="meta").is_meta
    with pytest.raises(NotImplementedError, match="Cannot copy out of meta tensor; no data!"):
        value.to("cpu")
    assert value.is_meta
    assert value.to("meta").is_meta
    assert value.to(torch.float64).is_meta


def test_compat_review_regressions_signatures_int_mm_and_mm_out():
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Public input= keyword on F.gelu and F.layer_norm
    x = torch.ones((2, 8), dtype=torch.float32, device=dev)
    g_out = torch.nn.functional.gelu(input=x, approximate="tanh")
    ln_out = torch.nn.functional.layer_norm(input=x, normalized_shape=(8,))
    assert tuple(g_out.shape) == (2, 8) and tuple(ln_out.shape) == (2, 8)

    # 2. torch.mm(out=empty(0)) resizing & bypassing autocast
    a = torch.full((2, 4), 256.0, dtype=torch.float32, device=dev)
    b = torch.full((4, 3), 256.0, dtype=torch.float32, device=dev)
    out = torch.empty(0, dtype=torch.float32, device=dev)
    if dev == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            res = torch.mm(a, b, out=out)
    else:
        res = torch.mm(a, b, out=out)
    assert res is out
    assert tuple(out.shape) == (2, 3)
    assert torch.isfinite(out).all()
    assert float(out[0, 0].cpu().item()) == 262144.0

    # 3. uint8 torch._int_mm exact int32 contraction without FP64 dependency
    u_a = torch.full((16, 32), 200, dtype=torch.uint8, device=dev)
    u_b = torch.full((32, 16), 150, dtype=torch.uint8, device=dev)
    u_mm = torch._int_mm(u_a, u_b)
    assert u_mm.dtype == torch.int32
    assert int(u_mm[0, 0].cpu().item()) == 200 * 150 * 32

    # 4. copy_ invalid non_blocking raises TypeError rather than silently succeeding
    dst = torch.zeros((4,), dtype=torch.float32, device=dev)
    src = torch.ones((4,), dtype=torch.float32, device=dev)
    with pytest.raises(TypeError):
        dst.copy_(src, "invalid_non_blocking")


def test_numpy_to_meta_avoids_host_data_allocation():
    broad = np.broadcast_to(np.array(1, dtype=np.float64), (8 * 1024 * 1024,))
    for builder in (
        lambda: torch.tensor(broad, dtype=torch.float32, device="meta"),
        lambda: torch.as_tensor(broad, dtype=torch.float32, device="meta"),
    ):
        tracemalloc.start()
        value = builder()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert value.is_meta and value.data_ptr() == 0
        assert tuple(value.shape) == (8 * 1024 * 1024,)
        assert value.dtype == torch.float32
        assert peak < 1024 * 1024, f"unexpected host allocation peak: {peak} bytes"

    with torch.device("meta"):
        tracemalloc.start()
        t_ctx = torch.tensor(broad, dtype=torch.float32)
        at_ctx = torch.as_tensor(broad, dtype=torch.float32)
        _, peak_ctx = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    assert t_ctx.is_meta and at_ctx.is_meta and peak_ctx < 1024 * 1024

    transposed_np = np.arange(6, dtype=np.float32).reshape(2, 3).T
    vt = torch.tensor(transposed_np, device="meta")
    assert vt.is_meta and tuple(vt.shape) == (3, 2) and vt.stride() == (1, 3)
    real_t = torch.ones((2, 3), requires_grad=True).t()
    v_from_var = torch.tensor(real_t, device="meta")
    assert v_from_var.is_meta and v_from_var.stride() == (1, 3)
    assert v_from_var.is_leaf and not v_from_var.requires_grad


def test_like_factories_accept_keyword_input_for_meta():
    m = torch.empty((2, 3), device="meta").t()
    factories = (
        ("empty_like", {}),
        ("zeros_like", {}),
        ("ones_like", {}),
        ("full_like", {"fill_value": 3.0}),
        ("rand_like", {}),
        ("randn_like", {}),
        ("randint_like", {"high": 10}),
    )
    for fn_name, extra in factories:
        fn = getattr(torch, fn_name)
        inherited = fn(input=m, **extra)
        assert inherited.is_meta and inherited.data_ptr() == 0
        assert tuple(inherited.shape) == (3, 2) and inherited.stride() == (1, 3)

        explicit_meta = fn(input=m, device="meta", **extra)
        assert explicit_meta.is_meta and explicit_meta.data_ptr() == 0
        assert tuple(explicit_meta.shape) == (3, 2) and explicit_meta.stride() == (1, 3)

        explicit_cpu = fn(input=m, device="cpu", **extra)
        assert explicit_cpu.device.type == "cpu" and explicit_cpu.data_ptr() != 0
        assert tuple(explicit_cpu.shape) == (3, 2)


def test_meta_overflowing_shapes_are_rejected():
    for shape in ((2**32, 2**32), (2**21, 2**21, 2**21), (2**62, 2), (0, 2**32, 2**32)):
        with pytest.raises(RuntimeError):
            torch.empty(shape, device="meta")
    with pytest.raises(RuntimeError):
        torch.empty((2**32,), device="meta").expand(2**32, 2**32)
    with pytest.raises(RuntimeError):
        torch.empty((1,), device="meta").reshape(2**32, 2**32)


def test_meta_preserves_non_contiguous_layout_and_memory_format():
    assert torch.ones(2, 3).t().to("meta").stride() == (1, 3)
    m_t = torch.empty((2, 3), device="meta").t()
    assert torch.empty_like(m_t).stride() == (1, 3)
    assert torch.empty_like(m_t, memory_format=torch.contiguous_format).stride() == (2, 1)

    cl4 = torch.empty((2, 3, 4, 5), device="meta", memory_format=torch.channels_last)
    assert cl4.is_meta and cl4.data_ptr() == 0 and cl4.stride() == (60, 1, 15, 3)
    cl4_singleton = torch.empty((2, 1, 4, 5), device="meta", memory_format=torch.channels_last)
    assert cl4_singleton.stride() == (20, 1, 5, 1)
    cl5 = torch.empty((2, 3, 4, 5, 6), device="meta", memory_format=torch.channels_last_3d)
    assert cl5.is_meta and cl5.stride() == (360, 1, 90, 18, 3)

    to_cl4 = torch.ones((2, 3, 4, 5)).to("meta", memory_format=torch.channels_last)
    assert to_cl4.is_meta and to_cl4.stride() == (60, 1, 15, 3)
    assert to_cl4.to(memory_format=torch.contiguous_format).stride() == (60, 20, 5, 1)
    with pytest.raises(RuntimeError):
        torch.empty((2, 3), device="meta", memory_format=torch.channels_last)


def test_mixed_real_and_meta_ops_rejected_on_cpu_and_cuda():
    modes = (0, 1) if jt.has_cuda else (0,)
    for use_cuda in modes:
        with jt.flag_scope(use_cuda=use_cuda):
            m = torch.empty((2, 3), device="meta")
            r_cpu = torch.ones((2, 3), device="cpu")
            s_cpu = torch.tensor(1.0, device="cpu")
            mixed = [
                lambda: torch.where(m > 0, r_cpu, m),
                lambda: m == r_cpu,
                lambda: m < r_cpu,
                lambda: m + r_cpu,
                lambda: r_cpu + m,
                lambda: m + torch.ones(1, device="cpu"),
                lambda: torch.stack([m, r_cpu]),
                lambda: torch.cat([m, r_cpu]),
                lambda: torch.nn.Linear(3, 4)(m),
            ]
            if use_cuda:
                r_cuda = torch.ones((2, 3), device="cuda")
                s_cuda = torch.tensor(1.0, device="cuda")
                mixed += [
                    lambda: m + r_cuda,
                    lambda: m + s_cuda,
                    lambda: s_cuda + m,
                    lambda: m == s_cuda,
                    lambda: torch.where(m > 0, s_cuda, m),
                    lambda: torch.stack([m, r_cuda]),
                    lambda: torch.cat([m, r_cuda]),
                ]
            for call in mixed:
                with pytest.raises(RuntimeError):
                    call()

            assert (m + s_cpu).is_meta and tuple((m + s_cpu).shape) == (2, 3)
            assert (s_cpu + m).is_meta and tuple((s_cpu + m).shape) == (2, 3)
            assert (m == s_cpu).is_meta and (m == s_cpu).dtype == torch.bool
            assert torch.where(m > 0, s_cpu, m).is_meta
            assert torch.where(torch.tensor(True), m, m).is_meta
            assert m[torch.tensor([0, 1], device="cpu")].is_meta


def test_tensor_to_meta_preserves_autograd_and_honors_no_grad():
    x = torch.ones(2, requires_grad=True)
    y = x.to("meta")
    assert y.is_meta and y.data_ptr() == 0
    assert not y.is_leaf and y.grad_fn is not None and y.requires_grad

    with torch.no_grad():
        y_ng = x.to("meta")
    assert y_ng.is_meta and y_ng.data_ptr() == 0
    assert y_ng.is_leaf and y_ng.grad_fn is None and not y_ng.requires_grad

    m = torch.empty(2, device="meta", requires_grad=True)
    assert m.to("meta") is m
    m_copy = m.to("meta", copy=True)
    assert m_copy is not m and not m_copy.is_leaf and m_copy.grad_fn is not None and m_copy.requires_grad
    m_f64 = m.to(dtype=torch.float64)
    assert not m_f64.is_leaf and m_f64.grad_fn is not None and m_f64.requires_grad
    m_i64 = m.to(dtype=torch.int64)
    assert m_i64.is_leaf and m_i64.grad_fn is None and not m_i64.requires_grad
    with torch.no_grad():
        m_copy_ng = m.to("meta", copy=True)
    assert m_copy_ng.is_leaf and m_copy_ng.grad_fn is None and not m_copy_ng.requires_grad

    linear = torch.nn.Linear(4, 3)
    linear.bias.requires_grad_(False)
    linear.to("meta")
    assert linear.weight.is_meta and linear.weight.is_leaf and linear.weight.grad_fn is None
    assert linear.weight.requires_grad
    assert linear.bias.is_meta and linear.bias.is_leaf and not linear.bias.requires_grad


def test_meta_range_random_factories_and_integral_grad_validation():
    a1 = torch.arange(0, 6, step=2, device="meta")
    assert a1.is_meta and tuple(a1.shape) == (3,) and a1.dtype == torch.int64
    a2 = torch.arange(start=1, end=6, step=2, device="meta")
    assert a2.is_meta and tuple(a2.shape) == (3,) and a2.dtype == torch.int64
    af = torch.arange(5.0, device="meta")
    assert af.is_meta and tuple(af.shape) == (5,) and af.dtype == torch.float32

    ls = torch.linspace(0, 1, 5, device="meta")
    assert ls.is_meta and tuple(ls.shape) == (5,) and ls.dtype == torch.float32
    ls_kw = torch.linspace(start=0, end=1, steps=5, device="meta")
    assert ls_kw.is_meta and tuple(ls_kw.shape) == (5,)

    ri1 = torch.randint(10, (2,), device="meta")
    assert ri1.is_meta and tuple(ri1.shape) == (2,) and ri1.dtype == torch.int64
    ri2 = torch.randint(low=2, high=10, size=(2, 3), device="meta")
    assert ri2.is_meta and tuple(ri2.shape) == (2, 3) and ri2.dtype == torch.int64
    rp = torch.randperm(5, device="meta")
    assert rp.is_meta and tuple(rp.shape) == (5,) and rp.dtype == torch.int64

    invalid_grad_calls = (
        lambda: torch.empty((2,), dtype=torch.int64, device="meta", requires_grad=True),
        lambda: torch.zeros((2,), dtype=torch.bool, device="meta", requires_grad=True),
        lambda: torch.arange(5, device="meta", requires_grad=True),
        lambda: torch.randint(10, (2,), device="meta", requires_grad=True),
        lambda: torch.randint_like(torch.empty((2,), dtype=torch.int64, device="meta"), 10, requires_grad=True),
        lambda: torch.full((2,), 3, device="meta", requires_grad=True),
        lambda: torch.tensor([1, 2], device="meta", requires_grad=True),
    )
    for call in invalid_grad_calls:
        with pytest.raises(RuntimeError):
            call()


def test_homogeneous_meta_cat_and_stack_on_cpu_and_cuda():
    modes = (0, 1) if jt.has_cuda else (0,)
    for use_cuda in modes:
        with jt.flag_scope(use_cuda=use_cuda):
            m = torch.empty((2, 3), device="meta")
            n = torch.empty((4, 3), device="meta")

            c2 = torch.cat([m, n], dim=0)
            assert c2.is_meta and c2.data_ptr() == 0 and tuple(c2.shape) == (6, 3) and c2.dtype == torch.float32

            c_mixed_dt = torch.cat([m, m.double()], dim=0)
            assert c_mixed_dt.is_meta and c_mixed_dt.data_ptr() == 0
            assert tuple(c_mixed_dt.shape) == (4, 3) and c_mixed_dt.dtype == torch.float64

            c33 = torch.cat([m] * 33, dim=0)
            assert c33.is_meta and c33.data_ptr() == 0 and tuple(c33.shape) == (66, 3)

            c_t = torch.cat([m.t(), n.t()], dim=1)
            assert c_t.is_meta and c_t.data_ptr() == 0 and tuple(c_t.shape) == (3, 6)

            s2 = torch.stack([m, m], dim=0)
            assert s2.is_meta and s2.data_ptr() == 0 and tuple(s2.shape) == (2, 2, 3)

            s33 = torch.stack([m] * 33, dim=1)
            assert s33.is_meta and s33.data_ptr() == 0 and tuple(s33.shape) == (2, 33, 3)

            out_cat = torch.empty((6, 3), device="meta")
            res_cat = torch.cat([m, n], dim=0, out=out_cat)
            assert res_cat is out_cat and out_cat.is_meta and out_cat.data_ptr() == 0

            out_stack = torch.empty((2, 2, 3), device="meta")
            res_stack = torch.stack([m, m], dim=0, out=out_stack)
            assert res_stack is out_stack and out_stack.is_meta and out_stack.data_ptr() == 0


def test_meta_sequences_and_buffer_providers_avoid_host_allocation():
    import array

    broad = np.broadcast_to(np.array(1, dtype=np.float64), (8 * 1024 * 1024,))
    big_arr = array.array("d", [1.0]) * (1024 * 1024)
    big_rng = range(256 * 1024)

    cases = [
        ("list_wrapping_broadcast_np", lambda: torch.tensor([broad], dtype=torch.float32, device="meta"), (1, 8 * 1024 * 1024), torch.float32),
        ("array_double", lambda: torch.tensor(big_arr, device="meta"), (1024 * 1024,), torch.float32),
        ("range_256k", lambda: torch.tensor(big_rng, device="meta"), (256 * 1024,), torch.int64),
        ("as_tensor_range_256k", lambda: torch.as_tensor(big_rng, device="meta"), (256 * 1024,), torch.int64),
        ("as_tensor_list_broadcast_np", lambda: torch.as_tensor([broad], dtype=torch.float32, device="meta"), (1, 8 * 1024 * 1024), torch.float32),
    ]
    for label, builder, expected_shape, expected_dtype in cases:
        tracemalloc.start()
        val = builder()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert val.is_meta and val.data_ptr() == 0, label
        assert tuple(val.shape) == expected_shape, label
        assert val.dtype == expected_dtype, label
        assert peak < 1024 * 1024, f"{label} allocated {peak} bytes"

    ba = torch.tensor(bytearray([1, 2, 3]), device="meta")
    assert ba.is_meta and tuple(ba.shape) == (3,) and ba.dtype == torch.int64
    with pytest.raises(TypeError):
        torch.tensor(bytes([1, 2, 3]), device="meta")
    with pytest.raises(ValueError):
        torch.tensor([[1, 2], [3]], device="meta")


def test_meta_autograd_grad_and_backward_on_cpu_and_cuda():
    modes = (0, 1) if jt.has_cuda else (0,)
    for use_cuda in modes:
        with jt.flag_scope(use_cuda=use_cuda):
            x = torch.ones((), device="meta", requires_grad=True)
            g = torch.autograd.grad(x, x)[0]
            assert g.is_meta and g.data_ptr() == 0 and g.device.type == "meta"
            assert tuple(g.shape) == () and g.dtype == torch.float32

            x2 = torch.ones((2, 3), device="meta", requires_grad=True)
            y2 = x2.to(device="meta", dtype=torch.float64).sum()
            g2 = torch.autograd.grad(y2, x2)[0]
            assert g2.is_meta and g2.data_ptr() == 0 and tuple(g2.shape) == (2, 3) and g2.dtype == torch.float32

            go = torch.ones((2, 3), device="meta", dtype=torch.float64)
            y3 = x2.to(device="meta", dtype=torch.float64)
            g3 = torch.autograd.grad(y3, x2, grad_outputs=go)[0]
            assert g3.is_meta and g3.data_ptr() == 0 and tuple(g3.shape) == (2, 3) and g3.dtype == torch.float32

            x4 = torch.ones((2, 3), device="meta", requires_grad=True)
            y4 = (x4 * 2.0).sum()
            y4.backward()
            assert x4.grad is not None and x4.grad.is_meta and x4.grad.data_ptr() == 0
            assert tuple(x4.grad.shape) == (2, 3) and x4.grad.dtype == torch.float32


def test_as_tensor_to_meta_preserves_autograd():
    x = torch.ones((2, 3), requires_grad=True)
    y = torch.as_tensor(x, device="meta")
    assert y.is_meta and y.data_ptr() == 0
    assert not y.is_leaf and y.grad_fn is not None and y.requires_grad

    with torch.no_grad():
        y_ng = torch.as_tensor(x, device="meta")
    assert y_ng.is_meta and y_ng.is_leaf and y_ng.grad_fn is None and not y_ng.requires_grad

    xm = torch.ones((2, 3), device="meta", requires_grad=True)
    assert torch.as_tensor(xm, device="meta") is xm
    ym = torch.as_tensor(xm, device="meta", dtype=torch.float64)
    assert ym.is_meta and not ym.is_leaf and ym.grad_fn is not None and ym.requires_grad
    gx = torch.autograd.grad(ym.sum(), xm)[0]
    assert gx.is_meta and gx.data_ptr() == 0 and tuple(gx.shape) == (2, 3) and gx.dtype == torch.float32

    with torch.no_grad():
        ym_ng = torch.as_tensor(xm, device="meta", dtype=torch.float64)
    assert ym_ng.is_meta and ym_ng.is_leaf and ym_ng.grad_fn is None and not ym_ng.requires_grad


def test_meta_empty_dim_and_singleton_strides_match_pytorch():
    assert torch.empty((2, 0, 3), device="meta").stride() == (3, 3, 1)
    assert torch.empty((2, 0, 3)).to("meta").stride() == (3, 3, 1)
    assert torch.empty((0, 3, 4), device="meta").stride() == (12, 4, 1)
    assert torch.empty((2, 3, 0), device="meta").stride() == (3, 1, 1)
    assert torch.empty((2, 0, 0, 3), device="meta").stride() == (3, 3, 3, 1)
    assert torch.empty((2, 0, 4, 5), device="meta", memory_format=torch.channels_last).stride() == (0, 1, 0, 0)

    base = torch.empty((100,), device="meta")
    cases = [
        ((2, 1), (1, 8), (1, 1)),
        ((1, 2), (8, 1), (2, 1)),
        ((2, 1, 3), (3, 99, 1), (3, 3, 1)),
        ((2, 1, 3), (1, 99, 2), (1, 6, 2)),
        ((2, 1, 3), (1, 0, 2), (1, 2, 2)),
        ((1, 2, 1, 3), (0, 1, 0, 2), (6, 1, 6, 2)),
        ((2, 1, 3, 1), (1, 10, 2, 1), (1, 6, 2, 1)),
        ((2, 3), (1, 3), (1, 2)),
        ((2, 0, 3), (10, 5, 1), (3, 3, 1)),
        ((4, 1, 1, 1), (1, 2, 4, 1), (1, 4, 4, 1)),
    ]
    for shp, st, expected in cases:
        v = jt.core.meta_strided_view(base, list(shp), list(st), 0)
        el = torch.empty_like(v)
        assert el.is_meta and el.data_ptr() == 0
        assert el.stride() == expected, f"shape={shp} stride={st}: got {el.stride()}, expected {expected}"


def test_meta_slice_partition_cat_stack_and_indexed_backward_cpu_and_cuda():
    modes = (0, 1) if jt.has_cuda else (0,)
    for use_cuda in modes:
        with jt.flag_scope(use_cuda=use_cuda):
            # P1-1: axis-0 & axis-1 slice-partition backward (grad & .backward())
            x = torch.ones((2, 4), device="meta", requires_grad=True)
            g_ax0 = torch.autograd.grad((x[:1, :] + x[1:, :]).sum(), x)[0]
            assert g_ax0.is_meta and g_ax0.data_ptr() == 0 and tuple(g_ax0.shape) == (2, 4)
            g_ax1 = torch.autograd.grad((x[:, :2] + x[:, 2:]).sum(), x)[0]
            assert g_ax1.is_meta and g_ax1.data_ptr() == 0 and tuple(g_ax1.shape) == (2, 4)
            x_bw = torch.ones((2, 4), device="meta", requires_grad=True)
            (x_bw[:, :2] + x_bw[:, 2:]).sum().backward()
            assert x_bw.grad is not None and x_bw.grad.is_meta and tuple(x_bw.grad.shape) == (2, 4)

            # P1-2: backward through homogeneous meta cat/stack (2 & 33 inputs)
            for fn in (
                lambda t: torch.cat([t, t], dim=0).sum(),
                lambda t: torch.stack([t, t], dim=0).sum(),
                lambda t: torch.cat([t] * 33, dim=0).sum(),
            ):
                t = torch.ones((2, 4), device="meta", requires_grad=True)
                fn(t).backward()
                assert t.grad is not None and t.grad.is_meta and t.grad.data_ptr() == 0
                assert tuple(t.grad.shape) == (2, 4)

            # P1-3: SetitemOp value vs index classification
            cpu_idx = torch.tensor([0, 1], device="cpu")
            meta_idx = torch.empty((2,), dtype=torch.int64, device="meta")
            x_idx = torch.ones((4, 3), device="meta", requires_grad=True)
            g_idx = torch.autograd.grad(x_idx[cpu_idx].sum(), x_idx)[0]
            assert g_idx.is_meta and g_idx.data_ptr() == 0 and tuple(g_idx.shape) == (4, 3)

            m = torch.empty((4, 3), device="meta")
            m_val = torch.empty((2, 3), device="meta")
            r_val = torch.ones((2, 3), device="cpu")
            m[cpu_idx] = m_val
            assert m.is_meta and m.data_ptr() == 0
            m[meta_idx] = m_val
            assert m.is_meta and m.data_ptr() == 0
            with pytest.raises(RuntimeError, match="expected device meta"):
                m[meta_idx] = r_val


def test_meta_sequence_o1_memory_and_pytorch_dtype_promotion():
    import array
    import collections

    nested_ints = [[1]] * 65536
    np_scalars = [np.float32(1)] * 65536
    big_deque = collections.deque([1] * 262144)

    for label, builder, exp_shape, exp_dtype in (
        ("nested_65k", lambda: torch.tensor(nested_ints, device="meta"), (65536, 1), torch.int64),
        ("np_f32_65k", lambda: torch.tensor(np_scalars, device="meta"), (65536,), torch.float32),
        ("deque_256k", lambda: torch.tensor(big_deque, device="meta"), (262144,), torch.int64),
    ):
        tracemalloc.start()
        out = builder()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert out.is_meta and out.data_ptr() == 0, label
        assert tuple(out.shape) == exp_shape and out.dtype == exp_dtype, label
        assert peak < 64 * 1024, f"{label} allocated {peak} bytes"

    # P1-5: PyTorch 2.11 dtype promotion parity
    promo_cases = (
        ([[1], [2.0]], (2, 1), torch.float32),
        ([np.float32(1), 2], (2,), torch.float32),
        ([np.float16(0), 3], (2,), torch.float16),
        ([np.float16(0), 3.0], (2,), torch.float32),
        ([np.int32(1), 2], (2,), torch.int64),
        ([np.float16(1), np.int32(2)], (2,), torch.float16),
        ([np.float32(1), np.int64(2)], (2,), torch.float32),
        ([np.uint8(1), np.int8(2)], (2,), torch.int16),
        ([np.float32(1), 1j], (2,), torch.complex64),
        ([np.float64(1), 1j], (2,), torch.complex128),
        ([np.zeros(2, np.float32), [1, 2]], (2, 2), torch.float32),
        ([np.zeros(2, np.float16), [1.0, 2.0]], (2, 2), torch.float32),
        (memoryview(bytearray([1, 2])), (2,), torch.int64),
        (memoryview(array.array("d", [1.0])), (1,), torch.float32),
        (memoryview(array.array("i", [1])), (1,), torch.int64),
        (collections.deque([1, 2.0]), (2,), torch.float32),
    )
    for obj, exp_shape, exp_dtype in promo_cases:
        out = torch.tensor(obj, device="meta")
        assert out.is_meta and out.data_ptr() == 0
        assert tuple(out.shape) == exp_shape and out.dtype == exp_dtype, (obj, out.dtype)


def test_meta_inferred_empty_dense_stride_overflow_rejected():
    x = torch.empty((1, 2**32, 0, 1), device="meta")
    xe = x.expand(1, 2**32, 0, 2**32)
    assert xe.is_meta and tuple(xe.shape) == (1, 2**32, 0, 2**32)
    with pytest.raises(RuntimeError, match="overflow"):
        _ = xe + 1


def test_linear_meta_parameter_assignment_materializes_only_the_selected_holder():
    with torch.device("meta"):
        layer = torch.nn.Linear(4, 3, dtype=torch.float32)
        explicit_cpu = torch.nn.Linear(4, 3, device="cpu", dtype=torch.float32)
    explicit_meta = torch.nn.Linear(4, 3, bias=False, device="meta")
    assert layer.weight.is_meta and layer.bias.is_meta
    assert explicit_meta.weight.is_meta and explicit_meta.bias is None
    assert explicit_cpu.weight.device.type == explicit_cpu.bias.device.type == "cpu"
    bias = torch.arange(3, dtype=torch.float32, device="cpu")
    layer.load_state_dict({"bias": bias}, strict=False, assign=True)
    assert layer.weight.is_meta and layer.bias.device.type == "cpu"
    assert layer.bias.tolist() == [0., 1., 2.]
    weight = torch.ones((3, 4), dtype=torch.float32, device="cpu")
    layer.load_state_dict({"weight": weight}, strict=False, assign=True)
    assert layer.weight.device.type == "cpu"
    assert layer.weight.tolist() == [[1.] * 4] * 3
    assert layer.weight.requires_grad and layer.bias.requires_grad



def test_parameter_from_meta_conversion_preserves_shape_dtype_and_grad():
    real = torch.ones((2, 3), dtype=torch.float32, requires_grad=True)
    for device in ("meta", torch.device("meta")):
        moved = real.to(device, torch.float64)
        parameter = torch.nn.Parameter(moved)
        assert parameter.is_meta and moved.is_meta
        assert parameter.requires_grad and moved.requires_grad
        assert parameter.dtype == torch.float64 and tuple(parameter.shape) == (2, 3)
        assert real.device.type == "cpu" and real.tolist() == [[1.] * 3] * 2
        assert moved.to(device) is moved


def test_linear_uses_public_parameter_registration_with_accelerate():
    import pytest

    accelerate = pytest.importorskip("accelerate")
    with accelerate.init_empty_weights(include_buffers=False):
        layer = torch.nn.Linear(4, 3)
    assert layer.weight.is_meta and layer.bias.is_meta
    layer.load_state_dict({"weight": torch.ones((3, 4))}, strict=False, assign=True)
    assert layer.weight.device.type == "cpu" and layer.bias.is_meta
    layer.load_state_dict({"bias": torch.zeros(3)}, strict=False, assign=True)
    assert layer.bias.device.type == "cpu"
    assert layer(torch.ones((1, 4))).tolist() == [[4.] * 3]


def test_meta_parameter_internal_state_does_not_leak_into_constructor_keywords():
    original = torch.nn.Parameter(torch.empty((2, 3), device="meta"))
    assert original.is_meta and original.requires_grad
    assert "_jittor_torch_meta" not in original.__dict__
    assert original.device == torch.device("meta") and not original.is_cpu
    ordinary = torch.nn.Parameter(torch.empty((2, 3), device="cpu"))
    assert ordinary.is_cpu and not ordinary.is_meta
    assert original.device.type == "meta" and original.data_ptr() == 0
    constructor_kwargs = dict(original.__dict__, requires_grad=original.requires_grad)
    recreated = type(original)(original.to("meta"), **constructor_kwargs)
    assert recreated.is_meta and recreated.requires_grad
    assert tuple(recreated.shape) == (2, 3)
    assert recreated.dtype == original.dtype


def test_meta_parameter_registration_hook_reconstructs_public_parameter():
    old_registration = torch.nn.Module.register_parameter

    def register_meta(module, name, parameter):
        old_registration(module, name, parameter)
        if parameter is not None:
            current = module._parameters[name]
            kwargs = dict(current.__dict__, requires_grad=parameter.requires_grad)
            module._parameters[name] = type(current)(current.to("meta"), **kwargs)

    torch.nn.Module.register_parameter = register_meta
    try:
        layer = torch.nn.Linear(4, 3)
    finally:
        torch.nn.Module.register_parameter = old_registration
    assert layer.weight.is_meta and layer.bias.is_meta
    assert layer.weight.requires_grad and layer.bias.requires_grad
    layer.load_state_dict(
        {"weight": torch.ones((3, 4)), "bias": torch.zeros(3)}, assign=True)
    assert layer.weight.device.type == layer.bias.device.type == "cpu"
    assert layer(torch.ones((1, 4))).tolist() == [[4.] * 3]
