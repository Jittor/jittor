"""Foreach writes must preserve pre-write reads, storage and autograd edges."""
import jittor as jt
import numpy as np
import pytest
import torch

from _helpers.device_types import instantiate_device_type_tests, onlyCUDA
from jittor.compat.torch import foreach


def _array(t):
    t = t.detach()
    if t.dtype == torch.bfloat16:
        t = t.float()
    return t.cpu().numpy().copy()


def _ready(t):
    t.sync()
    return t


class TestForeachInplace:
    def test_binary_and_ternary_match_staged(self, device):
        y = _ready(torch.tensor([1.43, 2.17], device=device))
        z = _ready(torch.tensor([0.71, 1.35], device=device))
        for name, args, kwargs in (
            ("add", ([y],), {"alpha": .375}), ("sub", ([y],), {"alpha": .123}),
            ("mul", ([y],), {}), ("div", ([y],), {}), ("div", (1.25,), {}),
            ("addcmul", ([y], [z]), {"scalars": [.375]}),
            ("addcdiv", ([y], [z]), {"value": -.75}),
            ("lerp", ([y], .25), {}), ("lerp", ([y], [z]), {}),
            ("pow", ([y],), {}), ("pow", (1.005,), {}),
            ("maximum", ([y],), {}), ("minimum", ([y],), {}),
            ("clamp_min", (1.5,), {}), ("clamp_max", ([z],), {}),
        ):
            x = _ready(torch.tensor([.9241, 2.841], device=device))
            expected = _array(getattr(torch, "_foreach_" + name)([x], *args, **kwargs)[0])
            before = x._saved_storage_version()
            assert getattr(torch, "_foreach_" + name + "_")((x,), *args, **kwargs) is None
            assert x.device.type == device
            assert x._saved_storage_version()[1] == before[1]
            np.testing.assert_array_equal(_array(x), expected, err_msg=name)

    def test_unary_retains_aliases(self, device):
        for name in foreach._UNARY_NAMES:
            x = _ready(torch.tensor([.25, .75], device=device))
            alias = _ready(x.detach())
            expected = _array(getattr(torch, "_foreach_" + name)([x])[0])
            assert getattr(torch, "_foreach_" + name + "_")([x]) is None
            np.testing.assert_array_equal(_array(alias), expected, err_msg=name)

    def test_scalar_list_casts_and_rounding(self, device):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            x = _ready(torch.tensor([.9241, 2.841], dtype=dtype, device=device))
            y = _ready(torch.tensor([1.43, 2.17], dtype=dtype, device=device))
            expected = x.clone()
            expected.copy_(torch._foreach_add([x], [y], alpha=.375)[0])
            _ready(expected)
            torch._foreach_add_([x], [y], alpha=.375)
            assert x.dtype == dtype
            np.testing.assert_array_equal(_array(x), _array(expected))
        x = torch.tensor([1, 2], device=device)
        y = torch.tensor([3., 4.], device=device)
        torch._foreach_add_([x, y], [1, -.25])
        np.testing.assert_array_equal(_array(x), [2, 3])
        np.testing.assert_array_equal(_array(y), [2.75, 3.75])

    def test_replaced_storage_has_independent_token(self, device):
        a = _ready(torch.tensor([1., 2.], device=device))
        b = _ready(torch.tensor([3., 4.], device=device))
        holder = _ready(torch.zeros(2, device=device))
        holder.data = a
        alias = _ready(holder.detach())
        assert a._saved_storage_version()[1] != alias._saved_storage_version()[1]
        assert a._mem_ptr_now == alias._mem_ptr_now != 0
        with torch.no_grad():
            assert not foreach._can_stream(torch, [a, b], ([b, alias],))
            torch._foreach_add_([a, b], [b, alias])
        np.testing.assert_array_equal(_array(a), [4., 6.])
        np.testing.assert_array_equal(_array(b), [4., 6.])

    def test_backward_reads_prewrite_data_and_dlpack(self, device):
        for kind in ("data", "dlpack"):
            x = torch.tensor([2., 3.], device=device, requires_grad=True)
            out = _ready(x * 2)
            if kind == "data":
                rhs = out.data
                expected = [8., 12.]
            else:
                # Import only the final element and broadcast it across out.
                # Its new token and starting address both differ from out's.
                rhs = torch.from_dlpack(_ready(out.detach()[1:])).detach()
                _ready(rhs)
                assert rhs._mem_ptr_now == out._mem_ptr_now + out.element_size()
                assert not rhs._step_guarded_storage_version()
                expected = [12., 12.]
            torch._foreach_mul_([out], [rhs])
            out.sum().backward()
            np.testing.assert_array_equal(_array(x.grad), expected)

    def test_parameter_and_buffer_preflight(self, device):
        first = _ready(torch.tensor([1., 2.], device=device))
        version = first._saved_storage_version()
        with torch.no_grad():
            for wrap in (lambda x: torch.nn.Parameter(x, requires_grad=False), torch.nn.Buffer):
                integer = _ready(wrap(torch.tensor([2, 3], device=device)))
                with pytest.raises(RuntimeError, match="cast"):
                    torch._foreach_add_([integer], 1.5)
                with pytest.raises(RuntimeError, match="cast"):
                    torch._foreach_add_([first, integer], [1., 1.5])
                np.testing.assert_array_equal(_array(integer), [2, 3])

                dst = _ready(wrap(torch.ones(2, device=device)))
                with pytest.raises(RuntimeError, match="shape"):
                    torch._foreach_add_([first, dst], [1., torch.ones((2, 2), device=device)])
                assert first._saved_storage_version() == version
                np.testing.assert_array_equal(_array(first), [1., 2.])

        weight = _ready(torch.nn.Parameter(torch.tensor([2., 3.], device=device)))
        alias = _ready(weight.detach())
        with torch.no_grad():
            torch._foreach_add_([first, weight], [1., first])
        assert weight.requires_grad and weight.is_leaf
        np.testing.assert_array_equal(_array(alias), [3., 5.])

    def test_float_alpha_rejected_before_integral_write(self, device):
        first = _ready(torch.tensor([1., 2.], device=device))
        integer = _ready(torch.tensor([2, 3], device=device))
        other = _ready(torch.tensor([4, 5], device=device))
        mask = _ready(torch.tensor([True, False], device=device))
        before = first._saved_storage_version()
        for op in (torch._foreach_add_, torch._foreach_sub_):
            with pytest.raises(RuntimeError, match="alpha"):
                op([integer], [other], alpha=1.0)
            with pytest.raises(RuntimeError, match="alpha"):
                op([first, integer], [first, other], alpha=1.0)
            with pytest.raises(RuntimeError, match="alpha"):
                op([mask], [mask], alpha=1.0)
            assert first._saved_storage_version() == before
            np.testing.assert_array_equal(_array(integer), [2, 3])
        torch._foreach_add_([integer], [other], alpha=1)
        torch._foreach_sub_([first], [first], alpha=1.0)
        np.testing.assert_array_equal(_array(integer), [6, 8])
        np.testing.assert_array_equal(_array(first), [0., 0.])

    def test_dtype_errors_are_atomic(self, device):
        a = _ready(torch.tensor([1., 2.], device=device))
        b = _ready(torch.tensor([3., 4.], device=device))
        integer = _ready(torch.tensor([1, 2], device=device))
        mask = _ready(torch.tensor([True, False], device=device))
        before = a._saved_storage_version()
        with pytest.raises(RuntimeError, match="cast"):
            torch._foreach_add_([a, integer], [1., 1.5])
        with pytest.raises(RuntimeError, match="bool"):
            torch._foreach_sub_([a, b], [b, mask], alpha=2)
        with pytest.raises(RuntimeError, match="bool"):
            torch._foreach_sub_([a, mask], 1, alpha=2)
        with pytest.raises(RuntimeError, match="addcdiv"):
            torch._foreach_addcdiv_([a, b], [b, integer], [b, integer])
        for op in (torch._foreach_add_, torch._foreach_sub_):
            with pytest.raises(OverflowError):
                op([a, b], [1, 2**62], alpha=4)
        overlap = _ready(b.as_strided((2,), (0,)).data)
        assert not overlap._is_view() and not overlap._storage_is_contiguous()
        with pytest.raises(RuntimeError, match="overlap"):
            torch._foreach_add_([a, overlap], 1.)
        assert a._saved_storage_version() == before
        np.testing.assert_array_equal(_array(a), [1., 2.])
        np.testing.assert_array_equal(_array(integer), [1, 2])

    @onlyCUDA
    def test_cpu_scalar_tensor_on_cuda(self, device):
        x = _ready(torch.ones(2, device=device))
        torch._foreach_add_([x], torch.tensor(2., device="cpu"))
        assert x.device.type == device
        np.testing.assert_array_equal(_array(x), [3., 3.])

    @onlyCUDA
    def test_reciprocal_and_addcdiv_peak(self, device):
        xs = [_ready(torch.ones(4096, device=device)) for _ in range(128)]
        ys = [_ready(torch.ones_like(t)) for t in xs]
        zs = [_ready(torch.ones_like(t)) for t in xs]
        one_result = xs[0].numel() * xs[0].element_size()
        with torch.no_grad():
            for run in (lambda: torch._foreach_add_(xs[:2], xs[1::-1]),
                        lambda: torch._foreach_addcdiv_(xs, ys, zs, value=.125)):
                run()
                jt.sync_all(True)
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                run()
                jt.sync_all(True)
                torch.cuda.synchronize()
                assert torch.cuda.max_memory_allocated() - before <= one_result
                assert torch.cuda.memory_allocated() <= before

    def test_duplicate_and_later_reads(self, device):
        def pair():
            return [_ready(torch.tensor(v, device=device)) for v in ([1., 2.], [3., 4.])]

        a, b = pair()
        torch._foreach_add_([a, a], [1., 2.])
        np.testing.assert_array_equal(_array(a), [3., 4.])
        a, b = pair()
        torch._foreach_add_([a, b], [b, a])
        np.testing.assert_array_equal(_array(a), [4., 6.])
        np.testing.assert_array_equal(_array(b), [4., 6.])
        a, b = pair()
        torch._foreach_add_([a, b], a)
        np.testing.assert_array_equal(_array(b), [4., 6.])
        a, b = pair()
        alias = _ready(a.detach())
        torch._foreach_addcmul_([a, b], [b, b], [b, alias])
        np.testing.assert_array_equal(_array(b), [6., 12.])

    def test_no_grad_reciprocal_updates(self, device):
        with torch.no_grad():
            for alpha in (1, .375):
                a = _ready(torch.tensor([1., 2.], device=device))
                b = _ready(torch.tensor([3., 4.], device=device))
                versions = [t._saved_storage_version() for t in (a, b)]
                torch._foreach_add_([a, b], [b, a], alpha=alpha)
                for t, before in zip((a, b), versions):
                    assert t._saved_storage_version()[1:] == [before[1], before[2] + 1]
                np.testing.assert_array_equal(_array(a), [1. + 3. * alpha, 2. + 4. * alpha])
                np.testing.assert_array_equal(_array(b), [3. + alpha, 4. + 2. * alpha])

    def test_staged_addcdiv_with_later_reader(self, device):
        with torch.no_grad():
            a = _ready(torch.tensor([2., 4.], device=device))
            b = _ready(torch.tensor([6., 8.], device=device))
            divisor = _ready(torch.tensor([2., 2.], device=device))
            torch._foreach_addcdiv_([a, b], [b, a], [divisor, divisor], value=.5)
            np.testing.assert_array_equal(_array(a), [3.5, 6.])
            np.testing.assert_array_equal(_array(b), [6.5, 9.])

    def test_views_and_broadcast(self, device):
        x = torch.arange(10, device=device, dtype=torch.float32)
        torch._foreach_add_([x[:6], x[4:]], [10., 20.])
        np.testing.assert_array_equal(_array(x), np.arange(10) + ([10] * 4 + [20] * 6))
        x = torch.arange(10, device=device, dtype=torch.float32)
        y = torch.ones(6, device=device)
        torch._foreach_add_([x[:6], y], [1., x[4:]])
        np.testing.assert_array_equal(_array(y), np.arange(5, 11))
        z = torch.ones((2, 2), device=device)
        torch._foreach_mul_([z], torch.tensor([2., 3.], device=device))
        np.testing.assert_array_equal(_array(z), [[2., 3.], [2., 3.]])

    def test_late_errors_are_atomic(self, device):
        a = _ready(torch.tensor([1., 2.], device=device))
        b = _ready(torch.ones(2, device=device))
        leaf = _ready(torch.ones(2, device=device, requires_grad=True))
        version = a._saved_storage_version()
        with pytest.raises(RuntimeError, match="leaf Variable"):
            torch._foreach_add_([a, leaf], 2.)
        with pytest.raises(RuntimeError, match="shape"):
            torch._foreach_mul_([a, b], [b, _ready(torch.ones((2, 2), device=device))])
        with pytest.raises(RuntimeError):
            torch._foreach_lerp_([a, b], [b, a], [1.])
        with pytest.raises(TypeError):
            torch._foreach_neg_([a, 1])
        assert a._saved_storage_version() == version
        np.testing.assert_array_equal(_array(a), [1., 2.])
        with torch.no_grad():
            torch._foreach_add_([leaf], [leaf])
        assert leaf.requires_grad and leaf.is_leaf
        np.testing.assert_array_equal(_array(leaf), [2., 2.])

    def test_nonleaf_both_gradients(self, device):
        for name, dx, dy in (("add", [2., 2.], [1., 1.]),
                             ("sub", [2., 2.], [-1., -1.]),
                             ("mul", [4., 8.], [4., 8.]),
                             ("div", [1., .5], [-1., -.5])):
            x = torch.tensor([2., 4.], device=device, requires_grad=True)
            y = torch.tensor([2., 4.], device=device, requires_grad=True)
            out = _ready(x * 2)
            getattr(torch, "_foreach_" + name + "_")([out], [_ready(y)])
            out.sum().backward()
            np.testing.assert_array_equal(_array(x.grad), dx)
            np.testing.assert_array_equal(_array(y.grad), dy)
        x = torch.tensor([2., 4.], device=device, requires_grad=True)
        out = x * 2
        torch._foreach_add_([out], [out])
        out.sum().backward()
        np.testing.assert_array_equal(_array(x.grad), [4., 4.])

    def test_saved_inputs_for_backward(self, device):
        for name, dx, dy, dz in (
            ("pow", [16., 32.], np.log([4., 8.]) * [16., 64.], None),
            ("addcmul", [2., 2.], [1., 2.], [2., 2.]),
            ("addcdiv", [2., 2.], [1., .5], [-2., -.5]),
            ("lerp", [1.5, 1.5], [.25, .25], None),
        ):
            x = torch.tensor([2., 4.], device=device, requires_grad=True)
            y = torch.tensor([2., 2.], device=device, requires_grad=True)
            z = torch.tensor([1., 2.], device=device, requires_grad=True)
            out = x * 2
            args = {"pow": ([y],), "lerp": ([y], .25)}.get(name, ([y], [z]))
            getattr(torch, "_foreach_" + name + "_")([out], *args)
            out.sum().backward()
            np.testing.assert_array_equal(_array(x.grad), dx)
            np.testing.assert_allclose(_array(y.grad), dy, rtol=1e-6)
            if dz is not None:
                np.testing.assert_array_equal(_array(z.grad), dz)

    def test_late_unsupported_scalar_combination(self, device):
        a = _ready(torch.ones(2, device=device))
        b = _ready(torch.ones(2, device=device))
        with pytest.raises(ZeroDivisionError):
            torch._foreach_addcdiv_([a, b], [b, 1], [b, 0])
        np.testing.assert_array_equal(_array(a), [1., 1.])

    @onlyCUDA
    def test_device_mismatch_is_atomic(self, device):
        x = _ready(torch.ones(2, device=device))
        y = _ready(torch.ones(2, device=device))
        with pytest.raises(RuntimeError):
            torch._foreach_add_([x, y], [y, torch.ones(2, device="cpu")])
        with torch.no_grad(), pytest.raises(RuntimeError):
            torch._foreach_add_([x, torch.nn.Parameter(y)],
                                [y, torch.nn.Buffer(torch.ones(2, device="cpu"))])
        np.testing.assert_array_equal(_array(x), [1., 1.])

    @onlyCUDA
    def test_ready_add_uses_no_temporary_storage(self, device):
        xs = [_ready(torch.ones(4096, device=device)) for _ in range(16)]
        ys = [_ready(torch.ones(4096, device=device)) for _ in xs]
        with torch.no_grad():
            torch._foreach_add_(xs, ys)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            torch._foreach_add_(xs, ys)
            torch.cuda.synchronize()
            assert torch.cuda.max_memory_allocated() <= before
        assert xs[-1][0].item() == 3.

    def test_scalar_scalars_and_weights_kwargs(self, device):
        binary_ops = ("add", "sub", "mul", "div", "maximum", "minimum", "clamp_min", "clamp_max")
        for name in binary_ops:
            out_fn = getattr(torch, "_foreach_" + name)
            inp_fn = getattr(torch, "_foreach_" + name + "_")

            xs = [_ready(torch.tensor([2., 4.], device=device)), _ready(torch.tensor([6., 8.], device=device))]
            expected_s = [_array(t) for t in out_fn(xs, 2.0)]
            got_s = [_array(t) for t in out_fn(xs, scalar=2.0)]
            got_s0d = [_array(t) for t in out_fn(xs, scalar=torch.tensor(2.0, device=device))]
            for e, g, g0 in zip(expected_s, got_s, got_s0d):
                np.testing.assert_allclose(g, e, rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(g0, e, rtol=1e-6, atol=1e-6)

            clones = [_ready(t.clone()) for t in xs]
            assert inp_fn(clones, scalar=2.0) is None
            for e, c in zip(expected_s, clones):
                np.testing.assert_allclose(_array(c), e, rtol=1e-6, atol=1e-6)

            expected_l = [_array(t) for t in out_fn(xs, [2.0, 4.0])]
            got_l = [_array(t) for t in out_fn(xs, scalars=[2.0, 4.0])]
            clones_l = [_ready(t.clone()) for t in xs]
            assert inp_fn(clones_l, scalars=(2.0, 4.0)) is None
            for e, g, c in zip(expected_l, got_l, clones_l):
                np.testing.assert_allclose(g, e, rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(_array(c), e, rtol=1e-6, atol=1e-6)

        xs = [_ready(torch.tensor([1., 2.], device=device)), _ready(torch.tensor([3., 4.], device=device))]
        t1 = [_ready(torch.tensor([2., 2.], device=device)), _ready(torch.tensor([4., 4.], device=device))]
        t2 = [_ready(torch.tensor([2., 4.], device=device)), _ready(torch.tensor([2., 2.], device=device))]
        for name in ("addcmul", "addcdiv"):
            out_fn = getattr(torch, "_foreach_" + name)
            inp_fn = getattr(torch, "_foreach_" + name + "_")
            s1d = torch.tensor([0.5, 0.25], device=device)
            expected = [_array(t) for t in out_fn(xs, t1, t2, [0.5, 0.25])]
            got_list = [_array(t) for t in out_fn(xs, t1, t2, scalars=[0.5, 0.25])]
            got_tensor = [_array(t) for t in out_fn(xs, t1, t2, scalars=s1d)]
            got_pos_tensor = [_array(t) for t in out_fn(xs, t1, t2, s1d)]
            clones = [_ready(t.clone()) for t in xs]
            assert inp_fn(clones, t1, t2, scalars=s1d) is None
            clones_pos = [_ready(t.clone()) for t in xs]
            assert inp_fn(clones_pos, t1, t2, s1d) is None
            for e, gl, gt, gp, c, cp in zip(expected, got_list, got_tensor, got_pos_tensor, clones, clones_pos):
                np.testing.assert_allclose(gl, e, rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(gt, e, rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(gp, e, rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(_array(c), e, rtol=1e-6, atol=1e-6)
                np.testing.assert_allclose(_array(cp), e, rtol=1e-6, atol=1e-6)
            got_v0d = [_array(t) for t in out_fn(xs, t1, t2, value=torch.tensor(0.5, device=device))]
            exp_v0d = [_array(t) for t in out_fn(xs, t1, t2, value=0.5)]
            for e, gv in zip(exp_v0d, got_v0d):
                np.testing.assert_allclose(gv, e, rtol=1e-6, atol=1e-6)

        ws = [_ready(torch.tensor([0.25, 0.5], device=device)), _ready(torch.tensor([0.5, 0.75], device=device))]
        lerp_exp = [_array(torch.lerp(a, b, w)) for a, b, w in zip(xs, t1, ws)]
        lerp_got = [_array(t) for t in torch._foreach_lerp(xs, t1, weights=ws)]
        lerp_clones = [_ready(t.clone()) for t in xs]
        assert torch._foreach_lerp_(lerp_clones, t1, weights=ws) is None
        for e, g, c in zip(lerp_exp, lerp_got, lerp_clones):
            np.testing.assert_allclose(g, e, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(_array(c), e, rtol=1e-6, atol=1e-6)

        ema = [_ready(torch.tensor([1., 2.], device=device)), _ready(torch.tensor([3., 4.], device=device))]
        src = [_ready(torch.tensor([5., 6.], device=device)), _ready(torch.tensor([7., 8.], device=device))]
        with torch.no_grad():
            torch._foreach_mul_(ema, scalar=0.9)
            torch._foreach_add_(ema, src, alpha=0.1)
        np.testing.assert_allclose(_array(ema[0]), [1.4, 2.4], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(_array(ema[1]), [3.4, 4.4], rtol=1e-6, atol=1e-6)

        with pytest.raises(TypeError):
            torch._foreach_add(xs, scalar=1.0, alpha=1)
        with pytest.raises(TypeError):
            torch._foreach_sub_(xs, scalars=[1.0, 2.0], alpha=1)
        with pytest.raises(TypeError):
            torch._foreach_mul_(xs, scalar=[1.0, 2.0])
        with pytest.raises(TypeError):
            torch._foreach_mul_(xs, scalar=torch.ones(2, device=device))
        with pytest.raises(TypeError):
            torch._foreach_mul(xs, scalar=torch.tensor(2.0, device=device, requires_grad=True))
        with pytest.raises(TypeError):
            torch._foreach_mul_(xs, scalars=1.0)
        with pytest.raises(TypeError):
            torch._foreach_mul_(xs, scalars=[torch.tensor(1.0, device=device), torch.tensor(2.0, device=device)])
        with pytest.raises(TypeError):
            torch._foreach_mul(xs, t1, scalar=2.0)
        with pytest.raises(TypeError):
            torch._foreach_mul(xs)
        with pytest.raises(TypeError):
            torch._foreach_addcmul(xs, t1, t2, value=0.5, scalars=[0.5, 0.25])
        with pytest.raises(TypeError):
            torch._foreach_addcmul(xs, t1, t2, [0.5, 0.25], value=0.5)
        with pytest.raises(TypeError):
            torch._foreach_addcmul(xs, t1, t2, value=[0.5, 0.25])
        with pytest.raises(TypeError):
            torch._foreach_addcmul(xs, t1, t2, value=torch.tensor([0.5, 0.25], device=device))
        with pytest.raises(TypeError):
            torch._foreach_addcmul(xs, t1, t2, value=torch.tensor(0.5, device=device, requires_grad=True))
        with pytest.raises(TypeError):
            torch._foreach_addcmul(xs, t1, t2, scalars=0.5)
        with pytest.raises(RuntimeError, match="dimension 1"):
            torch._foreach_addcmul(xs, t1, t2, scalars=torch.ones((2, 1), device=device))
        with pytest.raises(RuntimeError, match="dimension 1"):
            torch._foreach_addcmul(xs, t1, t2, scalars=torch.tensor(0.5, device=device))
        with pytest.raises(RuntimeError, match="dimension 1"):
            torch._foreach_addcmul(xs, t1, t2, torch.tensor(0.5, device=device))
        with pytest.raises(RuntimeError):
            torch._foreach_addcmul(xs, t1, t2, scalars=torch.ones(3, device=device))
        with pytest.raises(TypeError):
            torch._foreach_lerp(xs, t1, weights=[0.5, 0.25])
        with pytest.raises(TypeError):
            torch._foreach_lerp(xs, t1, weight=0.5, weights=ws)


instantiate_device_type_tests(TestForeachInplace, globals())


def test_foreign_imports_with_distinct_tokens():
    data = np.arange(10, dtype=np.float32)
    a = torch.from_dlpack(data[:6])
    b = torch.from_dlpack(data[4:])
    assert a._saved_storage_version()[1] != b._saved_storage_version()[1]
    assert not a._step_guarded_storage_version()
    y = torch.ones(6, device="cpu")
    # The DLPack producer can import as a trainable leaf.
    with torch.no_grad():
        torch._foreach_add_([a, y], [10., b])
    np.testing.assert_array_equal(_array(y), np.arange(5, 11))
    np.testing.assert_array_equal(data[:6], np.arange(6) + 10)


def test_guard_leaves_pending_and_exposed_storage_alone():
    x = torch.ones(4, device="cpu")
    version = x._host_cache_version()
    finished = x.is_finished
    assert not foreach._can_stream(torch, [x, x], ())
    assert x.is_finished == finished and x._host_cache_version() == version
    _ready(x)
    assert foreach._can_stream(torch, [x], ())
    x.data_ptr()
    assert not foreach._can_stream(torch, [x], ())


def test_custom_tensor_is_not_streamed():
    class Custom(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return NotImplemented

    t = torch.Tensor._make_subclass(Custom, _ready(torch.ones(2)), False)
    assert not foreach._can_stream(torch, [t], ())
    assert not foreach._can_stream(torch, [_ready(torch.ones(2))], ([t],))


def test_staged_operations_skip_stream_guard(monkeypatch):
    def unexpected_guard(*args):
        pytest.fail("staged operation inspected streaming eligibility")

    monkeypatch.setattr(foreach, "_can_stream", unexpected_guard)
    with torch.no_grad():
        y = _ready(torch.ones(2, device="cpu"))
        for name, args in (("pow", (2.,)), ("clamp_min", (.5,)), ("clamp_max", (.5,)),
                           ("maximum", ([y],)), ("minimum", ([y],)), ("sqrt", ()),
                           ("addcdiv", ([y], [y]))):
            x = _ready(torch.ones(2, device="cpu"))
            foreach.FOREACH_OPS["_foreach_" + name + "_"]([x], *args)


def test_foreach_torch_function_dispatch():
    calls = []

    class Decline(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append((cls, func, types, args, kwargs))
            return NotImplemented

    class Accept(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append((cls, func, types, args, kwargs))
            return "handled"

    a = torch.Tensor._make_subclass(Decline, _ready(torch.ones(2)), False)
    b = torch.Tensor._make_subclass(Accept, _ready(torch.ones(2)), False)
    items, other = [a], [b]
    for op in (torch._foreach_add, torch._foreach_add_):
        calls.clear()
        assert op(items, other, alpha=.5) == "handled"
        assert [call[0] for call in calls] == [Decline, Accept]
        for _, func, types, args, kwargs in calls:
            assert func is op and types == (Decline, Accept)
            assert args[0] is items and args[1] is other and kwargs == {"alpha": .5}
    assert torch._foreach_neg_([b]) == "handled"
    assert torch._foreach_mul([torch.ones(2)], other=[b]) == "handled"
    assert torch._foreach_mul_([b], scalar=0.5) == "handled"
    with pytest.raises(TypeError, match="no implementation found"):
        torch._foreach_abs_(items)
