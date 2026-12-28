"""Compare every parameter and moment against the scalar Adam trajectory."""
from unittest.mock import patch

from _helpers.child_process import run_python_child

import numpy as np
import pytest

import jittor as jt
from jittor.optim.algorithms import adam
from jittor._runtime import dispatch


def _snapshot(values):
    jt.sync(values)
    return [x.detach().copy().float32().numpy().copy() for x in values]


def _native_trajectory(dtype, decay, fused):
    rng = np.random.RandomState(123)

    def tensor(shape):
        return jt.array(rng.normal(size=shape).astype("float32")).cast(dtype).stop_grad()

    params = [tensor(shape).start_grad() for shape in [(8192,), (3, 5), (6,), (11,)]]
    params[2].stop_grad()
    opt = jt.nn.Adam([dict(params=params[:3]), dict(params=params[3:], lr=.02)],
                     lr=.007, eps=.003, weight_decay=decay, fused=fused)
    for step in range(4):
        for group in opt.param_groups:
            group["grads"] = [tensor(p.shape) for p in group["params"]]
        if step == 1:
            opt.param_groups[0]["grads"][1] = None
        opt.step()
        yield _snapshot([x for group in opt.param_groups
                         for key in ("params", "m", "values") for x in group[key]])
    assert opt.param_groups[0]["param_steps"] == [4, 3, 0]
    assert opt.param_groups[1]["param_steps"] == [4]


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("decay", [0., .01])
def test_native_trajectory(dtype, decay):
    _assert_native_trajectory(dtype, decay)


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
@pytest.mark.parametrize("decay", [0., .01])
def test_native_backend_rounding(decay):
    with jt.flag_scope(cuda_kernel_math="backend"):
        _assert_native_trajectory("float32", decay)


def _assert_native_trajectory(dtype, decay):
    with jt.flag_scope(use_cuda=1):
        expected = list(_native_trajectory(dtype, decay, False))
        with patch.object(adam, "_cuda_adam_updates", wraps=adam._cuda_adam_updates) as provider:
            with dispatch.override_kernel("optim.adam_fused", "cuda", provider,
                                          supports=adam._supports_cuda_adam):
                actual = list(_native_trajectory(dtype, decay, None))
            assert provider.call_count == 8
        for reference, observed in zip(expected, actual):
            for a, b in zip(reference, observed):
                np.testing.assert_array_equal(a, b)


def test_cpu_opt_out():
    with jt.flag_scope(use_cuda=0), patch.object(adam, "select_kernel") as select:
        expected = list(_native_trajectory("float32", .01, False))
        actual = list(_native_trajectory("float32", .01, True))
        select.assert_not_called()
        for reference, observed in zip(expected, actual):
            for a, b in zip(reference, observed):
                np.testing.assert_array_equal(a, b)


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_native_unsupported_layout_and_dtype():
    with jt.flag_scope(use_cuda=1):
        z = jt.array(np.array([1 + 2j, 2 - 3j], dtype=np.complex64))
        assert not adam._supports_cuda_adam([(z, jt.zeros_like(z), jt.zeros_like(z), z.copy(), 0)])
        p = jt.array(np.arange(12, dtype="float32").reshape(3, 4))
        for param, grad in [(p, p.float16()), (p.transpose(1, 0), jt.ones((4, 3)))]:
            param.start_grad()
            optimizer = jt.nn.Adam([param], lr=.01, weight_decay=.01)
            optimizer.param_groups[0]["grads"] = [grad]
            with patch.object(adam, "adam_update", wraps=adam.adam_update) as scalar:
                optimizer.step()
                assert scalar.called
            param.sync()


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_native_overlapping_storage_falls_back_unfused():
    with jt.flag_scope(use_cuda=1):
        # Overlapping writable parameters with distinct starting pointers.
        base = jt.array(np.arange(1, 9, dtype="float32"))
        base.sync()
        p0 = base[:-1]._alias().start_grad()
        p1 = base[1:]._alias().start_grad()
        g0 = jt.ones((7,), dtype="float32") * 0.1
        g1 = jt.ones((7,), dtype="float32") * -0.2
        m0, v0 = jt.zeros((7,), dtype="float32"), jt.zeros((7,), dtype="float32")
        m1, v1 = jt.zeros((7,), dtype="float32"), jt.zeros((7,), dtype="float32")
        jt.sync([g0, g1, m0, v0, m1, v1])
        assert p0._mem_ptr_now != p1._mem_ptr_now
        assert not adam._supports_cuda_adam([(p0, m0, v0, g0, 0), (p1, m1, v1, g1, 0)])

        opt = jt.nn.Adam([p0, p1], lr=.01, weight_decay=.01)
        opt.param_groups[0]["grads"] = [g0, g1]
        with patch.object(adam, "adam_update", wraps=adam.adam_update) as scalar:
            opt.step()
            assert scalar.call_count == 2
        jt.sync([p0, p1])

        # Gradient partially overlapping writable parameter storage.
        base2 = jt.array(np.arange(1, 9, dtype="float32"))
        base2.sync()
        p = base2[:-1]._alias().start_grad()
        g = base2[1:]
        g.sync()
        m, v = jt.zeros((7,), dtype="float32"), jt.zeros((7,), dtype="float32")
        jt.sync([m, v])
        assert p._mem_ptr_now != g._mem_ptr_now
        assert not adam._supports_cuda_adam([(p, m, v, g, 0)])

        ref_base = jt.array(np.arange(1, 9, dtype="float32"))
        ref_base.sync()
        ref_p = ref_base[:-1]._alias().start_grad()
        ref_g = ref_base[1:]
        ref_g.sync()
        opt_auto = jt.nn.Adam([p], lr=.01, weight_decay=.01)
        opt_auto.param_groups[0]["grads"] = [g]
        opt_ref = jt.nn.Adam([ref_p], lr=.01, weight_decay=.01, fused=False)
        opt_ref.param_groups[0]["grads"] = [ref_g]
        with patch.object(adam, "adam_update", wraps=adam.adam_update) as scalar:
            opt_auto.step()
            assert scalar.call_count == 1
        opt_ref.step()
        jt.sync([p, ref_p])
        np.testing.assert_array_equal(p.numpy(), ref_p.numpy())

        # Pending (unallocated) overlapping slices without base.sync().
        lazy_base = jt.arange(1, 9).float32() * 1.5
        lp0 = lazy_base[:-1]._alias().start_grad()
        lp1 = lazy_base[1:]._alias().start_grad()
        assert lp0._mem_ptr_now == 0 and lp1._mem_ptr_now == 0
        assert not lp0._has_view_provenance() and not lp1._has_view_provenance()
        lm0, lv0 = jt.zeros((7,), dtype="float32"), jt.zeros((7,), dtype="float32")
        lm1, lv1 = jt.zeros((7,), dtype="float32"), jt.zeros((7,), dtype="float32")
        lg0 = jt.ones((7,), dtype="float32") * 0.1
        lg1 = jt.ones((7,), dtype="float32") * -0.2
        assert not adam._supports_cuda_adam([(lp0, lm0, lv0, lg0, 0), (lp1, lm1, lv1, lg1, 0)])
        lopt = jt.nn.Adam([lp0, lp1], lr=.01, weight_decay=.01)
        lopt.param_groups[0]["grads"] = [lg0, lg1]
        with patch.object(adam, "adam_update", wraps=adam.adam_update) as scalar:
            lopt.step()
            assert scalar.call_count == 2
        jt.sync([lp0, lp1])

        # Pending (unallocated) gradient slice overlapping lazy base parameter.
        lazy_base2 = jt.arange(1, 9).float32() * 1.5
        lp = lazy_base2[:-1]._alias().start_grad()
        lg = lazy_base2[1:]._alias()
        assert lp._mem_ptr_now == 0 and lg._mem_ptr_now == 0
        lm, lv = jt.zeros((7,), dtype="float32"), jt.zeros((7,), dtype="float32")
        assert not adam._supports_cuda_adam([(lp, lm, lv, lg, 0)])
        lopt2 = jt.nn.Adam([lp], lr=.01, weight_decay=.01)
        lopt2.param_groups[0]["grads"] = [lg]
        with patch.object(adam, "adam_update", wraps=adam.adam_update) as scalar:
            lopt2.step()
            assert scalar.call_count == 1
        jt.sync([lp])


@pytest.mark.skipif(not jt.has_cuda, reason="CUDA required")
def test_torch_adam():
    # tests/optim belongs to the native gate. Install the shim only in a child.
    run_python_child([__file__], env={"JITTOR_TORCH_SHIM": "1"}, check=True)


def _torch_trajectory(torch, dtype, decay, maximize, decoupled, **options):
    rng = np.random.RandomState(83)

    def tensor(shape):
        return torch.tensor(rng.normal(size=shape), dtype=dtype, device="cuda")

    params = [torch.nn.Parameter(tensor(shape), requires_grad=(i != 2))
              for i, shape in enumerate([(1024,), (2, 3), (8,), (13,)])]
    opt = torch.optim.Adam([dict(params=params[:3]), dict(params=params[3:], lr=.02)],
                           lr=.007, eps=.003, weight_decay=decay, maximize=maximize,
                           decoupled_weight_decay=decoupled, **options)
    for index in range(4):
        for i, p in enumerate(params):
            p.grad = None if (i == 1 and index == 1) else tensor(p.shape)
        grads = [p.grad for p in params if p.grad is not None]
        before = _snapshot(grads)
        opt.step()
        for unchanged, value in zip(before, _snapshot(grads)):
            np.testing.assert_array_equal(unchanged, value)
        yield _snapshot([x for group in opt.param_groups
                         for key in ("params", "m", "values") for x in group[key]])
    assert [int(opt.state[p]["step"]) for p in (params[0], params[1], params[3])] == [4, 3, 4]


def _capture(torch, compiled):
    p = torch.nn.Parameter(torch.tensor([.2, -.3], device="cuda"))
    opt = torch.optim.Adam([p], lr=.003, weight_decay=.01, maximize=True)

    def step():
        loss = p.square().sum()
        loss.backward()
        opt.step()
        opt.zero_grad()
        return loss.detach()

    runner = torch.compile(step, mode="reduce-overhead") if compiled else step
    try:
        for index in range(9):
            opt.param_groups[0].update(lr=.001 * (1 + index % 3), weight_decay=.01 + index * .002)
            runner().item()
        if compiled:
            assert runner.stats["graph"] > 0, (runner.stats, runner._graph_refused)
        assert int(opt.state[p]["step"]) == 9
        return _snapshot([p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"]])
    finally:
        if compiled:
            runner.invalidate()


def _torch_checks():
    import torch
    assert issubclass(torch.Tensor, jt.Var)
    with pytest.raises(NotImplementedError, match="amsgrad"):
        torch.optim.Adam([torch.nn.Parameter(torch.ones(2))], amsgrad=True)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for maximize in (False, True):
            args = (torch, dtype, .01, maximize, False)
            expected = list(_torch_trajectory(*args, fused=False, foreach=False))
            with patch.object(adam, "_cuda_adam_updates", wraps=adam._cuda_adam_updates) as provider:
                with dispatch.override_kernel("optim.adam_fused", "cuda", provider,
                                              supports=adam._supports_cuda_adam):
                    actual = list(_torch_trajectory(*args))
                    assert provider.call_count == 8
                    provider.reset_mock()
                    list(_torch_trajectory(*args, foreach=False))
                    assert not provider.called
                    provider.reset_mock()
                    explicit = list(_torch_trajectory(*args, fused=True, foreach=False))
                    assert provider.call_count == 8
                    for reference, observed in zip(expected, explicit):
                        for a, b in zip(reference, observed):
                            np.testing.assert_array_equal(a, b)
            for reference, observed in zip(expected, actual):
                for a, b in zip(reference, observed):
                    np.testing.assert_array_equal(a, b)
    # The existing AdamW provider accumulates in FP32. Use its dtype
    # budgets for controls, keeping coupled decay bit-exact above.
    for dtype, rtol, atol in [(torch.float32, 1e-5, 1e-7),
                              (torch.float16, 2e-3, 2e-3),
                              (torch.bfloat16, 2e-2, 2e-2)]:
        for decay, decoupled in [(0., False), (0., True), (.01, True)]:
            for maximize in (False, True):
                args = (torch, dtype, decay, maximize, decoupled)
                for reference, observed in zip(_torch_trajectory(*args, fused=False, foreach=False),
                                               _torch_trajectory(*args)):
                    for a, b in zip(reference, observed):
                        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)
    p = torch.nn.Parameter(torch.tensor([1., 2.], device="cuda"))
    opt = torch.optim.Adam([p], lr=.01, weight_decay=.01)
    alias = p.detach()
    for _ in range(3):
        before = p.detach().cpu().numpy().copy()
        pending = p.detach().clone()
        version = p._autograd_version()
        p.grad = torch.tensor([.1, -.2], device="cuda")
        opt.step()
        assert p.data_ptr() == alias.data_ptr()
        assert p._autograd_version() == alias._autograd_version() > version
        assert p.is_leaf and p.requires_grad
        np.testing.assert_array_equal(pending.cpu().numpy(), before)
        np.testing.assert_array_equal(alias.cpu().numpy(), p.detach().cpu().numpy())
    for reference, observed in zip(_capture(torch, False), _capture(torch, True)):
        np.testing.assert_array_equal(reference, observed)


if __name__ == "__main__":
    with jt.flag_scope(use_cuda=1):
        _torch_checks()
