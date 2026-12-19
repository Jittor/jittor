"""Torch-compat ROCm training, BF16/FP32 AdamW, fused SGD, grad norm/scale, and strided linear grad tests."""

import pytest
import jittor as jt

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


# ========================================================================
# test_rocm_training.py
# ========================================================================

import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import override_kernel, registered_kernel



def test_rocm_default_adamw_uses_fused_provider_and_matches_opt_out():
    from jittor.backends.rocm.kernels import optim
    raw = np.random.RandomState(196).normal(size=(17, 23)).astype("float32")
    seed = torch.tensor(np.random.RandomState(197).normal(size=raw.shape).astype("float32"),
                        device="cuda")

    def train(fused=None):
        parameter = torch.nn.Parameter(torch.tensor(raw, device="cuda"))
        optimizer = torch.optim.AdamW([parameter], lr=1e-3, weight_decay=.01, fused=fused)
        for _ in range(4):
            optimizer.zero_grad(set_to_none=True)
            (parameter.square() * seed).sum().backward()
            optimizer.step()
        parameter.sync()
        assert parameter.location() == "device"
        return parameter.detach().cpu().numpy().copy()

    calls = []
    original = registered_kernel("optim.adamw_fused", "rocm")
    assert original is not None
    def traced(*args):
        calls.append(True)
        return original(*args)
    with override_kernel("optim.adamw_fused", "rocm", traced, supports=optim._supports_adamw):
        reference = train(False)
        assert calls == []
        actual = train()
    assert len(calls) == 4
    np.testing.assert_allclose(actual, reference, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rocm_amp_conv2d_forward_backward(dtype):
    raw = np.arange(2*3*7*8, dtype="float32").reshape(2,3,7,8) % 7 / 8
    weight = np.arange(4*3*3*2, dtype="float32").reshape(4,3,3,2) % 5 / 8
    x = torch.tensor(raw, device="cuda", requires_grad=True)
    w = torch.tensor(weight, device="cuda", requires_grad=True)
    with torch.autocast(device_type="cuda", dtype=dtype):
        y = torch.nn.functional.conv2d(x, w, stride=(2,1), padding=(1,0))
    y.sync()
    assert y.location() == "device" and y.dtype == dtype
    y.float().sum().backward()
    for value in (x.grad, w.grad):
        value.sync()
        assert value.location() == "device" and value.dtype == torch.float32
        assert np.isfinite(value.cpu().numpy()).all()
    with torch.no_grad():
        reference = torch.nn.functional.conv2d(x.float(), w.float(), stride=(2,1), padding=(1,0))
        np.testing.assert_allclose(y.float().cpu().numpy(), reference.cpu().numpy(),
                                   rtol=0.008, atol=0.005)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rocm_amp_layer_norm_and_cross_entropy_use_fp32(dtype):
    raw = np.random.RandomState(198).normal(size=(4, 17)).astype("float32")
    labels = torch.tensor([1, 3, 5, 7], device="cuda", dtype=torch.long)
    x = torch.tensor(raw, device="cuda", requires_grad=True)
    weight = torch.ones(17, device="cuda", requires_grad=True)
    bias = torch.zeros(17, device="cuda", requires_grad=True)
    with torch.autocast(device_type="cuda", dtype=dtype):
        y = torch.nn.functional.layer_norm(x, (17,), weight, bias)
        loss = torch.nn.functional.cross_entropy(y, labels)
    assert y.dtype == torch.float32 and loss.dtype == torch.float32
    loss.backward()
    grad = x.grad.detach().cpu().numpy().copy()
    z = torch.tensor(raw, device="cuda", requires_grad=True)
    reference = torch.nn.functional.cross_entropy(
        torch.nn.functional.layer_norm(z, (17,), weight.detach(), bias.detach()), labels)
    reference.backward()
    np.testing.assert_allclose(loss.detach().cpu().numpy(), reference.detach().cpu().numpy(),
                               rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(grad, z.grad.cpu().numpy(), rtol=2e-5, atol=2e-6)


def test_rocm_bfloat16_unary_math_on_torch_frontend():
    raw = np.array([.25, .5, 1., 2., 4.], dtype="float32")
    x = torch.tensor(raw, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        for op, reference in ((torch.log, np.log), (torch.sqrt, np.sqrt), (torch.exp, np.exp)):
            y = op(x)
            y.sync()
            assert y.location() == "device" and y.dtype == torch.bfloat16
            np.testing.assert_allclose(y.float().cpu().numpy(), reference(raw), rtol=0.008, atol=0.002)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rocm_amp_batchnorm_preserves_activation_dtype(dtype):
    rng = np.random.RandomState(201)
    x = torch.tensor(rng.normal(size=(2, 4, 5, 7)).astype("float32"),
                     device="cuda", dtype=dtype, requires_grad=True)
    w = torch.ones(4, device="cuda", requires_grad=True)
    b = torch.zeros(4, device="cuda", requires_grad=True)
    mean = torch.zeros(4, device="cuda")
    var = torch.ones(4, device="cuda")
    with torch.autocast(device_type="cuda", dtype=dtype):
        y = torch.nn.functional.batch_norm(x, mean, var, w, b, training=True)
    y.sync()
    assert y.location() == "device" and y.dtype == dtype
    raw = x.float().detach().cpu().numpy()
    expected = (raw-raw.mean((0,2,3),keepdims=True))/np.sqrt(raw.var((0,2,3),keepdims=True)+1e-5)
    np.testing.assert_allclose(y.float().cpu().numpy(), expected, rtol=0.008, atol=0.002)
    y.float().sum().backward()
    assert x.grad is not None
    x.grad.sync()
    assert x.grad.location() == "device"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rocm_low_precision_maxpool_backward(dtype):
    raw = np.arange(2*3*8*8,dtype="float32").reshape(2,3,8,8) % 19
    x = torch.tensor(raw, device="cuda", dtype=dtype, requires_grad=True)
    y = torch.nn.functional.max_pool2d(x, 2, stride=2)
    y.sync()
    assert y.location() == "device" and y.dtype == dtype
    expected = raw.reshape(2,3,4,2,4,2).max((3,5))
    np.testing.assert_array_equal(y.float().cpu().numpy(), expected)
    y.float().sum().backward()
    x.grad.sync()
    assert x.grad.location() == "device"
    np.testing.assert_array_equal(x.grad.float().cpu().numpy().sum((2,3)),
                                  np.full((2,3),16))


def test_rocm_bf16_mixed_ternary_backward():
    x = torch.tensor(np.linspace(-1,1,128,dtype="float32"),device="cuda",requires_grad=True)
    mask = x > 0
    with torch.autocast("cuda",dtype=torch.bfloat16):
        narrow = x.to(torch.bfloat16)
        y = torch.where(mask, narrow, x.float())
        loss = (y.float().square()).sum()
    loss.backward()
    x.grad.sync()
    assert x.grad.location() == "device"
    assert np.isfinite(x.grad.cpu().numpy()).all()


# ========================================================================
# test_torch_rocm_bf16_adamw.py
# ========================================================================

import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime import step_capture
from jittor._runtime.dispatch import select_kernel



def snap(tensor):
    tensor.sync()
    assert tensor.location() == 'device'
    return tensor.detach().float().cpu().numpy().copy()


def trajectory(*, compiled=False, unfused=False, rebind=False):
    rng = np.random.default_rng(173)
    # Exercise scalar, 64-bit and 128-bit vector paths across multiple
    # staged AdamW blocks, including an incomplete final block.
    sizes = (1031, 4100, 8200)
    params = [torch.nn.Parameter(torch.tensor(rng.normal(0., .3, n).astype('float32'),
                                              device='cuda', dtype=torch.bfloat16))
              for n in sizes]
    opt = torch.optim.AdamW(params, lr=.013, weight_decay=.13, betas=(.853, .971), eps=.002,
                            **({'fused': False, 'foreach': False} if unfused else {}))
    group = opt.param_groups[0]
    def step(x, y, z):
        opt.zero_grad(set_to_none=True)
        loss = ((params[0]*x).sum() + (params[1]*y).sum() + (params[2]*z).sum())
        loss.backward()
        grads = tuple(p.grad.detach().clone() for p in params)
        opt.step()
        return loss.detach(), grads
    run = step
    history = []
    for i in range(11):
        if i == 1 and compiled:
            run = step_capture.StepCapture(step, record=False)
        if i == 4:
            group['lr'] *= .25
        if i == 5:
            group['betas'] = (.877, .985)
            group['weight_decay'] = 0.
        if i == 6:
            group['eps'] *= 5.
        if i == 7 and rebind:
            # The retained graph must not keep writing the preceding mapping.
            opt.state[params[1]]['exp_avg'] = torch.empty_like(params[1]).fill_(.03)
        inputs = [torch.tensor(rng.normal(0., .3, n).astype('float32'),
                               device='cuda', dtype=torch.bfloat16) for n in sizes]
        with jt.flag_scope(auto_graph_replay=0):
            loss, grads = run(*inputs)
        history.append([snap(loss), *map(snap, grads), *map(snap, params),
                        *map(snap,group['m']), *map(snap,group['values']),
                        *[np.array(int(value)) for value in group['_torch_steps']]])
    if compiled:
        assert run.stats['replayed'] >= 3, (run.stats, run.refused, run.last_invalidated)
        run.invalidate()
    return history


@pytest.mark.parametrize('compiled,rebind', [(False, True), (True, False), (True, True)])
def test_bf16_adamw_step_matches_unfused_parameters_moments_and_gradients(compiled,rebind):
    expected = trajectory(unfused=True, rebind=rebind)
    actual = trajectory(compiled=compiled, rebind=rebind)
    for e, a in zip(expected, actual):
        for x, y in zip(e,a):
            np.testing.assert_array_equal(x,y)


def test_bf16_adamw_mixed_skipped_and_replaced_parameters():
    def run(unfused):
        options = {'fused':False,'foreach':False} if unfused else {}
        p,q = [torch.nn.Parameter(torch.ones(n,device='cuda',dtype=torch.bfloat16)) for n in (321,17)]
        w = torch.nn.Parameter(torch.ones(31,device='cuda'))
        opt = torch.optim.AdamW([p,q],lr=.01, **options)
        group = opt.param_groups[0]
        for i in range(6):
            if i == 3:
                # Keep the pre-existing FP32 fused policy identical in both twins.
                group['fused'] = group['foreach'] = None
                opt.param_groups[0]['params'][0] = w
            for j,param in enumerate(group['params']):
                param.grad = None if j == 1 and i % 2 else torch.full_like(param, float(i+.25))
            opt.step()
        return [snap(t) for t in (p,q,w,*group['m'],*group['values'])] + [np.array(int(v)) for v in group['_torch_steps']]
    for v,w in zip(run(False),run(True)):
        np.testing.assert_array_equal(v,w)


@pytest.mark.parametrize('size,offset', [(39, 0), (39, 2), (39, 1)])
def test_staged_bf16_adamw_rounding_bits(size, offset):
    # Raw BF16 includes signed zeros, subnormals, both infinities, and NaNs
    # with different signs and payloads. The offsets select vector, pair
    # and scalar paths, all with an incomplete final pack.
    samples = np.array([0x3f81, 0x3f82, 0xbf81, 0x0001, 0x0003, 0x007f,
                        0x0080, 0x8001, 0x0000, 0x8000, 0x7f80, 0xff80,
                        0x7fa5, 0xffc1, 0x4000], dtype=np.uint16)

    def make(bits):
        padded = np.pad(np.resize(bits, size), (offset, 0))
        return torch.tensor(padded.view(np.int16), device='cuda').view(torch.bfloat16)[offset:]

    def round_bf16(x):
        u = np.asarray(x, dtype=np.float32).view(np.uint32)
        y = (u + 0x7fff + ((u >> 16) & 1)) >> 16
        return np.where((u & 0x7fffffff) > 0x7f800000, 0x7fc0, y).astype(np.uint16)

    def widen(bits):
        return (bits.astype(np.uint32) << 16).view(np.float32)

    p, m, v, g = [make(bits) for bits in (samples, np.roll(samples, 2),
                 np.full_like(samples, 0x3f80), np.roll(samples, 10))]
    pp, mm, vv, gg = [widen(np.resize(bits, size)) for bits in (
        samples, np.roll(samples, 2), np.full_like(samples, 0x3f80), np.roll(samples, 10))]
    # Multiplication by one half makes the odd subnormal significands exact
    # halfway cases, including rounding to signed zero and rounding up to even.
    r = lambda x: widen(round_bf16(x))
    with np.errstate(invalid='ignore', over='ignore'):
        mm = r(r(mm * .5) + r(gg * .5))
        vv = r(r(vv * .5) + r(r(gg * gg) * .5))
        denom = r(r(r(np.sqrt(vv)) / .75) + .25)
        pp = r(r(pp * .5) - r(r(mm * .25) / denom))
    step = torch.tensor([.5, .5, .5, .5, .5, .25, .75, .25], device='cuda')
    with torch.no_grad(), forbid_backend_fallbacks():
        results = jt.fused_adamw([p], [m], [v], [g], step, 0., .5, .5, 0., .25, True)
        for result, expected in zip(results, (pp, mm, vv)):
            assert result.sync().location() == 'device'
            actual = result.view(torch.int16).cpu().numpy().view(np.uint16)
            np.testing.assert_array_equal(actual, round_bf16(expected))


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_adamw_multi_tensor_vector_prefix_matches_unaligned_scalar_bits(dtype):
    rng = np.random.default_rng(1547)
    # Cross workgroup boundaries and the 64-entry launch table. Both full
    # vectors and scalar tails should agree exactly with scalar updates.
    sizes = (4111, 2051, 7, 0) + tuple(range(1, 65))
    operands = [[rng.uniform(.05, .5, size=n).astype(np.float32) for n in sizes]
                for _ in range(4)]
    staged = dtype == torch.bfloat16
    bits = torch.int32 if dtype == torch.float32 else torch.int16

    def run(offset):
        backing = [[torch.tensor(np.pad(raw, (offset, 1), constant_values=-2.),
                                  device='cuda', dtype=dtype) for raw in values]
                   for values in operands]
        p, m, v, g = [[x[offset:-1] for x in values] for values in backing]
        header = ([.875, .125, .96875, .03125, .9921875, .02, .5, .001] if staged else
                  [1., .0625, 0., .875, .96875, .125, .001, .02, .5])
        step = torch.tensor(header, device='cuda')
        with torch.no_grad(), forbid_backend_fallbacks():
            result = jt.fused_adamw(p, m, v, g, step, .0625, .875, .96875, .125, .001, staged)
            jt.sync(result)
            assert all(x.location() == 'device' for x in result if x.numel())
        for values in backing:
            for x in values:
                endpoints = x.float().cpu().numpy()
                assert endpoints[-1] == -2.
                assert not offset or endpoints[0] == -2.
        return [x.view(bits).cpu().numpy().copy() for x in result if x.numel()]

    reference = run(1)
    for got, expected in zip(run(0), reference, strict=True):
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize('dtype,channels,offset', [
    (torch.float32, 16, 0), (torch.float16, 16, 0), (torch.bfloat16, 16, 0),
    (torch.bfloat16, 16, 1), (torch.bfloat16, 18, 0),
])
def test_sdpa_training_pack_and_odd_width_wave_rows(dtype, channels, offset):
    from jittor.backends.rocm.kernels import attention_rows

    rng = np.random.default_rng(1548)
    batch, heads, queries, keys = 2, 9, 177, 197

    def operand(length):
        shape = (batch, length, heads, channels + offset)
        raw = rng.uniform(-.5, .5, size=shape).astype(np.float32)
        value = torch.tensor(raw, dtype=dtype, device='cuda').transpose(1, 2)[..., offset:]
        return value, value.float().cpu().numpy().astype(np.float64)

    (q, a), (k, b), (v, c), (dy, d) = [operand(n) for n in (queries, keys, keys, queries)]
    allowed = rng.random((1, 1, queries, keys)) > .2
    allowed[..., 3, :] = False
    keep = torch.tensor(allowed, device='cuda')
    with torch.no_grad(), forbid_backend_fallbacks():
        out = attention_rows._packed_compute(q, k, v, None, False, .25, keep)[0]
        grads = attention_rows._packed_compute(q, k, v, dy, False, .25, keep)
        actual = [snap(x) for x in (out, *grads)]

    a *= .25
    scores = np.where(allowed, a @ b.swapaxes(-1, -2), -np.inf)
    max_score = scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores - np.where(np.isfinite(max_score), max_score, 0.))
    total = weights.sum(axis=-1, keepdims=True)
    p = weights / np.where(total > 0, total, 1.)
    dp = d @ c.swapaxes(-1, -2)
    ds = p * (dp - (dp * p).sum(axis=-1, keepdims=True))
    pt, dst = p.swapaxes(-1, -2), ds.swapaxes(-1, -2)
    for got, expected in zip(actual, (p @ c, ds @ b * .25, dst @ a, pt @ d), strict=True):
        tol = 3e-6 if dtype == torch.float32 else 5e-4 if dtype == torch.float16 else 4e-3
        np.testing.assert_allclose(got, expected, atol=tol * .02, rtol=tol)
    np.testing.assert_array_equal(actual[0][..., 3, :], 0.)
    np.testing.assert_array_equal(actual[1][..., 3, :], 0.)


def test_bf16_adamw_declines_views_hooks_and_distributed_parameters():
    p,m,v,g = [torch.tensor(np.full((3,5),i+.5,np.float32),device='cuda',dtype=torch.bfloat16) for i in range(4)]
    jt.sync([p,m,v,g])
    p.requires_grad_(True)
    def selected(): return select_kernel('optim.torch_adamw_bf16', [(p,m,v,g,1)])
    assert selected() is not None
    assert select_kernel('optim.torch_adamw_bf16', [(p,p,v,g,1)]) is None
    assert select_kernel('optim.torch_adamw_bf16', [(p.T,m.T,v.T,g.T,1)]) is None
    handle = p.register_post_accumulate_grad_hook(lambda param: None)
    try:
        assert selected() is None
    finally:
        handle.remove()
    p._jittor_ddp_state = object()
    try:
        assert selected() is None
    finally:
        del p._jittor_ddp_state
    with jt.flag_scope(amp_reg=18):
        assert selected() is None


def test_eager_bf16_adamw_keeps_aliases_and_nonfinite_gradients(monkeypatch):
    from jittor.compat.torch import optimizer_adam

    selected = optimizer_adam._dispatch.select_kernel
    calls = []

    def observe(name, *args, **kwargs):
        provider = selected(name, *args, **kwargs)
        if name == 'optim.torch_adamw_bf16' and provider is not None:
            calls.append(True)
        return provider

    monkeypatch.setattr(optimizer_adam._dispatch, 'select_kernel', observe)

    def run(fused):
        p = torch.nn.Parameter(torch.tensor([-.5, .25, .125, -0.], device='cuda', dtype=torch.bfloat16))
        opt = torch.optim.AdamW([p], lr=.007, fused=fused)
        p.grad = torch.full_like(p, .125)
        opt.step()
        p.sync()
        alias = p.detach()
        moment = opt.state[p]['exp_avg'].detach()
        variance = opt.state[p]['exp_avg_sq'].detach()
        history = []
        for gradient in ([.25, -.5, .75, -0.], [.125, np.inf, -np.inf, np.nan]):
            opt.param_groups[0]['lr'] *= .5
            p.grad = torch.tensor(gradient, device='cuda', dtype=torch.bfloat16)
            grad = p.grad.detach()
            p.sync()
            moment.sync()
            variance.sync()
            version = p._version
            opt.step()
            history.append([*map(snap, (p, alias, moment, variance, p.grad, grad)),
                            np.array(p._version - version)])
        return history

    with jt.flag_scope(auto_graph_replay=0):
        reference = run(False)
        assert not calls
        actual = run(None)
        assert len(calls) == 3
    for expected_step, actual_step in zip(reference, actual):
        for expected, value in zip(expected_step, actual_step):
            np.testing.assert_array_equal(value, expected)
            if value.dtype.kind == 'f':
                zeros = expected == 0
                np.testing.assert_array_equal(np.signbit(value[zeros]), np.signbit(expected[zeros]))


def test_eager_bf16_adamw_grad_scaler_skips_overflow():
    p = torch.nn.Parameter(torch.tensor([.5, -.25, .25], device='cuda', dtype=torch.bfloat16))
    opt = torch.optim.AdamW([p], lr=.01)
    scaler = torch.amp.GradScaler('cuda', init_scale=8., growth_interval=4)

    def step(values):
        opt.zero_grad(set_to_none=True)
        loss = (p * torch.tensor(values, device='cuda', dtype=p.dtype)).sum()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        state = opt.state[p]
        return [snap(p), snap(state['exp_avg']), snap(state['exp_avg_sq']), int(state['step'])]

    with jt.flag_scope(auto_graph_replay=0):
        before = step([.5, -.25, .25])
        after = step([.5, np.inf, .25])
        assert scaler.get_scale() == 4.
        assert before[-1] == after[-1] == 1
        for expected, value in zip(before[:-1], after[:-1]):
            np.testing.assert_array_equal(value, expected)
        assert step([.25, -.5, .125])[-1] == 2


def test_bf16_optimizer_only_capture_declines_external_gradients():
    p = torch.nn.Parameter(torch.tensor([.5, -.25], device='cuda', dtype=torch.bfloat16))
    opt = torch.optim.AdamW([p], lr=.01)
    def step():
        opt.step()
        return p.detach().clone()
    run = step_capture.StepCapture(step, record=False)
    try:
        for i in range(4):
            p.grad = torch.full_like(p, .5*i + .25)
            run().sync()
        assert run.stats['replayed'] == 0
        assert 'gradients from the captured backward' in run.refused
        assert int(opt.state[p]['step'].item()) == 4
    finally:
        run.invalidate()


# ========================================================================
# test_torch_rocm_fp32_adamw_replay.py
# ========================================================================

import jittor as jt
import numpy as np
import pytest
import torch

from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')
def test_fp32_adamw_replay_reads_live_step_and_hyperparameters():
    if not torch.cuda.is_available():
        pytest.skip('HIP device required')

    def trajectory(captured):
        # A split launch with a vectorized tensor and an odd-sized tensor
        # whose final workgroup straddles the element bound.
        first = torch.nn.Parameter(torch.linspace(-.25, .45, 5432, device='cuda'))
        second = torch.nn.Parameter(torch.linspace(.12, -.25, 1171, device='cuda'))
        opt = torch.optim.AdamW([first, second], lr=.002, weight_decay=.01, fused=True)

        def update(scale):
            loss = ((first * scale).square().mean() + (second + scale).square().mean())
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            return loss.detach()

        runner = torch.compile(update, mode='reduce-overhead') if captured else update
        values = []
        try:
            for i in range(12):
                group = opt.param_groups[0]
                group['lr'] = .002 + .00005 * i
                group['betas'] = (.91, .9991) if i < 4 else (.88, .9987)
                group['weight_decay'] = .01 + .001 * i
                group['eps'] = 1e-6 if i < 6 else 2e-6
                loss = runner(torch.tensor([1. + .125 * i], device='cuda'))
                values.append(loss.item())
            if captured:
                assert runner.stats['replayed'] >= 6, runner.refused
        finally:
            if captured:
                runner.invalidate()

        # Exposing the public step tensor makes it an authoritative alias.
        # Taking that alias between calls would require device readbacks.
        for p in (first, second):
            state = opt.state[p]
            values.extend((p.detach().cpu().numpy().copy(),
                           state['exp_avg'].cpu().numpy().copy(),
                           state['exp_avg_sq'].cpu().numpy().copy(), int(state['step'])))
        return values

    with forbid_backend_fallbacks(), jt.flag_scope(auto_graph_replay=0):
        same_eager = trajectory(False)
        replayed = trajectory(True)
    for i, (before, after) in enumerate(zip(same_eager, replayed, strict=True)):
        np.testing.assert_allclose(before, after, atol=1e-7, rtol=1e-6, err_msg=f'value {i}')


# ========================================================================
# test_torch_rocm_fused_sgd.py
# ========================================================================

import numpy as np
import pytest
import torch

import jittor as jt
from jittor._runtime import forbid_backend_fallbacks
from jittor._runtime.dispatch import override_kernel
from jittor.backends.rocm.kernels.optim import _supports_sgd, fused_sgd_updates



@pytest.mark.parametrize("fused", [None, True, False])
def test_rocm_sgd_execution_and_state(fused):
    calls = []

    def counted(entries, *args):
        calls.append((len(entries), args[-1]))
        return fused_sgd_updates(entries, *args)

    expected = np.array([1., -2., .25, .5], dtype=np.float32)
    parameter = torch.nn.Parameter(torch.tensor(expected.copy(), device="cuda"))
    alias = parameter.detach()
    optimizer = torch.optim.SGD([parameter], lr=.125, momentum=.9, dampening=.25,
                                weight_decay=.1, fused=fused)
    before = jt.core.backend_fallback_count()
    with forbid_backend_fallbacks(), override_kernel("optim.sgd_fused", "rocm", counted,
                                                      supports=_supports_sgd):
        momentum = None
        for scale in (1., 2., -.5):
            gradient = np.array([.5, .25, -.5, .75], dtype=np.float32) * scale
            parameter.grad = torch.tensor(gradient, device="cuda")
            optimizer.step()
            assert parameter.is_cuda
            state = optimizer.state[parameter]["momentum_buffer"]
            assert state.is_cuda
            direction = gradient + expected * .1
            momentum = direction if momentum is None else .9 * momentum + .75 * direction
            expected -= .125 * momentum
            np.testing.assert_allclose(alias.cpu().numpy(), expected, rtol=1e-6, atol=2e-7)
            np.testing.assert_allclose(state.detach().cpu().numpy(), momentum, rtol=1e-6, atol=2e-7)
            np.testing.assert_array_equal(parameter.grad.cpu().numpy(), gradient)
    assert calls == ([(1, 1), (1, 2), (1, 2)] if fused is not False else [])
    assert jt.core.backend_fallback_count() == before


# ========================================================================
# test_torch_rocm_grad_norm.py
# ========================================================================

import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import select_kernel, override_kernel



def test_materialized_clone_has_independent_storage_and_gradient_history():
    raw = np.arange(32, dtype=np.float32).reshape(4, 8)
    x = torch.tensor(raw, device='cuda').sync()
    original_version = x._version
    y = torch.clone(x)
    assert type(y) is torch.Tensor and y.is_finished and not y.requires_grad
    assert y.device == x.device and y.data_ptr() != x.data_ptr()
    assert y._version == 0
    x.fill_(3.)
    assert x._version == original_version + 1 and y._version == 0
    np.testing.assert_array_equal(y.cpu().numpy(), raw)

    trainable = torch.tensor(raw, device='cuda', requires_grad=True).sync()
    assert jt.core._try_eager_rocm_clone(trainable) is None
    clone = trainable.clone()
    clone.sum().backward()
    np.testing.assert_array_equal(trainable.grad.cpu().numpy(), np.ones_like(raw))
    with torch.no_grad():
        stopped = trainable.clone()
        assert stopped.is_finished and not stopped.requires_grad
        view = trainable.T
        assert jt.core._try_eager_rocm_clone(view) is None
        preserved = view.clone()
        assert preserved.stride() == view.stride()
        np.testing.assert_array_equal(preserved.cpu().numpy(), raw.T)


@pytest.mark.parametrize('dtype', [torch.int32, torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('functional', [False, True])
def test_rocm_eager_clone_preserves_values_and_layout(dtype, functional):
    raw = np.arange(35, dtype=np.float32).reshape(5, 7)
    x = torch.tensor(raw, dtype=dtype, device='cuda').sync()
    y = torch.clone(x) if functional else x.clone()
    assert y.is_finished and not y.requires_grad and y.is_leaf
    assert y.location() == 'device' and y.device == x.device
    assert type(y) is torch.Tensor and y.dtype == dtype and y.stride() == x.stride()
    assert y.data_ptr() != x.data_ptr()
    x.fill_(1)
    np.testing.assert_array_equal(y.float().cpu().numpy(), raw)


def test_rocm_clone_declines_offset_views_hooks_and_subclasses():
    raw = np.arange(35, dtype=np.float32).reshape(5, 7)
    x = torch.tensor(raw, device='cuda', requires_grad=True).sync()
    seen = []
    hook = x.register_hook(lambda grad: seen.append(grad))
    try:
        with torch.no_grad():
            offset = x[1:, :].sync()
            assert offset.is_contiguous() and offset.storage_offset() == 7
            assert jt.core._try_eager_rocm_clone(offset) is None
            assert jt.core._try_eager_rocm_clone(x) is None
            copy = offset.clone()
            assert copy.storage_offset() == 0 and not copy.requires_grad
            assert copy.location() == 'device' or copy.sync().location() == 'device'
            np.testing.assert_array_equal(copy.cpu().numpy(), raw[1:])
        x.clone().sum().backward()
        assert len(seen) == 1
        np.testing.assert_array_equal(seen[0].cpu().numpy(), np.ones_like(raw))
    finally:
        hook.remove()

    class Derived(torch.Tensor):
        def clone(self, *, memory_format=None):
            seen.append(memory_format)
            return super().clone(memory_format=memory_format)

    with torch.no_grad():
        value = x.as_subclass(Derived).sync()
        assert type(value) is Derived
        copy = value.clone(memory_format=torch.contiguous_format)
        assert seen[-1] == torch.contiguous_format
        np.testing.assert_array_equal(copy.cpu().numpy(), raw)
        np.testing.assert_array_equal(torch.clone(input=value).cpu().numpy(), raw)


def test_rocm_clone_hip_graph_replay_owns_independent_snapshots():
    with torch.no_grad():
        step = jt.capture_step(lambda x: x.clone(), record=True)
        try:
            outputs = []
            for i in range(6):
                x = torch.full((3, 7), float(i), device='cuda').sync()
                y = step(x).sync()
                assert y.data_ptr() != x.data_ptr() and y.location() == 'device'
                x.fill_(-1.)
                outputs.append(y)
            assert step.refused is None and step.stats['graph'] > 0, step.graph_refused
            assert len({y.data_ptr() for y in outputs}) == len(outputs)
            for i, y in enumerate(outputs):
                np.testing.assert_array_equal(y.cpu().numpy(), np.full((3, 7), i))
        finally:
            step.invalidate()


class _RoundBeforeWeightRMSNorm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.linspace(.25, 1.25, 64, device='cuda').bfloat16())
        self.variance_epsilon = 1.e-6

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


def test_bfloat16_rms_dispatch_reads_live_epsilon_and_provider():
    from jittor._runtime import dispatch
    from jittor.backends.rocm import kernels
    from jittor.compat.torch.installers.nn.module_methods import _rocm_bfloat16_rms_state

    assert registered_kernel('nn.rms_norm.training', 'rocm') is kernels._rms_norm_training
    assert _rocm_bfloat16_rms_state(torch.nn, dispatch, kernels) is not None
    module = _RoundBeforeWeightRMSNorm().eval()
    raw = np.random.default_rng(31).normal(size=(1, 7, 64)).astype(np.float32)
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        for eps in (1.e-6, .5, 1.e-6):
            module.variance_epsilon = eps
            # Different rank and row count with the same width and epsilon.
            for shape in ((1, 7, 64), (7, 64), (1, 1, 64)):
                x = torch.tensor(raw.reshape(-1, 64)[:np.prod(shape[:-1])].reshape(shape),
                                 dtype=torch.bfloat16, device='cuda')
                y = module(x).sync()
                assert y.location() == 'device' and not y.requires_grad
                provider = select_kernel('nn.rms_norm.inference', x, module.weight, eps)
                assert provider is not None
                expected = provider(x, module.weight, eps)
                np.testing.assert_array_equal(y.float().cpu().numpy(), expected.float().cpu().numpy())
        with override_kernel('nn.rms_norm.inference', 'rocm', lambda x, *_: torch.zeros_like(x)):
            # A replaced provider must not reuse a cached stock launch.
            np.testing.assert_array_equal(module(x).float().cpu().numpy(), np.zeros((1, 1, 64)))
        with override_kernel('nn.rms_norm.training', 'rocm', lambda x, *_: torch.ones_like(x)):
            assert _rocm_bfloat16_rms_state(torch.nn, dispatch, kernels) is None
            np.testing.assert_array_equal(module(x).float().cpu().numpy(), np.ones((1, 1, 64)))
        np.testing.assert_allclose(module(x).float().cpu().numpy(),
                                   module.forward(x).float().cpu().numpy(), atol=.015625, rtol=.008)


@pytest.mark.parametrize('count', [2, 31, 32, 33, 128, 129])
def test_clip_grad_norm_multi_input(count):
    rng = np.random.default_rng(776+count)
    # Nonuniform and non-tile-aligned tensors, including a scalar and small
    # gradients. The stock API must scale the full live gradients, not only
    # return the correct scalar norm.
    inputs = [rng.normal(size=(1+(i*57)%4097,)).astype('float32') for i in range(count)]
    # Include an aligned full tile and an odd tail in the same batch.
    inputs[-1] = rng.normal(size=(4099,)).astype('float32')
    params = [torch.nn.Parameter(torch.zeros(v.shape, device='cuda')) for v in inputs]
    for p,v in zip(params,inputs):
        p.grad = torch.tensor(v, device='cuda')
    grads = [p.grad for p in params]
    reference = np.sqrt(sum(np.square(v.astype('float64')).sum() for v in inputs))
    provider = select_kernel('nn.grad_norm.l2_squared',grads)
    assert provider is not None
    calls=[]
    def tracked(values):
        calls.append(len(values))
        return provider(values)
    with override_kernel('nn.grad_norm.l2_squared','rocm',tracked):
        actual=torch.nn.utils.clip_grad_norm_(params,0.75)
    actual.sync()
    assert actual.location()=='device' and actual.dtype==torch.float32
    assert calls == [count]
    np.testing.assert_allclose(actual.item(), reference, rtol=2e-6, atol=2e-6)
    factor=0.75/(reference+1e-6)
    for p,expected in zip(params, inputs):
        p.grad.sync()
        assert p.grad.location()=='device' and p.grad.dtype==torch.float32
        np.testing.assert_allclose(p.grad.cpu().numpy(),expected*factor,rtol=3e-6,atol=1e-8)


def test_clip_grad_norm_consumes_parameter_iterator_and_keeps_missing_grad():
    a, b, missing = [torch.nn.Parameter(torch.zeros(3, device='cuda')) for _ in range(3)]
    a.grad = torch.tensor([3., 0., 0.], device='cuda')
    b.grad = torch.tensor([0., 4., 0.], device='cuda')
    seen = []

    def parameters():
        for p in (a, missing, b):
            seen.append(id(p))
            yield p

    total = torch.nn.utils.clip_grad_norm_(parameters(), 2.5)
    assert seen == [id(a), id(missing), id(b)] and missing.grad is None
    assert total.sync().location() == 'device' and total.item() == 5.
    factor = 2.5 / (5. + 1e-6)
    np.testing.assert_allclose(a.grad.cpu().numpy(), [3. * factor, 0., 0.], rtol=1e-6)
    np.testing.assert_allclose(b.grad.cpu().numpy(), [0., 4. * factor, 0.], rtol=1e-6)


@pytest.mark.parametrize('value',[float('nan'),float('inf'),float('-inf')])
def test_clip_grad_norm_nonfinite_and_error(value):
    params=[torch.nn.Parameter(torch.zeros(5,device='cuda')) for _ in range(2)]
    raw=np.array([1.,2.,value,4.,5.],np.float32)
    params[0].grad=torch.tensor(raw,device='cuda');params[1].grad=torch.ones(5,device='cuda')
    with pytest.raises(RuntimeError, match='non-finite'):
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    np.testing.assert_array_equal(params[0].grad.cpu().numpy(),raw)
    np.testing.assert_array_equal(params[1].grad.cpu().numpy(),np.ones(5,np.float32))
    total=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=False)
    value_is_nan=np.isnan(value)
    assert np.isnan(total.item()) if value_is_nan else np.isposinf(total.item())
    for i,param in enumerate(params):
        got=param.grad.cpu().numpy()
        if value_is_nan:
            assert np.isnan(got).all()
        elif i==0:
            assert np.isnan(got[2]) and np.all(got[[0,1,3,4]]==0)
        else:
            np.testing.assert_array_equal(got,np.zeros(5,np.float32))


def test_norm_repeated_inputs_and_unsupported_routes():
    from jittor.backends.rocm.kernels.grad_ops import supported_l2_squared as supported, l2_squared
    from jittor.compat.torch.grad import _get_total_norm_device
    raw=np.arange(30,dtype=np.float32).reshape(5,6)-10
    x=torch.tensor(raw,device='cuda')
    y=torch.tensor(raw[:3],device='cuda')
    assert supported([x,x,y])
    total=_get_total_norm_device([x,x,y])
    np.testing.assert_allclose(total.item(),np.sqrt(2*np.square(raw.astype('float64')).sum()+np.square(raw[:3].astype('float64')).sum()),rtol=2e-6)
    assert not supported([x])
    assert not supported([x,x.half()])
    assert not supported([x,x.T])
    empty=torch.empty((0,),device='cuda')
    assert supported([x,empty])
    np.testing.assert_allclose(l2_squared([x,empty]).item(),np.square(raw).sum(),rtol=2e-6)
    train=x.clone().requires_grad_(True)
    assert not supported([x,train])
    assert l2_squared([x,train]) is None
    with jt.flag_scope(amp_reg=18): assert not supported([x,y])
    # Non-L2 norms retain the public implementation and must not call our provider.
    def invalid(*args): raise AssertionError('L2 provider used for another norm')
    with override_kernel('nn.grad_norm.l2_squared','rocm',invalid):
        assert _get_total_norm_device([x,y],1.).item()==float(np.abs(raw).sum()+np.abs(raw[:3]).sum())


# ========================================================================
# test_torch_rocm_narrow_grad_norm.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
import torch
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import select_kernel



@pytest.mark.parametrize('dtypes', [('float16',), ('bfloat16',), ('float16', 'bfloat16', 'float32')])
def test_narrow_norm_rounding_and_scale(dtypes):
    values = []
    parameters = []
    norms = []
    for i in range(37):
        dtype = getattr(torch, dtypes[i % len(dtypes)])
        # Includes a zero-length gradient and multiple partial blocks.
        size = (0, 1, 17, 2099)[i % 4]
        a = np.random.default_rng(81 + i).normal(size=size).astype(np.float32) / 7
        tensor = torch.tensor(a, dtype=dtype, device='cuda')
        parameter = torch.nn.Parameter(torch.zeros_like(tensor))
        parameter.grad = tensor
        parameters.append(parameter)
        values.append(tensor.float().cpu().numpy().copy())
        n = np.linalg.norm(values[-1].astype(np.float64))
        norms.append(torch.tensor(n, dtype=dtype).float().item())
    grads = [p.grad for p in parameters]
    assert select_kernel('nn.grad_norm.narrow_l2', grads) is not None
    dtype = getattr(torch, dtypes[0]) if len(dtypes) == 1 else torch.float32
    expected = torch.tensor(np.linalg.norm(norms), dtype=dtype, device='cuda')
    result = torch.nn.utils.clip_grad_norm_(parameters, .25)
    assert result.dtype == dtype and result.sync().location() == 'device'
    np.testing.assert_allclose(result.float().item(),expected.float().item(),rtol=2e-6)
    factor = .25 / (expected + 1e-6)
    for p, original in zip(parameters,values):
        ref = torch.tensor(original, dtype=p.dtype, device='cuda') * factor.to(p.dtype)
        np.testing.assert_array_equal(p.grad.float().cpu().numpy(), ref.float().cpu().numpy())


def test_narrow_norm_nonfinite_and_all_empty():
    from jittor.compat.torch.grad import _get_total_norm_device
    empty = torch.empty(0, dtype=torch.float16, device='cuda')
    total = _get_total_norm_device([empty, empty])
    assert total.dtype == torch.float16 and total.item() == 0
    for v in (float('inf'),float('nan')):
        x = torch.tensor([v], dtype=torch.bfloat16, device='cuda')
        with pytest.raises(RuntimeError, match='non-finite'):
            _get_total_norm_device([x,empty], error_if_nonfinite=True)


# ========================================================================
# test_torch_rocm_grad_scale.py
# ========================================================================

import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import registered_kernel, override_kernel


_OPERATION = 'nn.clip_grad.scale'


@pytest.mark.parametrize('dtypes', [('float32',), ('float16',), ('bfloat16',), ('float32', 'float16', 'bfloat16')])
def test_multi_tensor_scale_matches_scalar_updates_over_steps(dtypes):
    rng = np.random.default_rng(384)
    values = [rng.normal(size=(3, (i * 43) % 257 + 1)).astype(np.float32) for i in range(35)]

    def parameters():
        result = []
        for i, value in enumerate(values):
            dtype = getattr(torch, dtypes[i % len(dtypes)])
            grad = torch.tensor(value, dtype=dtype, device='cuda').clone()
            p = torch.nn.Parameter(torch.zeros_like(grad))
            p.grad = grad
            result.append(p)
        return result

    reference, actual = parameters(), parameters()
    refs = [p.grad for p in actual]
    provider = registered_kernel(_OPERATION, 'rocm')
    calls = []

    def tracked(grads, coefficient):
        calls.append(len(grads))
        return provider(grads, coefficient)

    for limit in (0.75, 400.0, 0.15):
        with override_kernel(_OPERATION, 'rocm', lambda *_: False):
            want = torch.nn.utils.clip_grad_norm_(reference, limit)
        with override_kernel(_OPERATION, 'rocm', tracked):
            got = torch.nn.utils.clip_grad_norm_(actual, limit)
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got.float().cpu().numpy(), want.float().cpu().numpy())
        for p, q, grad in zip(actual, reference, refs):
            assert p.grad is grad and p.grad.dtype == q.grad.dtype
            assert p.grad.sync().location() == 'device'
            np.testing.assert_array_equal(p.grad.float().cpu().numpy(), q.grad.float().cpu().numpy())
    assert calls == [35, 35, 35]


@pytest.mark.parametrize('max_norm', [0.5, 1000., -0.5, float('nan')])
def test_rocm_clip_l2_native_matches_unfused_and_preserves_old_readers(max_norm, monkeypatch):
    from jittor.compat.torch import grad as compat_grad

    values = [np.linspace(-2., 3., 4099, dtype=np.float32),
              np.arange(15, dtype=np.float32).reshape(3, 5)]

    def make_params():
        params = []
        for value in values:
            param = torch.nn.Parameter(torch.zeros(value.shape, device='cuda'))
            param.grad = torch.tensor(value, device='cuda').clone()
            params.append(param)
        return params

    reference, actual = make_params(), make_params()
    original = [p.grad for p in actual]
    old_readers = [g + 1 for g in original]
    build = jt.core._try_rocm_clip_grad_l2
    called = []

    def tracked(*args):
        out = build(*args)
        called.append(out is not None)
        return out

    monkeypatch.setattr(jt.core, '_try_rocm_clip_grad_l2', tracked)
    with monkeypatch.context() as fallback:
        fallback.setattr(compat_grad, '_try_rocm_clip_l2', lambda *_: None)
        want = torch.nn.utils.clip_grad_norm_(reference, max_norm)
    got = torch.nn.utils.clip_grad_norm_(actual, max_norm)
    assert called == [True]
    assert got.sync().location() == 'device'
    np.testing.assert_allclose(got.cpu().numpy(), want.cpu().numpy(), rtol=2e-6)
    for p, q, g, read, value in zip(actual, reference, original, old_readers, values):
        assert p.grad is g and g.sync().location() == 'device'
        np.testing.assert_allclose(g.cpu().numpy(), q.grad.cpu().numpy(), rtol=2e-6)
        np.testing.assert_array_equal(read.cpu().numpy(), value + 1)


def test_rocm_clip_l2_native_declines_view_and_duplicate_before_updating():
    from jittor.compat.torch.grad import _BACKEND_MT_CLIP_SCALE

    x = torch.ones((4, 3), device='cuda')
    y = torch.ones_like(x)
    total = torch.tensor(2., device='cuda')
    version = x._version
    assert _BACKEND_MT_CLIP_SCALE([x, x], total, 0.25) is None
    assert _BACKEND_MT_CLIP_SCALE([x, y[:, :2]], total, 0.25) is None
    assert _BACKEND_MT_CLIP_SCALE([x, y.requires_grad_()], total, 0.25) is None
    assert x._version == version
    np.testing.assert_array_equal(x.cpu().numpy(), np.ones((4, 3)))


@pytest.mark.parametrize('order, expected', [(0., 2.), (1., 10.), (2., np.sqrt(30.)), (float('inf'), 4.)])
def test_public_clip_orders_with_empty_gradient(order, expected):
    params = [torch.nn.Parameter(torch.zeros(n, device='cuda')) for n in (0, 2, 3)]
    vals = [[], [1., -2.], [3., 0., -4.]]
    for p, value in zip(params, vals):
        p.grad = torch.tensor(value, device='cuda', dtype=torch.float32)
    total = torch.nn.utils.clip_grad_norm_(params, 1., norm_type=order)
    assert total.sync().location() == 'device'
    np.testing.assert_allclose(total.item(), expected, rtol=2e-6)
    for p, value in zip(params, vals):
        np.testing.assert_allclose(p.grad.cpu().numpy(), np.asarray(value) / (expected + 1e-6), rtol=2e-6)


def test_sharded_l2_reduces_squares_before_root(monkeypatch):
    from jittor.compat.torch import grad as compat_grad

    grads = [torch.tensor([3., 4.], device='cuda'), torch.empty(0, device='cuda')]
    reductions = []

    def other_shard(value, how):
        assert how == 'sum'
        assert value._producer_name() == 'rocm_multi_tensor_l2_norm'
        reductions.append(float(value.item()))
        return value + 144.

    monkeypatch.setattr(compat_grad._collectives, '_reduce_scalar', other_shard)
    total = compat_grad._clip_grad_norm_device(grads, 1., shard_reduce=True)
    assert reductions == [25.]
    assert total.item() == 13.
    np.testing.assert_allclose(grads[0].cpu().numpy(), np.array([3., 4.]) / (13. + 1e-6), rtol=2e-6)


def test_scale_provider_keeps_aliased_and_view_gradients_on_existing_path():
    from jittor.backends.rocm.kernels.grad_ops import supports_scale as supported
    from jittor.compat.torch.grad import _clip_grads_with_norm_device

    x = torch.ones((3, 5), device='cuda')
    y = torch.ones((3, 5), device='cuda')
    total = torch.tensor(2, dtype=torch.float32, device='cuda')
    assert supported([x, y], total)
    assert not supported([x, x], total)
    assert not supported([x.T, y], total)
    assert not supported([x, y.requires_grad_()], total)
    _clip_grads_with_norm_device([x, x], 1.0, total)
    np.testing.assert_allclose(x.cpu().numpy(), 0.25, rtol=2e-6)


# ========================================================================
# test_torch_rocm_strided_linear_grad.py
# ========================================================================

import jittor as jt
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from _helpers.rocm import assert_torch_rocm_tensor


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('layout', ['transposed', 'broadcast'])
def test_weight_gradient_accepts_noncontiguous_cotangent(dtype, layout):
    if not jt.compiler.has_rocm or not torch.cuda.is_available():
        pytest.skip('requires a real ROCm device')

    rng = np.random.default_rng(257)
    inputs = rng.integers(-3, 4, size=(2, 3, 17)).astype(np.float32) / 8
    weights = rng.integers(-3, 4, size=(29, 17)).astype(np.float32) / 8
    if layout == 'transposed':
        storage = rng.integers(-3, 4, size=(3, 2, 29)).astype(np.float32) / 8
        expected_seed = storage.transpose(1, 0, 2)
    else:
        storage = rng.integers(-3, 4, size=(1, 3, 29)).astype(np.float32) / 8
        expected_seed = np.broadcast_to(storage, (2, 3, 29))

    with jt.flag_scope(backend_fallback='error', auto_graph_replay=0):
        x = torch.tensor(inputs, dtype=dtype, device='cuda', requires_grad=True)
        w = torch.tensor(weights, dtype=dtype, device='cuda', requires_grad=True)
        seed_base = torch.tensor(storage, dtype=dtype, device='cuda')
        seed = seed_base.transpose(0, 1) if layout == 'transposed' else seed_base.expand(2, 3, 29)
        assert not seed.is_contiguous()
        y = F.linear(x, w)
        assert y._producer_name() == 'hipblas_matmul'
        dx, dw = torch.autograd.grad(y, (x, w), grad_outputs=seed, create_graph=True)
        expected_dx = expected_seed @ weights
        expected_dw = expected_seed.reshape(-1, 29).T @ inputs.reshape(-1, 17)
        (dxdw,) = torch.autograd.grad(dw.sum(), (x,))
        expected_dxdw = np.broadcast_to(expected_seed.sum(axis=-1, keepdims=True), inputs.shape)
        for actual, expected in ((dx, expected_dx), (dw, expected_dw), (dxdw, expected_dxdw)):
            assert_torch_rocm_tensor(actual)
            rounded = torch.tensor(expected.copy(), dtype=dtype, device='cpu').float().numpy()
            np.testing.assert_array_equal(actual.float().cpu().numpy(), rounded)


def test_torch_rocm_cuda_rng_state_fork_rng_and_checkpoint():
    if not jt.compiler.has_rocm or not torch.cuda.is_available():
        pytest.skip('requires a real ROCm device')

    torch.cuda.manual_seed(202612)
    assert torch.cuda.initial_seed() == 202612
    torch.cuda.manual_seed_all(202612)
    assert torch.cuda.initial_seed() == 202612

    first = torch.randn(13, device='cuda')
    saved_state = torch.cuda.get_rng_state()
    saved_all = torch.cuda.get_rng_state_all()
    expected_next = torch.randn(19, device='cuda').cpu().numpy().copy()

    torch.cuda.set_rng_state(saved_state)
    replayed = torch.randn(19, device='cuda').cpu().numpy().copy()
    np.testing.assert_array_equal(expected_next, replayed)
    assert first.location() == 'device'

    torch.cuda.set_rng_state_all(saved_all)
    with torch.random.fork_rng(devices=[0]):
        torch.cuda.manual_seed(999991)
        fork_draw = torch.randn(19, device='cuda').cpu().numpy().copy()
        assert not np.array_equal(fork_draw, expected_next)
    after_fork = torch.randn(19, device='cuda').cpu().numpy().copy()
    np.testing.assert_array_equal(after_fork, expected_next)

    # Activation checkpoint with preserve_rng_state=True must replay the exact
    # forward ROCm dropout mask during backward and restore outside RNG state.
    torch.cuda.manual_seed(424242)
    x = torch.ones(128, device='cuda', dtype=torch.float32, requires_grad=True)
    forward_outputs = []

    def body(inp):
        dropped = F.dropout(inp, p=0.5, training=True)
        forward_outputs.append(dropped.detach().cpu().numpy().copy())
        return dropped * 3.0

    y = torch.utils.checkpoint.checkpoint(body, x, use_reentrant=False, preserve_rng_state=True)
    _ = torch.rand(23, device='cuda')
    post_fwd_state = torch.cuda.get_rng_state()
    expected_post_bwd = torch.rand(17, device='cuda').cpu().numpy().copy()
    torch.cuda.set_rng_state(post_fwd_state)

    y.sum().backward()
    assert len(forward_outputs) == 2
    np.testing.assert_array_equal(forward_outputs[0], forward_outputs[1])
    np.testing.assert_allclose(x.grad.cpu().numpy(), forward_outputs[0] * 3.0, rtol=0, atol=0)
    actual_post_bwd = torch.rand(17, device='cuda').cpu().numpy().copy()
    np.testing.assert_array_equal(actual_post_bwd, expected_post_bwd)


def test_rocm_fused_clip_grad_l2_rejects_dispatch_overrides_and_subclasses():
    """Fused ROCm clip_grad_l2 enforces canonical type, dispatch-hook, and state guards."""
    if not jt.compiler.has_rocm or not torch.cuda.is_available():
        pytest.skip('requires a real ROCm device')
    from jittor.backends.rocm.kernels.grad_ops import _clip_l2_source
    from jittor.compat.torch.tensor_object_state import TensorObjectState

    g1 = torch.tensor([3.0, 0.0], device='cuda', dtype=torch.float32).sync()
    g2 = torch.tensor([0.0, 4.0], device='cuda', dtype=torch.float32).sync()
    src = _clip_l2_source(2)

    # Positive check: canonical plain tensors are admitted.
    ok_norm = jt.core._try_rocm_clip_grad_l2([g1, g2], torch.Tensor, 10.0, src)
    assert ok_norm is not None
    assert float(ok_norm.cpu().item()) == pytest.approx(5.0)

    # Non-aliased, stop-grad, explicitly ROCm-placed substituted Tensor subclass must be declined.
    class _FakeTensor(torch.Tensor):
        _frontend_backend = jt

    from jittor._core.var import placement_scope_like
    from jittor.compat.torch.frontend import tensor_frontend
    with tensor_frontend(_FakeTensor, device='cuda'):
        s1 = jt.array([3.0, 0.0], dtype='float32').stop_grad().sync()
        s2 = jt.array([0.0, 4.0], dtype='float32').stop_grad().sync()
    assert type(s1) is _FakeTensor and type(s2) is _FakeTensor
    assert not s1.requires_grad and not s2.requires_grad
    assert s1.placement_backend == g1.placement_backend and s2.placement_backend == g2.placement_backend
    assert jt.core._try_rocm_clip_grad_l2([s1, s2], _FakeTensor, 10.0, src) is None

    # Native jt.Var class overrides (update / __torch_function__ / dispatch hooks) must be declined.
    orig_var_update = jt.Var.__dict__['update']
    jt.Var.update = lambda self, other: orig_var_update(self, other)
    try:
        assert jt.core._try_rocm_clip_grad_l2([g1, g2], torch.Tensor, 10.0, src) is None
    finally:
        jt.Var.update = orig_var_update

    with placement_scope_like(g1):
        v1 = jt.array([3.0, 0.0], dtype='float32').stop_grad().sync()
        v2 = jt.array([0.0, 4.0], dtype='float32').stop_grad().sync()
    assert type(v1) is jt.Var and type(v2) is jt.Var
    assert v1.is_stop_grad() and v2.is_stop_grad()
    assert v1.placement_backend == g1.placement_backend and v2.placement_backend == g2.placement_backend
    # Positive control: unadulterated native jt.Var grads are admitted.
    ok_native = jt.core._try_rocm_clip_grad_l2([v1, v2], jt.Var, 10.0, src)
    assert ok_native is not None and float(ok_native.numpy().item()) == pytest.approx(5.0)
    jt.Var.__torch_function__ = classmethod(lambda cls, func, types, args=(), kwargs=None: NotImplemented)
    try:
        assert jt.core._try_rocm_clip_grad_l2([v1, v2], jt.Var, 10.0, src) is None
        assert jt.core._try_rocm_clip_grad_l2([v1, v2], torch.Tensor, 10.0, src) is None
    finally:
        delattr(jt.Var, '__torch_function__')

    # Class-level dispatch hooks (including __torch_function__) must be declined.
    orig_tf = torch.Tensor.__dict__.get('__torch_function__')
    torch.Tensor.__torch_function__ = classmethod(lambda cls, func, types, args=(), kwargs=None: NotImplemented)
    try:
        assert jt.core._try_rocm_clip_grad_l2([g1, g2], torch.Tensor, 10.0, src) is None
    finally:
        if orig_tf is not None:
            torch.Tensor.__torch_function__ = orig_tf
        else:
            delattr(torch.Tensor, '__torch_function__')

    for attr in ('__torch_dispatch__', '_jt_op_dispatch', '_torch_wrapper_meta'):
        setattr(torch.Tensor, attr, staticmethod(lambda *a, **k: None))
        try:
            assert jt.core._try_rocm_clip_grad_l2([g1, g2], torch.Tensor, 10.0, src) is None
        finally:
            delattr(torch.Tensor, attr)

    # Instance-level dispatch markers must be declined.
    for attr in ('__torch_function__', '__torch_dispatch__', '_jt_op_dispatch', '_torch_wrapper_meta'):
        g1.__dict__[attr] = True
        try:
            assert jt.core._try_rocm_clip_grad_l2([g1, g2], torch.Tensor, 10.0, src) is None
        finally:
            g1.__dict__.pop(attr, None)

    # Swapped TensorObjectState C slot descriptor must be declined.
    g1._jittor_torch_force_cpu = True
    orig_fc = TensorObjectState.force_cpu
    try:
        TensorObjectState.force_cpu = TensorObjectState.force_cuda
        assert jt.core._try_rocm_clip_grad_l2([g1, g2], torch.Tensor, 10.0, src) is None
    finally:
        TensorObjectState.force_cpu = orig_fc
        g1._jittor_torch_force_cpu = False
