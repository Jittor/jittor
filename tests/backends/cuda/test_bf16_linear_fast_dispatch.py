"""CUDA BF16 Linear shortcuts live in the Torch frontend, in a separate process."""
import cProfile
import importlib
import sys
from unittest.mock import patch

import numpy as np
import pytest


@pytest.mark.parametrize("case", ["dispatch", "rounding", "fallback", "replay", "training"])
def test_bf16_linear(case):
    from _helpers.capability import require_accelerator
    from _helpers.child_process import run_python_child

    require_accelerator("cuda")
    result = run_python_child(
        [__file__, case], env={"JITTOR_TORCH_SHIM": "1", "REAL_TORCH_SITE": ""},
        merge_stderr=True, timeout=600)
    assert result.returncode == 0, result.stdout
    assert "verified " + case in result.stdout, result.stdout


def _layer(width=512, dtype=None):
    layer = nn.Linear(width, width).cuda().to(dtype=dtype or torch.bfloat16).eval()
    # Publish the parameters before checking the eager and lazy routes.
    jt.sync_all(True)
    return layer


def _calls(layer):
    return (layer, lambda x: F.linear(x, layer.weight, layer.bias))


def _profile(fn, x):
    profile = cProfile.Profile()
    y = profile.runcall(fn, x)
    frames = sum(e.callcount for e in profile.getstats()
                 if e.code is lt.lt_linear_cuda.__code__)
    return y, frames


def _equal(y, ref):
    assert y.device.type == "cuda" and y.dtype == ref.dtype
    np.testing.assert_array_equal(y.float().cpu().numpy(), ref.float().cpu().numpy())


def dispatch():
    with torch.no_grad():
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            layer = _layer(dtype=dtype)
            for shape in ((1, 512), (2, 8, 512)):
                a = torch.randn(*shape, device="cuda", dtype=dtype)
                jt.sync_all(True)
                for fn in _calls(layer):
                    fn(a).sum().item()
                    # Direct finished+finished add is now eager for f16/bf16;
                    # use a scalar add (broadcast op) to keep x genuinely lazy.
                    x = a + 0.0
                    if dtype == torch.bfloat16:
                        assert not x.is_finished
                    y, frames = _profile(fn, x)
                    assert frames == 0
                    if dtype == torch.bfloat16:
                        assert not x.is_finished and not y.is_finished
                        assert [v.id for v in y._inputs()] == [x.id, layer.weight.id, layer.bias.id]
                        assert "_fuse_activation" not in y.__dict__
                    ref = lt.lt_linear_cuda(x, layer.weight, layer.bias)
                    if dtype == torch.bfloat16 and len(shape) == 3:
                        for act, act_fn in (
                            ("relu", F.relu),
                            ("gelu_tanh", lambda t: F.gelu(t, approximate="tanh")),
                        ):
                            fused = act_fn(fn(x))
                            _equal(fused, ref._fuse_activation[1](act))
                    _equal(y, ref)
                    assert x.is_finished
                    _equal(fn(x), lt.lt_linear_cuda(x, layer.weight, layer.bias))


def rounding():
    # Rounding 1 + 2^-8 to BF16 before adding 2^-8 returns 1 instead of 1 + 2^-7.
    with torch.no_grad():
        layer = _layer()
        w = np.zeros((512, 512), np.float32)
        w[:, :2] = (1., 2. ** -8)
        layer.weight.copy_(torch.tensor(w, device="cuda", dtype=torch.bfloat16))
        layer.bias.fill_(2. ** -8)
        for shape in ((1, 512), (16, 512)):
            a = torch.full(shape, 1.0, device="cuda", dtype=torch.bfloat16)
            jt.sync_all(True)
            for fn in _calls(layer):
                x = a + 0.0
                for ready in (False, True):
                    assert x.is_finished == ready
                    out = fn(x)
                    assert out.dtype == torch.bfloat16 and out.device.type == "cuda"
                    np.testing.assert_array_equal(out.float().cpu().numpy(), 1. + 2. ** -7)


def fallback():
    from jittor._runtime import dispatch as registry

    owner = importlib.import_module("jittor.nn.functional.linear")
    with torch.no_grad():
        layer = _layer()
        a = torch.randn(17, 512, dtype=torch.bfloat16, device="cuda")
        jt.sync_all(True)
        offset = a[1:]
        strided = torch.randn(512, 16, dtype=torch.bfloat16, device="cuda").t()
        assert offset.storage_offset() > 0 and not strided.is_contiguous()
        for fn in _calls(layer):
            def check(x):
                y, frames = _profile(fn, x)
                assert frames == 1
                _equal(y, owner.linear(x, layer.weight, layer.bias))

            check(offset)
            check(strided)
            check(a.float())
            with jt.flag_scope(amp_reg=jt.amp_flags.prefer_bfloat16):
                check(a)
            with jt.flag_scope(keep_graph=2):
                check(a)
            with patch.object(owner, "_lt_linear_cuda", return_value=a) as override:
                assert fn(a) is a
                override.assert_called_once()
            torch.use_deterministic_algorithms(True)
            try:
                assert jt.core.backend_deterministic_algorithms_enabled()
                check(a)
                with registry.override_kernel("linear_bias_accumulator", "cuda",
                                              lambda *args: a, priority=100):
                    assert fn(a) is a
            finally:
                torch.use_deterministic_algorithms(False)
        small = _layer(64)
        for fn in _calls(small):
            _, frames = _profile(fn, torch.ones(1, 64, dtype=torch.bfloat16, device="cuda"))
            assert frames == 1
        seen = []
        handle = layer.register_forward_hook(lambda *args: seen.append(True))
        layer(a)
        handle.remove()
        assert seen == [True]


def replay():
    layer = _layer()
    model = nn.Sequential(layer).eval()
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=1):
        for i in range(8):
            x = torch.full((1, 1, 512), float(i), device="cuda", dtype=torch.bfloat16)
            _equal(model(x), lt.lt_linear_cuda(x, layer.weight, layer.bias))
        assert model.__dict__["_auto_graph_replay"].replay is not None


def training():
    layer = _layer().train()
    for fn in _calls(layer):
        x = torch.ones(1, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = fn(x)
        assert y.requires_grad
        dx, dw, db = torch.autograd.grad(y.sum(), (x, layer.weight, layer.bias))
        assert dx.device.type == dw.device.type == db.device.type == "cuda"
        np.testing.assert_array_equal(dw.float().cpu().numpy(), 1.)
        np.testing.assert_array_equal(db.float().cpu().numpy(), 1.)


if __name__ == "__main__":
    import jittor as jt
    import torch
    from torch import nn
    from torch.nn import functional as F

    lt = importlib.import_module("jittor.backends.cuda.kernels.cublas.lt_linear_cuda")
    torch.manual_seed(17)
    cases = {fn.__name__: fn for fn in (dispatch, rounding, fallback, replay, training)}
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        cases[sys.argv[1]]()
    print("verified", sys.argv[1])
