"""Maximizing SGD shares Torch's execution policy and checkpoint semantics."""

from itertools import product
from unittest.mock import patch

import numpy as np
import pytest
import torch

from _optimizer_contract_support import require_optimizer_backend  # noqa: F401


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("foreach,fused", [
    pair for pair in product((None, False, True), repeat=2) if pair != (True, True)
])
@pytest.mark.parametrize("options", [
    {},
    dict(momentum=.9),
    dict(momentum=.5, dampening=.25, weight_decay=.125),
    dict(momentum=.5, nesterov=True, weight_decay=.125),
])
def test_maximize_mixed_groups_and_resume(device, foreach, fused, options):
    expected = np.array([[1., -2.], [.5, .25], [-1., 2.]], dtype=np.float32)
    velocity = None

    def make(**kwargs):
        params = [torch.tensor(row.copy(), device=device, requires_grad=True) for row in expected]
        groups = [{"params": params[:2]}, {"params": params[2:], "maximize": False}]
        return params, torch.optim.SGD(groups, lr=.125, **kwargs)

    params, opt = make(maximize=True, foreach=foreach, fused=fused, **options)
    for step, scale in enumerate((1., -.5, .25)):
        if step == 2:
            state = opt.state_dict()
            params, opt = make()
            opt.load_state_dict(state)
            groups = opt.state_dict()["param_groups"]
            assert [g["maximize"] for g in groups] == [True, False]
            assert all(g["foreach"] is foreach and g["fused"] is fused for g in groups)

        opt.zero_grad()
        grad = np.array([.5, -.25], dtype=np.float32) * scale
        g = torch.tensor(grad, device=device)
        sum((p * g).sum() for p in params).backward()
        published = [p.grad for p in params]
        if hasattr(torch, "_torch_compat_install_context"):
            import jittor as jt
            from jittor._runtime.dispatch import dispatch_context, select_kernel

            backend = dispatch_context(params[0]).backend
            with patch.object(jt, "fused_sgd", wraps=jt.fused_sgd) as launch:
                opt.step()
            # A restored buffer can move to its parameter's device in pre_step.
            kernel = None
            if backend in ("cpu", "cuda"):
                kernel = select_kernel("optim.sgd_fused", [
                    params[0], published[0], opt.param_groups[0]["values"][0],
                ])
            enabled = fused is not False and (fused is True or foreach is not False)
            calls = [(len(c.args[0]), c.args[8]) for c in launch.call_args_list]
            if getattr(kernel, "supports_maximize", False) is True:
                assert calls == ([(2, True), (1, False)] if enabled else [])
        else:
            opt.step()

        direction = np.stack([-grad, -grad, grad]) + options.get("weight_decay", 0) * expected
        if "momentum" in options:
            m = options["momentum"]
            velocity = (direction if velocity is None else
                        m * velocity + (1 - options.get("dampening", 0)) * direction)
            direction = direction + m * velocity if options.get("nesterov") else velocity
        expected -= .125 * direction
        for i, p in enumerate(params):
            assert p.device.type == device
            assert p.grad is published[i]
            np.testing.assert_array_equal(p.grad.cpu().numpy(), grad)
            np.testing.assert_array_equal(p.detach().cpu().numpy(), expected[i])
            buf = opt.state.get(p, {}).get("momentum_buffer")
            if velocity is None:
                assert buf is None
            else:
                np.testing.assert_array_equal(buf.cpu().numpy(), velocity[i])
