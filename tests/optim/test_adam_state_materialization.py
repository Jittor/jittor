"""Torch Adam state boundaries do not depend on which result is read first."""
import numpy as np
import pytest
import jittor as jt

from jittor.optim.algorithms.adam import adam_update


def _update(dtype, decoupled, states_first, gradient_first=False):
    rng = np.random.RandomState(13)
    parameter, gradient, second_moment, first_moment = (
        rng.uniform(low, high, 332).astype(dtype)
        for low, high in ((-.2, .3), (-.04, .04), (1e-5, 5e-4), (-.003, .003)))
    parameter = jt.array(parameter, dtype=dtype).start_grad()
    gradient = jt.array(gradient, dtype=dtype).start_grad()
    gradient = gradient * .37 + .0007
    second_moment = jt.array(second_moment, dtype=dtype).stop_grad()
    first_moment = jt.array(first_moment, dtype=dtype).stop_grad()
    if gradient_first:
        gradient.sync()
    result = adam_update(
        parameter, gradient, second_moment, first_moment,
        lr=.003, eps=1e-5, weight_decay=.02, betas=(.8, .93), step=3,
        decoupled_weight_decay=decoupled, torch_math=True)
    if states_first:
        first_moment.sync()
        second_moment.sync()
    result.sync()
    return tuple(np.array(value.numpy(), copy=True)
                 for value in (result, first_moment, second_moment))


@pytest.mark.parametrize("dtype", ("float32", "float64"))
@pytest.mark.parametrize("decoupled", (False, True), ids=("Adam", "AdamW"))
def test_torch_adam_cpu_state_and_parameter_fetch_order(dtype, decoupled):
    # A fresh checkpoint materializes states; an uninterrupted step may consume
    # them in the same fused kernel as the parameter. Both must round alike.
    with jt.flag_scope(use_cuda=0):
        parameters_first = _update(dtype, decoupled, states_first=False)
        states_first = _update(dtype, decoupled, states_first=True)
    for left, right in zip(parameters_first, states_first):
        assert left.dtype == right.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("dtype", ("float32", "float64"))
@pytest.mark.parametrize("decoupled", (False, True), ids=("Adam", "AdamW"))
def test_torch_adam_cpu_gradient_materialization(dtype, decoupled):
    with jt.flag_scope(use_cuda=0):
        lazy = _update(dtype, decoupled, states_first=False)
        materialized = _update(dtype, decoupled, states_first=False, gradient_first=True)
    for left, right in zip(lazy, materialized):
        assert left.dtype == right.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(left, right)


def test_acl_fused_adamw_partitions_mixed_groups_and_restores_order(monkeypatch):
    from jittor.backends.acl.kernels.ops import adamw_op
    from jittor.optim.algorithms.adam import _acl_fused_adamw_updates
    from jittor._core.dtypes import dtype_name

    specs = [(0, "float32"), (0, "bfloat16"), (1, "float32"),
             (0, "float32"), (0, "bfloat16"), (0, "float16")]
    entries = []
    calls = []

    def capture(params, moments, variances, grads, step, *options):
        assert options == (0.01, 0.9, 0.999, 0.1, 1e-8)
        assert len({dtype_name(x.dtype) for x in params}) == 1
        ids = [int(p.float32().item()) for p in params]
        for index, tensors in zip(ids, zip(moments, variances, grads)):
            assert [int(v.float32().item()) for v in tensors] == [
                index + 10, index + 20, index + 30]
        calls.append((int(step.item()), dtype_name(params[0].dtype), ids))
        return params, moments, variances

    monkeypatch.setattr(adamw_op, "fused_adamw_acl", capture)
    with jt.flag_scope(use_cuda=0):
        for i, (step, dtype) in enumerate(specs):
            values = tuple(jt.array([float(i + k)], dtype=dtype)
                           for k in (0, 10, 20, 30))
            entries.append(values + (step,))
        result = _acl_fused_adamw_updates(entries, 0.01, 0.9, 0.999, 0.1, 1e-8)
        assert calls == [(0, "float32", [0, 3]), (0, "bfloat16", [1, 4]),
                         (1, "float32", [2]), (0, "float16", [5])]
        assert len(result) == len(entries)
        for i, (p, m, v) in enumerate(result):
            assert [int(x.float32().item()) for x in (p, m, v)] == [i, i + 10, i + 20]
            assert all(dtype_name(x.dtype) == specs[i][1] for x in (p, m, v))
