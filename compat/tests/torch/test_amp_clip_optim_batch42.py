"""Regression coverage for Issue Batch 42 against Torch 2.11 contracts."""

import pytest
import torch


def _parameter(values=(1.0, 2.0), grad=None):
    parameter = torch.nn.Parameter(torch.tensor(values))
    if grad is not None:
        parameter.grad = torch.tensor(grad)
    return parameter


@pytest.mark.parametrize("call", [
    lambda: torch.set_autocast_enabled("cpu", 1),
    lambda: torch.set_autocast_enabled("cuda", "yes"),
    lambda: torch.set_autocast_cpu_enabled("yes"),
    lambda: torch.set_autocast_cache_enabled(0),
])
def test_autocast_setters_require_real_bools(call):
    with pytest.raises(TypeError):
        call()


@pytest.mark.parametrize("kwargs", [{"enabled": "no"}, {"cache_enabled": "no"}, {"enabled": 0}])
def test_autocast_context_requires_real_bools(kwargs):
    with pytest.raises(TypeError):
        with torch.autocast("cpu", **kwargs):
            pass


def test_cpu_autocast_unsupported_float_dtype_warns_and_disables():
    with pytest.warns(UserWarning):
        with torch.autocast("cpu", dtype=torch.float32):
            assert not torch.is_autocast_enabled("cpu")
            assert torch.get_autocast_dtype("cpu") is torch.float32


def test_legacy_autocast_uses_configured_dtype():
    torch.set_autocast_dtype("cpu", torch.float16)
    try:
        assert torch.cpu.amp.autocast(dtype=None).fast_dtype in ("float16", torch.float16)
    finally:
        torch.set_autocast_dtype("cpu", torch.bfloat16)


def test_cpu_autocast_linear_accepts_broadcastable_biases():
    h = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    for bias in (torch.tensor(1.0), torch.ones((2, 2)), torch.tensor([[1.0, 2.0]])):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            result = torch.nn.functional.linear(h, weight, bias)
        assert result.dtype is torch.bfloat16
        assert tuple(result.shape) == (2, 2)


@pytest.mark.parametrize("state", [None, {"scale": "x", "growth_factor": 2.0,
    "backoff_factor": 0.5, "growth_interval": 2000, "_growth_tracker": 0}])
def test_grad_scaler_load_state_dict_contract(state):
    scaler = torch.amp.GradScaler("cpu")
    if state is None:
        with pytest.raises(TypeError):
            scaler.load_state_dict(state)
    else:
        assert scaler.load_state_dict(state) is None
        assert scaler.get_scale() == "x"


def test_grad_scaler_preserves_tensor_scale_type():
    scaler = torch.amp.GradScaler("cpu")
    scale = torch.tensor(512.0)
    state = dict(scaler.state_dict())
    state["scale"] = scale
    scaler.load_state_dict(state)
    assert isinstance(scaler.get_scale(), torch.Tensor)


@pytest.mark.parametrize("fn", [
    lambda: torch.nn.utils.clip_grad_norm_([123], 1.0),
    lambda: torch.nn.utils.clip_grad_norm_([None], 1.0),
    lambda: torch.nn.utils.clip_grad_value_([123], 1.0),
])
def test_clip_grad_rejects_non_tensor_entries(fn):
    with pytest.raises(AttributeError):
        fn()


@pytest.mark.parametrize("fn", [
    lambda: torch.nn.utils.clip_grad_norm_([], "bad"),
    lambda: torch.nn.utils.clip_grad_norm_([], 1.0, norm_type="bad"),
    lambda: torch.nn.utils.clip_grad_norm_([_parameter()], "bad"),
    lambda: torch.nn.utils.clip_grad_norm_([_parameter()], 1.0, norm_type="bad"),
    lambda: torch.nn.utils.clip_grad_value_([], "bad"),
    lambda: torch.nn.utils.clip_grad_value_([_parameter(grad=(-2.0, 2.0))], "bad"),
])
def test_clip_grad_validates_arguments_before_empty_gradient_return(fn):
    with pytest.raises(ValueError):
        fn()


@pytest.mark.parametrize("name, kwargs", [
    ("Adadelta", {"lr": 1.0}), ("Adamax", {"lr": 0.002}),
    ("ASGD", {"lr": 0.01}), ("NAdam", {"lr": 0.01}),
    ("RAdam", {"lr": 0.01}), ("SparseAdam", {"lr": 0.001}),
    ("Adafactor", {"lr": 0.01}),
])
def test_exported_optimizers_construct_and_step(name, kwargs):
    parameter = _parameter((1.0, -2.0))
    optimizer = getattr(torch.optim, name)([parameter], **kwargs)
    optimizer.zero_grad()
    (parameter * parameter).sum().backward()
    optimizer.step()
    assert tuple(parameter.shape) == (2,)


@pytest.mark.parametrize("name, kwargs", [
    ("SGD", {"lr": -0.1}), ("SGD", {"lr": 0.1, "momentum": -0.1}),
    ("SGD", {"lr": 0.1, "weight_decay": -0.1}), ("Adam", {"lr": -0.1}),
    ("Adam", {"lr": 0.1, "betas": (-0.1, 0.9)}),
    ("Adam", {"lr": 0.1, "eps": -1e-8}), ("AdamW", {"lr": -0.1}),
])
def test_optimizer_hyperparameters_fail_fast(name, kwargs):
    with pytest.raises(ValueError):
        getattr(torch.optim, name)([_parameter()], **kwargs)


@pytest.mark.parametrize("name", ["Adam", "AdamW"])
def test_adam_execution_options_are_accepted_at_construction(name):
    parameter = _parameter()
    assert getattr(torch.optim, name)([parameter], amsgrad=True)
    assert getattr(torch.optim, name)([parameter], differentiable=True)
    assert getattr(torch.optim, name)([parameter], capturable=True)


def test_lbfgs_step_is_executable():
    parameter = _parameter((1.0, -2.0))
    optimizer = torch.optim.LBFGS([parameter], lr=0.1, max_iter=5)

    def closure():
        optimizer.zero_grad()
        loss = (parameter * parameter).sum()
        loss.backward()
        return loss

    assert optimizer.step(closure) is not None
    assert tuple(parameter.shape) == (2,)


@pytest.mark.parametrize("factor", [-0.5, 1.5])
def test_constant_lr_rejects_factor(factor):
    with pytest.raises(ValueError):
        torch.optim.lr_scheduler.ConstantLR(torch.optim.SGD([_parameter()], lr=0.1), factor=factor)


@pytest.mark.parametrize("kwargs", [
    {"start_factor": 0.0}, {"start_factor": 1.5}, {"end_factor": -0.5}, {"end_factor": 1.5},
])
def test_linear_lr_rejects_factors(kwargs):
    with pytest.raises(ValueError):
        torch.optim.lr_scheduler.LinearLR(torch.optim.SGD([_parameter()], lr=0.1), **kwargs)


@pytest.mark.parametrize("kwargs", [
    {"total_steps": 4.5}, {"total_steps": 5.0}, {"total_steps": "5"},
    {"epochs": 2.5, "steps_per_epoch": 2}, {"pct_start": -0.1}, {"pct_start": 1.5},
])
def test_one_cycle_rejects_invalid_step_configuration(kwargs):
    with pytest.raises((TypeError, ValueError)):
        torch.optim.lr_scheduler.OneCycleLR(
            torch.optim.SGD([_parameter()], lr=0.1), max_lr=0.1, **kwargs)


def test_composite_scheduler_validation():
    optimizer = torch.optim.SGD([_parameter()], lr=0.1)
    child = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    with pytest.raises(ValueError):
        torch.optim.lr_scheduler.SequentialLR(optimizer, [child], [1, 2])
    with pytest.raises(ValueError):
        torch.optim.lr_scheduler.SequentialLR(optimizer, [], [])
    with pytest.raises(ValueError):
        torch.optim.lr_scheduler.ChainedScheduler([])


def test_reduce_on_plateau_step_requires_metrics_keyword_and_value():
    optimizer = torch.optim.SGD([_parameter()], lr=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1)
    scheduler.step(metrics=1.0)
    with pytest.raises(TypeError):
        scheduler.step()
    with pytest.raises(TypeError):
        scheduler.step(None)


def _trajectory(name, kwargs, shape=(3,), steps=5):
    values = [1.0, -2.0, 0.5] if len(shape) == 1 else [0.5, 1.0, 1.5, 2.0]
    parameter = torch.nn.Parameter(torch.tensor(values).reshape(shape))
    optimizer = getattr(torch.optim, name)([parameter], **kwargs)
    for _ in range(steps):
        optimizer.zero_grad()
        (parameter * parameter).sum().backward()
        optimizer.step()
    return parameter.detach().reshape(-1).tolist()


@pytest.mark.parametrize("name, kwargs, expected", [
    ("Adadelta", {"lr": 1.0}, [0.98363137, -1.98359919, 0.48369595]),
    ("Adamax", {"lr": 0.002}, [0.99000180, -1.98999095, 0.49002352]),
    ("ASGD", {"lr": 0.01, "lambd": 1e-3, "alpha": 0.75, "t0": 10, "weight_decay": 0.01},
     [0.90341491, -1.80682981, 0.45170745]),
    ("NAdam", {"lr": 0.01, "weight_decay": 0.01}, [0.95976019, -1.95963216, 0.46002114]),
    ("RAdam", {"lr": 0.01, "weight_decay": 0.01}, [0.90168023, -1.80336046, 0.45084012]),
    ("Adafactor", {"lr": 0.01}, [0.93570882, -1.93535209, 0.43644598]),
])
def test_optimizer_trajectory_matches_torch_211(name, kwargs, expected):
    assert _trajectory(name, kwargs) == pytest.approx(expected, abs=2e-5)


def test_adafactor_factored_trajectory_matches_torch_211():
    actual = _trajectory("Adafactor", {"lr": 0.01}, shape=(2, 2))
    assert actual == pytest.approx([0.44903958, 0.92721814, 1.43068874, 1.93446469], abs=2e-5)


def test_sparse_adam_sparse_index_trajectory_matches_torch_211():
    parameter = _parameter((1.0, -2.0, 0.5))
    optimizer = torch.optim.SparseAdam([parameter], lr=0.01)
    for _ in range(5):
        optimizer.zero_grad()
        parameter.grad = torch.sparse_coo_tensor(
            torch.tensor([[0, 2]]), torch.tensor([2.0, 1.0]), (3,))
        optimizer.step()
    assert parameter.tolist() == pytest.approx([0.95000005, -2.0, 0.45000005], abs=2e-5)


@pytest.mark.parametrize("name", ["Adam", "AdamW"])
def test_amsgrad_trajectory_and_max_state(name):
    parameter = _parameter((1.0,))
    optimizer = getattr(torch.optim, name)([parameter], lr=0.1, amsgrad=True)
    for gradient in ([10.0], [0.1], [0.1]):
        parameter.grad = torch.tensor(gradient)
        optimizer.step()
    assert parameter.tolist() == pytest.approx(
        [0.77932584 if name == "Adam" else 0.77659649], abs=2e-5)
    assert "max_exp_avg_sq" in optimizer.state_dict()["state"][0]


@pytest.mark.parametrize("line_search_fn", [None, "strong_wolfe"])
def test_lbfgs_multi_step_quadratic_is_executable(line_search_fn):
    parameter = _parameter((1.0, -2.0, 0.5))
    optimizer = torch.optim.LBFGS([parameter], lr=0.1, max_iter=5,
                                  line_search_fn=line_search_fn)

    def closure():
        optimizer.zero_grad()
        loss = (parameter * parameter).sum()
        loss.backward()
        return loss

    for _ in range(3):
        optimizer.step(closure)
    threshold = 0.4 if line_search_fn is None else 1e-4
    assert float((parameter * parameter).sum()) < threshold


def test_clip_grad_norm_non_tensor_precedes_numeric_conversion():
    with pytest.raises(AttributeError):
        torch.nn.utils.clip_grad_norm_([123], "bad")


def test_amp_rejects_string_dtypes():
    ctx = torch.autocast("cpu", dtype="float16")
    with pytest.raises(TypeError):
        with ctx: pass
    with pytest.raises(TypeError):
        torch.set_autocast_dtype("cpu", "float16")
    decorator = torch.amp.custom_fwd(device_type="cpu", cast_inputs="float32")
    wrapped = decorator(lambda ctx, value: value)
    with pytest.raises(TypeError):
        wrapped(type("Ctx", (), {})(), torch.tensor(1.0))


def test_reduce_on_plateau_factor_validation_is_fail_fast():
    parameter = _parameter()
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    with pytest.raises(ValueError, match="Factor should be < 1.0"):
        torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=1.0)


def test_mixed_amsgrad_groups_and_state_round_trip():
    p0 = _parameter((1.0,)); p1 = _parameter((2.0,))
    optimizer = torch.optim.Adam([{"params": [p0]}, {"params": [p1], "amsgrad": True}], lr=0.1)
    for gradient in (10.0, 0.1, 0.1):
        p0.grad = torch.tensor([gradient]); p1.grad = torch.tensor([gradient]); optimizer.step()
    state = optimizer.state_dict()
    assert all("param_steps" not in group for group in state["param_groups"])
    assert "max_exp_avg_sq" in state["state"][1]
    q0 = _parameter((1.0,)); q1 = _parameter((2.0,))
    restored = torch.optim.Adam([{"params": [q0]}, {"params": [q1], "amsgrad": True}], lr=0.1)
    restored.load_state_dict(state)
    assert "max_exp_avg_sq" in restored.state_dict()["state"][1]
    q0.grad = torch.tensor([0.1]); q1.grad = torch.tensor([0.1]); restored.step()
    assert q0.tolist() == pytest.approx([0.9560015], abs=2e-5)
    assert q1.tolist() == pytest.approx([1.9560015], abs=1e-4)


@pytest.mark.parametrize("name, kwargs", [("Adadelta", {"lr": 1.0}), ("Adamax", {}),
    ("ASGD", {}), ("NAdam", {}), ("RAdam", {}), ("SparseAdam", {})])
def test_new_optimizer_state_schema_and_round_trip(name, kwargs):
    parameter = _parameter((1.0, -2.0, 0.5)); optimizer = getattr(torch.optim, name)([parameter], **kwargs)
    for _ in range(2):
        if name == "SparseAdam":
            parameter.grad = torch.sparse_coo_tensor(torch.tensor([[0, 2]]), torch.tensor([2.0, 1.0]), (3,))
        else:
            optimizer.zero_grad(); (parameter * parameter).sum().backward()
        optimizer.step()
    state = optimizer.state_dict(); entry = state["state"][0]
    assert not any(key.startswith("_batch42") for key in state["param_groups"][0])
    expected = {
        "Adadelta": {"step", "square_avg", "acc_delta"}, "Adamax": {"step", "exp_avg", "exp_inf"},
        "ASGD": {"step", "eta", "mu", "ax"}, "NAdam": {"step", "mu_product", "exp_avg", "exp_avg_sq"},
        "RAdam": {"step", "exp_avg", "exp_avg_sq"}, "SparseAdam": {"step", "exp_avg", "exp_avg_sq"},
    }[name]
    assert set(entry) == expected
    restored_param = _parameter((1.0, -2.0, 0.5)); restored = getattr(torch.optim, name)([restored_param], **kwargs)
    restored.load_state_dict(state)
    assert set(restored.state_dict()["state"][0]) == expected


def test_adafactor_state_schema_vector_and_factored():
    for shape, expected in [((3,), {"step", "variance"}), ((2, 2), {"step", "row_var", "col_var"})]:
        parameter = torch.nn.Parameter(torch.arange(1.0, 1.0 + int(torch.tensor(shape).prod())).reshape(shape))
        optimizer = torch.optim.Adafactor([parameter], lr=0.01)
        optimizer.zero_grad(); (parameter * parameter).sum().backward(); optimizer.step()
        assert set(optimizer.state_dict()["state"][0]) == expected


def test_lbfgs_state_schema_round_trip():
    parameter = _parameter((1.0, -2.0)); optimizer = torch.optim.LBFGS([parameter], lr=0.1, max_iter=3)
    def closure():
        optimizer.zero_grad(); loss = (parameter * parameter).sum(); loss.backward(); return loss
    optimizer.step(closure); state = optimizer.state_dict()["state"][0]
    assert {"func_evals", "n_iter", "al", "d", "t", "old_dirs", "old_stps", "ro", "H_diag", "prev_flat_grad", "prev_loss"} <= set(state)
    restored_param = _parameter((1.0, -2.0)); restored = torch.optim.LBFGS([restored_param], lr=0.1, max_iter=3)
    restored.load_state_dict(optimizer.state_dict()); assert set(restored.state_dict()["state"][0]) == set(state)
