"""Matched NPU component checks for bounded BF16 Adam updates."""

import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest
import jittor as jt
import torch

from jittor._runtime.dispatch import dispatch_context
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.optim.algorithms import adam as adam_module
from jittor.optim.algorithms.adam import adam_update
from jittor.backends.acl.kernels.ops import adam_update as acl_adam
from jittor.optim.base import _update_preserve_dtype
from jittor.compat.torch.installers.tensor.method_api import _optimizer_write_scope
from jittor.compat.torch import optimizer_adam as compat_adam


# The receipt below pins a particular overlay and Core DSO by SHA-256.
# Current builds exercise both optimizers in test_adam_update_acl.py.
pytestmark = pytest.mark.skipif(
    "JITTOR_ADAM_OVERLAY_ROOT" not in os.environ, reason="requires an ACL device with the pinned Adam overlay")


_LR = 1e-5
_EPS = 1e-8
_WEIGHT_DECAY = 0.1
_BETAS = (0.9, 0.95)
_STEPS = (1, 2, 3)
_GRAD_SCALES = (1.0, 0.75, 0.65625)


def _runtime_profile():
    assert getattr(jt.compiler, "has_acl", 0), "candidate runtime lacks ACL"
    assert "torch._C" not in sys.modules, "native PyTorch DSO loaded in candidate arm"
    overlay = Path(os.environ["JITTOR_ADAM_OVERLAY_ROOT"]).resolve()
    expected_core = Path(os.environ["JITTOR_ADAM_EXPECTED_CORE_PATH"]).resolve()
    expected_core_sha = os.environ["JITTOR_ADAM_EXPECTED_CORE_SHA256"]
    assert Path(adam_module.__file__).resolve() == (
        overlay / "optim/algorithms/adam.py")
    assert Path(compat_adam.__file__).resolve() == overlay / "compat/torch/optimizer_adam.py"
    core_path = Path(jt.core.__file__).resolve()
    assert core_path == expected_core
    assert hashlib.sha256(core_path.read_bytes()).hexdigest() == expected_core_sha
    assert expected_core_sha == "5b878c577885aa1d528a496f1e4e7ffa82f7ead2ada121550f9ec36e46ae993a"
    assert "jittor.compat" in torch.Tensor.__module__
    return {
        "jittor_file": str(Path(jt.__file__).resolve()),
        "adam_file": str(Path(adam_module.__file__).resolve()),
        "optimizer_adam_file": str(Path(compat_adam.__file__).resolve()),
        "torch_file": str(Path(torch.__file__).resolve()),
        "torch_tensor_module": torch.Tensor.__module__,
        "core_path": str(core_path),
        "core_sha256": expected_core_sha,
        "backend": "acl",
        "fallback_count": 0,
    }


def _make_inputs(count, seed):
    rng = np.random.RandomState(seed)
    arrays = {
        "p": rng.uniform(-0.25, 0.25, count).astype(np.float32),
        "g": rng.uniform(-0.04, 0.04, count).astype(np.float32),
        "v": rng.uniform(0.05, 0.15, count).astype(np.float32),
        "m": rng.uniform(-0.1, 0.1, count).astype(np.float32),
    }
    state = [torch.tensor(arrays[name], dtype=torch.bfloat16, device="npu")
             for name in ("p", "g", "v", "m")]
    state[0].requires_grad_(True)
    return state, arrays


def _as_float(value):
    value.sync()
    return value.detach().float().cpu().numpy().copy()


def _pending_snapshots(state):
    expected = tuple(_as_float(value) for value in state)
    snapshots = tuple(value.clone() for value in state)
    assert all(not snapshot._mem_ptr_now for snapshot in snapshots), (
        "reader clones must remain lazy until optimizer write scope resolves them")
    return snapshots, expected


def _run_reference(state, step):
    p, g, v, m = state
    readers, before = _pending_snapshots((p, m, v))
    with _optimizer_write_scope():
        updated = adam_update(
            p, g, v, m, lr=_LR, eps=_EPS, weight_decay=_WEIGHT_DECAY,
            betas=_BETAS, step=step, decoupled_weight_decay=True,
            torch_math=True)
        _update_preserve_dtype(p, updated)
    assert all(np.array_equal(_as_float(snapshot), old)
               for snapshot, old in zip(readers, before))


def _run_bounded(state, step):
    p, g, v, m = state
    readers, before = _pending_snapshots((p, m, v))
    pointers = tuple(int(item._storage_address) for item in state)
    with _optimizer_write_scope(), forbid_backend_fallbacks():
        assert acl_adam.try_tiled_adam_update(
            p, g, v, m, lr=_LR, eps=_EPS, weight_decay=_WEIGHT_DECAY,
            betas=_BETAS, step=step,
            decoupled_weight_decay=True, torch_math=True)
    assert tuple(int(item._storage_address) for item in state) == pointers
    assert all(np.array_equal(_as_float(snapshot), old)
               for snapshot, old in zip(readers, before))


def _write_arrays(name, tensors):
    directory = Path(os.environ["JITTOR_ADAM_ARRAYS_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (name + ".npz")
    arrays = {key: _as_float(value) for key, value in tensors.items()}
    np.savez(path, **arrays)
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "arrays": {key: {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
        } for key, value in arrays.items()},
    }


def test_bounded_bf16_adam_matches_whole_expression_with_tail_and_pending_readers():
    assert acl_adam.TILE_ELEMENTS == 1 << 20
    count = acl_adam.TILE_ELEMENTS + 17
    profile = _runtime_profile()
    with jt.flag_scope(use_acl=1, use_cuda=1), forbid_backend_fallbacks():
        reference, initial = _make_inputs(count, 71)
        candidate, _ = _make_inputs(count, 71)
        assert dispatch_context(reference[0]).backend == "acl"
        assert reference[0].location() == "device"
        for step, scale in zip(_STEPS, _GRAD_SCALES):
            gradient = torch.tensor(initial["g"] * scale,
                                    dtype=torch.bfloat16, device="npu")
            reference[1] = gradient
            candidate[1] = torch.tensor(initial["g"] * scale,
                                        dtype=torch.bfloat16, device="npu")
            _run_reference(reference, step)
            _run_bounded(candidate, step)
        for original, bounded in zip(reference, candidate):
            np.testing.assert_array_equal(_as_float(original), _as_float(bounded))
    profile["direct_helper_steps"] = len(_STEPS)
    profile["tile_elements"] = acl_adam.TILE_ELEMENTS
    profile["tail_elements"] = 17
    profile["p5_hyperparameters"] = {
        "lr": _LR, "eps": _EPS, "betas": list(_BETAS),
        "weight_decay": _WEIGHT_DECAY,
    }
    profile["comparison"] = "whole-expression candidate vs bounded candidate, exact"
    profile["arrays"] = {
        "candidate_reference": _write_arrays(
            "candidate-original-expression", {
                "p": reference[0], "m": reference[3], "v": reference[2]}),
        "candidate_bounded": _write_arrays(
            "candidate-bounded-expression", {
                "p": candidate[0], "m": candidate[3], "v": candidate[2]}),
    }
    _write_runtime_receipt("direct-helper", profile)


def test_real_adamw_step_calls_bounded_and_advances_live_counters():
    assert acl_adam.TILE_ELEMENTS == 1 << 20
    profile = _runtime_profile()
    count = acl_adam.TILE_ELEMENTS + 17
    with jt.flag_scope(use_acl=1, use_cuda=1), forbid_backend_fallbacks():
        rng = np.random.RandomState(91)
        large_init = rng.uniform(-0.25, 0.25, count).astype(np.float32)
        small_init = rng.uniform(-0.25, 0.25, 19).astype(np.float32)
        large = torch.tensor(large_init, dtype=torch.bfloat16, device="npu",
                             requires_grad=True)
        small = torch.tensor(small_init, dtype=torch.bfloat16, device="npu",
                             requires_grad=True)
        optimizer = torch.optim.AdamW(
            [large, small], lr=_LR, eps=_EPS, betas=_BETAS,
            weight_decay=_WEIGHT_DECAY, fused=False, foreach=False)
        group = optimizer.param_groups[0]
        state_rng = np.random.RandomState(92)
        group["values"] = [
            torch.tensor(state_rng.uniform(0.05, 0.15, count).astype(np.float32),
                         dtype=torch.bfloat16, device="npu"),
            torch.tensor(state_rng.uniform(0.05, 0.15, 19).astype(np.float32),
                         dtype=torch.bfloat16, device="npu"),
        ]
        group["m"] = [
            torch.tensor(state_rng.uniform(-0.1, 0.1, count).astype(np.float32),
                         dtype=torch.bfloat16, device="npu"),
            torch.tensor(state_rng.uniform(-0.1, 0.1, 19).astype(np.float32),
                         dtype=torch.bfloat16, device="npu"),
        ]
        calls = []
        original_helper = acl_adam.try_tiled_adam_update

        def count_helper(*args, **kwargs):
            result = original_helper(*args, **kwargs)
            calls.append(bool(result))
            return result

        with patch.object(acl_adam, "try_tiled_adam_update", count_helper):
            for step in _STEPS[:2]:
                grad_rng = np.random.RandomState(100 + step)
                large.grad = torch.tensor(
                    grad_rng.uniform(-0.04, 0.04, count).astype(np.float32),
                    dtype=torch.bfloat16, device="npu")
                small.grad = torch.tensor(
                    grad_rng.uniform(-0.04, 0.04, 19).astype(np.float32),
                    dtype=torch.bfloat16, device="npu")
                before = tuple(_as_float(value) for value in (
                    large, group["m"][0], group["values"][0]))
                readers = tuple(value.clone() for value in (
                    large, group["m"][0], group["values"][0]))
                assert all(not reader._mem_ptr_now for reader in readers)
                gradient_before = (_as_float(large.grad), _as_float(small.grad))
                optimizer.step()
                assert calls[-2:] == [True, False]
                assert int(optimizer.state[large]["step"].item()) == step
                assert int(optimizer.state[small]["step"].item()) == step
                assert all(np.array_equal(_as_float(reader), old)
                           for reader, old in zip(readers, before))
                assert np.array_equal(_as_float(large.grad), gradient_before[0])
                assert np.array_equal(_as_float(small.grad), gradient_before[1])
    profile["real_adamw_step_calls"] = len(calls)
    profile["bounded_helper_results"] = calls
    profile["optimizer"] = {
        "class": "torch.optim.AdamW",
        "fused": False,
        "foreach": False,
        "steps": list(_STEPS[:2]),
        "parameter_count": 2,
        "p5_hyperparameters": {
            "lr": _LR, "eps": _EPS, "betas": list(_BETAS),
            "weight_decay": _WEIGHT_DECAY,
        },
    }
    profile["arrays"] = _write_arrays(
        "real-adamw-step", {
            "large_p": large, "large_m": group["m"][0],
            "large_v": group["values"][0], "small_p": small,
            "small_m": group["m"][1], "small_v": group["values"][1],
        })
    _write_runtime_receipt("real-adamw-step", profile)


def test_bounded_bf16_adam_falls_back_for_aliasing_and_strided_inputs():
    profile = _runtime_profile()
    count = acl_adam.TILE_ELEMENTS + 17
    with jt.flag_scope(use_acl=1, use_cuda=1), forbid_backend_fallbacks():
        p, _g, v, m = _make_inputs(count, 72)[0]
        assert not acl_adam.try_tiled_adam_update(
            p, p, v, m, lr=_LR, eps=_EPS, weight_decay=_WEIGHT_DECAY,
            betas=_BETAS, step=1, torch_math=True)
        base = _make_inputs(count * 2, 73)[0]
        p, g, v, m = [item.view(count, 2).transpose(0, 1) for item in base]
        assert not p._storage_is_contiguous()
        assert not acl_adam.try_tiled_adam_update(
            p, g, v, m, lr=_LR, eps=_EPS, weight_decay=_WEIGHT_DECAY,
            betas=_BETAS, step=1, torch_math=True)
    profile["unsupported_cases"] = ["aliased parameter/gradient", "strided tensors"]
    _write_runtime_receipt("unsupported-fallbacks", profile)


def _write_runtime_receipt(case, profile):
    result_dir = Path(os.environ["JITTOR_ADAM_COMPONENT_RESULT_DIR"])
    result_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "schema": "adam_bounded_acl_candidate_component_result_v1",
        "status": "completed",
        "case": case,
        "framework_imported": True,
        "npu_initialized": True,
        "model_loaded": False,
        "source_profile": profile,
        "skip_count": 0,
        "fallback_count": 0,
    }
    path = result_dir / (case + ".json")
    path.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8")
