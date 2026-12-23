
from _helpers import capability as _test_capability
import unittest

import numpy as np

import torch
import jittor as jt
from jittor.nn.backends import hooks as backend_hooks
from jittor._runtime.dispatch import override_kernel, registered_kernel


def _assert_acl_device(test_case, value):
    """Check executed placement before a host fetch changes tensor residency."""
    test_case.assertTrue(jt.compiler.has_acl)
    test_case.assertEqual(jt.runtime.use_cuda, 1)
    value.sync()
    test_case.assertEqual(value.location(), "device")
    test_case.assertGreaterEqual(value.device_id, 0)
    # -1 is native FollowRuntime, which selects ACL in this runtime;
    # 2 is explicit BackendId::Acl. Do not force native graph placement.
    test_case.assertIn(value.placement_backend, (-1, 2))
    return value


def _fetch_acl(test_case, values, *, as_float=False):
    values = list(values)
    for value in values:
        _assert_acl_device(test_case, value)
    if as_float:
        values = [value.float() for value in values]
    return jt.fetch_sync(values)


def _bfloat16_round(values):
    values = np.asarray(values, dtype=np.float32)
    bits = values.view(np.uint32).copy()
    bits += np.uint32(0x7fff) + ((bits >> 16) & np.uint32(1))
    return (bits & np.uint32(0xffff0000)).view(np.float32)


def _sort_projection_records(torch_owner, device, check_device=None):
    """FP32 sort values and input gradients for distinct and stable tied keys."""
    shape = (3, 4)
    grid = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    unique = ((grid * 7) % 13 - 6) / 8
    tied = grid % 2
    projection = ((grid * 5) % 17 - 8) / 16
    records = []
    for tied_keys, data in ((False, unique), (True, tied)):
        for axis in (0, -1):
            for descending in (False, True):
                for stable in ((True,) if tied_keys else (False, True)):
                    source = torch_owner.tensor(
                        data, dtype=torch_owner.float32, device=device,
                        requires_grad=True)
                    weight = torch_owner.tensor(
                        projection, dtype=torch_owner.float32, device=device)
                    ordered = torch_owner.sort(
                        source, dim=axis, descending=descending, stable=stable)
                    loss = (ordered.values * weight).sum()
                    loss.backward()
                    for value in (source, ordered.values, source.grad):
                        assert value.dtype == torch_owner.float32
                        assert tuple(value.shape) == shape
                    assert ordered.indices.dtype == torch_owner.int64
                    assert tuple(ordered.indices.shape) == shape
                    assert loss.dtype == torch_owner.float32
                    assert loss.numel() == 1
                    for value in (source, weight, ordered.values,
                                  ordered.indices, loss, source.grad):
                        assert value.device.type == "npu"
                    if check_device is not None:
                        for value in (source, weight, ordered.values,
                                      ordered.indices, loss, source.grad):
                            check_device(value)
                    values = ordered.values.detach().cpu().numpy()
                    indices = ordered.indices.detach().cpu().numpy()
                    gradient = source.grad.detach().cpu().numpy()
                    assert np.isfinite(values).all()
                    assert np.isfinite(gradient).all()
                    assert np.isfinite(loss.detach().cpu().item())
                    records.append({
                        "tied": tied_keys, "axis": axis,
                        "descending": descending, "stable": stable,
                        "values": values.tolist(), "indices": indices.tolist(),
                        "gradient": gradient.tolist(),
                    })
    return records


@unittest.skipIf(not _test_capability.check_accelerator('acl', backend=jt).enabled, "No ACL found")
class TestACLTorchCompat(unittest.TestCase):
    @jt.flag_scope(use_acl=1, use_cuda=1, backend_fallback="error")
    def test_sdpa_constants_follow_query_device(self):
        from jittor.backends.acl.kernels._soc import kernel_available

        if torch.npu.device_count() < 2 or not kernel_available("FlashAttention"):
            self.skipTest("requires two visible NPUs with FlashAttention")
        current = torch.npu.current_device()
        other = (current + 1) % torch.npu.device_count()
        rng = np.random.default_rng(102)
        data = [rng.standard_normal((2, h, 42, 128), dtype=np.float32) * 0.12 for h in (32, 8, 8)]
        q, k, v = [_bfloat16_round(x) for x in data]
        k, v = (x.repeat(4, axis=1) for x in (k, v))
        scores = q @ k.swapaxes(-1, -2) / np.sqrt(128)
        for index, causal in ((other, False), (other, True), (current, True), (other, True)):
            device = torch.device("npu", index)
            query, key, value = (torch.tensor(x, dtype=torch.bfloat16, device=device) for x in data)
            with torch.no_grad(), torch.device("cpu"):
                output = torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, is_causal=causal, enable_gqa=True)
            self.assertEqual(output.device, device)
            self.assertEqual(torch.npu.current_device(), current)
            weights = scores if not causal else np.where(
                np.triu(np.ones((42, 42), dtype=np.bool_), 1), -np.inf, scores)
            weights = np.exp(weights - weights.max(axis=-1, keepdims=True))
            expected = weights / weights.sum(axis=-1, keepdims=True) @ v
            np.testing.assert_allclose(output.float().cpu().numpy(), expected, atol=0.005, rtol=0.04)

    def setUp(self):
        # Fail closed if the runner imports binary PyTorch or the old native alias.
        self.assertIsNot(torch, jt)
        self.assertIsNot(torch.Tensor, jt.Var)
        self.assertIs(torch.Tensor._frontend_backend, jt)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_mem_get_info_reads_driver_bytes_for_requested_devices(self):
        before = torch.npu.current_device()
        for index in range(torch.npu.device_count()):
            device = torch.device("npu", index)
            free, total = torch.npu.mem_get_info(device)
            self.assertGreater(total, 0)
            self.assertGreaterEqual(free, 0)
            self.assertLessEqual(free, total)
            self.assertEqual(total, jt.core.device_memory_info(index)[1])
            self.assertEqual(total, torch.npu.mem_get_info(str(device))[1])
        self.assertEqual(torch.npu.current_device(), before)
        with self.assertRaisesRegex(ValueError, "index out of range"):
            torch.npu.mem_get_info(torch.npu.device_count())

    @jt.flag_scope(use_acl=1, use_cuda=1, backend_fallback="error")
    def test_cross_entropy_uses_noncurrent_npu_for_class_indices(self):
        if torch.npu.device_count() < 2:
            self.skipTest("requires two visible NPUs")
        index = (torch.npu.current_device() + 1) % torch.npu.device_count()
        device = torch.device("npu", index)
        before = torch.npu.current_device()
        source = [[1., -1., 2.], [-2., 3., 0.]]
        labels = [2, -100]
        reference = torch.nn.functional.cross_entropy(
            torch.tensor(source, device="cpu"), torch.tensor(labels, device="cpu"),
            reduction="none",
        )
        logits = torch.tensor(source, device=device, requires_grad=True)
        target = torch.tensor(labels, device=device)
        loss = torch.nn.CrossEntropyLoss(reduction="none")
        value = loss(logits, target)
        value.sum().backward()
        self.assertEqual(torch.npu.current_device(), before)
        self.assertEqual(value.device, device)
        self.assertEqual(logits.grad.device, device)
        np.testing.assert_allclose(value.detach().cpu().numpy(), reference.numpy(), rtol=1e-5)
        np.testing.assert_array_equal(logits.grad.detach().cpu().numpy()[1], [0., 0., 0.])

    @jt.flag_scope(use_acl=1, use_cuda=1, backend_fallback="error")
    def test_slice_gradient_keeps_cached_padding_on_input_device(self):
        if torch.npu.device_count() < 2:
            self.skipTest("requires two visible NPUs")
        before = torch.npu.current_device()
        other = (before + 1) % torch.npu.device_count()
        source = [[1., 2., 3., 4.], [5., 6., 7., 8.]]
        for index in (before, other, before, other):
            device = torch.device("npu", index)
            values = torch.tensor(source, device=device, requires_grad=True)
            result = values[..., 2:]
            self.assertEqual(result.device, device)
            result.sum().backward()
            self.assertEqual(values.grad.device, device)
            np.testing.assert_array_equal(result.detach().cpu().numpy(), [[3., 4.], [7., 8.]])
            np.testing.assert_array_equal(values.grad.cpu().numpy(), [[0., 0., 1., 1.]] * 2)
            self.assertEqual(torch.npu.current_device(), before)

    @jt.flag_scope(use_acl=1, use_cuda=1, backend_fallback="error")
    def test_clip_grad_norm_uses_one_coefficient_across_npus(self):
        if torch.npu.device_count() < 2:
            self.skipTest("requires two visible NPUs")
        before = torch.npu.current_device()
        other = (before + 1) % torch.npu.device_count()
        for order, expected in ((1, 10.), (2, np.sqrt(34.)), (3, 118. ** (1. / 3)), (float('inf'), 4.)):
            parameters = []
            payloads = ([3., 4.], [0., -3.])
            for index, payload in zip((other, before), payloads):
                device = torch.device("npu", index)
                value = torch.nn.Parameter(torch.ones(2, device=device))
                value.grad = torch.tensor(payload, device=device)
                parameters.append(value)
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1., norm_type=order)
            self.assertEqual(norm.device, parameters[0].device)
            self.assertAlmostEqual(float(norm.item()), expected, places=4)
            for parameter, payload in zip(parameters, payloads):
                self.assertEqual(parameter.grad.device, parameter.device)
                np.testing.assert_allclose(parameter.grad.cpu().numpy(),
                                           np.asarray(payload) / (expected + 1e-6), atol=3e-6)

    @jt.flag_scope(use_acl=1, use_cuda=1, backend_fallback="error")
    def test_adamw_updates_ordinary_and_noncurrent_npu_parameters(self):
        if torch.npu.device_count() < 2:
            self.skipTest("requires two visible NPUs")
        first = torch.npu.current_device()
        indices = (first, (first + 1) % torch.npu.device_count())
        devices = [torch.device("npu", index) for index in indices]
        parameters = [torch.nn.Parameter(torch.ones(2, device=device)) for device in devices]
        optimizer = torch.optim.AdamW(parameters, lr=0.1, weight_decay=0.1)
        for _ in range(2):
            for parameter, device in zip(parameters, devices):
                parameter.grad = torch.tensor([1., -1.], device=device)
            optimizer.step()
        for parameter, device in zip(parameters, devices):
            self.assertEqual(parameter.device, device)
            state = optimizer.state[parameter]
            self.assertEqual(state['exp_avg'].device, device)
            self.assertEqual(state['exp_avg_sq'].device, device)
            self.assertEqual(int(state['step'].item()), 2)
            np.testing.assert_allclose(parameter.detach().cpu().numpy(), [0.7811, 1.1791], atol=2e-5)

    @jt.flag_scope(use_acl=1, use_cuda=1, backend_fallback="error")
    def test_graph_shift_restores_python_thread_state(self):
        from _helpers.child_process import run_child_script

        result = run_child_script("""
import ctypes
import numpy as np
import jittor as jt
import torch

gil_held = ctypes.pythonapi.PyGILState_Check
gil_held.restype = ctypes.c_int
assert str(jt.flags.backend_fallback) == "error"
assert int(jt.core.backend_fallback_count()) == 0
values = [0, 1, 7, 15, 16, 127, 128, 255]
with jt.flag_scope(use_acl=1, use_cuda=1, backend_fallback="error"):
    source = torch.tensor(values, dtype=torch.uint8, device="npu:0")
    # The first GE compile must preserve its caller's Python thread state;
    # a second graph launch must remain usable in the same fresh process.
    for operation, expected in (
            (lambda value: value << 4, [(value << 4) & 255 for value in values]),
            (lambda value: value >> 4, [value >> 4 for value in values])):
        output = operation(source)
        torch.npu.synchronize()
        assert gil_held() == 1
        assert isinstance(output, jt.Var)
        assert output.dtype == torch.uint8 and tuple(output.shape) == (8,)
        assert output.device.type == "npu" and output.location() == "device"
        np.testing.assert_array_equal(output.detach().cpu().numpy(), expected)
    assert str(jt.flags.backend_fallback) == "error"
    assert int(jt.core.backend_fallback_count()) == 0
print("ACL first graph compile and subsequent Python/device execution completed")
""", env={"JT_BACKEND_FALLBACK": "error", "JT_ASYNC_EXECUTION": "0"}, text=True,
            crash_isolated=True, name="acl-ge-first-compile")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @jt.flag_scope(use_acl=1, use_cuda=1, backend_fallback="error")
    def test_npu_rng_round_trip_and_cuda_seed_noop(self):
        from unittest.mock import patch
        import os

        self.assertIs(torch.npu.random.get_rng_state, torch.npu.get_rng_state)
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0'}):
            self.assertFalse(torch.cuda.is_available())
            self.assertEqual(torch.cuda.device_count(), 0)
            torch.npu.manual_seed_all(712)
            saved = torch.npu.get_rng_state_all()
            torch.cuda.manual_seed_all(103)
            self.assertEqual(len(saved), torch.npu.device_count())
            for left, right in zip(saved, torch.npu.get_rng_state_all()):
                self.assertEqual(left.device.type, 'cpu')
                self.assertEqual(left.dtype, torch.uint8)
                np.testing.assert_array_equal(left.numpy(), right.numpy())
        devices = [torch.device('npu', i) for i in range(torch.npu.device_count())]
        expected = [torch.rand(19, device=device).cpu().numpy() for device in devices]
        torch.npu.random.set_rng_state_all(saved)
        for device, answer in zip(devices, expected):
            np.testing.assert_array_equal(torch.rand(19, device=device).cpu().numpy(), answer)
        torch.npu.set_rng_state(saved[0], devices[0])
        np.testing.assert_array_equal(torch.rand(19, device=devices[0]).cpu().numpy(), expected[0])

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_max_memory_reserved_reads_acl_pool_peak(self):
        device = torch.device("npu", torch.npu.current_device())
        torch.npu.empty_cache()
        baseline = jt.core.device_memory_reserved(device.index)
        tensor = torch.ones(4 * 1024 * 1024, device=device)
        _assert_acl_device(self, tensor)
        live = jt.core.device_memory_reserved(device.index)
        self.assertGreaterEqual(live, baseline + tensor.numel() * tensor.element_size())
        peak = torch.npu.max_memory_reserved(device=device)
        self.assertGreaterEqual(peak, live)
        self.assertEqual(peak, jt.core.device_memory_reserved_peak(device.index))
        for argument in (None, device.index, str(device)):
            self.assertEqual(torch.npu.max_memory_reserved(device=argument), peak)
        del tensor
        torch.npu.empty_cache()
        self.assertLess(jt.core.device_memory_reserved(device.index), live)
        self.assertEqual(torch.npu.max_memory_reserved(device), peak)
        with jt.flag_scope(use_sfrl_allocator=0):
            with self.assertRaisesRegex(NotImplementedError, "does not record NPU reservation peaks"):
                torch.npu.max_memory_reserved(device)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_sort_axes_options_and_projection_backward_matches_torch_npu(self):
        import inspect
        import json
        import os
        import subprocess
        import tempfile
        from _helpers.child_process import child_env, default_timeout

        oracle = os.environ.get("REAL_TORCH_PYTHON", "")
        if not oracle:
            if os.environ.get("JITTOR_REQUIRE_REAL_TORCH") == "1":
                self.fail("REAL_TORCH_PYTHON is required for sort gradients")
            self.skipTest("independent PyTorch is not configured")
        source = (
            "import torch\n"
            "assert not hasattr(torch, '_torch_compat_install_context')\n"
            "import torch_npu, numpy as np, json\n"
            "assert torch.npu.is_available()\n"
            "torch.npu.set_device(0)\n"
        )
        source += inspect.getsource(_sort_projection_records)
        source += "\nprint(json.dumps(_sort_projection_records(torch, 'npu:0')))\n"
        env = child_env(without_torch_mode=True, repo_paths=False)
        with tempfile.TemporaryDirectory() as cwd:
            result = subprocess.run(
                [oracle, "-c", source], env=env, cwd=cwd,
                capture_output=True, text=True, timeout=default_timeout())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        expected = json.loads(result.stdout.strip().splitlines()[-1])
        before = jt.core.backend_fallback_count()
        actual = _sort_projection_records(
            torch, "npu:0", lambda value: _assert_acl_device(self, value))
        self.assertEqual(len(actual), 12)
        self.assertEqual(actual, expected)
        self.assertEqual(jt.core.backend_fallback_count(), before)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_independent_frontend_tensor_executes_on_acl(self):
        source = torch.tensor([1.0, 2.0], device="npu", requires_grad=True)
        output = (source * source).sum()
        gradient, = torch.autograd.grad(output, source)
        self.assertIs(type(source), torch.Tensor)
        self.assertIs(type(output), torch.Tensor)
        self.assertIs(type(gradient), torch.Tensor)
        output.sync()
        gradient.sync()
        self.assertEqual(output.placement_backend, 2)
        self.assertEqual(gradient.placement_backend, 2)
        self.assertEqual(output.location(), "device")
        self.assertEqual(gradient.location(), "device")
        self.assertEqual(output.item(), 5.0)
        np.testing.assert_array_equal(gradient.detach().cpu().numpy(), [2.0, 4.0])

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_fused_adamw_bfloat16_matches_cann_two_steps(self):
        initial = [1.0, -2.0, 0.5, -0.25, 4.0, -8.0, 0.125, -0.0625]
        parameters = [
            torch.tensor(initial, dtype=torch.bfloat16).requires_grad_(True)
            for _ in range(2)
        ]
        optimizer = torch.optim.AdamW(
            parameters, lr=0.01, betas=(0.9, 0.999), eps=1e-8,
            weight_decay=0.1, fused=True)
        gradients = (
            [0.25, -0.5, 1.0, -2.0, 0.03125, -0.0625, 4.0, -8.0],
            [-0.125, 0.25, -0.5, 1.0, -0.015625, 0.03125, -2.0, 4.0],
        )
        expected_parameters = (
            [0.98828125, -1.984375, 0.490234375, -0.240234375,
             3.984375, -7.96875, 0.11474609375, -0.052490234375],
            [0.984375, -1.9765625, 0.486328125, -0.2373046875,
             3.984375, -7.96875, 0.11181640625, -0.0498046875],
        )

        with jt.log_capture_scope(
            log_v=0, log_vprefix="acl_op_exec.cc=100"
        ) as logs:
            for gradient, expected in zip(gradients, expected_parameters):
                for parameter in parameters:
                    parameter.grad = torch.tensor(
                        gradient, dtype=torch.bfloat16)
                optimizer.step()
                for parameter in parameters:
                    np.testing.assert_array_equal(
                        parameter.float().numpy(),
                        np.asarray(expected, dtype=np.float32),
                    )

        expected_moment = np.asarray(
            [0.010009765625, -0.02001953125, 0.0400390625, -0.080078125,
             0.001251220703125, -0.00250244140625, 0.16015625, -0.3203125],
            dtype=np.float32,
        )
        expected_variance = np.asarray(
            [7.82012939453125e-05, 0.00031280517578125, 0.001251220703125,
             0.0050048828125, 1.2218952178955078e-06,
             4.887580871582031e-06, 0.02001953125, 0.080078125],
            dtype=np.float32,
        )
        for parameter in parameters:
            state = optimizer.state[parameter]
            self.assertEqual(state["step"], 2.0)
            np.testing.assert_array_equal(
                state["exp_avg"].float().numpy(), expected_moment)
            np.testing.assert_array_equal(
                state["exp_avg_sq"].float().numpy(), expected_variance)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_adamw_bfloat16_state_scalar_stays_on_acl(self):
        parameter = torch.tensor([1.0, -2.0], dtype=torch.bfloat16)
        parameter.requires_grad_(True)
        optimizer = torch.optim.AdamW([parameter], lr=0.01)
        before = parameter.float().numpy().copy()

        with jt.log_capture_scope(
            log_v=0, log_vprefix="acl_op_exec.cc=100"
        ) as logs:
            (parameter * parameter).sum().backward()
            optimizer.step()
            after = parameter.float().numpy()

        self.assertEqual(str(parameter.dtype).replace("torch.", ""), "bfloat16")
        self.assertEqual(
            str(optimizer.state[parameter]["exp_avg"].dtype).replace("torch.", ""),
            "bfloat16",
        )
        self.assertEqual(
            str(optimizer.state[parameter]["exp_avg_sq"].dtype).replace("torch.", ""),
            "bfloat16",
        )
        self.assertTrue(np.isfinite(after).all())
        self.assertFalse(np.array_equal(after, before))

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_standard_rms_norm_bfloat16_matches_pytorch_order(self):
        class FixtureRMSNorm(torch.nn.Module):
            def __init__(self, weight):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(
                    weight, dtype=torch.bfloat16))
                self.variance_epsilon = 1e-6

            def forward(self, hidden_states):
                raise AssertionError("standard RMSNorm missed ACL dispatch")

        rng = np.random.RandomState(20260901)
        source_np = rng.randn(2, 3, 128).astype("float32")
        weight_np = rng.uniform(0.1, 1.2, size=(128,)).astype("float32")
        cotangent_np = rng.randn(2, 3, 128).astype("float32")
        source_bf = _bfloat16_round(source_np)
        weight_bf = _bfloat16_round(weight_np)
        cotangent_bf = _bfloat16_round(cotangent_np)

        module = FixtureRMSNorm(weight_bf)
        source = torch.tensor(
            source_bf, dtype=torch.bfloat16).requires_grad_(True)
        cotangent = torch.tensor(cotangent_bf, dtype=torch.bfloat16)
        output = module(source)
        cached = getattr(
            module.weight, "_torch_acl_rms_norm_unit_weight", None)
        repeated = module(source)
        self.assertIs(
            getattr(module.weight, "_torch_acl_rms_norm_unit_weight", None),
            cached,
        )
        grad_source, grad_weight = torch.autograd.grad(
            (output * cotangent).sum(), (source, module.weight)
        )
        with torch.no_grad():
            inference = module(source)
        values = _fetch_acl(
            self, [output, repeated, inference, grad_source, grad_weight],
            as_float=True)

        inverse_rms = np.float32(1.0) / np.sqrt(
            np.mean(
                source_bf * source_bf,
                axis=-1,
                keepdims=True,
                dtype=np.float32,
            ) + np.float32(1e-6)
        )
        normalized = source_bf * inverse_rms
        normalized_bf = _bfloat16_round(normalized)
        expected_output = _bfloat16_round(weight_bf * normalized_bf)
        grad_normalized = _bfloat16_round(cotangent_bf * weight_bf)
        mean_projection = np.mean(
            grad_normalized * normalized,
            axis=-1,
            keepdims=True,
            dtype=np.float32,
        )
        expected_grad_source = _bfloat16_round(
            inverse_rms * (grad_normalized - normalized * mean_projection)
        )
        expected_grad_weight = _bfloat16_round(np.sum(
            _bfloat16_round(cotangent_bf * normalized_bf),
            axis=(0, 1),
            dtype=np.float32,
        ))
        expected = (
            expected_output,
            expected_output,
            expected_output,
            expected_grad_source,
            expected_grad_weight,
        )
        for actual, reference in zip(values, expected):
            np.testing.assert_array_equal(actual, reference)
        self.assertIsNotNone(cached)
        self.assertEqual(str(cached.dtype).replace("torch.", ""), "bfloat16")

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_dual_rms_norm_bfloat16_matches_pytorch_order(self):
        rng = np.random.RandomState(20260902)
        first_np = rng.randn(2, 3, 128).astype("float32")
        second_np = rng.randn(2, 2, 128).astype("float32")
        first_weight_np = rng.uniform(0.1, 1.2, 128).astype("float32")
        second_weight_np = rng.uniform(0.1, 1.2, 128).astype("float32")

        first_bf = _bfloat16_round(first_np)
        second_bf = _bfloat16_round(second_np)
        first_weight_bf = _bfloat16_round(first_weight_np)
        second_weight_bf = _bfloat16_round(second_weight_np)
        first = torch.tensor(first_bf, dtype=torch.bfloat16)
        second = torch.tensor(second_bf, dtype=torch.bfloat16)
        first_weight = torch.tensor(first_weight_bf, dtype=torch.bfloat16)
        second_weight = torch.tensor(second_weight_bf, dtype=torch.bfloat16)

        with torch.no_grad(), jt.log_capture_scope(
                log_v=0, log_vprefix="acl_op_exec.cc=100") as logs:
            actual = jt.nn.dual_rms_norm(
                first, second, first_weight, second_weight, 1e-6)
            values = jt.fetch_sync([value.float() for value in actual])
            locations = tuple(value.location() for value in actual)

        def reference(value, weight):
            inverse_rms = np.float32(1.0) / np.sqrt(
                np.mean(
                    value * value, axis=-1, keepdims=True, dtype=np.float32
                ) + np.float32(1e-6)
            )
            normalized = _bfloat16_round(value * inverse_rms)
            return _bfloat16_round(weight * normalized)

        self.assertEqual(locations, ("device", "device"))
        np.testing.assert_array_equal(
            values[0], reference(first_bf, first_weight_bf))
        np.testing.assert_array_equal(
            values[1], reference(second_bf, second_weight_bf))

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_grouped_qk_rms_norm_rotary_matches_separate_ops(self):
        rng = np.random.RandomState(20260902)
        head_size = 128
        query_np = rng.randn(1, 16 * head_size).astype("float32")
        key_np = rng.randn(1, 8 * head_size).astype("float32")
        query_weight_np = rng.uniform(0.1, 1.2, head_size).astype("float32")
        key_weight_np = rng.uniform(0.1, 1.2, head_size).astype("float32")
        inv = 1.0 / (
            10000 ** (np.arange(0, head_size, 2) / head_size)
        )
        angles = np.arange(32)[:, None] * inv[None, :]
        cache_np = np.concatenate(
            (np.cos(angles), np.sin(angles)), axis=-1
        ).astype("float32")

        query = torch.tensor(query_np, dtype=torch.bfloat16)
        key = torch.tensor(key_np, dtype=torch.bfloat16)
        query_weight = torch.tensor(query_weight_np, dtype=torch.bfloat16)
        key_weight = torch.tensor(key_weight_np, dtype=torch.bfloat16)
        positions = torch.tensor([13], dtype=torch.int64)
        cache = torch.tensor(cache_np, dtype=torch.bfloat16)

        with torch.no_grad(), jt.log_capture_scope(
                log_v=0, log_vprefix="acl_op_exec.cc=100") as logs:
            actual = backend_hooks.acl_grouped_qk_rms_norm_rotary(
                positions, query, key, query_weight, key_weight,
                cache, head_size, head_size, True, 1e-6)
            query_view = query.reshape((1, 16, head_size))
            key_view = key.reshape((1, 8, head_size))
            reference_query, reference_key = jt.nn.dual_rms_norm(
                query_view, key_view, query_weight, key_weight, 1e-6)
            reference = jt.nn.rotary_embedding(
                positions,
                reference_query.reshape(query.shape),
                reference_key.reshape(key.shape),
                cache,
                head_size=head_size,
                rotary_dim=head_size,
                is_neox=True,
            )
            values = jt.fetch_sync([
                actual[0].float(), actual[1].float(),
                reference[0].float(), reference[1].float(),
            ])
            locations = actual[0].location(), actual[1].location()

        self.assertEqual(locations, ("device", "device"))
        np.testing.assert_array_equal(values[0], values[2])
        np.testing.assert_array_equal(values[1], values[3])

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_python_float_truediv_stays_on_acl(self):
        source_np = np.array([0.12345679, 1.2345679, 3.25], dtype=np.float32)
        scale = 0.28209479177387814
        source = torch.tensor(source_np, dtype=torch.float32)
        source.requires_grad_(True)

        with jt.log_capture_scope(
            log_v=0, log_vprefix="acl_op_exec.cc=100"
        ) as logs:
            quotient = source / scale
            reflected = scale / source
            gradient = torch.autograd.grad(
                (quotient + reflected).sum(), source
            )[0]
            self.assertEqual(str(quotient.dtype).replace("torch.", ""), "float32")
            self.assertEqual(str(reflected.dtype).replace("torch.", ""), "float32")
            quotient, reflected, gradient = jt.fetch_sync(
                [quotient, reflected, gradient]
            )

        scale32 = np.float32(scale)
        np.testing.assert_array_equal(quotient, source_np / scale32)
        np.testing.assert_array_equal(reflected, scale32 / source_np)
        np.testing.assert_allclose(
            gradient,
            np.float32(1.0) / scale32 - scale32 / (source_np * source_np),
            rtol=2e-6,
            atol=2e-6,
        )

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_python_float_mul_keeps_bfloat16_on_acl(self):
        source_np = _bfloat16_round(np.asarray(
            [1.0, -2.0, 3.5, -7.25], dtype=np.float32))
        scale = 128 ** -0.5
        source = torch.tensor(source_np, dtype=torch.bfloat16)

        with jt.log_capture_scope(
            log_v=0, log_vprefix="acl_op_exec.cc=100"
        ) as logs:
            scaled = source * scale
            reflected = scale * source
            self.assertEqual(str(scaled.dtype).replace("torch.", ""), "bfloat16")
            self.assertEqual(str(reflected.dtype).replace("torch.", ""), "bfloat16")
            scaled.sync()
            reflected.sync()
            values = jt.fetch_sync([scaled.float(), reflected.float()])

        expected = _bfloat16_round(source_np * np.float32(scale))
        np.testing.assert_array_equal(values[0], expected)
        np.testing.assert_array_equal(values[1], expected)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_roll_bfloat16_forward_backward_stays_on_acl(self):
        rng = np.random.RandomState(20260901)
        source_np = _bfloat16_round(rng.randn(2, 3, 8).astype("float32"))
        cotangent_np = _bfloat16_round(rng.randn(2, 3, 8).astype("float32"))
        source = torch.tensor(
            source_np, dtype=torch.bfloat16).requires_grad_(True)
        cotangent = torch.tensor(cotangent_np, dtype=torch.bfloat16)

        output = torch.roll(source, shifts=4, dims=-1)
        flat = torch.roll(source, shifts=5)
        gradient = torch.autograd.grad(
            (output * cotangent).sum(), source
        )[0]
        values = _fetch_acl(
            self, [output, flat, gradient], as_float=True)

        np.testing.assert_array_equal(values[0], np.roll(source_np, 4, axis=-1))
        np.testing.assert_array_equal(values[1], np.roll(source_np.reshape(-1), 5).reshape(source_np.shape))
        np.testing.assert_array_equal(values[2], np.roll(cotangent_np, -4, axis=-1))

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_nearest_interpolate_forward_backward_stays_on_acl(self):
        source_np = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
        for output_size in ((6, 8), (5, 7)):
            with self.subTest(output_size=output_size):
                source = torch.tensor(source_np, dtype=torch.float32)
                source.requires_grad_(True)

                with jt.log_capture_scope(
                    log_v=0, log_vprefix="acl_op_exec.cc=100"
                ) as logs:
                    output = torch.nn.functional.interpolate(
                        source, size=output_size, mode="nearest"
                    )
                    weight = torch.arange(
                        output.numel(), dtype=torch.float32
                    ).reshape(output.shape)
                    gradient = torch.autograd.grad(
                        (output * weight).sum(), source
                    )[0]
                    output, gradient = jt.fetch_sync([output, gradient])

                row_indices = np.floor(
                    np.arange(output_size[0]) * source_np.shape[2] / output_size[0]
                ).astype(np.int64)
                column_indices = np.floor(
                    np.arange(output_size[1]) * source_np.shape[3] / output_size[1]
                ).astype(np.int64)
                expected_output = np.take(
                    np.take(source_np, row_indices, axis=2), column_indices, axis=3
                )
                expected_weight = np.arange(
                    np.prod(expected_output.shape), dtype=np.float32
                ).reshape(expected_output.shape)
                expected_gradient = np.zeros_like(source_np)
                for output_row, input_row in enumerate(row_indices):
                    for output_column, input_column in enumerate(column_indices):
                        expected_gradient[:, :, input_row, input_column] += (
                            expected_weight[:, :, output_row, output_column]
                        )

                np.testing.assert_array_equal(output, expected_output)
                np.testing.assert_array_equal(gradient, expected_gradient)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_group_norm_forward_backward_stays_on_acl(self):
        source_np = np.random.RandomState(0).randn(2, 4, 3, 5).astype("float32")
        weight_np = np.array([0.5, 1.25, -0.75, 2.0], dtype="float32")
        bias_np = np.array([-0.2, 0.1, 0.3, -0.4], dtype="float32")
        loss_weight_np = np.random.RandomState(1).randn(2, 4, 3, 5).astype(
            "float32"
        )

        candidates = []
        native_dispatches = []
        acl_group_norm = registered_kernel("nn.group_norm", "acl")
        self.assertIsNotNone(acl_group_norm)

        def record_group_norm(*args):
            result = acl_group_norm(*args)
            native_dispatches.append(result is not None)
            return result

        with override_kernel("nn.group_norm", "acl", record_group_norm):
            self.assertTrue(jt.flags.use_acl)
            self.assertTrue(jt.flags.use_cuda)
            with jt.log_capture_scope(
                log_v=0, log_vprefix="acl_op_exec.cc=100"
            ) as logs:
                module = torch.nn.GroupNorm(2, 4, eps=1e-5)
                module.weight.assign(weight_np)
                module.bias.assign(bias_np)
                module_source = torch.tensor(source_np)
                module_source.requires_grad_(True)
                module_output = module(module_source)
                module_grads = torch.autograd.grad(
                    (module_output * torch.tensor(loss_weight_np)).sum(),
                    (module_source, module.weight, module.bias),
                )
                candidates.append(
                    jt.fetch_sync([module_output] + list(module_grads))
                )

                functional_source = torch.tensor(source_np)
                functional_weight = torch.tensor(weight_np)
                functional_bias = torch.tensor(bias_np)
                for value in (
                    functional_source, functional_weight, functional_bias
                ):
                    value.requires_grad_(True)
                functional_output = torch.nn.functional.group_norm(
                    functional_source, 2, functional_weight, functional_bias, 1e-5
                )
                functional_grads = torch.autograd.grad(
                    (functional_output * torch.tensor(loss_weight_np)).sum(),
                    (functional_source, functional_weight, functional_bias),
                )
                candidates.append(
                    jt.fetch_sync([functional_output] + list(functional_grads))
                )

        self.assertEqual(native_dispatches, [True, True])
        with jt.flag_scope(use_acl=0, use_cuda=0):
            reference_module = torch.nn.GroupNorm(2, 4, eps=1e-5)
            reference_module.weight.assign(weight_np)
            reference_module.bias.assign(bias_np)
            reference_source = torch.tensor(source_np)
            reference_source.requires_grad_(True)
            reference_output = reference_module(reference_source)
            reference_grads = torch.autograd.grad(
                (reference_output * torch.tensor(loss_weight_np)).sum(),
                (
                    reference_source,
                    reference_module.weight,
                    reference_module.bias,
                ),
            )
            reference = jt.fetch_sync([reference_output] + list(reference_grads))

        for candidate in candidates:
            for actual, expected in zip(candidate, reference):
                np.testing.assert_allclose(
                    actual, expected, rtol=2e-4, atol=2e-4
                )

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_batch_norm_eval_forward_backward_stays_on_acl(self):
        rng = np.random.RandomState(20260831)
        source_np = rng.randn(2, 4, 3, 5).astype("float32")
        weight_np = rng.randn(4).astype("float32")
        bias_np = rng.randn(4).astype("float32")
        mean_np = rng.randn(4).astype("float32")
        variance_np = (np.abs(rng.randn(4)) + 0.5).astype("float32")
        loss_weight_np = rng.randn(*source_np.shape).astype("float32")

        dispatches = []
        acl_batch_norm = registered_kernel("nn.batch_norm.eval", "acl")
        self.assertIsNotNone(acl_batch_norm)

        def record_batch_norm(*args):
            result = acl_batch_norm(*args)
            dispatches.append(result is not None)
            return result

        with override_kernel("nn.batch_norm.eval", "acl", record_batch_norm):
            module = torch.nn.BatchNorm2d(4)
            module.eval()
            module.weight.assign(weight_np).start_grad()
            module.bias.assign(bias_np).start_grad()
            module.running_mean.assign(mean_np)
            module.running_var.assign(variance_np)
            source = torch.tensor(source_np)
            source.requires_grad_(True)
            with jt.log_capture_scope(
                log_v=0, log_vprefix="acl_op_exec.cc=100"
            ) as logs:
                output = module(source)
                gradients = torch.autograd.grad(
                    (output * torch.tensor(loss_weight_np)).sum(),
                    (source, module.weight, module.bias),
                )
                candidate = jt.fetch_sync([output] + list(gradients))

        invstd = 1.0 / np.sqrt(variance_np + 1e-5)
        broadcast = (None, slice(None), None, None)
        normalized = (
            source_np - mean_np[broadcast]
        ) * invstd[broadcast]
        expected = [
            normalized * weight_np[broadcast] + bias_np[broadcast],
            loss_weight_np * weight_np[broadcast] * invstd[broadcast],
            (loss_weight_np * normalized).sum(axis=(0, 2, 3)),
            loss_weight_np.sum(axis=(0, 2, 3)),
        ]

        self.assertEqual(dispatches, [True])
        for actual, reference in zip(candidate, expected):
            np.testing.assert_allclose(
                actual, reference, rtol=2e-4, atol=2e-4
            )

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_layer_norm_forward_backward_stays_on_acl(self):
        rng = np.random.RandomState(20260831)
        source_np = rng.randn(2, 12, 32).astype("float32")
        weight_np = rng.randn(32).astype("float32")
        bias_np = rng.randn(32).astype("float32")
        loss_weight_np = rng.randn(*source_np.shape).astype("float32")

        module = torch.nn.LayerNorm(32)
        module.weight.assign(weight_np)
        module.bias.assign(bias_np)
        source = torch.tensor(source_np)
        source.requires_grad_(True)
        with jt.log_capture_scope(
            log_v=0, log_vprefix="acl_op_exec.cc=100"
        ) as logs:
            output = module(source)
            gradients = torch.autograd.grad(
                (output * torch.tensor(loss_weight_np)).sum(),
                (source, module.weight, module.bias),
            )
            candidate = jt.fetch_sync([output] + list(gradients))

        with jt.flag_scope(use_acl=0, use_cuda=0):
            reference_module = torch.nn.LayerNorm(32)
            reference_module.weight.assign(weight_np)
            reference_module.bias.assign(bias_np)
            reference_source = torch.tensor(source_np)
            reference_source.requires_grad_(True)
            reference_output = reference_module(reference_source)
            reference_gradients = torch.autograd.grad(
                (reference_output * torch.tensor(loss_weight_np)).sum(),
                (
                    reference_source,
                    reference_module.weight,
                    reference_module.bias,
                ),
            )
            reference = jt.fetch_sync(
                [reference_output] + list(reference_gradients)
            )

        for actual, expected in zip(candidate, reference):
            np.testing.assert_allclose(
                actual, expected, rtol=2e-4, atol=2e-4
            )

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_conv2d_without_bias_forward_backward_stays_on_acl(self):
        rng = np.random.RandomState(20260831)
        source_np = rng.randn(2, 3, 8, 8).astype("float32")
        weight_np = rng.randn(5, 3, 3, 3).astype("float32")
        loss_weight_np = rng.randn(2, 5, 8, 8).astype("float32")

        source = torch.tensor(source_np)
        weight = torch.tensor(weight_np)
        source.requires_grad_(True)
        weight.requires_grad_(True)
        with jt.log_capture_scope(
            log_v=0, log_vprefix="acl_op_exec.cc=100"
        ) as logs:
            output = torch.nn.functional.conv2d(
                source, weight, bias=None, padding=1
            )
            gradients = torch.autograd.grad(
                (output * torch.tensor(loss_weight_np)).sum(),
                (source, weight),
            )
            candidate = jt.fetch_sync([output] + list(gradients))

        with jt.flag_scope(use_acl=0, use_cuda=0):
            reference_source = torch.tensor(source_np)
            reference_weight = torch.tensor(weight_np)
            reference_source.requires_grad_(True)
            reference_weight.requires_grad_(True)
            reference_output = torch.nn.functional.conv2d(
                reference_source, reference_weight, bias=None, padding=1
            )
            reference_gradients = torch.autograd.grad(
                (reference_output * torch.tensor(loss_weight_np)).sum(),
                (reference_source, reference_weight),
            )
            reference = jt.fetch_sync(
                [reference_output] + list(reference_gradients)
            )

        for actual, expected in zip(candidate, reference):
            np.testing.assert_allclose(
                actual, expected, rtol=3e-4, atol=3e-4
            )

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_silu_forward_backward_stays_on_acl(self):
        source_np = np.array(
            [-4.0, -1.25, -0.1, 0.0, 0.75, 3.5, 5.9375],
            dtype="float32",
        )
        loss_weight_np = np.array(
            [0.25, -0.5, 1.5, 2.0, -1.0, 0.75, 1.0], dtype="float32"
        )

        self.assertTrue(jt.flags.use_acl)
        self.assertTrue(jt.flags.use_cuda)
        source = torch.tensor(source_np)
        source.requires_grad_(True)
        output = torch.nn.functional.silu(source)
        self.assertIs(type(output), torch.Tensor)
        gradient = torch.autograd.grad(
            (output * torch.tensor(loss_weight_np)).sum(), source
        )[0]
        candidate = _fetch_acl(self, [output, gradient])

        with jt.flag_scope(use_acl=0, use_cuda=0):
            reference_source = torch.tensor(source_np)
            reference_source.requires_grad_(True)
            reference_output = torch.nn.functional.silu(reference_source)
            reference_gradient = torch.autograd.grad(
                (reference_output * torch.tensor(loss_weight_np)).sum(),
                reference_source,
            )[0]
            reference = jt.fetch_sync([reference_output, reference_gradient])

        for actual, expected in zip(candidate, reference):
            np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)

        with jt.flag_scope(use_acl=1, use_cuda=1):
            self.assertTrue(jt.flags.use_acl)
            self.assertTrue(jt.flags.use_cuda)
            source_bf = torch.tensor(source_np, dtype=torch.bfloat16)
            source_bf.requires_grad_(True)
            loss_weight_bf = torch.tensor(loss_weight_np, dtype=torch.bfloat16)
            self.assertEqual(str(source_bf.dtype).replace("torch.", ""), "bfloat16")
            self.assertEqual(str(loss_weight_bf.dtype).replace("torch.", ""), "bfloat16")
            output_bf = torch.nn.functional.silu(source_bf)
            output_bf.sync()
            gradient_bf = torch.autograd.grad(
                (output_bf * loss_weight_bf).sum(), source_bf
            )[0]
            self.assertEqual(str(output_bf.dtype).replace("torch.", ""), "bfloat16")
            self.assertEqual(str(gradient_bf.dtype).replace("torch.", ""), "bfloat16")
            bf_values = _fetch_acl(self, [output_bf, gradient_bf])

        expected_output_bf = np.asarray(
            [-0.07177734375, -0.279296875, -0.047607421875,
             0.0, 0.5078125, 3.390625, 5.90625],
            dtype=np.float32,
        )
        expected_gradient_bf = np.asarray(
            [-0.01318359375, -0.0031585693359375, 0.67578125,
             1.0, -0.84375, 0.80078125, 1.015625],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(bf_values[0], expected_output_bf)
        np.testing.assert_array_equal(bf_values[1], expected_gradient_bf)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_silu_float16_forward_backward_stays_on_acl(self):
        from jittor._runtime.fallback import forbid_backend_fallbacks

        # Half-precision inputs, including saturated sigmoid tails, zero,
        # and SiLU's negative-slope region. The oracle evaluates the function
        # and its derivative independently in NumPy, rounding only the result.
        source_np = np.asarray(
            [-12.0, -8.0, -4.0, -1.25, -0.125, 0.0,
             0.125, 0.75, 3.5, 5.9375, 8.0, 12.0],
            dtype=np.float16,
        ).reshape(3, 4)
        cotangent_np = np.asarray(
            [0.25, -0.5, 1.5, 2.0, -1.0, 0.75,
             -0.25, 1.25, 0.5, -1.5, 2.0, -0.75],
            dtype=np.float16,
        ).reshape(3, 4)
        source_reference = source_np.astype(np.float32)
        sigmoid = 1.0 / (1.0 + np.exp(-source_reference))
        expected_output = (source_reference * sigmoid).astype(np.float16)
        expected_gradient = (
            cotangent_np.astype(np.float32)
            * sigmoid * (1.0 + source_reference * (1.0 - sigmoid))
        ).astype(np.float16)

        acl_silu = registered_kernel("nn.silu", "acl")
        self.assertIsNotNone(acl_silu)
        dispatches = []

        def record_silu(*args, **kwargs):
            result = acl_silu(*args, **kwargs)
            dispatches.append(result is not None)
            return result

        fallback_before = jt.core.backend_fallback_count()
        with forbid_backend_fallbacks(), override_kernel("nn.silu", "acl", record_silu):
            source = torch.tensor(
                source_np, dtype=torch.float16, device="npu", requires_grad=True)
            cotangent = torch.tensor(cotangent_np, dtype=torch.float16, device="npu")
            with torch.no_grad():
                inference = torch.nn.functional.silu(source)
            output = torch.nn.functional.silu(source)
            gradient = torch.autograd.grad((output * cotangent).sum(), source)[0]
            for value in (inference, output, gradient):
                self.assertIs(type(value), torch.Tensor)
                self.assertEqual(value.dtype, torch.float16)
                self.assertEqual(tuple(value.shape), source_np.shape)
            candidate = _fetch_acl(self, [inference, output, gradient])
        self.assertEqual(dispatches, [True, True])
        self.assertEqual(jt.core.backend_fallback_count(), fallback_before)
        for actual, expected in zip(
            candidate, [expected_output, expected_output, expected_gradient]
        ):
            self.assertTrue(np.isfinite(actual).all())
            np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_sdpa_forward_backward_stays_on_acl(self):
        rng = np.random.RandomState(20260830)
        shape = (2, 1, 64, 32)
        query_np, key_np, value_np, loss_weight_np = (
            rng.randn(*shape).astype("float32") * 0.1 for _ in range(4)
        )

        self.assertTrue(jt.flags.use_acl)
        self.assertTrue(jt.flags.use_cuda)
        inputs = [
            torch.tensor(value) for value in (query_np, key_np, value_np)
        ]
        for value in inputs:
            value.requires_grad_(True)
        with jt.log_capture_scope(
            log_v=0, log_vprefix="acl_op_exec.cc=100"
        ) as logs:
            output = torch.nn.functional.scaled_dot_product_attention(
                *inputs, dropout_p=0.0, is_causal=False
            )
            grads = torch.autograd.grad(
                (output * torch.tensor(loss_weight_np)).sum(), inputs
            )
            candidate = jt.fetch_sync([output] + list(grads))

        with jt.flag_scope(use_acl=0, use_cuda=0):
            reference_inputs = [
                torch.tensor(value) for value in (query_np, key_np, value_np)
            ]
            for value in reference_inputs:
                value.requires_grad_(True)
            reference_output = torch.nn.functional.scaled_dot_product_attention(
                *reference_inputs, dropout_p=0.0, is_causal=False
            )
            reference_grads = torch.autograd.grad(
                (reference_output * torch.tensor(loss_weight_np)).sum(),
                reference_inputs,
            )
            reference = jt.fetch_sync(
                [reference_output] + list(reference_grads)
            )

        for actual, expected in zip(candidate, reference):
            np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-5)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_sdpa_boolean_mask_layouts_stay_on_acl(self):
        # aclnnFlashAttentionScoreV2 broadcasts a boolean attenMask over batch
        # and heads itself, so the provider hands it the caller's mask instead
        # of expanding it to [b, n, s, s] (64 MiB at 2048 tokens, plus two
        # score-sized casts on the ACL backend). Every layout a caller may pass
        # still has to select the same keys as the composite path.
        rng = np.random.RandomState(20261029)
        shape = (2, 2, 8, 32)
        query_np, key_np, value_np, loss_weight_np = (
            rng.randn(*shape).astype("float32") * 0.1 for _ in range(4)
        )
        keep = rng.rand(shape[-2], shape[-2]) > 0.15
        keep[~keep.any(-1), 0] = True
        per_batch = np.stack([keep, np.roll(keep, 1, axis=0)])
        key_axis = np.ones(shape[-2], dtype=bool)
        key_axis[1:3] = False
        layouts = (
            keep[None, None],
            per_batch[:, None],
            key_axis[None, None, None],
        )
        candidates = []
        from jittor.backends.acl.kernels.ops import flashattention_op as attention
        provider = attention.scaled_dot_product_attention_acl
        backends = []
        for mask_np in layouts:
            # Place explicitly: under the shim the default device is the host
            # unless a test says otherwise (KI-TEST-016), and this case is
            # about where the provider runs, not about the default.
            inputs = [
                torch.tensor(value, device="npu")
                for value in (query_np, key_np, value_np)
            ]
            for value in inputs:
                value.requires_grad_(True)
            mask = torch.tensor(mask_np, device="npu")
            mask.requires_grad_(False)
            # Only the ACL provider writes `backend_name`; the default is the
            # same string, so start from a sentinel to tell "the provider
            # answered" from "something else ran".
            provider.backend_name = "unset"
            output = torch.nn.functional.scaled_dot_product_attention(
                *inputs,
                attn_mask=mask,
                dropout_p=0.0,
                is_causal=False,
            )
            grads = torch.autograd.grad(
                (output * torch.tensor(loss_weight_np, device="npu")).sum(), inputs
            )
            backends.append(provider.backend_name)
            for value in [output] + list(grads):
                _assert_acl_device(self, value)
            candidates.append(jt.fetch_sync([output] + list(grads)))

        self.assertEqual(backends, ["acl_flash_attention_score_v2"] * len(layouts))
        references = []
        with jt.flag_scope(use_acl=0, use_cuda=0):
            for mask_np in layouts:
                inputs = [
                    torch.tensor(value)
                    for value in (query_np, key_np, value_np)
                ]
                for value in inputs:
                    value.requires_grad_(True)
                output = torch.nn.functional.scaled_dot_product_attention(
                    *inputs,
                    attn_mask=torch.tensor(mask_np),
                    dropout_p=0.0,
                    is_causal=False,
                )
                grads = torch.autograd.grad(
                    (output * torch.tensor(loss_weight_np)).sum(), inputs
                )
                references.append(jt.fetch_sync([output] + list(grads)))

        for candidate, reference in zip(candidates, references):
            for actual, expected in zip(candidate, reference):
                np.testing.assert_allclose(
                    actual, expected, rtol=3e-5, atol=3e-5
                )

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_sdpa_causal_and_additive_backward_stay_on_acl(self):
        rng = np.random.RandomState(20260831)
        shape = (2, 2, 8, 32)
        query_np, key_np, value_np, loss_weight_np = (
            rng.randn(*shape).astype("float32") * 0.1 for _ in range(4)
        )
        additive_np = rng.randn(shape[-2], shape[-2]).astype("float32") * 0.05
        candidates = []
        native_dispatches = []
        acl_attention = registered_kernel("nn.scaled_dot_product_attention", "acl")
        self.assertIsNotNone(acl_attention)

        def record_attention(*args, **kwargs):
            result = acl_attention(*args, **kwargs)
            native_dispatches.append(result is not None)
            return result

        with override_kernel("nn.scaled_dot_product_attention", "acl", record_attention):
            with jt.log_capture_scope(
                log_v=0, log_vprefix="acl_op_exec.cc=100"
            ) as logs:
                for is_causal, mask_np in (
                    (True, None),
                    (False, additive_np),
                ):
                    inputs = [
                        torch.tensor(value)
                        for value in (query_np, key_np, value_np)
                    ]
                    for value in inputs:
                        value.requires_grad_(True)
                    mask = (
                        None if mask_np is None
                        else torch.tensor(mask_np).requires_grad_(False)
                    )
                    output = torch.nn.functional.scaled_dot_product_attention(
                        *inputs,
                        attn_mask=mask,
                        dropout_p=0.0,
                        is_causal=is_causal,
                    )
                    grads = torch.autograd.grad(
                        (output * torch.tensor(loss_weight_np)).sum(), inputs
                    )
                    candidates.append(jt.fetch_sync([output] + list(grads)))

        self.assertEqual(native_dispatches, [True, True])
        trainable_mask = torch.tensor(additive_np)
        trainable_mask.requires_grad_(True)
        self.assertIsNone(
            acl_attention(
                *(torch.tensor(value) for value in (
                    query_np, key_np, value_np
                )),
                attn_mask=trainable_mask,
            )
        )
        references = []
        with jt.flag_scope(use_acl=0, use_cuda=0):
            for is_causal, mask_np in (
                (True, None),
                (False, additive_np),
            ):
                inputs = [
                    torch.tensor(value)
                    for value in (query_np, key_np, value_np)
                ]
                for value in inputs:
                    value.requires_grad_(True)
                mask = None if mask_np is None else torch.tensor(mask_np)
                output = torch.nn.functional.scaled_dot_product_attention(
                    *inputs,
                    attn_mask=mask,
                    dropout_p=0.0,
                    is_causal=is_causal,
                )
                grads = torch.autograd.grad(
                    (output * torch.tensor(loss_weight_np)).sum(), inputs
                )
                references.append(jt.fetch_sync([output] + list(grads)))

        for candidate, reference in zip(candidates, references):
            for actual, expected in zip(candidate, reference):
                np.testing.assert_allclose(
                    actual, expected, rtol=3e-5, atol=3e-5
                )

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_relu_inplace_argument_stays_on_acl(self):
        source = torch.tensor([-2.0, -0.5, 1.0, 3.0], dtype=torch.float32)
        source.requires_grad_(True)
        relu = torch.nn.ReLU(inplace=True)
        leaky_relu = torch.nn.LeakyReLU(negative_slope=0.2, inplace=True)

        with jt.log_capture_scope(
            log_v=0, log_vprefix="acl_op_exec.cc=100"
        ) as logs:
            output = (
                relu(source)
                + torch.nn.functional.relu(source, inplace=True)
                + leaky_relu(source)
                + torch.nn.functional.leaky_relu(
                    source, negative_slope=0.2, inplace=True
                )
            )
            gradient = torch.autograd.grad(output.sum(), source)[0]
            self.assertTrue(output.is_cuda)
            self.assertTrue(gradient.is_cuda)
            output, gradient = jt.fetch_sync([output, gradient])

        self.assertTrue(relu.inplace)
        self.assertTrue(leaky_relu.inplace)
        self.assertEqual(leaky_relu.negative_slope, 0.2)
        np.testing.assert_allclose(output, [-0.8, -0.2, 4.0, 12.0])
        np.testing.assert_allclose(gradient, [0.4, 0.4, 4.0, 4.0])

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_empty_native_shapes_stay_on_device(self):
        native_shape = torch.ones((2, 3)).shape
        for shape in ((2, 3), [2, 3], native_shape):
            value = torch.empty(shape)
            value.sync()
            self.assertEqual(tuple(value.shape), (2, 3))
            self.assertTrue(value.is_cuda)
            self.assertEqual(value.location(), "device")

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_empty_cuda_tensor(self):
        device = torch.device("cuda")
        empty = torch.tensor([], dtype=torch.float32, device=device)
        self.assertEqual(empty.numel(), 0)
        self.assertTrue(empty.is_cuda)

        value = torch.tensor([1.0], dtype=torch.float32, device=device)
        joined = torch.cat((empty, value))
        np.testing.assert_array_equal(joined.cpu().numpy(), [1.0])

    def test_default_device_follows_execution_flag(self):
        with jt.flag_scope(use_acl=0, use_cuda=0):
            self.assertEqual(torch.get_default_device().type, "cpu")
        with jt.flag_scope(use_acl=1, use_cuda=1):
            self.assertEqual(torch.get_default_device().type, "cuda")

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_constant_pad_forward_backward_stays_on_acl(self):
        acl_pad = registered_kernel("nn.constant_pad", "acl")
        self.assertIsNotNone(acl_pad)
        calls = []

        def record_acl_pad(x, amounts, value):
            calls.append((tuple(amounts), value))
            return acl_pad(x, amounts, value)

        with override_kernel("nn.constant_pad", "acl", record_acl_pad):
            with jt.log_capture_scope(
                log_v=0, log_vprefix="acl_op_exec.cc=100"
            ) as logs:
                labels = torch.tensor([[1, 2, 3]], dtype=torch.int64)
                shifted = torch.nn.functional.pad(
                    labels, (0, 1), value=-100
                )[:, 1:]

                source = torch.tensor(
                    [[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32
                )
                source.requires_grad_(True)
                padded = torch.nn.functional.pad(
                    source, (1, 2, 2, 1), value=3.5
                )
                weight = torch.arange(
                    padded.numel(), dtype=torch.float32
                ).reshape(padded.shape)
                gradient = torch.autograd.grad(
                    (padded * weight).sum(), source
                )[0]
                self.assertTrue(shifted.is_cuda)
                self.assertTrue(padded.is_cuda)
                self.assertTrue(gradient.is_cuda)
                shifted, padded, gradient = jt.fetch_sync(
                    [shifted, padded, gradient]
                )

        np.testing.assert_array_equal(shifted, [[2, 3, -100]])
        np.testing.assert_array_equal(
            padded,
            [
                [3.5, 3.5, 3.5, 3.5, 3.5],
                [3.5, 3.5, 3.5, 3.5, 3.5],
                [3.5, 1.0, 2.0, 3.5, 3.5],
                [3.5, 3.0, 4.0, 3.5, 3.5],
                [3.5, 3.5, 3.5, 3.5, 3.5],
            ],
        )
        np.testing.assert_array_equal(gradient, [[11.0, 12.0], [16.0, 17.0]])

        self.assertEqual(calls, [((0, 1), -100), ((1, 2, 2, 1), 3.5)])

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_npu_int64_roll_stays_on_acl(self):
        from jittor._runtime.fallback import forbid_backend_fallbacks

        before = jt.core.backend_fallback_count()
        with jt.runtime.scope(backend_fallback="error"), forbid_backend_fallbacks():
            labels = torch.tensor([[-100, 10, 11, 2], [-100, 12, 13, 2]],
                                  dtype=torch.int64, device="npu:0")
            rolled = torch.roll(labels, -1, 1)
            _assert_acl_device(self, rolled)
            np.testing.assert_array_equal(
                rolled.detach().cpu().numpy(),
                [[10, 11, 2, -100], [12, 13, 2, -100]],
            )
        self.assertEqual(jt.core.backend_fallback_count() - before, 0)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_npu_bare_none_index_preserves_values_and_gradient(self):
        from jittor._runtime.fallback import forbid_backend_fallbacks

        before = jt.core.backend_fallback_count()
        with jt.runtime.scope(backend_fallback="error"), forbid_backend_fallbacks():
            for data in (np.array(3.0, dtype=np.float32),
                         np.array([2.0, -3.0, 4.0], dtype=np.float32)):
                with self.subTest(shape=data.shape):
                    source = torch.tensor(data, device="npu", requires_grad=True)
                    expanded = source[None]
                    self.assertEqual(tuple(expanded.shape), (1,) + data.shape)
                    _assert_acl_device(self, expanded)
                    (expanded * 2.0).sum().backward()
                    self.assertIsNotNone(source.grad)
                    self.assertEqual(tuple(source.grad.shape), data.shape)
                    _assert_acl_device(self, source)
                    _assert_acl_device(self, source.grad)
                    actual, gradient = _fetch_acl(
                        self, [expanded.detach().clone(), source.grad.detach().clone()])
                    np.testing.assert_array_equal(actual, data[None])
                    np.testing.assert_array_equal(
                        gradient, np.full(data.shape, 2.0, dtype=np.float32))
        self.assertEqual(jt.core.backend_fallback_count(), before)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_npu_bool_slice_assignment_uses_exact_device_payload(self):
        """CANN bool slice writes lower via exact int8 payload, no host fallback."""
        from jittor._runtime.fallback import forbid_backend_fallbacks

        before = jt.core.backend_fallback_count()
        with jt.runtime.scope(backend_fallback="error"), forbid_backend_fallbacks():
            scalar = torch.zeros((1, 1), dtype=torch.bool, device="npu")
            scalar[0, 0] = True
            self.assertEqual(scalar.dtype, torch.bool)
            np.testing.assert_array_equal(_fetch_acl(self, [scalar])[0], [[True]])

            column = torch.tensor([[True, False, True], [False, True, False]],
                                  dtype=torch.bool, device="npu")
            column[:, 1] = torch.tensor([True, False], dtype=torch.bool, device="npu")
            self.assertEqual(column.dtype, torch.bool)
            np.testing.assert_array_equal(_fetch_acl(self, [column])[0],
                                          [[True, True, True], [False, False, False]])

            broadcast = torch.zeros((3, 3), dtype=torch.bool, device="npu")
            broadcast[1:, :] = torch.tensor([True, False, True], dtype=torch.bool, device="npu")
            np.testing.assert_array_equal(
                _fetch_acl(self, [broadcast])[0],
                [[False, False, False], [True, False, True], [True, False, True]])

            stepped = torch.ones((2, 4), dtype=torch.bool, device="npu")
            stepped[:, ::2] = False
            np.testing.assert_array_equal(_fetch_acl(self, [stepped])[0],
                                          [[False, True, False, True],
                                           [False, True, False, True]])

            # Casting to int8 before truth conversion would turn +/-256 into 0.
            numeric = torch.zeros((1, 3), dtype=torch.bool, device="npu")
            numeric[:, :] = torch.tensor([[-256, 0, 256]], dtype=torch.int32, device="npu")
            self.assertEqual(numeric.dtype, torch.bool)
            np.testing.assert_array_equal(_fetch_acl(self, [numeric])[0], [[True, False, True]])

            narrow = torch.tensor([[-128, 0, 127]], dtype=torch.int8, device="npu")
            narrow[:, 1:2] = torch.tensor([[-1]], dtype=torch.int8, device="npu")
            self.assertEqual(narrow.dtype, torch.int8)
            np.testing.assert_array_equal(_fetch_acl(self, [narrow])[0], [[-128, -1, 127]])
        self.assertEqual(jt.core.backend_fallback_count() - before, 0)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_npu_single_bool_index_with_full_slices(self):
        """A boolean column index selects device coordinates, not host data."""
        from jittor._runtime.fallback import forbid_backend_fallbacks

        before = jt.core.backend_fallback_count()
        with jt.runtime.scope(backend_fallback="error"), forbid_backend_fallbacks():
            labels = torch.tensor([[-100, 11, -100, 13]], dtype=torch.int64, device="npu")
            mask = (labels != -100)[0]
            selected = labels[:, mask]
            self.assertEqual(tuple(selected.shape), (1, 2))
            self.assertEqual(selected.dtype, torch.int64)
            np.testing.assert_array_equal(_fetch_acl(self, [selected])[0], [[11, 13]])

            values = torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.]],
                                  device="npu", requires_grad=True)
            gathered = values[..., mask]
            gathered.sum().backward()
            np.testing.assert_array_equal(_fetch_acl(self, [gathered])[0], [[2., 4.], [6., 8.]])
            np.testing.assert_array_equal(_fetch_acl(self, [values.grad])[0],
                                          [[0., 1., 0., 1.], [0., 1., 0., 1.]])

            full = values[:, torch.ones(4, dtype=torch.bool, device="npu")]
            np.testing.assert_array_equal(_fetch_acl(self, [full])[0],
                                          [[1., 2., 3., 4.], [5., 6., 7., 8.]])

            # An all-false mask leaves CANN's Nonzero nothing to write.
            empty = values[:, torch.zeros(4, dtype=torch.bool, device="npu")]
            self.assertEqual(tuple(empty.shape), (2, 0))
            self.assertEqual(empty.dtype, values.dtype)
            empty_gradient = torch.autograd.grad(empty.sum(), values)[0]
            np.testing.assert_array_equal(_fetch_acl(self, [empty_gradient])[0],
                                          [[0., 0., 0., 0.], [0., 0., 0., 0.]])

            # More than one match: a bool sum would saturate at True and shape
            # the output for a single row.
            many = torch.arange(6, device="npu").reshape(2, 3)
            rows, columns = torch.nonzero(many > 0, as_tuple=True)
            np.testing.assert_array_equal(_fetch_acl(self, [rows])[0], [0, 0, 1, 1, 1])
            np.testing.assert_array_equal(_fetch_acl(self, [columns])[0], [1, 2, 0, 1, 2])
        self.assertEqual(jt.core.backend_fallback_count() - before, 0)

    @jt.flag_scope(use_acl=1, use_cuda=1)
    def test_npu_deterministic_policy_toggles_backend_and_restores_state(self):
        """The policy lives in the ACL runtime, not in a Python shadow flag."""
        from jittor._runtime.fallback import forbid_backend_fallbacks

        previous = torch.are_deterministic_algorithms_enabled()
        before = jt.core.backend_fallback_count()
        with jt.runtime.scope(backend_fallback="error"), forbid_backend_fallbacks():
            try:
                for enabled in (True, False, True):
                    torch.use_deterministic_algorithms(enabled)
                    self.assertEqual(torch.are_deterministic_algorithms_enabled(), enabled)
                    self.assertEqual(
                        bool(jt.core.backend_get_deterministic_algorithms()), enabled)
                    value = torch.ones((4,), device="npu").sum()
                    _assert_acl_device(self, value)
                    self.assertEqual(value.item(), 4)
                # Refused rather than silently ignored: a caller that asked to
                # be warned instead of stopped would get neither.
                with self.assertRaisesRegex(NotImplementedError, "warn_only"):
                    torch.use_deterministic_algorithms(False, warn_only=True)
                self.assertTrue(torch.are_deterministic_algorithms_enabled())
                with self.assertRaises(TypeError):
                    torch.use_deterministic_algorithms(1)
            finally:
                torch.use_deterministic_algorithms(previous)
            self.assertEqual(torch.are_deterministic_algorithms_enabled(), previous)
            self.assertEqual(jt.core.backend_fallback_count() - before, 0)
