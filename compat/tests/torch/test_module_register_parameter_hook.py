"""Regression tests for Module.register_parameter / register_buffer hook dispatch."""

import contextlib
import unittest

import torch
import torch.nn as nn


@contextlib.contextmanager
def _init_on_device_patch(device, include_buffers=False):
    """Exact monkey-patch pattern used by accelerate.init_empty_weights / init_on_device."""
    old_register_parameter = nn.Module.register_parameter
    old_register_buffer = nn.Module.register_buffer

    def register_empty_parameter(module, name, param):
        old_register_parameter(module, name, param)
        if param is not None:
            param_cls = type(module._parameters[name])
            kwargs = dict(module._parameters[name].__dict__)
            kwargs["requires_grad"] = param.requires_grad
            module._parameters[name] = param_cls(
                module._parameters[name].to(device), **kwargs
            )

    def register_empty_buffer(module, name, buffer, persistent=True):
        old_register_buffer(module, name, buffer, persistent=persistent)
        if buffer is not None:
            module._buffers[name] = module._buffers[name].to(device)

    nn.Module.register_parameter = register_empty_parameter
    if include_buffers:
        nn.Module.register_buffer = register_empty_buffer
    try:
        yield
    finally:
        nn.Module.register_parameter = old_register_parameter
        if include_buffers:
            nn.Module.register_buffer = old_register_buffer


class TestModuleRegisterParameterHook(unittest.TestCase):
    def test_monkeypatched_register_parameter_moves_standard_layers_to_meta(self):
        class CustomModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.empty((8, 4)))
                self.frozen = nn.Parameter(torch.empty((4,)), requires_grad=False)

        with _init_on_device_patch(torch.device("meta")):
            modules = {
                "custom": CustomModule(),
                "linear": nn.Linear(16, 8, bias=True),
                "linear_nobias": nn.Linear(16, 8, bias=False),
                "conv1d": nn.Conv1d(4, 8, 3),
                "conv2d": nn.Conv2d(4, 8, 3),
                "conv3d": nn.Conv3d(4, 8, 3),
                "convt2d": nn.ConvTranspose2d(4, 8, 3),
                "embedding": nn.Embedding(32, 16),
                "layernorm": nn.LayerNorm(16),
                "groupnorm": nn.GroupNorm(2, 8),
                "bn1d": nn.BatchNorm1d(8),
                "bn2d": nn.BatchNorm2d(8),
                "mha": nn.MultiheadAttention(16, 4),
                "lstm": nn.LSTM(8, 16),
            }

        for mod_name, mod in modules.items():
            params = list(mod.named_parameters())
            self.assertGreater(len(params), 0, f"{mod_name} should have parameters")
            for pname, param in params:
                self.assertEqual(
                    param.device.type,
                    "meta",
                    f"{mod_name}.{pname} expected meta device, got {param.device}",
                )
                self.assertTrue(
                    isinstance(param, nn.Parameter),
                    f"{mod_name}.{pname} lost nn.Parameter type: {type(param)}",
                )
                self.assertEqual(
                    getattr(param, "_mem_ptr_now", 0),
                    0,
                    f"{mod_name}.{pname} unexpectedly allocated storage",
                )

        self.assertFalse(modules["custom"].frozen.requires_grad)
        self.assertTrue(modules["custom"].weight.requires_grad)

    def test_reset_parameters_sees_meta_before_init_for_linear_conv2d_embedding(self):
        observed = {}

        class TrackedLinear(nn.Linear):
            def reset_parameters(self):
                observed["linear"] = self.weight.device.type
                super().reset_parameters()

        class TrackedConv2d(nn.Conv2d):
            def reset_parameters(self):
                observed["conv2d"] = self.weight.device.type
                super().reset_parameters()

        class TrackedEmbedding(nn.Embedding):
            def reset_parameters(self):
                observed["embedding"] = self.weight.device.type
                super().reset_parameters()

        with _init_on_device_patch(torch.device("meta")):
            TrackedLinear(16, 8)
            TrackedConv2d(4, 8, 3)
            TrackedEmbedding(32, 16)

        self.assertEqual(
            observed,
            {"linear": "meta", "conv2d": "meta", "embedding": "meta"},
        )

    def test_subclass_register_parameter_and_buffer_overrides_invoked_by_setattr(self):
        events = []

        class RecordingModule(nn.Module):
            def register_parameter(self, name, param):
                events.append(("param", name, param is None))
                super().register_parameter(name, param)

            def register_buffer(self, name, tensor, persistent=True):
                events.append(("buffer", name, tensor is None, persistent))
                super().register_buffer(name, tensor, persistent=persistent)

        m = RecordingModule()
        m.w = nn.Parameter(torch.zeros(4))
        m.w = None
        m.b = nn.Buffer(torch.ones(4), persistent=False)

        self.assertEqual(
            events,
            [
                ("param", "w", False),
                ("param", "w", True),
                ("buffer", "b", False, False),
            ],
        )
        self.assertIsNone(m.w)
        self.assertIn("w", m.__dict__["_parameter_names"])
        self.assertIn("b", m._buffers)

    def test_instance_bound_register_parameter_override_invoked_by_setattr(self):
        seen = []
        m = nn.Module()
        orig = m.register_parameter

        def custom_reg(name, param):
            seen.append((name, param is None))
            return orig(name, param)

        m.register_parameter = custom_reg
        m.p = nn.Parameter(torch.zeros(2))
        m.p = None
        self.assertEqual(seen, [("p", False), ("p", True)])
        self.assertIsNone(m.p)

    def test_monkeypatched_register_buffer_moves_batchnorm_buffers(self):
        with _init_on_device_patch(torch.device("meta"), include_buffers=True):
            bn = nn.BatchNorm2d(8)

        for bname, buf in bn.named_buffers():
            self.assertEqual(
                buf.device.type,
                "meta",
                f"bn.{bname} expected meta device, got {buf.device}",
            )

    def test_monkeypatched_register_parameter_moves_layers_to_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        target = torch.device("cuda:0")
        with _init_on_device_patch(target):
            linear = nn.Linear(16, 8)
            conv = nn.Conv2d(4, 8, 3)
            emb = nn.Embedding(32, 16)
        for mod in (linear, conv, emb):
            for pname, param in mod.named_parameters():
                self.assertEqual(param.device.type, "cuda", pname)

    def test_setattr_parameter_over_existing_attr_or_buffer_with_custom_hook(self):
        class OverwriteModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = None
                self.weight = nn.Parameter(torch.empty((4, 4)))
                self.register_buffer("buf", torch.ones(4))
                self.buf = nn.Parameter(torch.zeros(4))
                self.plain = torch.ones(4)
                self.plain = nn.Parameter(torch.zeros(4))

        with _init_on_device_patch(torch.device("meta")):
            mod = OverwriteModule()
            for pname in ("weight", "buf", "plain"):
                self.assertIn(pname, mod._parameters)
                self.assertNotIn(pname, mod._buffers)
                self.assertEqual(mod._parameters[pname].device.type, "meta")
            # Class-level attribute/method collision must still raise KeyError.
            with self.assertRaises(KeyError):
                mod.forward = nn.Parameter(torch.zeros(2))

        class FailingRegisterModule(nn.Module):
            def register_parameter(self, name, param):
                raise RuntimeError("boom")

        fm = FailingRegisterModule()
        orig_buf = torch.ones(3)
        fm.register_buffer("b", orig_buf)
        with self.assertRaisesRegex(RuntimeError, "boom"):
            fm.b = nn.Parameter(torch.zeros(3))
        # Failed registration must restore prior buffer slot atomically.
        self.assertIn("b", fm._buffers)
        self.assertIs(fm.b, orig_buf)

    def test_register_buffer_called_once_on_batchnorm_instancenorm_and_loss(self):
        from collections import Counter

        buf_counts = Counter()
        param_counts = Counter()
        old_reg_buf = nn.Module.register_buffer
        old_reg_param = nn.Module.register_parameter

        def counting_reg_buf(module, name, tensor, persistent=True):
            buf_counts[(type(module).__name__, name)] += 1
            return old_reg_buf(module, name, tensor, persistent=persistent)

        def counting_reg_param(module, name, param):
            param_counts[(type(module).__name__, name)] += 1
            return old_reg_param(module, name, param)

        nn.Module.register_buffer = counting_reg_buf
        nn.Module.register_parameter = counting_reg_param
        try:
            nn.BatchNorm2d(4)
            nn.InstanceNorm2d(4, track_running_stats=True)
            nn.CrossEntropyLoss(weight=torch.ones(4))
            nn.BCEWithLogitsLoss(weight=torch.ones(4), pos_weight=torch.ones(4))
            nn.Conv2d(4, 8, 3, bias=False)
        finally:
            nn.Module.register_buffer = old_reg_buf
            nn.Module.register_parameter = old_reg_param

        self.assertEqual(buf_counts[("BatchNorm2d", "running_mean")], 1)
        self.assertEqual(buf_counts[("BatchNorm2d", "running_var")], 1)
        self.assertEqual(param_counts[("BatchNorm2d", "weight")], 1)
        self.assertEqual(param_counts[("BatchNorm2d", "bias")], 1)
        self.assertEqual(buf_counts[("InstanceNorm2d", "running_mean")], 1)
        self.assertEqual(buf_counts[("InstanceNorm2d", "running_var")], 1)
        self.assertEqual(buf_counts[("InstanceNorm2d", "num_batches_tracked")], 1)
        self.assertEqual(buf_counts[("CrossEntropyLoss", "weight")], 1)
        self.assertEqual(buf_counts[("BCEWithLogitsLoss", "weight")], 1)
        self.assertEqual(buf_counts[("BCEWithLogitsLoss", "pos_weight")], 1)
        self.assertEqual(param_counts[("Conv2d", "weight")], 1)
        self.assertEqual(param_counts[("Conv2d", "bias")], 0)


if __name__ == "__main__":
    unittest.main()
