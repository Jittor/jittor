"""Torch-grade serialization / state_dict round-trip tests for ``import torch``.

Part of the torch-grade test-suite rewrite (sibling of ``test_torch_compat_ops.py``).
Locks the *semantics* of the save/load and state_dict layer that ``jittor`` exposes
under the torch API: numeric values must survive a round-trip with zero error, module
parameters/buffers must be enumerable and reloadable, and numpy<->Var conversions must
be faithful. Runs on BOTH CPU and CUDA when the build has it.

Independent reference = the original numpy arrays (and a freshly-built module's forward
output), never jittor compared against itself.

Genuine jittor/torch divergences are ``@unittest.skip``-ped with a ``REASON:``:
  * ``torch.save``/``torch.load`` round-trip downcasts float64->float32 and
    int64->int32 (the portable-pickle reload goes through ``jt.array`` which narrows
    wide dtypes; the on-disk numpy data is the correct dtype, only the reload narrows).

Temp files are written under ``tempfile.mkdtemp()`` ($TMPDIR or /tmp) and cleaned up.

Run:  python -m pytest compat/tests/torch/test_torch_compat_serialize.py
      python -m pytest compat/tests/torch/test_torch_compat_serialize.py
"""

from _helpers import capability as _test_capability
import json
import os
import shutil
import struct
import tempfile
import unittest
import numpy as np
import torch
import jittor as jt
import jittor.nn as nn

# The legacy cuda sweep label also exercises the registered ACL/ROCm backend.
_DEVICES = [("cpu", 0)] + ([("cuda", 1)] if _test_capability.any_accelerator_enabled(backend=jt) else [])


def both_devices(fn):
    """Run ``fn(device_name)`` once per available device under the right flag scope."""
    for name, use_cuda in _DEVICES:
        with jt.flag_scope(use_cuda=use_cuda):
            actual_device = str(jt.empty((0,), dtype="float32").device)
            with torch.device(actual_device):
                probe = torch.empty((0,))
                assert str(probe.device) == actual_device
                fn(name)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="jt_serial_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def path(self, name):
        return os.path.join(self.tmp, name)

    def ac(self, got, ref, atol=1e-6, rtol=1e-6, msg=""):
        g = np.asarray(got); r = np.asarray(ref)
        self.assertEqual(tuple(g.shape), tuple(r.shape), f"shape {g.shape}!={r.shape}; {msg}")
        np.testing.assert_allclose(g, r, atol=atol, rtol=rtol, err_msg=msg)

    def ae(self, got, ref, msg=""):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref), err_msg=msg)


# ---------------------------------------------------------------------------
# torch.save / torch.load
# ---------------------------------------------------------------------------
class TestSafetensorsHardening(Base):
    """Aliased tensors are refused and corrupt files fail at open, as safetensors does."""

    def setUp(self):
        super().setUp()
        try:
            import safetensors
            import safetensors.torch as st
        except ImportError:
            self.skipTest("safetensors is not installed")
        self.st, self.error = st, safetensors.SafetensorError

    def _write(self, name, header, payload):
        path = self.path(name)
        with open(path, "wb") as handle:
            handle.write(self._raw(header, payload))
        return path

    def test_shared_storage_is_refused_and_distinct_tensors_round_trip(self):
        def body(dev):
            weight = torch.randn(3, 4, device=dev)
            layer = torch.nn.Linear(4, 4).to(dev)
            for name, tensors in (("same", {"a": weight, "b": weight}),
                                  ("tied", {"embed": layer.weight, "head": layer.weight})):
                path = self.path(f"{name}_{dev}.safetensors")
                with self.assertRaisesRegex(RuntimeError, "share memory"):
                    self.st.save_file(tensors, path)
                self.assertFalse(os.path.exists(path), f"{name} wrote a file {dev}")
                with self.assertRaisesRegex(RuntimeError, "share memory"):
                    self.st.save(tensors)
            path = self.path(f"distinct_{dev}.safetensors")
            self.st.save_file({"a": weight, "b": weight.clone()}, path)
            loaded = self.st.load_file(path)
            self.ae(loaded["a"].numpy(), weight.numpy(), f"distinct a {dev}")
            self.ae(loaded["b"].numpy(), weight.numpy(), f"distinct b {dev}")
        both_devices(body)

    def test_corrupt_headers_raise_safetensor_error_at_open(self):
        from safetensors import safe_open
        payload = np.arange(6, dtype=np.float32).tobytes()
        header = {"w": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}}
        raw_header = json.dumps(header).encode("utf-8")
        cases = {
            "header too small": b"\x01\x02",
            "header too large": struct.pack("<Q", 10 ** 9) + raw_header + payload,
            "invalid JSON": struct.pack("<Q", 5) + b"{abc}" + payload,
            "expected an object": struct.pack("<Q", 2) + b"[]" + payload,
            "invalid UTF-8": struct.pack("<Q", 2) + b"\xff\xfe" + payload,
            "not fully covered": struct.pack("<Q", len(raw_header)) + raw_header + payload[:-2],
            "invalid tensor info": self._raw({"w": {"dtype": "F32", "shape": [2, 3],
                                                    "data_offsets": [24, 0]}}, payload),
        }
        for message, data in cases.items():
            with self.subTest(message=message):
                path = self.path("corrupt.safetensors")
                with open(path, "wb") as handle:
                    handle.write(data)
                with self.assertRaisesRegex(self.error, message):
                    safe_open(path, framework="pt", device="cpu")
                with self.assertRaisesRegex(self.error, message):
                    self.st.load(data)
        path = self._write("ok.safetensors", header, payload)
        with safe_open(path, framework="pt", device="cpu") as reader:
            self.ae(reader.get_tensor("w").numpy(), np.arange(6, dtype=np.float32).reshape(2, 3))

    def test_payload_truncated_after_open_fails_explicitly(self):
        from safetensors import safe_open
        payload = np.arange(6, dtype=np.float32).tobytes()
        path = self._write("shrinks.safetensors", {
            "w": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}}, payload)
        with safe_open(path, framework="pt", device="cpu") as reader:
            with open(path, "rb+") as handle:
                handle.seek(-2, os.SEEK_END)
                handle.truncate()
            with self.assertRaisesRegex(EOFError, "short safetensors payload.*'w'"):
                reader.get_tensor("w")

    @staticmethod
    def _raw(header, payload):
        raw = json.dumps(header).encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw + payload


class TestSaveLoad(Base):
    def test_save_load_tensor_zero_error(self):
        x = np.random.RandomState(0).randn(3, 4, 5).astype("float32")
        def body(dev):
            p = self.path(f"t_{dev}.pkl")
            torch.save(torch.tensor(x), p)
            y = torch.load(p)
            self.ac(y.numpy(), x, atol=0, rtol=0, msg=f"tensor roundtrip {dev}")
        both_devices(body)

    def test_save_load_dict_of_tensors(self):
        rs = np.random.RandomState(1)
        a = rs.randn(2, 3).astype("float32")
        b = rs.randn(4).astype("float32")
        def body(dev):
            d = {"a": torch.tensor(a), "b": torch.tensor(b), "step": 7}
            p = self.path(f"d_{dev}.pkl")
            torch.save(d, p)
            e = torch.load(p)
            self.ac(e["a"].numpy(), a, atol=0, rtol=0, msg=f"dict a {dev}")
            self.ac(e["b"].numpy(), b, atol=0, rtol=0, msg=f"dict b {dev}")
            self.assertEqual(e["step"], 7, f"non-tensor value survives {dev}")
        both_devices(body)

    def test_save_load_nested_list(self):
        rs = np.random.RandomState(2)
        a = rs.randn(2, 2).astype("float32")
        b = rs.randn(3).astype("float32")
        def body(dev):
            obj = {"layers": [torch.tensor(a), torch.tensor(b)], "name": "net"}
            p = self.path(f"nested_{dev}.pkl")
            torch.save(obj, p)
            e = torch.load(p)
            self.ac(e["layers"][0].numpy(), a, atol=0, rtol=0, msg=f"nested0 {dev}")
            self.ac(e["layers"][1].numpy(), b, atol=0, rtol=0, msg=f"nested1 {dev}")
            self.assertEqual(e["name"], "net", f"nested name {dev}")
        both_devices(body)

    def test_save_load_module_state_dict_then_forward(self):
        # The real-world contract: persist a module, reload into a fresh one,
        # the reloaded module must produce identical output.
        rs = np.random.RandomState(3)
        x = rs.randn(2, 3, 8, 8).astype("float32")
        def body(dev):
            src = nn.Conv2d(3, 5, 3, padding=1)
            out_src = src(torch.tensor(x)).numpy()
            p = self.path(f"sd_{dev}.pkl")
            torch.save(src.state_dict(), p)
            sd = torch.load(p)
            dst = nn.Conv2d(3, 5, 3, padding=1)
            dst.load_state_dict(sd)
            out_dst = dst(torch.tensor(x)).numpy()
            self.ac(out_dst, out_src, atol=1e-5, msg=f"module roundtrip forward {dev}")
        both_devices(body)

    def test_save_load_dtypes_preserved(self):
        # Narrow dtypes survive the portable-pickle round-trip exactly.
        def body(dev):
            for dt in ["float32", "float16", "int32", "int16", "int8", "uint8", "bool"]:
                a = (np.arange(6) % 2).astype(dt) if dt == "bool" \
                    else np.arange(6).astype(dt)
                p = self.path(f"dt_{dt}_{dev}.pkl")
                torch.save(torch.from_numpy(a), p)
                y = torch.load(p)
                yn = y.numpy()
                self.assertEqual(yn.dtype.name, dt, f"dtype {dt} preserved {dev}")
                self.ae(yn, a, msg=f"dtype {dt} values {dev}")
        both_devices(body)

    def test_save_load_wide_dtypes_preserved(self):
        # fixed: _from_portable now reloads via from_numpy (preserves float64/int64)
        # instead of jt.array (which narrowed wide dtypes -> silent checkpoint downcast)
        def body(dev):
            for dt in ["float64", "int64"]:
                a = np.arange(6).astype(dt)
                p = self.path(f"wide_{dt}_{dev}.pkl")
                torch.save(torch.from_numpy(a), p)
                y = torch.load(p)
                self.assertEqual(y.numpy().dtype.name, dt,
                                 f"wide dtype {dt} preserved {dev}")
        both_devices(body)

    def test_save_syncs_pending_updates(self):
        def body(dev):
            p = self.path(f"pending_{dev}.pkl")
            x = torch.zeros(4)
            x.update(x + 3)
            torch.save({"x": x}, p)
            y = torch.load(p)["x"]
            self.ac(y.numpy(), np.full(4, 3, dtype=np.float32),
                    atol=0, rtol=0, msg=f"pending update saved {dev}")
        both_devices(body)


# ---------------------------------------------------------------------------
# module.state_dict / load_state_dict
# ---------------------------------------------------------------------------
class TestStateDict(Base):
    def test_state_dict_keys_and_values(self):
        def body(dev):
            m = nn.Conv2d(2, 3, 3)
            sd = m.state_dict()
            self.assertIn("weight", sd, f"weight key {dev}")
            self.assertIn("bias", sd, f"bias key {dev}")
            self.assertEqual(tuple(sd["weight"].shape), (3, 2, 3, 3),
                             f"weight shape {dev}")
            self.assertEqual(tuple(sd["bias"].shape), (3,), f"bias shape {dev}")
        both_devices(body)

    def test_state_dict_to_numpy(self):
        def body(dev):
            m = nn.Conv2d(2, 3, 3)
            sd = m.state_dict(to="numpy")
            self.assertIsInstance(sd["weight"], np.ndarray, f"numpy weight {dev}")
            # numpy view must equal the live Var
            live = dict(m.named_parameters())["weight"].numpy()
            self.ac(sd["weight"], live, atol=0, rtol=0, msg=f"state_dict numpy {dev}")
        both_devices(body)

    def test_load_state_dict_from_numpy_roundtrip(self):
        # state_dict(to="numpy") -> load_state_dict must restore the exact values.
        rs = np.random.RandomState(10)
        x = rs.randn(1, 2, 6, 6).astype("float32")
        def body(dev):
            src = nn.Conv2d(2, 4, 3)
            sd = src.state_dict(to="numpy")
            dst = nn.Conv2d(2, 4, 3)
            dst.load_state_dict(sd)
            for k, v in dst.named_parameters():
                self.ac(v.numpy(), sd[k], atol=0, rtol=0,
                        msg=f"param {k} restored {dev}")
            self.ac(dst(torch.tensor(x)).numpy(), src(torch.tensor(x)).numpy(),
                    atol=1e-5, msg=f"forward after load_state_dict {dev}")
        both_devices(body)

    def test_load_state_dict_modifies_target(self):
        # Loading must actually change the target's weights (not silently no-op).
        def body(dev):
            a = nn.Conv2d(2, 3, 3)
            b = nn.Conv2d(2, 3, 3)
            wa = dict(a.named_parameters())["weight"].numpy()
            wb = dict(b.named_parameters())["weight"].numpy()
            # random init makes them differ; after load they must match a.
            self.assertFalse(np.allclose(wa, wb), f"precondition differ {dev}")
            b.load_state_dict(a.state_dict())
            wb2 = dict(b.named_parameters())["weight"].numpy()
            self.ac(wb2, wa, atol=0, rtol=0, msg=f"load changed weights {dev}")
        both_devices(body)

    def test_load_state_dict_preserves_target_dtype(self):
        def body(dev):
            # torch.nn, not jittor.nn: ``.data`` is the torch frontend's
            # detached alias here, where the native one is the numpy view.
            dst = torch.nn.Linear(4, 3)
            dst.weight.data = dst.weight.data.bfloat16()
            dst.bias.data = dst.bias.data.bfloat16()
            src = {
                "weight": torch.ones_like(dst.weight.float()),
                "bias": torch.zeros_like(dst.bias.float()),
            }
            dst.load_state_dict(src)
            params = dict(dst.named_parameters())
            self.assertEqual(params["weight"].dtype, torch.bfloat16, f"weight dtype {dev}")
            self.assertEqual(params["bias"].dtype, torch.bfloat16, f"bias dtype {dev}")

        both_devices(body)

    def test_load_state_dict_preserves_target_device(self):
        def body(dev):
            dst = torch.nn.Linear(4, 3)
            before = {
                name: (int(value.placement_backend), int(value.device_id))
                for name, value in dst.named_parameters()
            }
            source = {
                name: value.detach().cpu()
                for name, value in torch.nn.Linear(4, 3).state_dict().items()
            }
            dst.load_state_dict(source)
            after = {
                name: (int(value.placement_backend), int(value.device_id))
                for name, value in dst.named_parameters()
            }
            self.assertEqual(after, before, f"target placement {dev}")
            output = dst(torch.ones((2, 4)))
            output.sync()
            self.assertEqual(
                int(output.placement_backend),
                next(iter(before.values()))[0],
                f"forward placement {dev}",
            )

        both_devices(body)

    def test_state_dict_load_state_dict_multilayer(self):
        # A small Sequential-like stack: keys are dotted submodule paths.
        rs = np.random.RandomState(11)
        x = rs.randn(2, 3, 8, 8).astype("float32")

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(3, 4, 3, padding=1)
                self.bn = nn.BatchNorm2d(4)
                self.conv2 = nn.Conv2d(4, 2, 3, padding=1)

            def execute(self, x):
                return self.conv2(self.bn(self.conv1(x)))

        def body(dev):
            src = Net(); src.eval()
            sd = src.state_dict()
            keys = set(sd.keys())
            self.assertTrue(any(k.startswith("conv1.") for k in keys),
                            f"dotted conv1 key {dev}: {sorted(keys)}")
            self.assertTrue(any("bn" in k and "running_mean" in k for k in keys),
                            f"bn running_mean in state_dict {dev}")
            out_src = src(torch.tensor(x)).numpy()
            dst = Net(); dst.eval()
            dst.load_state_dict(sd)
            out_dst = dst(torch.tensor(x)).numpy()
            self.ac(out_dst, out_src, atol=1e-4, msg=f"multilayer roundtrip {dev}")
        both_devices(body)


# ---------------------------------------------------------------------------
# named_parameters / parameters / named_buffers
# ---------------------------------------------------------------------------
class TestParamsBuffers(Base):
    def test_named_parameters_conv(self):
        def body(dev):
            m = nn.Conv2d(2, 3, 3)
            names = [k for k, _ in m.named_parameters()]
            self.assertIn("weight", names, f"weight param {dev}")
            self.assertIn("bias", names, f"bias param {dev}")
            for _, v in m.named_parameters():
                self.assertIsInstance(v, jt.Var, f"param is Var {dev}")
        both_devices(body)

    def test_parameters_count_matches_named(self):
        def body(dev):
            m = nn.Conv2d(3, 5, 3)
            self.assertEqual(len(list(m.parameters())),
                             len(list(m.named_parameters())),
                             f"parameters vs named_parameters count {dev}")
        both_devices(body)

    def test_batchnorm_buffers_vs_parameters(self):
        # running_mean/running_var/num_batches_tracked are BUFFERS, not parameters;
        # weight/bias are parameters. They must be disjoint.
        def body(dev):
            m = nn.BatchNorm2d(4)
            pnames = [k for k, _ in m.named_parameters()]
            bnames = [k for k, _ in m.named_buffers()]
            self.assertIn("weight", pnames, f"bn weight is param {dev}")
            self.assertIn("bias", pnames, f"bn bias is param {dev}")
            self.assertTrue(any("running_mean" in b for b in bnames),
                            f"running_mean is buffer {dev}: {bnames}")
            self.assertTrue(any("running_var" in b for b in bnames),
                            f"running_var is buffer {dev}: {bnames}")
            # buffers must NOT leak into parameters
            self.assertFalse(any("running_mean" in p for p in pnames),
                             f"running_mean not in params {dev}")
            self.assertFalse(any("running_var" in p for p in pnames),
                             f"running_var not in params {dev}")
        both_devices(body)

    def test_named_buffers_values_are_vars(self):
        def body(dev):
            m = nn.BatchNorm2d(3)
            for name, v in m.named_buffers():
                self.assertIsInstance(v, jt.Var, f"buffer {name} is Var {dev}")
        both_devices(body)


# ---------------------------------------------------------------------------
# from_numpy / .numpy()
# ---------------------------------------------------------------------------
class TestFromNumpy(Base):
    def test_from_numpy_roundtrip_values(self):
        rs = np.random.RandomState(20)
        a = rs.randn(3, 4).astype("float32")
        def body(dev):
            v = torch.from_numpy(a)
            self.assertIsInstance(v, jt.Var, f"from_numpy -> Var {dev}")
            self.ac(v.numpy(), a, atol=0, rtol=0, msg=f"from_numpy roundtrip {dev}")
        both_devices(body)

    def test_from_numpy_dtype_preserved_common(self):
        def body(dev):
            for dt in ["float32", "float16", "int32", "int16", "int8", "uint8", "bool"]:
                a = (np.arange(6) % 2).astype(dt) if dt == "bool" \
                    else np.arange(6).astype(dt)
                v = torch.from_numpy(a)
                self.assertEqual(v.numpy().dtype.name, dt,
                                 f"from_numpy dtype {dt} {dev}")
        both_devices(body)

    def test_from_numpy_wide_dtypes(self):
        # Unlike plain jt.array (which narrows), the torch-compat from_numpy
        # PRESERVES float64 and int64 (matching torch). This is the counterpart
        # to the skipped save/load wide-dtype case.
        def body(dev):
            for dt in ["float64", "int64"]:
                a = np.arange(6).astype(dt)
                v = torch.from_numpy(a)
                self.assertEqual(v.numpy().dtype.name, dt,
                                 f"from_numpy wide dtype {dt} {dev}")
                self.ae(v.numpy(), a, msg=f"from_numpy wide values {dt} {dev}")
        both_devices(body)

    def test_numpy_preserves_shape_and_multidim(self):
        rs = np.random.RandomState(21)
        a = rs.randn(2, 3, 4, 5).astype("float32")
        def body(dev):
            v = torch.from_numpy(a)
            out = v.numpy()
            self.assertEqual(out.shape, a.shape, f"numpy shape {dev}")
            self.ac(out, a, atol=0, rtol=0, msg=f"numpy 4d values {dev}")
        both_devices(body)

    def test_frombuffer_common_dtypes_and_offset(self):
        raw = np.arange(10, dtype=np.int32).tobytes()

        def body(dev):
            v = torch.frombuffer(raw, dtype=torch.int32, count=4, offset=8)
            self.assertEqual(v.numpy().dtype.name, "int32",
                             f"frombuffer dtype {dev}")
            self.ae(v.numpy(), np.arange(2, 6, dtype=np.int32),
                    msg=f"frombuffer values {dev}")
        both_devices(body)

    def test_frombuffer_requires_grad_registers_leaf(self):
        raw = np.asarray([1.0, 2.0, 3.0], dtype=np.float32).tobytes()

        def body(dev):
            # An unrelated live optimizer must not hide standalone input leaves.
            parameter = torch.nn.Parameter(torch.tensor([0.0]))
            optimizer = torch.optim.SGD([parameter], lr=0.1)
            v = torch.frombuffer(raw, dtype=torch.float32, requires_grad=True)
            self.assertFalse(v.is_stop_grad(), f"requires_grad leaf {dev}")
            loss = (v * v).sum()
            loss.backward()
            self.assertIsNotNone(optimizer)
            self.assertIsNotNone(v.grad, f"frombuffer grad populated {dev}")
            self.ac(v.grad.numpy(), np.asarray([2.0, 4.0, 6.0], dtype=np.float32),
                    msg=f"frombuffer grad {dev}")
        both_devices(body)


class TestStateDictTorchKeywords(unittest.TestCase):
    """``Module.state_dict`` accepts Torch's keyword arguments.

    Wrapper modules forward them straight through -- ms-swift's tuner base
    calls ``self.base_model.state_dict(destination=..., prefix=...,
    keep_vars=...)`` -- so rejecting them broke saving an adapted model even
    though the forward and backward passes were fine.
    """

    def _module(self):
        return jt.nn.Sequential(jt.nn.Linear(4, 4), jt.nn.ReLU(), jt.nn.Linear(4, 2))

    def test_prefix_is_applied_to_every_key(self):
        module = self._module()
        plain = set(module.state_dict().keys())
        self.assertTrue(plain)
        prefixed = set(module.state_dict(prefix="base_model.").keys())
        self.assertEqual(prefixed, {"base_model." + key for key in plain})

    def test_destination_is_updated_and_returned(self):
        module = self._module()
        destination = {"already": 1}
        returned = module.state_dict(destination=destination)
        self.assertIs(returned, destination)
        self.assertIn("already", returned)
        for key in module.state_dict():
            self.assertIn(key, returned)

    def test_keep_vars_false_detaches_without_changing_values(self):
        module = jt.nn.Linear(4, 4)
        live = module.state_dict()["weight"]
        detached = module.state_dict(keep_vars=False)["weight"]
        self.assertIs(live, module.weight)
        self.assertIsNot(detached, module.weight)
        np.testing.assert_array_equal(detached.numpy(), live.numpy())
        # No gradient reaches the parameter through a detached entry.
        through_detached = jt.grad((detached * 2).sum(), module.weight, retain_graph=True)
        self.assertEqual(float(np.abs(through_detached.numpy()).max()), 0.0)
        through_live = jt.grad((live * 2).sum(), module.weight)
        self.assertEqual(float(np.abs(through_live.numpy()).max()), 2.0)

    def test_default_still_returns_live_vars(self):
        module = jt.nn.Linear(4, 4)
        self.assertIs(module.state_dict()["weight"], module.weight)


if __name__ == "__main__":
    unittest.main(verbosity=2)

class TestRawNativePortable(Base):
    """Portable save accepts native Vars without installing Torch methods."""

    def _roundtrip(self, values, name):
        import io
        from jittor.compat.torch.serialization import portable
        jt.sync(list(values.values()), device_sync=False, weak_sync=False)
        before = {k: (type(v), int(v._storage_address), str(v.device),
                      int(v.placement_backend), int(v.device_id),
                      tuple(v.shape), tuple(v._storage_strides()),
                      int(v._storage_offset()), bool(v.requires_grad))
                  for k, v in values.items()}
        stream = io.BytesIO()
        torch.save(values, stream)
        after = {k: (type(v), int(v._storage_address), str(v.device),
                     int(v.placement_backend), int(v.device_id),
                     tuple(v.shape), tuple(v._storage_strides()),
                     int(v._storage_offset()), bool(v.requires_grad))
                 for k, v in values.items()}
        self.assertEqual(before, after, name)
        stream.seek(0)
        loaded = torch.load(stream, map_location='cpu')
        for k, v in values.items():
            self.assertEqual(tuple(loaded[k].shape), tuple(v.shape), k)
            self.assertEqual(loaded[k].stride(), tuple(v._storage_strides()), k)
            self.assertEqual(loaded[k].storage_offset(), int(v._storage_offset()), k)
            self.assertEqual(bool(loaded[k].requires_grad), bool(v.requires_grad), k)
            self.assertEqual(str(loaded[k].device), 'cpu', k)
            self.assertEqual(portable._jittor_dtype_name(loaded[k].dtype),
                             portable._jittor_dtype_name(v.dtype), k)
        self.assertFalse(hasattr(jt.Var, 'untyped_storage'))
        return loaded

    def test_raw_layouts_mixed_frontend_aliases_and_parameters(self):
        def body(dev):
            ref = np.arange(12, dtype=np.float32).reshape(3, 4)
            root = jt.array(ref)
            root.start_grad()
            physical = root._storage_permute((1, 0))
            packed = physical.contiguous()
            front = torch.Tensor(root, device=dev)
            parameter = torch.nn.Parameter(front, requires_grad=True)
            seed = root[:, 0:1]
            seed.sync()
            values = dict(root=root, offset=root[1:, 1:], overlap=root[:, 1:3],
                          transpose=physical, packed=packed, frontend=front,
                          parameter=parameter, repeated=root,
                          expanded=seed.expand((3, 3)),
                          scalar=jt.array(np.array(2.5, dtype=np.float32)),
                          empty=jt.empty((0,), 'float32'),
                          other_empty=jt.empty((0,), 'float32'),
                          empty_offset=root[3:3])
            expected = dict(root=ref, offset=ref[1:, 1:], overlap=ref[:, 1:3],
                            transpose=ref.T, packed=ref.T, frontend=ref,
                            parameter=ref, repeated=ref,
                            expanded=np.repeat(ref[:, 0:1], 3, axis=1),
                            scalar=np.array(2.5, dtype=np.float32),
                            empty=np.empty((0,), dtype=np.float32),
                            other_empty=np.empty((0,), dtype=np.float32),
                            empty_offset=ref[3:3])
            from jittor.compat.torch.serialization import portable
            _, _, groups = portable._snapshot_tensors(values)
            self.assertNotEqual(groups[id(values['empty'])], groups[id(values['other_empty'])])
            self.assertEqual(tuple(values['expanded']._storage_strides()), (4, 0))
            self.assertEqual(groups[id(values['expanded'])], groups[id(root)])
            loaded = self._roundtrip(values, dev)
            self.assertIs(loaded['root'], loaded['repeated'])
            self.assertIsNot(loaded['empty'], loaded['other_empty'])
            self.assertIsInstance(loaded['parameter'], torch.nn.Parameter)
            self.assertNotIsInstance(loaded['root'], torch.nn.Parameter)
            ptr = loaded['root'].untyped_storage().data_ptr()
            self.assertNotEqual(ptr, 0)
            for key in ('offset', 'overlap', 'transpose', 'frontend', 'parameter', 'expanded'):
                self.assertEqual(loaded[key].untyped_storage().data_ptr(), ptr, key)
            self.assertNotEqual(loaded['packed'].untyped_storage().data_ptr(), ptr)
            for key, want in expected.items():
                self.ae(loaded[key].numpy(), want)
                self.ae(values[key].numpy(), want)
            with torch.no_grad():
                loaded['root'][1, 1] = 77
            self.assertEqual(float(loaded['offset'][0, 0]), 77)
            self.assertEqual(float(loaded['transpose'][1, 1]), 77)
            self.ae(root.numpy(), ref)
        both_devices(body)

    def test_raw_siblings_keep_allocation_after_python_parent_release(self):
        import gc
        def body(dev):
            root = jt.array(np.arange(16, dtype=np.float32))
            left, right = root[1:5], root[10:16:2]
            jt.sync([left, right], device_sync=False, weak_sync=False)
            del root
            gc.collect()
            self.assertIsNone(left._storage_view_base_object())
            loaded = self._roundtrip({'left': left, 'right': right}, dev)
            self.ae(loaded['left'].numpy(), [1, 2, 3, 4])
            self.ae(loaded['right'].numpy(), [10, 12, 14])
            self.assertEqual(loaded['left'].untyped_storage().data_ptr(),
                             loaded['right'].untyped_storage().data_ptr())
            # A surviving short sibling still carries the original allocation.
            del right
            gc.collect()
            only = self._roundtrip({'left': left}, dev)['left']
            self.ae(only.numpy(), [1, 2, 3, 4])
        both_devices(body)

    def test_raw_sole_prefix_and_empty_survivors_preserve_backing_bytes(self):
        import gc
        def body(dev):
            ref = np.arange(16, dtype=np.float32)
            ref.view(np.uint32)[-2:] = [0x80000000, 0x7fc01234]
            for count in (4, 0):
                with self.subTest(device=dev, count=count):
                    root = jt.array(ref)
                    view = root[:count]
                    view.sync()
                    del root
                    gc.collect()
                    self.assertIsNone(view._storage_view_base_object())
                    self.assertEqual(int(view._storage_offset()), 0)
                    self.assertTrue(view._storage_is_contiguous())
                    original = view._storage_flat_view()
                    self.assertEqual(original.numpy().tobytes(), ref.tobytes())
                    del original
                    restored = self._roundtrip({'view': view}, dev)['view']
                    flat = restored._storage_flat_view()
                    self.assertEqual(int(flat.numel()) * int(flat.element_size()), ref.nbytes)
                    self.assertEqual(flat.numpy().tobytes(), ref.tobytes())
                    self.ae(restored.numpy(), ref[:count])
        both_devices(body)

    def test_raw_wide_and_dtype_views_preserve_physical_bytes(self):
        def body(dev):
            samples = [
                np.array([0x8000000000000000, 0x7ff8000000001234,
                          0x3ff0000000000001, 0], dtype=np.uint64).view(np.float64),
                np.array([2**60 + 3, -(2**60) + 7, 0, -1], dtype=np.int64),
                np.array([2**63 + 9, 2**64 - 1, 0, 1], dtype=np.uint64),
            ]
            for sample in samples:
                raw = jt.array(sample, dtype=sample.dtype.name)
                byte = jt.reinterpret_view(raw, (sample.nbytes,), 'uint8')
                loaded = self._roundtrip({'raw': raw, 'bytes': byte, 'tail': raw[1:]}, dev)
                self.ae(loaded['bytes'].numpy(), sample.view(np.uint8))
                self.assertEqual(loaded['raw'].numpy().tobytes(), sample.tobytes())
                self.assertEqual(raw.numpy().tobytes(), sample.tobytes())
                self.assertEqual(loaded['raw'].untyped_storage().data_ptr(),
                                 loaded['bytes'].untyped_storage().data_ptr())
            complex_values = np.array([1 + 2j, -3 - 4j], dtype=np.complex128)
            raw = jt.array(complex_values, dtype=complex_values.dtype.name)
            loaded = self._roundtrip({'raw': raw, 'tail': raw[1:]}, dev)
            self.assertEqual(loaded['raw'].numpy().tobytes(), complex_values.tobytes())
            bits = np.array([0x8000, 0x7fc3, 0x3f80, 0x0000], dtype=np.uint16)
            words = jt.array(bits, dtype=bits.dtype.name)
            bf16 = jt.reinterpret_view(words, (4,), 'bfloat16')
            loaded = self._roundtrip({'bf16': bf16, 'words': words}, dev)
            self.ae(loaded['bf16'].view(torch.uint16).numpy(), bits)
            self.ae(loaded['words'].numpy(), bits)
            # BF16 alone must not pass through a numeric float32 snapshot.
            loaded = self._roundtrip({'bf16': bf16}, dev)
            self.ae(loaded['bf16'].view(torch.uint16).numpy(), bits)
        both_devices(body)

    def test_raw_save_keeps_lazy_old_readers_and_pending_updates(self):
        def body(dev):
            raw = jt.array(np.arange(6, dtype=np.float32))
            raw.sync()
            old = raw + 10
            raw.update(raw + 3)
            loaded = self._roundtrip({'raw': raw}, dev)['raw']
            self.ae(loaded.numpy(), np.arange(6, dtype=np.float32) + 3)
            self.ae(raw.numpy(), np.arange(6, dtype=np.float32) + 3)
            self.ae(old.numpy(), np.arange(6, dtype=np.float32) + 10)
        both_devices(body)

    def test_raw_grouped_fetch_waits_and_recovers_after_copy_error(self):
        import threading
        import types
        from unittest import mock
        from jittor.compat.torch.serialization import portable
        real_fetch = jt.core.ops.fetch
        threads, calls = [], []
        raw = jt.array(np.arange(8, dtype=np.float32))
        values = {'left': raw[1:4], 'right': raw[4:8]}
        def delayed_fetch(operands, callback):
            calls.append(len(operands))
            def publish(*arrays):
                copies = [np.array(a, copy=True) for a in arrays]
                worker = threading.Timer(0.05, lambda: callback(*copies))
                threads.append(worker)
                worker.start()
            return real_fetch(operands, publish)
        try:
            with mock.patch.object(jt.core.ops, 'fetch', delayed_fetch):
                loaded = self._roundtrip(values, 'delayed')
            self.assertEqual(calls, [1])
            self.ae(loaded['right'].numpy(), [4, 5, 6, 7])
        finally:
            for worker in threads:
                worker.join(timeout=5)
                self.assertFalse(worker.is_alive())
        failure = ValueError('raw checkpoint copy failed')
        with mock.patch.object(portable, 'np', types.SimpleNamespace(
                array=mock.Mock(side_effect=failure))):
            with self.assertRaises(ValueError) as caught:
                portable._snapshot_tensors(values)
        self.assertIs(caught.exception, failure)
        loaded = self._roundtrip(values, 'after failure')
        self.ae(loaded['left'].numpy(), [1, 2, 3])
        self.ae(raw.numpy(), np.arange(8, dtype=np.float32))
        jt.sync_all()

    def test_raw_insufficient_storage_carrier_is_refused(self):
        from unittest import mock
        from jittor.compat.torch.serialization import portable
        raw = jt.array(np.arange(8, dtype=np.float32))
        values = {'left': raw[1:4], 'right': raw[4:8]}
        short = jt.array([0.0])
        with mock.patch.object(jt.Var, '_storage_flat_view', return_value=short):
            with self.assertRaisesRegex(RuntimeError, 'carrier does not cover saved views'):
                portable._snapshot_tensors(values)
        loaded = self._roundtrip(values, 'valid carrier')
        self.ae(loaded['right'].numpy(), [4, 5, 6, 7])
        self.ae(raw.numpy(), np.arange(8, dtype=np.float32))

    def test_raw_unknown_storage_width_is_refused(self):
        from unittest import mock
        from jittor.compat.torch.serialization import portable
        raw = jt.array([1.0])
        with mock.patch.object(portable, '_jittor_dtype_name', return_value='unknown'):
            with self.assertRaisesRegex(TypeError, 'unsupported checkpoint storage dtype'):
                portable._snapshot_tensors(raw)
        self.ae(self._roundtrip({'raw': raw}, 'known dtype')['raw'].numpy(), [1.0])


if __name__ == "__main__":
    unittest.main()
