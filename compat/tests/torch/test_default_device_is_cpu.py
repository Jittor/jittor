"""A tensor with no `device=` belongs on the CPU, as in torch.

The shim reported the default device from `jt.flags.use_cuda`, which conflates
two things torch keeps apart: *the accelerator is enabled* and *the accelerator
is the default device*. CUDA being available never moves torch's default off
the CPU; only `set_default_device` does.

What the conflation cost: MiniMax-H3's VAE does `latent = latent.float().cpu()`
and then builds its normalisation constants with a plain `torch.tensor(...)`.
Under torch both sit on the CPU. Here the constants landed on cuda:0 and the
subtract died inside `device_copy_op` with "Expected all tensor inputs on the
same backend and device" -- 245 s into a generation, in code that is ordinary
torch.
"""
import unittest

import jittor as jt
import torch


def _name(tensor):
    return str(getattr(tensor, "device", "?")).split(":")[0]


class TestDefaultDeviceIsCpu(unittest.TestCase):
    def setUp(self):
        # `set_default_device` toggles `use_cuda` as part of its job, so a test
        # that calls it leaks that flag process-wide unless the flag is put back
        # too. The state-leak gate catches exactly this, and it caught this file.
        self._use_cuda = int(jt.flags.use_cuda)

    def tearDown(self):
        torch.set_default_device("cpu")
        jt.flags.use_cuda = self._use_cuda

    def test_tensor_without_device_is_cpu(self):
        with jt.flag_scope(use_cuda=1 if jt.has_cuda else 0):
            self.assertEqual(_name(torch.tensor([1.0, 2.0])), "cpu")

    def test_get_default_device_is_cpu(self):
        with jt.flag_scope(use_cuda=1 if jt.has_cuda else 0):
            self.assertEqual(str(torch.get_default_device()), "cpu")

    def test_a_cpu_tensor_and_a_fresh_constant_combine(self):
        # The H3 VAE shape, reduced.
        with jt.flag_scope(use_cuda=1 if jt.has_cuda else 0):
            latent = torch.ones((1, 4, 2, 2, 2)).float().cpu()
            mean = torch.tensor([0.1, 0.2, 0.3, 0.4]).view(1, 4, 1, 1, 1)
            self.assertEqual(_name(latent - mean), "cpu")

    @unittest.skipUnless(jt.has_cuda, "no CUDA device")
    def test_an_explicit_device_still_wins(self):
        with jt.flag_scope(use_cuda=1):
            self.assertEqual(_name(torch.tensor([1.0], device="cuda")), "cuda")

    @unittest.skipUnless(jt.has_cuda, "no CUDA device")
    def test_set_default_device_still_moves_it(self):
        # The point is not "always CPU"; it is "CPU until asked otherwise".
        with jt.flag_scope(use_cuda=1):
            torch.set_default_device("cuda")
            self.assertEqual(_name(torch.tensor([1.0])), "cuda")
            self.assertEqual(str(torch.get_default_device()).split(":")[0], "cuda")
            torch.set_default_device("cpu")
            self.assertEqual(_name(torch.tensor([1.0])), "cpu")

    @unittest.skipUnless(jt.has_cuda, "no CUDA device")
    def test_a_device_context_still_wins(self):
        # `with torch.device(d):` outranks the default, as in torch.
        with jt.flag_scope(use_cuda=1):
            with torch.device("cuda"):
                self.assertEqual(_name(torch.tensor([1.0])), "cuda")

    @unittest.skipUnless(jt.has_cuda, "no CUDA device")
    def test_like_factories_still_inherit(self):
        # `*_like` takes the source's device, not the default.
        with jt.flag_scope(use_cuda=1):
            source = torch.ones(3, device="cuda")
            self.assertEqual(_name(torch.zeros_like(source)), "cuda")


class _PackedDiff(torch.nn.Module):
    """Transformers' packed-sequence check, `masking_utils.py`, reduced."""

    def forward(self, position_ids):
        first = position_ids[:, :1] - 1
        diff = torch.diff(position_ids, prepend=first, dim=-1)
        return torch.cat([diff, position_ids], dim=-1)


class TestTheDefaultIsOnlyForConstructors(unittest.TestCase):
    """The default device answers *where a new tensor goes*, nothing more.

    It is not where an op puts its result. When every module call entered an
    ambient placement of "the default device", a whole forward ran under a CPU
    placement: `torch.diff(..., prepend=...)` on CUDA inputs built its
    concatenation buffer on the host and died in `setitem` -- Qwen3's first
    forward, every SD1.5 UNet step, BERT and ViT all failed on a GPU in
    ordinary `model.to("cuda")` code.
    """

    @unittest.skipUnless(jt.has_cuda, "no CUDA device")
    def test_a_forward_follows_its_inputs(self):
        with jt.flag_scope(use_cuda=1):
            ids = torch.arange(4, device="cuda").reshape(1, 4)
            out = _PackedDiff().to("cuda")(ids)
            self.assertEqual(_name(out), "cuda")
            self.assertEqual(out.cpu().tolist(), [[1, 1, 1, 1, 0, 1, 2, 3]])

    @unittest.skipUnless(jt.has_cuda, "no CUDA device")
    def test_a_bare_factory_inside_a_forward_is_still_cpu(self):
        # The other half: torch builds `torch.ones(2)` on the default device
        # whether or not it is called from a forward.
        class Factory(torch.nn.Module):
            def forward(self, x):
                return torch.ones(2)

        with jt.flag_scope(use_cuda=1):
            out = Factory()(torch.ones(2, device="cuda"))
            self.assertEqual(_name(out), "cpu")

    def test_a_module_built_without_a_device_is_cpu(self):
        with jt.flag_scope(use_cuda=1 if jt.has_cuda else 0):
            self.assertEqual(_name(torch.nn.Linear(2, 2).weight), "cpu")

    @unittest.skipUnless(jt.has_cuda, "no CUDA device")
    def test_optimizer_state_follows_its_parameters(self):
        with jt.flag_scope(use_cuda=1):
            model = torch.nn.Linear(4, 2).to("cuda")
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            before = model.weight.detach().clone()
            model(torch.ones(3, 4, device="cuda")).sum().backward()
            optimizer.step()
            self.assertEqual(_name(model.weight), "cuda")
            self.assertFalse(torch.equal(model.weight.detach().cpu(),
                                         before.cpu()))


class TestPublicDefaultDeviceContexts(unittest.TestCase):
    """The getter observes public context metadata without changing factories."""

    def setUp(self):
        import sys

        self._previous_default = torch.get_default_device()
        self._backend = sys.modules.get("jittor")
        self._use_cuda = (int(self._backend.flags.use_cuda)
                          if self._backend is not None else None)
        torch.set_default_device("cpu")

    def tearDown(self):
        torch.set_default_device(self._previous_default)
        if self._backend is not None:
            self._backend.flags.use_cuda = self._use_cuda

    def test_explicit_cpu_index_is_metadata_not_factory_spelling(self):
        with torch.device("cpu:0"):
            self.assertEqual(str(torch.get_default_device()), "cpu:0")
            self.assertEqual(str(torch.empty(0).device), "cpu")
        self.assertEqual(str(torch.get_default_device()), "cpu")

    def test_nested_cpu_meta_contexts_restore_innermost_metadata(self):
        with torch.device("meta:3"):
            self.assertEqual(str(torch.get_default_device()), "meta:3")
            with torch.device("cpu:0"):
                self.assertEqual(str(torch.get_default_device()), "cpu:0")
                with torch.device("meta"):
                    self.assertEqual(str(torch.get_default_device()), "meta")
                self.assertEqual(str(torch.get_default_device()), "cpu:0")
            self.assertEqual(str(torch.get_default_device()), "meta:3")
        self.assertEqual(str(torch.get_default_device()), "cpu")

    def test_same_context_object_can_be_reentered_and_reused(self):
        for name in ("cpu", "cpu:0", "meta", "meta:3"):
            context = torch.device(name)
            with context:
                self.assertEqual(str(torch.get_default_device()), name)
                with context:
                    self.assertEqual(str(torch.get_default_device()), name)
                self.assertEqual(str(torch.get_default_device()), name)
            self.assertEqual(str(torch.get_default_device()), "cpu")
            with context:
                self.assertEqual(str(torch.get_default_device()), name)
            self.assertEqual(str(torch.get_default_device()), "cpu")

    def test_context_exception_restores_default(self):
        with torch.device("meta:3"):
            with self.assertRaisesRegex(RuntimeError, "^public device scope failure$"):
                with torch.device("cpu:0"):
                    self.assertEqual(str(torch.get_default_device()), "cpu:0")
                    raise RuntimeError("public device scope failure")
            self.assertEqual(str(torch.get_default_device()), "meta:3")
        self.assertEqual(str(torch.get_default_device()), "cpu")

    def test_context_overrides_persistent_cpu_default_without_changing_it(self):
        torch.set_default_device("cpu")
        with torch.device("meta"):
            self.assertEqual(str(torch.get_default_device()), "meta")
        self.assertEqual(str(torch.get_default_device()), "cpu")
        torch.set_default_device(None)
        self.assertEqual(str(torch.get_default_device()), "cpu")

    def test_context_getter_is_thread_local(self):
        import threading

        entered = threading.Barrier(3, timeout=10)
        release = threading.Barrier(3, timeout=10)
        rows, errors = {}, []

        def worker(name):
            try:
                with torch.device(name):
                    rows[name] = str(torch.get_default_device())
                    entered.wait()
                    release.wait()
                    rows[name + "_held"] = str(torch.get_default_device())
                rows[name + "_after"] = str(torch.get_default_device())
            except BaseException as error:
                errors.append(error)
                entered.abort()
                release.abort()

        threads = [threading.Thread(target=worker, args=(name,)) for name in ("cpu:0", "meta:3")]
        for thread in threads:
            thread.start()
        try:
            entered.wait()
            self.assertEqual(str(torch.get_default_device()), "cpu")
            release.wait()
        finally:
            for thread in threads:
                thread.join(timeout=15)
            entered.abort()
            release.abort()
            for thread in threads:
                thread.join(timeout=1)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(errors, [])
        for name in ("cpu:0", "meta:3"):
            self.assertEqual(rows[name], name)
            self.assertEqual(rows[name + "_held"], name)
            self.assertEqual(rows[name + "_after"], "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_cuda_context_query_matches_factory_before_and_after(self):
        expected = "cuda:%d" % torch.cuda.current_device()
        with torch.device("cuda"):
            self.assertEqual(str(torch.get_default_device()), expected)
            self.assertEqual(str(torch.empty(0).device), expected)
            self.assertEqual(str(torch.get_default_device()), expected)
        self.assertEqual(str(torch.get_default_device()), "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_explicit_cuda_index_metadata_and_nested_cpu_meta(self):
        expected = "cuda:%d" % torch.cuda.current_device()
        with torch.device(expected):
            self.assertEqual(str(torch.get_default_device()), expected)
            with torch.device("meta:3"):
                self.assertEqual(str(torch.get_default_device()), "meta:3")
                with torch.device("cpu:0"):
                    self.assertEqual(str(torch.get_default_device()), "cpu:0")
                self.assertEqual(str(torch.get_default_device()), "meta:3")
            self.assertEqual(str(torch.get_default_device()), expected)
        self.assertEqual(str(torch.get_default_device()), "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_cuda_context_exception_restores_cpu(self):
        with self.assertRaisesRegex(RuntimeError, "^CUDA public scope failure$"):
            with torch.device("cuda"):
                self.assertEqual(torch.get_default_device().type, "cuda")
                raise RuntimeError("CUDA public scope failure")
        self.assertEqual(str(torch.get_default_device()), "cpu")
        self.assertEqual(str(torch.empty(0).device), "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_persistent_cuda_default_survives_public_cpu_override(self):
        torch.set_default_device("cuda")
        expected = "cuda:%d" % torch.cuda.current_device()
        try:
            self.assertEqual(str(torch.get_default_device()), expected)
            with torch.device("cpu"):
                self.assertEqual(str(torch.get_default_device()), "cpu")
                self.assertEqual(str(torch.empty(0).device), "cpu")
            self.assertEqual(str(torch.get_default_device()), expected)
        finally:
            torch.set_default_device("cpu")


class TestDefaultDeviceQueryInternalAllocationIsolation(unittest.TestCase):
    @unittest.skipUnless(jt.has_cuda, "no CUDA device")
    def test_public_cuda_context_wins_even_when_runtime_flag_is_off(self):
        with jt.flag_scope(use_cuda=0), torch.device("cuda"):
            self.assertEqual(torch.get_default_device().type, "cuda")
            self.assertEqual(int(jt.flags.use_cuda), 0)

    @unittest.skipUnless(jt.has_cuda, "no CUDA device")
    def test_input_local_cpu_allocation_does_not_change_public_cuda_query(self):
        from jittor._core.var import device_scope_like

        source = torch.ones(1, device="cpu")
        with jt.flag_scope(use_cuda=1), torch.device("cuda"):
            expected = str(torch.get_default_device())
            with device_scope_like(source, prefer_reference=True):
                self.assertEqual(str(torch.get_default_device()), expected)
                self.assertEqual(str(jt.empty((0,)).device), "cpu")
            self.assertEqual(str(torch.get_default_device()), expected)
            self.assertEqual(source.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
